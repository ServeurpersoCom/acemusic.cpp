// dit.h: ACE Music V1 Flash DiT (flow matching) via ggml
//
// Three towers of Qwen3.5 layers (qwen35.h). Two causal text encoders turn the
// caption and the lyrics into conditions, once per song. The backbone predicts
// the flow velocity of every audio frame from the sequence
//   [caption, lyrics, vocal reference, time, audio frames]
// It is bidirectional: attention is unmasked, every second GDN layer scans the
// sequence backwards, and the audio frames read the refiner rows of the last layers.
//
// Audio frame: proj_in([target_proj(latent), src_proj(source), mask_embed, time_embed])
//              + music_proj(music_embed(code)), a time mark every fifth frame
// Time token: MLP of the sinusoidal embedding of the flow time
// Velocity: flow_head(proj_out(backbone output of the audio frames))

#pragma once
#include "backend.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf-weights.h"
#include "langid.h"
#include "qwen35.h"
#include "timer.h"
#include "yyjson.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const int   DIT_GRAPH_NODES        = 4096;
static const int   DIT_TIME_MARK_INTERVAL = 5;         // audio frames per time mark
static const float DIT_TIMESTEP_PERIOD    = 10000.0f;  // longest period of the timestep sinusoid

struct DiT {
    Qwen35Tower          backbone, prompt, lyric;
    struct ggml_tensor * target_w, *target_b;                      // latent -> H
    struct ggml_tensor * src_w, *src_b;                            // source latent -> H
    struct ggml_tensor * in_w, *in_b;                              // [target, source, mask, time mark] 4H -> H
    struct ggml_tensor * mask_embed, *time_embed, *music_embed;    // F32 tables [H, 2], [H, marks], [E, codes]
    struct ggml_tensor * music_proj;                               // E -> H
    struct ggml_tensor * prompt_w, *prompt_b, *lyric_w, *lyric_b;  // text H -> H
    struct ggml_tensor * t0_w, *t0_b, *t2_w, *t2_b;                // timestep MLP
    struct ggml_tensor * null_vocal;                               // [H]
    struct ggml_tensor * out_w, *out_b, *flow_w, *flow_b;          // H -> H -> latent

    float         shift;                                           // time shift of the sampler grid
    const float * silence;  // [silence_rows, latent] in the mapping: the source of a generation
    int           silence_rows;

    GGUFModel            gf;      // stays mapped: the text encoders read their token rows from it
    LangID               langid;  // language of the lyrics a plan does not name, read from the mapping
    ggml_backend_t       backend;
    ggml_backend_t       cpu_backend;
    ggml_backend_sched_t sched;
    WeightCtx            wctx;

    // Graph cache of one window (avoids rebuild per solver evaluation)
    struct ggml_context * graph_ctx;
    std::vector<uint8_t>  graph_buf;                      // backing for graph_ctx
    struct ggml_cgraph *  graph;
    struct ggml_tensor *  in_value, *in_source;           // F32 [latent, T]
    struct ggml_tensor *  in_mask, *in_marks, *in_codes;  // I32 [T]
    struct ggml_tensor *  in_prompt, *in_lyric;           // F32 [text H, P], [text H, L]
    struct ggml_tensor *  in_t_freq;                      // F32 [timestep dim]
    struct ggml_tensor *  in_positions, *in_reverse;      // I32 [S]
    struct ggml_tensor *  graph_velocity;                 // F32 [latent, T]
    int                   graph_T, graph_P, graph_L;      // cached lengths (graph_T 0 = no cache)
};

// Load helpers
// ConvTranspose1d of kernel 1 (IC, OC, 1) -> its linear weight F32 [IC, OC]
static struct ggml_tensor * dit_load_conv_t(WeightCtx * wctx, const GGUFModel & gf, const std::string & name) {
    struct ggml_tensor * src = ggml_get_tensor(gf.meta, name.c_str());
    if (!src) {
        fprintf(stderr, "[GGUF] FATAL: tensor '%s' not found\n", name.c_str());
        exit(1);
    }
    const int64_t oc = src->ne[1], ic = src->ne[2];
    auto          flat = std::make_unique<float[]>((size_t) (ic * oc));
    auto          buf  = std::make_unique<float[]>((size_t) (ic * oc));
    qwen35_read_f32(gf, name.c_str(), 0, flat.get(), ic * oc);
    for (int64_t i = 0; i < ic; i++) {
        for (int64_t o = 0; o < oc; o++) {
            buf[(size_t) (o * ic + i)] = flat[(size_t) (i * oc + o)];
        }
    }
    struct ggml_tensor * t = ggml_new_tensor_2d(wctx->ctx, GGML_TYPE_F32, ic, oc);
    wctx->pending.push_back({ t, buf.get(), (size_t) (ic * oc) * sizeof(float), 0 });
    wctx->staging.push_back(std::move(buf));
    return t;
}

// Load model
static bool dit_load(DiT * m, const char * path) {
    m->gf = {};
    if (!gf_load(&m->gf, path)) {
        fprintf(stderr, "[DiT] FATAL: cannot load %s\n", path);
        return false;
    }
    const GGUFModel & gf   = m->gf;
    const char *      json = gf_get_str(gf, "acemusic-dit.config_json");
    yyjson_doc *      doc  = yyjson_read(json, strlen(json), 0);
    if (!doc) {
        fprintf(stderr, "[DiT] FATAL: no config json in %s\n", path);
        exit(1);
    }
    yyjson_val * root = yyjson_doc_get_root(doc);
    m->backbone.cfg   = qwen35_config(yyjson_obj_get(root, "tower"));
    m->prompt.cfg     = qwen35_config(yyjson_obj_get(root, "text_tower"));
    m->lyric.cfg      = m->prompt.cfg;
    m->shift          = (float) yyjson_get_num(yyjson_obj_get(yyjson_obj_get(root, "sampler"), "shift"));
    yyjson_doc_free(doc);

    BackendPair bp = backend_init("DiT", BACKEND_LANE_AUDIO);
    m->backend     = bp.backend;
    m->cpu_backend = bp.cpu_backend;
    m->sched       = backend_sched_new(bp, DIT_GRAPH_NODES);
    wctx_init(&m->wctx, (int) gguf_get_n_tensors(gf.gguf));
    WeightCtx * w = &m->wctx;

    qwen35_load_tower(&m->backbone, w, gf, "model.transformer.", "model.final_norm.weight");
    qwen35_load_tower(&m->prompt, w, gf, "prompt_encoder.transformer.", "prompt_encoder.norm.weight");
    qwen35_load_tower(&m->lyric, w, gf, "lyrics_encoder.transformer.", "lyrics_encoder.norm.weight");
    for (Qwen35Tower * t : { &m->backbone, &m->prompt, &m->lyric }) {
        t->use_flash_attn = bp.has_gpu;
        t->clamp_fp16     = false;
    }

    auto linear = [&](const std::string & name, struct ggml_tensor ** weight, struct ggml_tensor ** bias) {
        *weight = gf_load_tensor(w, gf, name + ".weight");
        *bias   = qwen35_load_f32(w, gf, name + ".bias", qwen35_identity);
    };
    linear("model.target_proj", &m->target_w, &m->target_b);
    linear("model.src_proj", &m->src_w, &m->src_b);
    linear("model.prompt_proj", &m->prompt_w, &m->prompt_b);
    linear("model.lyric_proj", &m->lyric_w, &m->lyric_b);
    linear("model.t_embed.mlp.0", &m->t0_w, &m->t0_b);
    linear("model.t_embed.mlp.2", &m->t2_w, &m->t2_b);
    linear("model.flow_head", &m->flow_w, &m->flow_b);
    // proj_in is a Conv1d of kernel 1 (OC, IC, 1): a linear weight as stored
    struct ggml_tensor * in = ggml_get_tensor(gf.meta, "model.proj_in.weight");
    m->in_w                 = gf_load_tensor(w, gf, "model.proj_in.weight", in->ne + 1, 2);
    m->in_b                 = qwen35_load_f32(w, gf, "model.proj_in.bias", qwen35_identity);
    m->out_w                = dit_load_conv_t(w, gf, "model.proj_out.weight");
    m->out_b                = qwen35_load_f32(w, gf, "model.proj_out.bias", qwen35_identity);
    m->mask_embed           = gf_load_tensor_f32(w, gf, "model.embeddings.mask_embed.weight");
    m->time_embed           = gf_load_tensor_f32(w, gf, "model.embeddings.time_embed.weight");
    m->music_embed          = gf_load_tensor_f32(w, gf, "model.embeddings.ace_music_token_embed.weight");
    m->music_proj           = gf_load_tensor(w, gf, "model.embeddings.ace_music_token_proj.weight");
    m->null_vocal           = gf_load_tensor_f32(w, gf, "model.vocal_ref_encoder.null_token");
    m->silence              = (const float *) gf_get_data(gf, "silence_latents");
    m->silence_rows         = (int) ggml_get_tensor(gf.meta, "silence_latents")->ne[1];
    if (!langid_load(&m->langid, gf) || !wctx_alloc(w, m->backend)) {
        exit(1);
    }

    m->graph_ctx = NULL;
    m->graph_T   = 0;
    fprintf(stderr, "[DiT] Loaded: backbone %dL H=%d, text encoders %dL H=%d, F32 activations\n",
            m->backbone.cfg.n_layers, m->backbone.cfg.hidden_size, m->prompt.cfg.n_layers, m->prompt.cfg.hidden_size);
    return true;
}

// Graph building
static struct ggml_tensor * dit_linear(struct ggml_context * ctx,
                                       struct ggml_tensor *  w,
                                       struct ggml_tensor *  b,
                                       struct ggml_tensor *  x) {
    return ggml_add(ctx, ggml_mul_mat(ctx, w, x), b);
}

static void dit_drop_graph(DiT * m) {
    if (m->graph_ctx) {
        ggml_backend_sched_reset(m->sched);
        ggml_free(m->graph_ctx);
        m->graph_ctx = NULL;
    }
    m->graph_T = 0;
}

// Text encoders
// Encode one text with its causal tower: token ids [n] -> hidden [n, text H] flat.
// The window graph loses its buffers to this one and is rebuilt on its next use.
static bool dit_encode_text(DiT *               m,
                            const Qwen35Tower & t,
                            const char *        table_name,
                            const int32_t *     ids,
                            int                 n,
                            float *             hidden) {
    Timer     timer;
    const int H = t.cfg.hidden_size;
    dit_drop_graph(m);

    std::vector<uint8_t>    buf(ggml_tensor_overhead() * DIT_GRAPH_NODES +
                                ggml_graph_overhead_custom(DIT_GRAPH_NODES, false));
    struct ggml_init_params p   = { buf.size(), buf.data(), true };
    struct ggml_context *   ctx = ggml_init(p);

    struct ggml_tensor * x         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, n);
    struct ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    struct ggml_tensor * mask      = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, n);
    ggml_set_input(x);
    ggml_set_input(positions);
    ggml_set_input(mask);
    struct ggml_tensor * y = qwen35_tower(ctx, t, x, positions, mask, NULL, 0);
    ggml_set_output(y);
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, DIT_GRAPH_NODES, false);
    ggml_build_forward_expand(graph, y);
    if (!ggml_backend_sched_alloc_graph(m->sched, graph)) {
        fprintf(stderr, "[DiT] FATAL: graph alloc failed for %d text tokens\n", n);
        ggml_free(ctx);
        return false;
    }

    // token rows from the mapped table, causal mask [query, key]
    // a row converts from the type the table ships in, quantized or not
    const size_t             row_size = ggml_row_size(ggml_get_tensor(m->gf.meta, table_name)->type, H);
    std::vector<float>       rows((size_t) n * H);
    std::vector<int32_t>     pos(n);
    std::vector<ggml_fp16_t> causal((size_t) n * n);
    for (int i = 0; i < n; i++) {
        qwen35_read_f32(m->gf, table_name, (size_t) ids[i] * row_size, rows.data() + (size_t) i * H, H);
        pos[i] = i;
        for (int j = 0; j < n; j++) {
            causal[(size_t) i * n + j] = ggml_fp32_to_fp16(j <= i ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(x, rows.data(), 0, rows.size() * sizeof(float));
    ggml_backend_tensor_set(positions, pos.data(), 0, pos.size() * sizeof(int32_t));
    ggml_backend_tensor_set(mask, causal.data(), 0, causal.size() * sizeof(ggml_fp16_t));

    ggml_backend_sched_graph_compute(m->sched, graph);
    ggml_backend_tensor_get(y, hidden, 0, (size_t) n * H * sizeof(float));
    fprintf(stderr, "[DiT] Encoded: %d tokens, %d nodes, %.0f ms\n", n, ggml_graph_n_nodes(graph), timer.ms());

    ggml_backend_sched_reset(m->sched);
    ggml_free(ctx);
    return true;
}

static bool dit_encode_prompt(DiT * m, const int32_t * ids, int n, float * hidden) {
    return dit_encode_text(m, m->prompt, "prompt_encoder.embed_tokens.weight", ids, n, hidden);
}

static bool dit_encode_lyric(DiT * m, const int32_t * ids, int n, float * hidden) {
    return dit_encode_text(m, m->lyric, "lyrics_encoder.embed_tokens.weight", ids, n, hidden);
}

// Backbone
// Build the velocity graph of one window: T audio frames after P caption and L lyric tokens
static void dit_build_graph(struct ggml_context * ctx, DiT * m, int T, int P, int L) {
    const int64_t H = m->backbone.cfg.hidden_size, S = P + L + 2 + T;
    m->in_value     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m->target_w->ne[0], T);
    m->in_source    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m->src_w->ne[0], T);
    m->in_mask      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    m->in_marks     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    m->in_codes     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    m->in_prompt    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m->prompt_w->ne[0], P);
    m->in_lyric     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m->lyric_w->ne[0], L);
    m->in_t_freq    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m->t0_w->ne[0]);
    m->in_positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
    m->in_reverse   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
    ggml_set_input(m->in_value);
    ggml_set_input(m->in_t_freq);
    // The inputs of the window are written once and read by every evaluation: flagged as
    // outputs too, the allocator never hands their buffers to a later node.
    for (struct ggml_tensor * t : { m->in_source, m->in_mask, m->in_marks, m->in_codes, m->in_prompt, m->in_lyric,
                                    m->in_positions, m->in_reverse }) {
        ggml_set_input(t);
        ggml_set_output(t);
    }

    // audio frames: [target, source, mask, time mark] 4H -> H, plus the music code
    struct ggml_tensor * a = dit_linear(ctx, m->target_w, m->target_b, m->in_value);
    a                      = ggml_concat(ctx, a, dit_linear(ctx, m->src_w, m->src_b, m->in_source), 0);
    a                      = ggml_concat(ctx, a, ggml_get_rows(ctx, m->mask_embed, m->in_mask), 0);
    a                      = ggml_concat(ctx, a, ggml_get_rows(ctx, m->time_embed, m->in_marks), 0);
    a                      = dit_linear(ctx, m->in_w, m->in_b, a);
    a = ggml_add(ctx, a, ggml_mul_mat(ctx, m->music_proj, ggml_get_rows(ctx, m->music_embed, m->in_codes)));

    // time token
    struct ggml_tensor * t = ggml_silu(ctx, dit_linear(ctx, m->t0_w, m->t0_b, m->in_t_freq));
    t                      = dit_linear(ctx, m->t2_w, m->t2_b, t);

    // [caption, lyrics, vocal reference, time, audio frames]
    struct ggml_tensor * x = dit_linear(ctx, m->prompt_w, m->prompt_b, m->in_prompt);
    x                      = ggml_concat(ctx, x, dit_linear(ctx, m->lyric_w, m->lyric_b, m->in_lyric), 1);
    x                      = ggml_concat(ctx, x, m->null_vocal, 1);
    x                      = ggml_concat(ctx, x, t, 1);
    x                      = ggml_concat(ctx, x, a, 1);

    x                 = qwen35_tower(ctx, m->backbone, x, m->in_positions, NULL, m->in_reverse, S - T);
    x                 = ggml_view_2d(ctx, x, H, T, x->nb[1], (size_t) (S - T) * x->nb[1]);
    m->graph_velocity = dit_linear(ctx, m->flow_w, m->flow_b, dit_linear(ctx, m->out_w, m->out_b, x));
}

// Set the window the next evaluations run on: its graph (cached per lengths) and every
// input that stays the same across the solver. Returns false on error.
static bool dit_set_window(DiT *           m,
                           const float *   prompt,  // [P, text H] flat
                           int             P,
                           const float *   lyric,   // [L, text H] flat
                           int             L,
                           const float *   source,  // [T, latent] flat
                           const int32_t * codes,   // [T] music codes
                           const int32_t * mask,    // [T] 1 on a frame to generate, 0 on padding
                           int             T) {
    const int S = P + L + 2 + T;
    if (m->graph_T != T || m->graph_P != P || m->graph_L != L) {
        dit_drop_graph(m);
        m->graph_buf.resize(ggml_tensor_overhead() * DIT_GRAPH_NODES +
                            ggml_graph_overhead_custom(DIT_GRAPH_NODES, false));
        struct ggml_init_params p   = { m->graph_buf.size(), m->graph_buf.data(), true };
        struct ggml_context *   ctx = ggml_init(p);

        dit_build_graph(ctx, m, T, P, L);
        ggml_set_output(m->graph_velocity);
        m->graph = ggml_new_graph_custom(ctx, DIT_GRAPH_NODES, false);
        ggml_build_forward_expand(m->graph, m->graph_velocity);
        if (!ggml_backend_sched_alloc_graph(m->sched, m->graph)) {
            fprintf(stderr, "[DiT] FATAL: graph alloc failed for S=%d\n", S);
            ggml_free(ctx);
            return false;
        }
        m->graph_ctx = ctx;
        m->graph_T   = T;
        m->graph_P   = P;
        m->graph_L   = L;
        fprintf(stderr, "[DiT] Graph: %d nodes, S=%d (P=%d, L=%d, T=%d)\n", ggml_graph_n_nodes(m->graph), S, P, L, T);
    }

    // a time mark every DIT_TIME_MARK_INTERVAL frames, 0 between them; positions and their reverse
    const int            n_marks = (int) m->time_embed->ne[1];
    std::vector<int32_t> marks(T), pos(S), rev(S);
    for (int i = 0; i < T; i++) {
        const int mark = i / DIT_TIME_MARK_INTERVAL + 1;
        marks[i]       = i % DIT_TIME_MARK_INTERVAL ? 0 : (mark < n_marks ? mark : n_marks - 1);
    }
    for (int i = 0; i < S; i++) {
        pos[i] = i;
        rev[i] = S - 1 - i;
    }
    ggml_backend_tensor_set(m->in_prompt, prompt, 0, ggml_nbytes(m->in_prompt));
    ggml_backend_tensor_set(m->in_lyric, lyric, 0, ggml_nbytes(m->in_lyric));
    ggml_backend_tensor_set(m->in_source, source, 0, ggml_nbytes(m->in_source));
    ggml_backend_tensor_set(m->in_codes, codes, 0, ggml_nbytes(m->in_codes));
    ggml_backend_tensor_set(m->in_mask, mask, 0, ggml_nbytes(m->in_mask));
    ggml_backend_tensor_set(m->in_marks, marks.data(), 0, ggml_nbytes(m->in_marks));
    ggml_backend_tensor_set(m->in_positions, pos.data(), 0, ggml_nbytes(m->in_positions));
    ggml_backend_tensor_set(m->in_reverse, rev.data(), 0, ggml_nbytes(m->in_reverse));
    return true;
}

// One solver evaluation on the window: latent [T, latent] at flow time `time` -> velocity [T, latent]
static void dit_velocity(DiT * m, const float * value, float time, float * velocity) {
    // sinusoidal embedding of the time: cosines then sines
    const int          dim = (int) m->in_t_freq->ne[0], half = dim / 2;
    std::vector<float> freq(dim);
    for (int i = 0; i < half; i++) {
        const float arg = time * expf(-logf(DIT_TIMESTEP_PERIOD) * (float) i / (float) half);
        freq[i]         = cosf(arg);
        freq[half + i]  = sinf(arg);
    }
    ggml_backend_tensor_set(m->in_t_freq, freq.data(), 0, ggml_nbytes(m->in_t_freq));
    ggml_backend_tensor_set(m->in_value, value, 0, ggml_nbytes(m->in_value));
    ggml_backend_sched_graph_compute(m->sched, m->graph);
    ggml_backend_tensor_get(m->graph_velocity, velocity, 0, ggml_nbytes(m->graph_velocity));
}

// Free
static void dit_free(DiT * m) {
    dit_drop_graph(m);
    ggml_backend_sched_free(m->sched);
    wctx_free(&m->wctx);
    gf_close(&m->gf);
    backend_release(BACKEND_LANE_AUDIO);
}
