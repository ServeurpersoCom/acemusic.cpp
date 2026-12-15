// audio-decoder.h: ACE Music V1 Flash spectral audio decoder (EAR_VAE2) via ggml
//
// Architecture: bottleneck(128->8192) -> block(1024->2048) -> split left / right
//               -> 7xblock per side -> conv(128->2,k=7) -> spectrum -> iSTFT
// Bottleneck: skip=linear(x) -> snake->linear->snake->linear->+skip, 1024 channels of 8 bins
// Block: skip=nearest_up(conv1x1(x)) -> snake->conv(k=3)->snake->convT->+skip
// Snake: x + sin^2(a * x) * inv_b, one factor pair per frequency bin
// ConvT: one plain conv with an output channel per phase, then the phases interleave
// Upsample: 2x2x1x1x1x1x1 = 4 frames and 2x2x2x2x4x2x2 = 256 bins per latent frame,
// iSTFT hop 480: 1920 samples per latent frame, T_audio = 1920 * T_latent.
//
// Activations are [time, frequency, channels], time fastest: a snake is the
// 2D pattern [T, F * C] with factors [1, F * C], the bottleneck output is the
// first 2D activation without a copy and a stereo side is a contiguous slice.
//
// The rewrite of the transposed convolutions as phase convolutions and the
// chunk ownership rule are adapted from src/cpp/convert/convert_audio_decoder.py
// and acemusic/backend/pytorch/audio_decoder.py of ACE-Music/ACE-Music-V1-Flash
// (Apache-2.0, see ACE-Music-V1-Flash.LICENSE).

#pragma once
#include "backend.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf-weights.h"
#include "istft.h"
#include "timer.h"

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

static const int AUDIO_DECODER_STREAM_BLOCKS = 7;  // per stereo side, after the pre-split block
static const int AUDIO_DECODER_BLOCKS        = 1 + AUDIO_DECODER_STREAM_BLOCKS;
static const int AUDIO_DECODER_SIDES         = 2;
static const int AUDIO_DECODER_SAMPLE_RATE   = 48000;
static const int AUDIO_DECODER_GRAPH_NODES   = 1024;

// Structs
struct AudioDecoderBlock {
    struct ggml_tensor * sa_in, *sb_in;    // snake alpha, 1/beta tiled on the input channels [1, F*IC]
    struct ggml_tensor * sa_mid, *sb_mid;  // snake alpha, 1/beta tiled on the output channels [1, F*OC]
    struct ggml_tensor * c1w, *c1b;        // conv1 F16 [3, 3, IC, OC], bias [1, 1, OC]
    struct ggml_tensor * ctw;              // conv_transpose as phases F16 [taps_t, taps_f, OC, stride_t*stride_f*OC]
    struct ggml_tensor * skw, *skb;        // projection F16 [1, 1, IC, OC], bias + conv_transpose bias [1, 1, OC]
    int                  stride_t, stride_f;
};

struct AudioDecoder {
    struct ggml_tensor *sa1, *sb1;  // bottleneck snake1 [1, 128]
    struct ggml_tensor *l1w, *l1b;  // linear1 F16 [1, 1, 128, 8192], bias [1, 1, 8192]
    struct ggml_tensor *sa2, *sb2;  // snake2 [1, 8192]
    struct ggml_tensor *l2w, *l2b;  // linear2 F16 [1, 1, 8192, 8192], bias [1, 1, 8192]
    struct ggml_tensor *skw, *skb;  // skip F16 [1, 1, 128, 8192], bias [1, 1, 8192]
    AudioDecoderBlock   blk[AUDIO_DECODER_BLOCKS];
    struct ggml_tensor *c2w, *c2b;  // output conv F16 [7, 7, 128, 2], bias [1, 1, 2]

    int   latent_channels;
    int   bins;            // frequency bins of the bottleneck output
    int   samples_per_latent;
    int   chunk, overlap;  // latent frames
    ISTFT istft;

    ggml_backend_t        backend;
    ggml_backend_t        cpu_backend;
    ggml_backend_sched_t  sched;
    ggml_backend_buffer_t buf;
    struct ggml_context * weight_ctx;  // holds weight tensor metadata

    // Graph cache for chunked decode (avoids rebuild per chunk)
    struct ggml_context * graph_ctx;
    std::vector<uint8_t>  graph_buf;  // backing for graph_ctx
    struct ggml_cgraph *  graph;
    struct ggml_tensor *  graph_input;
    struct ggml_tensor *  graph_output[AUDIO_DECODER_SIDES];  // spectrum [bins, frames, 2] per side
    int                   graph_T;                            // cached T_latent (0 = no cache)

    // Scratch buffers (reused across chunks)
    std::vector<float> scratch_in;  // transposed input [T * 128]
    std::vector<float> spectrum[AUDIO_DECODER_SIDES];
};

// Load helpers
// A release tensor in the mmapped GGUF. ne is in ggml order: the release shape reversed.
struct AudioDecoderSource {
    const float *   data;
    const int64_t * ne;
};

static AudioDecoderSource audio_decoder_source(const GGUFModel & gf, const std::string & name) {
    struct ggml_tensor * meta = ggml_get_tensor(gf.meta, name.c_str());
    if (!meta || meta->type != GGML_TYPE_F32) {
        fprintf(stderr, "[AudioDecoder] FATAL: F32 tensor '%s' not found\n", name.c_str());
        exit(1);
    }
    return { (const float *) gf_get_data(gf, name.c_str()), meta->ne };
}

// A weight tensor to create, its data kept in its final type until the backend buffer exists
struct AudioDecoderStage {
    struct ggml_tensor ** slot;
    enum ggml_type        type;
    int64_t               ne[4];
    std::vector<uint8_t>  data;
};

typedef std::vector<AudioDecoderStage> AudioDecoderStages;

// type is F32 or F16: kernels and matrices are cast to F16 here
static void audio_decoder_stage(AudioDecoderStages &       stages,
                                struct ggml_tensor **      slot,
                                enum ggml_type             type,
                                int64_t                    ne0,
                                int64_t                    ne1,
                                int64_t                    ne2,
                                int64_t                    ne3,
                                const std::vector<float> & values) {
    std::vector<uint8_t> data(values.size() * ggml_type_size(type));
    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(values.data(), (ggml_fp16_t *) data.data(), (int64_t) values.size());
    } else {
        memcpy(data.data(), values.data(), data.size());
    }
    AudioDecoderStage stage = {
        slot, type, { ne0, ne1, ne2, ne3 },
          std::move(data)
    };
    stages.push_back(std::move(stage));
}

static std::vector<float> audio_decoder_copy(const AudioDecoderSource & s, int64_t n) {
    return std::vector<float>(s.data, s.data + n);
}

// Snake factor [F], one per frequency bin -> [1, F*C]: element f + F*c is bin f.
// The bottleneck factors are per channel: [C] -> [1, C] with one "channel".
static void audio_decoder_stage_snake(AudioDecoderStages &  stages,
                                      struct ggml_tensor ** slot,
                                      const GGUFModel &     gf,
                                      const std::string &   name,
                                      int64_t               channels) {
    AudioDecoderSource s    = audio_decoder_source(gf, name);
    const int64_t      bins = s.ne[0];
    std::vector<float> d((size_t) (bins * channels));
    for (int64_t c = 0; c < channels; c++) {
        for (int64_t f = 0; f < bins; f++) {
            d[(size_t) (f + bins * c)] = s.data[f];
        }
    }
    audio_decoder_stage(stages, slot, GGML_TYPE_F32, 1, bins * channels, 1, 1, d);
}

// Linear or 1x1 conv weight (OC, IC) -> F16 [1, 1, IC, OC], the release order as is
static void audio_decoder_stage_linear(AudioDecoderStages &  stages,
                                       struct ggml_tensor ** slot,
                                       const GGUFModel &     gf,
                                       const std::string &   name) {
    AudioDecoderSource s = audio_decoder_source(gf, name);
    audio_decoder_stage(stages, slot, GGML_TYPE_F16, 1, 1, s.ne[0], s.ne[1], audio_decoder_copy(s, s.ne[0] * s.ne[1]));
}

// Conv weight (OC, KT, KF, IC) -> F16 [KT, KF, IC, OC]
static void audio_decoder_stage_conv(AudioDecoderStages &  stages,
                                     struct ggml_tensor ** slot,
                                     const GGUFModel &     gf,
                                     const std::string &   name) {
    AudioDecoderSource s  = audio_decoder_source(gf, name);
    const int64_t      ic = s.ne[0], kf = s.ne[1], kt = s.ne[2], oc = s.ne[3];
    std::vector<float> d((size_t) (kt * kf * ic * oc));
    for (int64_t o = 0; o < oc; o++) {
        for (int64_t t = 0; t < kt; t++) {
            for (int64_t f = 0; f < kf; f++) {
                for (int64_t i = 0; i < ic; i++) {
                    d[(size_t) (((o * ic + i) * kf + f) * kt + t)] = s.data[((o * kt + t) * kf + f) * ic + i];
                }
            }
        }
    }
    audio_decoder_stage(stages, slot, GGML_TYPE_F16, kt, kf, ic, oc, d);
}

// The kernel of a ConvTranspose2d is max(3, 2 * stride): an odd kernel is a stride of 1
static int audio_decoder_stride(int64_t kernel) {
    return kernel % 2 ? 1 : (int) (kernel / 2);
}

// ConvTranspose2d weight (OC, KT, KF, IC) -> the plain conv equal to it, F16
// [taps_t, taps_f, IC, stride_t*stride_f*OC], one output channel per phase.
// Per axis, with stride s, kernel K, padding (K - s) / 2 and taps = K / s:
// a conv of `taps` taps with padding taps / 2 = 1 computes sum(x[j - 1 + tap] * V[tap]).
// Its output j, for the phase kernel V[tap] = W[slot + s * (taps - 1 - tap)],
// is the transposed conv output s * j + slot - s / 2 (integer division, 0 for
// a stride of 1). Interleaving the phases (position s * j + slot) therefore
// puts output u at u + s / 2.
// Phase (slot_t, slot_f) of output channel o is channel slot_f + stride_f * (slot_t + stride_t * o),
// except on a block that doubles the frequency alone: there channel r + 2 * o holds the
// phase of output slot r, slot_f = 1 - r, which the graph reads as a strided view.
static void audio_decoder_stage_conv_t(AudioDecoderStages &  stages,
                                       struct ggml_tensor ** slot,
                                       const GGUFModel &     gf,
                                       const std::string &   name) {
    AudioDecoderSource s  = audio_decoder_source(gf, name);
    const int64_t      ic = s.ne[0], kf = s.ne[1], kt = s.ne[2], oc = s.ne[3];
    const int64_t      st = audio_decoder_stride(kt), sf = audio_decoder_stride(kf);
    const int64_t      tt = kt / st, tf = kf / sf;
    std::vector<float> d((size_t) (tt * tf * ic * st * sf * oc));
    for (int64_t o = 0; o < oc; o++) {
        for (int64_t slot_t = 0; slot_t < st; slot_t++) {
            for (int64_t slot_f = 0; slot_f < sf; slot_f++) {
                const int64_t r     = st == 1 && sf == 2 ? 1 - slot_f : slot_f;
                const int64_t phase = r + sf * (slot_t + st * o);
                for (int64_t tap_t = 0; tap_t < tt; tap_t++) {
                    for (int64_t tap_f = 0; tap_f < tf; tap_f++) {
                        const int64_t t   = slot_t + st * (tt - 1 - tap_t);
                        const int64_t f   = slot_f + sf * (tf - 1 - tap_f);
                        const float * src = s.data + ((o * kt + t) * kf + f) * ic;
                        for (int64_t i = 0; i < ic; i++) {
                            d[(size_t) (((phase * ic + i) * tf + tap_f) * tt + tap_t)] = src[i];
                        }
                    }
                }
            }
        }
    }
    audio_decoder_stage(stages, slot, GGML_TYPE_F16, tt, tf, ic, st * sf * oc, d);
}

// Bias [C] -> [1, 1, C], plus a second bias of the same size when named
static void audio_decoder_stage_bias(AudioDecoderStages &  stages,
                                     struct ggml_tensor ** slot,
                                     const GGUFModel &     gf,
                                     const std::string &   name,
                                     const std::string &   name2 = "") {
    AudioDecoderSource s = audio_decoder_source(gf, name);
    std::vector<float> d = audio_decoder_copy(s, s.ne[0]);
    if (!name2.empty()) {
        AudioDecoderSource s2 = audio_decoder_source(gf, name2);
        for (size_t c = 0; c < d.size(); c++) {
            d[c] += s2.data[c];
        }
    }
    audio_decoder_stage(stages, slot, GGML_TYPE_F32, 1, 1, s.ne[0], 1, d);
}

// Load model
static bool audio_decoder_load(AudioDecoder * m, const char * path) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path)) {
        fprintf(stderr, "[AudioDecoder] FATAL: cannot load %s\n", path);
        return false;
    }

    m->latent_channels    = (int) gf_get_u32(gf, "acemusic-decoder.latent_channels");
    m->samples_per_latent = (int) gf_get_u32(gf, "acemusic-decoder.samples_per_latent");
    m->chunk              = (int) gf_get_u32(gf, "acemusic-decoder.chunk_frames");
    m->overlap            = (int) gf_get_u32(gf, "acemusic-decoder.chunk_overlap");
    istft_init(&m->istft, (int) gf_get_u32(gf, "acemusic-decoder.fft_size"),
               (int) gf_get_u32(gf, "acemusic-decoder.hop_size"));

    // Phase 1: rearrange the release tensors, shapes come from the GGUF. A block
    // stages its snake factors once per channel count it is applied to.
    AudioDecoderStages stages;
    std::string        pfx = "bottleneck_block";
    audio_decoder_stage_snake(stages, &m->sa1, gf, pfx + ".act.alpha", 1);
    audio_decoder_stage_snake(stages, &m->sb1, gf, pfx + ".act.inverse_beta", 1);
    audio_decoder_stage_linear(stages, &m->l1w, gf, pfx + ".conv1.weight");
    audio_decoder_stage_bias(stages, &m->l1b, gf, pfx + ".conv1.bias");
    audio_decoder_stage_snake(stages, &m->sa2, gf, pfx + ".act2.alpha", 1);
    audio_decoder_stage_snake(stages, &m->sb2, gf, pfx + ".act2.inverse_beta", 1);
    audio_decoder_stage_linear(stages, &m->l2w, gf, pfx + ".conv2.weight");
    audio_decoder_stage_bias(stages, &m->l2b, gf, pfx + ".conv2.bias");
    audio_decoder_stage_linear(stages, &m->skw, gf, pfx + ".shortcut.weight");
    audio_decoder_stage_bias(stages, &m->skb, gf, pfx + ".shortcut.bias");

    for (int i = 0; i < AUDIO_DECODER_BLOCKS; i++) {
        AudioDecoderBlock & b = m->blk[i];
        pfx                   = i ? "decoder_stream." + std::to_string(i - 1) : "pre_split_block";
        AudioDecoderSource ct = audio_decoder_source(gf, pfx + ".transposed_conv.weight");
        AudioDecoderSource c1 = audio_decoder_source(gf, pfx + ".conv1.weight");
        b.stride_t            = audio_decoder_stride(ct.ne[2]);
        b.stride_f            = audio_decoder_stride(ct.ne[1]);
        audio_decoder_stage_snake(stages, &b.sa_in, gf, pfx + ".act.alpha", c1.ne[0]);
        audio_decoder_stage_snake(stages, &b.sb_in, gf, pfx + ".act.inverse_beta", c1.ne[0]);
        audio_decoder_stage_snake(stages, &b.sa_mid, gf, pfx + ".act.alpha", c1.ne[3]);
        audio_decoder_stage_snake(stages, &b.sb_mid, gf, pfx + ".act.inverse_beta", c1.ne[3]);
        audio_decoder_stage_conv(stages, &b.c1w, gf, pfx + ".conv1.weight");
        audio_decoder_stage_bias(stages, &b.c1b, gf, pfx + ".conv1.bias");
        audio_decoder_stage_conv_t(stages, &b.ctw, gf, pfx + ".transposed_conv.weight");
        audio_decoder_stage_linear(stages, &b.skw, gf, pfx + ".projection.weight");
        audio_decoder_stage_bias(stages, &b.skb, gf, pfx + ".projection.bias", pfx + ".transposed_conv.bias");
    }
    audio_decoder_stage_conv(stages, &m->c2w, gf, "output_conv.weight");
    audio_decoder_stage_bias(stages, &m->c2b, gf, "output_conv.bias");
    m->bins = (int) audio_decoder_source(gf, "pre_split_block.act.alpha").ne[0];

    // Phase 2: create tensor metadata (no_alloc context), allocate backend buffer
    struct ggml_init_params p = { ggml_tensor_overhead() * stages.size(), NULL, true };
    m->weight_ctx             = ggml_init(p);
    for (AudioDecoderStage & s : stages) {
        *s.slot = ggml_new_tensor(m->weight_ctx, s.type, 4, s.ne);
    }
    BackendPair bp = backend_init("AudioDecoder", BACKEND_LANE_AUDIO);
    m->backend     = bp.backend;
    m->cpu_backend = bp.cpu_backend;
    m->sched       = backend_sched_new(bp, AUDIO_DECODER_GRAPH_NODES);
    m->buf         = ggml_backend_alloc_ctx_tensors(m->weight_ctx, m->backend);
    if (!m->buf) {
        fprintf(stderr, "[AudioDecoder] FATAL: failed to allocate weight buffer\n");
        exit(1);
    }
    ggml_backend_buffer_set_usage(m->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fprintf(stderr, "[AudioDecoder] Backend: %s, Weight buffer: %.1f MB\n", ggml_backend_name(m->backend),
            (float) ggml_backend_buffer_get_size(m->buf) / (1024 * 1024));

    // Phase 3: upload
    for (AudioDecoderStage & s : stages) {
        ggml_backend_tensor_set(*s.slot, s.data.data(), 0, s.data.size());
    }

    m->graph_ctx = NULL;
    m->graph_T   = 0;
    fprintf(stderr, "[AudioDecoder] Loaded: %d blocks, upsample=%dx, F32 activations\n", AUDIO_DECODER_BLOCKS,
            m->samples_per_latent);
    gf_close(&gf);
    return true;
}

// Graph building
// Snake activation (5-op naive decomposition for backend pattern fusion)
// y = x + sin(a * x)^2 * inv_b
// x: [T, F, C] read as [T, F*C], a: [1, F*C], inv_b: [1, F*C]
// Backends pattern-match (mul -> sin -> sqr -> mul -> add) and dispatch
// to their fused snake kernel under the hood.
static struct ggml_tensor * audio_decoder_snake(struct ggml_context * ctx,
                                                struct ggml_tensor *  x,
                                                struct ggml_tensor *  a,
                                                struct ggml_tensor *  inv_b) {
    struct ggml_tensor * x2 = ggml_reshape_2d(ctx, x, x->ne[0], x->ne[1] * x->ne[2]);
    struct ggml_tensor * ax = ggml_mul(ctx, x2, a);
    struct ggml_tensor * s  = ggml_sin(ctx, ax);
    struct ggml_tensor * s2 = ggml_sqr(ctx, s);
    struct ggml_tensor * d  = ggml_mul(ctx, s2, inv_b);
    return ggml_reshape_3d(ctx, ggml_add(ctx, x2, d), x->ne[0], x->ne[1], x->ne[2]);
}

// Conv2d + bias, stride 1, padding K / 2: data [T, F, IC] -> [T_out, F_out, OC]
// An odd kernel keeps the size, the 2 taps of a phase conv add one position.
static struct ggml_tensor * audio_decoder_conv(struct ggml_context * ctx,
                                               struct ggml_tensor *  w,   // [KT, KF, IC, OC] (F16, pre-cast at load)
                                               struct ggml_tensor *  b,   // [1, 1, OC] or NULL
                                               struct ggml_tensor *  x) {  // [T, F, IC]
    // implicit GEMM conv, the patches only expand in shared memory; a 1x1 kernel is one GEMM
    struct ggml_tensor * y = ggml_conv_2d_direct(ctx, w, x, 1, 1, (int) w->ne[0] / 2, (int) w->ne[1] / 2, 1, 1);
    return b ? ggml_add(ctx, y, b) : y;
}

// Interleave the phases of [T, F, stride_t*stride_f*C] -> [stride_t*T, stride_f*F, C]
static struct ggml_tensor * audio_decoder_interleave(struct ggml_context * ctx,
                                                     struct ggml_tensor *  y,
                                                     int                   stride_t,
                                                     int                   stride_f) {
    if (stride_f > 1) {
        y = ggml_reshape_4d(ctx, y, y->ne[0], y->ne[1], stride_f, y->ne[2] / stride_f);
        y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));  // [T, slot_f, F, stride_t*C]
        y = ggml_reshape_3d(ctx, y, y->ne[0], y->ne[1] * y->ne[2], y->ne[3]);
    }
    if (stride_t > 1) {
        y = ggml_reshape_4d(ctx, y, y->ne[0], y->ne[1], stride_t, y->ne[2] / stride_t);
        y = ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3));  // [slot_t, T, stride_f*F, C]
        y = ggml_reshape_3d(ctx, y, y->ne[0] * y->ne[1], y->ne[2], y->ne[3]);
    }
    return y;
}

// Block forward: [T, F, IC] -> [stride_t*T, stride_f*F, OC]
static struct ggml_tensor * audio_decoder_block(struct ggml_context * ctx,
                                                AudioDecoderBlock *   b,
                                                struct ggml_tensor *  x) {
    const int64_t T = x->ne[0] * b->stride_t;
    const int64_t F = x->ne[1] * b->stride_f;

    // skip: the projection and both biases at the input resolution, then nearest upsample
    struct ggml_tensor * skip = audio_decoder_conv(ctx, b->skw, b->skb, x);

    // snake -> conv(k=3) -> snake -> conv_transpose (upsample)
    x = audio_decoder_snake(ctx, x, b->sa_in, b->sb_in);
    x = audio_decoder_conv(ctx, b->c1w, b->c1b, x);
    x = audio_decoder_snake(ctx, x, b->sa_mid, b->sb_mid);
    x = audio_decoder_conv(ctx, b->ctw, NULL, x);

    if (b->stride_t == 1 && b->stride_f == 2) {
        // output (t, 2 * f + r) is phase 1 - r at position f + r: the add reads the conv output
        // through a view [T, 2, F/2, C] and writes the interleaved order
        skip = ggml_interpolate(ctx, skip, T, F, skip->ne[2], 1, GGML_SCALE_MODE_NEAREST);
        x    = ggml_view_4d(ctx, x, T, 2, F / 2, x->ne[2] / 2, x->nb[1] + x->nb[2], x->nb[1], 2 * x->nb[2], 0);
        x    = ggml_add(ctx, x, ggml_reshape_4d(ctx, skip, T, 2, F / 2, skip->ne[2]));
        return ggml_reshape_3d(ctx, x, T, F, x->ne[3]);
    }
    if (b->stride_t > 1 || b->stride_f > 1) {
        skip = ggml_interpolate(ctx, skip, T, F, skip->ne[2], 1, GGML_SCALE_MODE_NEAREST);
        // a strided axis carries one extra phase group: output u sits at u + stride / 2
        x    = audio_decoder_interleave(ctx, x, b->stride_t, b->stride_f);
        x    = ggml_view_3d(ctx, x, T, F, x->ne[2], x->nb[1], x->nb[2],
                            (size_t) (b->stride_t / 2) * x->nb[0] + (size_t) (b->stride_f / 2) * x->nb[1]);
    }
    return ggml_add(ctx, x, skip);
}

// Build full decode graph
// latent: [T, 128] -> one spectrum [bins, 4*T, 2] (real, imaginary) per stereo side
static void audio_decoder_build_graph(struct ggml_context * ctx,
                                      AudioDecoder *        m,
                                      struct ggml_tensor *  latent,
                                      struct ggml_tensor ** spectrum) {
    // bottleneck on [T, 1, C]: [T, 1, 128] -> [T, 1, 8192]
    struct ggml_tensor * x    = ggml_reshape_3d(ctx, latent, latent->ne[0], 1, latent->ne[1]);
    struct ggml_tensor * skip = audio_decoder_conv(ctx, m->skw, m->skb, x);
    x                         = audio_decoder_snake(ctx, x, m->sa1, m->sb1);
    x                         = audio_decoder_conv(ctx, m->l1w, m->l1b, x);
    x                         = audio_decoder_snake(ctx, x, m->sa2, m->sb2);
    x                         = audio_decoder_conv(ctx, m->l2w, m->l2b, x);
    x                         = ggml_add(ctx, x, skip);

    // channel f + bins*c is bin f of 2D channel c: [T, 8192] -> [T, 8, 1024]
    x = ggml_reshape_3d(ctx, x, x->ne[0], m->bins, x->ne[2] / m->bins);
    x = audio_decoder_block(ctx, &m->blk[0], x);

    // each side reads its half of the channels and runs the stream blocks
    const int64_t C = x->ne[2] / AUDIO_DECODER_SIDES;
    for (int side = 0; side < AUDIO_DECODER_SIDES; side++) {
        struct ggml_tensor * y =
            ggml_view_3d(ctx, x, x->ne[0], x->ne[1], C, x->nb[1], x->nb[2], (size_t) (side * C) * x->nb[2]);
        for (int i = 1; i < AUDIO_DECODER_BLOCKS; i++) {
            y = audio_decoder_block(ctx, &m->blk[i], y);
        }
        // conv(128->2, k=7), then frequency fastest for the iSTFT: [4*T, bins, 2] -> [bins, 4*T, 2]
        y              = audio_decoder_conv(ctx, m->c2w, m->c2b, y);
        spectrum[side] = ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3));
    }
}

// Core compute: ensure graph cached, set input, run. Returns false on error.
// Outputs remain in m->graph_output for caller to read as needed.
static bool audio_decoder_compute(AudioDecoder * m,
                                  const float *  latent,    // [T_full, 128] time-major
                                  int            T_latent,  // window length to decode
                                  int            win_start) {          // offset into latent
    const int C = m->latent_channels;

    // Build graph only when T_latent changes (cached for chunked decode reuse)
    if (m->graph_T != T_latent) {
        if (m->graph_ctx) {
            ggml_backend_sched_reset(m->sched);
            ggml_free(m->graph_ctx);
        }
        m->graph_buf.resize(ggml_tensor_overhead() * AUDIO_DECODER_GRAPH_NODES +
                            ggml_graph_overhead_custom(AUDIO_DECODER_GRAPH_NODES, false));
        struct ggml_init_params p   = { m->graph_buf.size(), m->graph_buf.data(), true };
        struct ggml_context *   ctx = ggml_init(p);

        m->graph_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_latent, C);
        ggml_set_name(m->graph_input, "decoder_input");
        ggml_set_input(m->graph_input);

        audio_decoder_build_graph(ctx, m, m->graph_input, m->graph_output);
        m->graph = ggml_new_graph_custom(ctx, AUDIO_DECODER_GRAPH_NODES, false);
        for (int side = 0; side < AUDIO_DECODER_SIDES; side++) {
            ggml_set_output(m->graph_output[side]);
            ggml_build_forward_expand(m->graph, m->graph_output[side]);
        }

        if (!ggml_backend_sched_alloc_graph(m->sched, m->graph)) {
            fprintf(stderr, "[AudioDecoder] FATAL: graph alloc failed for T=%d\n", T_latent);
            ggml_free(ctx);
            m->graph_ctx = NULL;
            m->graph_T   = 0;
            return false;
        }

        m->graph_ctx = ctx;
        m->graph_T   = T_latent;
        istft_set_frames(&m->istft, (int) m->graph_output[0]->ne[1]);
        fprintf(stderr, "[AudioDecoder] Graph: %d nodes, T_latent=%d\n", ggml_graph_n_nodes(m->graph), T_latent);
    }

    // Extract window + transpose: [T, 128] time-major -> ggml [T, 128] channel-major
    m->scratch_in.resize((size_t) C * T_latent);
    for (int c = 0; c < C; c++) {
        for (int t = 0; t < T_latent; t++) {
            m->scratch_in[(size_t) c * T_latent + t] = latent[(size_t) (win_start + t) * C + c];
        }
    }
    ggml_backend_tensor_set(m->graph_input, m->scratch_in.data(), 0, m->scratch_in.size() * sizeof(float));

    ggml_backend_sched_graph_compute(m->sched, m->graph);
    return true;
}

// Decode API: latent [T_latent, 128] -> audio [2, T_audio] flat.
// Chunks of `chunk` latent frames overlap by `overlap`. A chunk owns its samples
// up to the middle of the overlap with the next one, and the last chunk is
// aligned to the end of the latent: the concatenated owned samples are the
// waveform, there is no crossfade. Both iSTFT of a chunk run in parallel.
// T_audio = samples_per_latent * T_latent. Returns T_audio or -1 on error.
static int audio_decoder_decode(AudioDecoder * m,
                                const float *  latent,  // [T_latent, 128] flat time-major
                                int            T_latent,
                                float *        audio_out) {    // [2, T_audio] flat (caller allocs)
    const int spl     = m->samples_per_latent;
    const int T_audio = T_latent * spl;

    Timer     decode_timer;
    const int last  = T_latent > m->chunk ? T_latent - m->chunk : 0;
    int       owned = 0;  // latent frames whose samples are written
    for (int start = 0; owned < T_latent; start += m->chunk - m->overlap) {
        if (start > last) {
            start = last;
        }
        const int end        = start + m->chunk < T_latent ? start + m->chunk : T_latent;
        const int stable_end = start == last ? end : end - m->overlap / 2;

        if (!audio_decoder_compute(m, latent, end - start, start)) {
            return -1;
        }
        for (int side = 0; side < AUDIO_DECODER_SIDES; side++) {
            m->spectrum[side].resize((size_t) ggml_nelements(m->graph_output[side]));
            ggml_backend_tensor_get(m->graph_output[side], m->spectrum[side].data(), 0,
                                    ggml_nbytes(m->graph_output[side]));
        }

        // Layout: [ch0: T_audio floats, ch1: T_audio floats], one iSTFT thread per side
        const int   from = (owned - start) * spl, to = (stable_end - start) * spl;
        std::thread workers[AUDIO_DECODER_SIDES];
        for (int side = 0; side < AUDIO_DECODER_SIDES; side++) {
            float * dst   = audio_out + (size_t) side * T_audio + (size_t) owned * spl;
            workers[side] = std::thread(istft_run, std::cref(m->istft), m->spectrum[side].data(), from, to, dst);
        }
        for (std::thread & worker : workers) {
            worker.join();
        }
        owned = stable_end;
    }

    fprintf(stderr, "[AudioDecoder] Decoded: T_latent=%d -> T_audio=%d (%.2fs @ %d Hz), %.0f ms\n", T_latent, T_audio,
            (float) T_audio / (float) AUDIO_DECODER_SAMPLE_RATE, AUDIO_DECODER_SAMPLE_RATE, decode_timer.ms());
    return T_audio;
}

// Free
static void audio_decoder_free(AudioDecoder * m) {
    if (m->graph_ctx) {
        ggml_backend_sched_reset(m->sched);
        ggml_free(m->graph_ctx);
    }
    if (m->sched) {
        ggml_backend_sched_free(m->sched);
    }
    if (m->buf) {
        ggml_backend_buffer_free(m->buf);
    }
    if (m->weight_ctx) {
        ggml_free(m->weight_ctx);
    }
    backend_release(BACKEND_LANE_AUDIO);
    *m = {};
}
