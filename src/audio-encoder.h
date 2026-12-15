// audio-encoder.h: VAE encoder of the ACE Music V1 Flash latents via ggml
//
// AceSpecEncoderV2 of romananderson/ACE-Music-V1-Flash-utils (Apache-2.0), a
// network trained to the latents the spectral audio decoder reads, its base
// pass: 48 kHz stereo -> [T, 128] latents at 25 Hz, 1920 samples per frame.
//
// Architecture: two STFT streams of the same 100 Hz frames (hop 480)
//   A: n_fft 4096, 2048 bins: conv(10->64,k=5) -> 7 down blocks -> block(512) -> [T, 8, 512] -> linear(4096->576)
//   B: n_fft  960,  480 bins: conv(10->32,k=5) -> 7 down blocks -> [T, 5, 192] -> linear(960->192)
// Input planes per stream: left, right, mid, side (real and imaginary), log|mid| and log|side| / 5,
// mid and side being (left +- right) / sqrt(2).
// Down block: skip=conv1x1(avgpool(x)) -> snake->conv(k=3)->snake->strided conv->+skip
// Snake: x + sin^2(a * x) * inv_b, one factor pair per frequency bin
// The strides bring both streams to 25 Hz, their 576 + 192 features go through 6 blocks of
//   depthwise conv(k=7)->linear->silu->linear, bidirectional attention with RoPE, SwiGLU,
//   each pre-normed (RMSNorm) and scaled per channel before its residual add,
// then RMSNorm and linear(768->128).
//
// Activations are [time, frequency, channels], time fastest, as in the decoder.
// The STFT and the input planes are computed on the CPU in double precision:
// a TF32 matrix product, the F32 GEMM of cuBLAS, loses the quiet bins beside
// the loud ones. The average pool of a skip folds into its 1x1 projection, a
// conv of kernel and stride the pool size, at load.
//
// A track runs in windows of 128 frames every 96, the 32 shared frames
// crossfaded, after a soft limiter of its peaks above 0.98, as encode_track of
// the reference does. Its closed loop refiner is not part of the GGUF: on
// generated songs it moves the latents away from the true ones.

#pragma once
#include "audio-decoder.h"
#include "backend.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf-weights.h"
#include "timer.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <thread>
#include <vector>

static const int   AUDIO_ENCODER_STREAM_BLOCKS = 7;
static const int   AUDIO_ENCODER_STREAMS       = 2;
static const int   AUDIO_ENCODER_PLANES        = 10;
static const int   AUDIO_ENCODER_HOP           = 480;
static const int   AUDIO_ENCODER_MAX_LAYERS    = 16;
static const int   AUDIO_ENCODER_GRAPH_NODES   = 2048;
static const float AUDIO_ENCODER_PEAK          = 0.98f;
static const int   AUDIO_ENCODER_PEAK_RADIUS   = 480;  // samples, 10 ms

// Structs
struct AudioEncoderBlock {
    struct ggml_tensor *sa1, *sb1;           // snake alpha, 1/beta tiled on the input channels [1, F*IC]
    struct ggml_tensor *sa2, *sb2;           // second snake, same shape
    struct ggml_tensor *c1w, *c1b;           // conv1 F16 [3, 3, IC, IC], bias [1, 1, IC]
    struct ggml_tensor *c2w, *c2b;           // strided conv F16 [KT, KF, IC, OC], bias [1, 1, OC]
    struct ggml_tensor *pw, *pb;             // skip: pool and projection F16 [ST, SF, IC, OC], bias [1, 1, OC], or NULL
    int                 stride_t, stride_f;
    int                 pad_t[2], pad_f[2];  // before, after
};

typedef std::complex<double> AudioEncoderComplex;

// Mixed radix FFT of n = 2^a 3^b 5^c points
struct AudioEncoderFFT {
    int                              n;
    std::vector<int>                 factors;  // radices, the first split first
    std::vector<AudioEncoderComplex> twiddle;  // exp(-2 pi i k / n) [n]
    std::vector<double>              window;   // periodic Hann [n]
};

struct AudioEncoderStream {
    int                 n_fft, bins;
    AudioEncoderFFT     fft;
    struct ggml_tensor *inw, *inb;  // input conv F16 [5, 5, 10, C0], bias [1, 1, C0]
    AudioEncoderBlock   blk[AUDIO_ENCODER_STREAM_BLOCKS + 1];
    int                 n_blk;
    struct ggml_tensor *projw, *projb;  // linear F16 [F*C, dim], bias [dim]
};

struct AudioEncoderLayer {
    struct ggml_tensor * dw_norm, *dw_w, *dw_b;  // norm [D], depthwise taps [D, 7], bias [D]
    struct ggml_tensor * pw1w, *pw1b, *pw2w, *pw2b;
    struct ggml_tensor * g_conv;
    struct ggml_tensor * attn_norm, *wq, *wk, *wv, *wo;
    struct ggml_tensor * g_attn;
    struct ggml_tensor * ffn_norm, *w1, *w2, *w3;  // silu(w1 x) * (w2 x) -> w3
    struct ggml_tensor * g_ffn;
};

struct AudioEncoder {
    AudioEncoderStream  stream[AUDIO_ENCODER_STREAMS];
    AudioEncoderLayer   layer[AUDIO_ENCODER_MAX_LAYERS];
    struct ggml_tensor *out_norm, *outw, *outb;  // RMSNorm [D], head F16 [D, 128], bias [128]

    int latent_channels, dim, layers, heads;
    int window, stride;  // latent frames
    int samples_per_latent;

    ggml_backend_t        backend;
    ggml_backend_t        cpu_backend;
    ggml_backend_sched_t  sched;
    ggml_backend_buffer_t buf;
    struct ggml_context * weight_ctx;

    // Graph cache, rebuilt when the window length changes
    struct ggml_context * graph_ctx;
    std::vector<uint8_t>  graph_buf;
    struct ggml_cgraph *  graph;
    struct ggml_tensor *  graph_planes[AUDIO_ENCODER_STREAMS];  // [4*T, bins, 10]
    struct ggml_tensor *  graph_pos;                            // [T]
    struct ggml_tensor *  graph_output;                         // [128, T]
    int                   graph_T;

    std::vector<float> scratch_planes[AUDIO_ENCODER_STREAMS];
};

// Load helpers
// A release tensor in the mmapped GGUF as F32. ne is in ggml order: the release shape reversed.
struct AudioEncoderSource {
    std::vector<float> data;
    int64_t            ne[4];
};

static AudioEncoderSource audio_encoder_source(const GGUFModel & gf, const std::string & name) {
    struct ggml_tensor * meta = ggml_get_tensor(gf.meta, name.c_str());
    if (!meta || (meta->type != GGML_TYPE_F32 && meta->type != GGML_TYPE_BF16)) {
        fprintf(stderr, "[AudioEncoder] FATAL: F32 or BF16 tensor '%s' not found\n", name.c_str());
        exit(1);
    }
    AudioEncoderSource s;
    memcpy(s.ne, meta->ne, sizeof(s.ne));
    const int64_t n = ggml_nelements(meta);
    s.data.resize((size_t) n);
    const void * p = gf_get_data(gf, name.c_str());
    if (meta->type == GGML_TYPE_F32) {
        memcpy(s.data.data(), p, (size_t) n * sizeof(float));
    } else {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) p, s.data.data(), n);
    }
    return s;
}

// A weight normed conv (g [OC], v [OC, IC, KT, KF]) folded to w = g * v / |v|, release order
static AudioEncoderSource audio_encoder_weight_norm(const GGUFModel & gf, const std::string & name) {
    AudioEncoderSource g   = audio_encoder_source(gf, name + ".parametrizations.weight.original0");
    AudioEncoderSource v   = audio_encoder_source(gf, name + ".parametrizations.weight.original1");
    const int64_t      oc  = v.ne[3];
    const size_t       per = v.data.size() / (size_t) oc;
    for (int64_t o = 0; o < oc; o++) {
        float * row = v.data.data() + (size_t) o * per;
        double  sum = 0.0;
        for (size_t i = 0; i < per; i++) {
            sum += (double) row[i] * row[i];
        }
        const float scale = (float) (g.data[(size_t) o] / std::sqrt(sum));
        for (size_t i = 0; i < per; i++) {
            row[i] *= scale;
        }
    }
    return v;
}

// Conv weight (OC, IC, KT, KF) -> F16 [KT, KF, IC, OC]
static void audio_encoder_stage_conv(AudioDecoderStages &       stages,
                                     struct ggml_tensor **      slot,
                                     const AudioEncoderSource & s) {
    const int64_t      kf = s.ne[0], kt = s.ne[1], ic = s.ne[2], oc = s.ne[3];
    std::vector<float> d(s.data.size());
    for (int64_t o = 0; o < oc; o++) {
        for (int64_t i = 0; i < ic; i++) {
            for (int64_t t = 0; t < kt; t++) {
                for (int64_t f = 0; f < kf; f++) {
                    d[(size_t) (((o * ic + i) * kf + f) * kt + t)] =
                        s.data[(size_t) (((o * ic + i) * kt + t) * kf + f)];
                }
            }
        }
    }
    audio_decoder_stage(stages, slot, GGML_TYPE_F16, kt, kf, ic, oc, d);
}

// 1x1 projection (OC, IC) after an average pool of (ST, SF) -> one conv F16
// [ST, SF, IC, OC] of stride (ST, SF), every tap the weight over ST * SF
static void audio_encoder_stage_pool_proj(AudioDecoderStages &       stages,
                                          struct ggml_tensor **      slot,
                                          const AudioEncoderSource & s,
                                          int                        st,
                                          int                        sf) {
    const int64_t      ic = s.ne[2], oc = s.ne[3];
    const float        k = 1.0f / (float) (st * sf);
    std::vector<float> d((size_t) (st * sf * ic * oc));
    for (int64_t o = 0; o < oc; o++) {
        for (int64_t i = 0; i < ic; i++) {
            for (int f = 0; f < sf; f++) {
                for (int t = 0; t < st; t++) {
                    d[(size_t) (((o * ic + i) * sf + f) * st + t)] = s.data[(size_t) (o * ic + i)] * k;
                }
            }
        }
    }
    audio_decoder_stage(stages, slot, GGML_TYPE_F16, st, sf, ic, oc, d);
}

// Snake log factors [F] -> exp(sign * x) tiled on the channels [1, F*C]: element f + F*c is bin f
static void audio_encoder_stage_snake(AudioDecoderStages &  stages,
                                      struct ggml_tensor ** slot,
                                      const GGUFModel &     gf,
                                      const std::string &   name,
                                      float                 sign,
                                      int64_t               channels) {
    AudioEncoderSource s    = audio_encoder_source(gf, name);
    const int64_t      bins = (int64_t) s.data.size();
    std::vector<float> d((size_t) (bins * channels));
    for (int64_t c = 0; c < channels; c++) {
        for (int64_t f = 0; f < bins; f++) {
            d[(size_t) (f + bins * c)] = std::exp(sign * s.data[(size_t) f]);
        }
    }
    audio_decoder_stage(stages, slot, GGML_TYPE_F32, 1, bins * channels, 1, 1, d);
}

// Vector [C] -> F32 [1, 1, C] (conv bias) or [C] (everything else)
static void audio_encoder_stage_vec(AudioDecoderStages &  stages,
                                    struct ggml_tensor ** slot,
                                    const GGUFModel &     gf,
                                    const std::string &   name,
                                    bool                  conv) {
    AudioEncoderSource s = audio_encoder_source(gf, name);
    const int64_t      n = (int64_t) s.data.size();
    audio_decoder_stage(stages, slot, GGML_TYPE_F32, conv ? 1 : n, 1, conv ? n : 1, 1, s.data);
}

// Linear weight (OUT, IN) -> F16 [IN, rows], rows [first, first + rows) of the output
static void audio_encoder_stage_linear(AudioDecoderStages &       stages,
                                       struct ggml_tensor **      slot,
                                       const AudioEncoderSource & s,
                                       int64_t                    first,
                                       int64_t                    rows) {
    const int64_t      in = s.ne[0];
    std::vector<float> d(s.data.begin() + first * in, s.data.begin() + (first + rows) * in);
    audio_decoder_stage(stages, slot, GGML_TYPE_F16, in, rows, 1, 1, d);
}

static void audio_encoder_stage_block(AudioDecoderStages & stages,
                                      AudioEncoderBlock *  b,
                                      const GGUFModel &    gf,
                                      const std::string &  pfx,
                                      int                  stride_t,
                                      int                  stride_f) {
    AudioEncoderSource c1 = audio_encoder_weight_norm(gf, pfx + ".conv1");
    AudioEncoderSource c2 = audio_encoder_weight_norm(gf, pfx + ".conv2");
    const int64_t      ic = c1.ne[2], oc = c2.ne[3];
    audio_encoder_stage_snake(stages, &b->sa1, gf, pfx + ".act1.alpha", 1.0f, ic);
    audio_encoder_stage_snake(stages, &b->sb1, gf, pfx + ".act1.beta", -1.0f, ic);
    audio_encoder_stage_snake(stages, &b->sa2, gf, pfx + ".act2.alpha", 1.0f, ic);
    audio_encoder_stage_snake(stages, &b->sb2, gf, pfx + ".act2.beta", -1.0f, ic);
    audio_encoder_stage_conv(stages, &b->c1w, c1);
    audio_encoder_stage_vec(stages, &b->c1b, gf, pfx + ".conv1.bias", true);
    audio_encoder_stage_conv(stages, &b->c2w, c2);
    audio_encoder_stage_vec(stages, &b->c2b, gf, pfx + ".conv2.bias", true);
    b->stride_t  = stride_t;
    b->stride_f  = stride_f;
    // kernel max(3, 2 * stride), padding (kernel - stride) split with the odd one after
    const int pt = (int) c2.ne[1] - stride_t, pf = (int) c2.ne[0] - stride_f;
    b->pad_t[0] = pt / 2;
    b->pad_t[1] = pt - pt / 2;
    b->pad_f[0] = pf / 2;
    b->pad_f[1] = pf - pf / 2;
    b->pw = b->pb = NULL;
    if (ic != oc || stride_t != 1 || stride_f != 1) {
        audio_encoder_stage_pool_proj(stages, &b->pw, audio_encoder_weight_norm(gf, pfx + ".proj"), stride_t, stride_f);
        audio_encoder_stage_vec(stages, &b->pb, gf, pfx + ".proj.bias", true);
    }
}

static void audio_encoder_fft_init(AudioEncoderFFT * f, int n) {
    const double tau = 2.0 * std::acos(-1.0);
    f->n             = n;
    f->factors.clear();
    for (int r = n; r > 1;) {
        const int p = r % 4 == 0 ? 4 : r % 2 == 0 ? 2 : r % 3 == 0 ? 3 : 5;
        f->factors.push_back(p);
        r /= p;
    }
    f->twiddle.resize((size_t) n);
    f->window.resize((size_t) n);
    for (int k = 0; k < n; k++) {
        f->twiddle[(size_t) k] = std::polar(1.0, -tau * k / n);
        f->window[(size_t) k]  = 0.5 - 0.5 * std::cos(tau * k / n);
    }
}

// Decimation in time: the m = len / p point transforms of the p interleaved
// subsequences, then one p point butterfly per output k, in place on y
static void audio_encoder_fft_run(const AudioEncoderFFT &     f,
                                  const AudioEncoderComplex * x,
                                  int                         x_stride,
                                  AudioEncoderComplex *       y,
                                  int                         len,
                                  int                         level) {
    if (len == 1) {
        y[0] = x[0];
        return;
    }
    const int p = f.factors[(size_t) level], m = len / p, step = f.n / len;
    for (int q = 0; q < p; q++) {
        audio_encoder_fft_run(f, x + q * x_stride, x_stride * p, y + q * m, m, level + 1);
    }
    AudioEncoderComplex t[5];
    for (int k = 0; k < m; k++) {
        for (int q = 0; q < p; q++) {
            t[q] = y[q * m + k] * f.twiddle[(size_t) ((q * k * step) % f.n)];
        }
        for (int s = 0; s < p; s++) {
            AudioEncoderComplex sum = t[0];
            for (int q = 1; q < p; q++) {
                sum += t[q] * f.twiddle[(size_t) ((q * s * m * step) % f.n)];
            }
            y[k + m * s] = sum;
        }
    }
}

// Load model
static bool audio_encoder_load(AudioEncoder * m, const char * path) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path)) {
        fprintf(stderr, "[AudioEncoder] FATAL: cannot load %s\n", path);
        return false;
    }
    m->latent_channels    = (int) gf_get_u32(gf, "acemusic-encoder.latent_dim");
    m->dim                = (int) gf_get_u32(gf, "acemusic-encoder.seq_dim");
    m->layers             = (int) gf_get_u32(gf, "acemusic-encoder.seq_layers");
    m->heads              = (int) gf_get_u32(gf, "acemusic-encoder.seq_heads");
    m->window             = (int) gf_get_u32(gf, "acemusic-encoder.window_frames");
    m->stride             = (int) gf_get_u32(gf, "acemusic-encoder.stride_frames");
    m->samples_per_latent = 4 * AUDIO_ENCODER_HOP;
    if (m->layers < 1 || m->layers > AUDIO_ENCODER_MAX_LAYERS || m->heads < 1 || m->dim % m->heads || m->stride < 1 ||
        m->stride > m->window) {
        fprintf(stderr, "[AudioEncoder] FATAL: %s: unexpected config (%d layers, %d heads, dim %d, window %d/%d)\n",
                path, m->layers, m->heads, m->dim, m->window, m->stride);
        gf_close(&gf);
        return false;
    }

    // Phase 1: rearrange the release tensors, shapes from the GGUF, strides from the architecture
    static const int strides[AUDIO_ENCODER_STREAMS][AUDIO_ENCODER_STREAM_BLOCKS][2] = {
        { { 1, 2 }, { 1, 2 }, { 1, 4 }, { 1, 2 }, { 1, 2 }, { 2, 2 }, { 2, 2 } },
        { { 1, 2 }, { 1, 2 }, { 1, 3 }, { 1, 2 }, { 1, 2 }, { 2, 2 }, { 2, 1 } },
    };
    static const int   ffts[AUDIO_ENCODER_STREAMS] = { 4096, 960 };
    AudioDecoderStages stages;
    for (int s = 0; s < AUDIO_ENCODER_STREAMS; s++) {
        AudioEncoderStream & st = m->stream[s];
        const std::string    n  = std::to_string(ffts[s]);
        st.n_fft                = ffts[s];
        st.bins                 = ffts[s] / 2;
        audio_encoder_fft_init(&st.fft, st.n_fft);
        audio_encoder_stage_conv(stages, &st.inw, audio_encoder_weight_norm(gf, "in_conv_" + n));
        audio_encoder_stage_vec(stages, &st.inb, gf, "in_conv_" + n + ".bias", true);
        for (int i = 0; i < AUDIO_ENCODER_STREAM_BLOCKS; i++) {
            audio_encoder_stage_block(stages, &st.blk[i], gf, "stream_" + n + "." + std::to_string(i), strides[s][i][0],
                                      strides[s][i][1]);
        }
        st.n_blk = AUDIO_ENCODER_STREAM_BLOCKS;
        if (s == 0) {
            audio_encoder_stage_block(stages, &st.blk[st.n_blk++], gf, "post_4096", 1, 1);
        }
        AudioEncoderSource pw = audio_encoder_source(gf, "proj_" + n + ".weight");
        audio_encoder_stage_linear(stages, &st.projw, pw, 0, pw.ne[1]);
        audio_encoder_stage_vec(stages, &st.projb, gf, "proj_" + n + ".bias", false);
    }
    for (int l = 0; l < m->layers; l++) {
        AudioEncoderLayer & L   = m->layer[l];
        const std::string   pfx = "seq_blocks." + std::to_string(l);
        audio_encoder_stage_vec(stages, &L.dw_norm, gf, pfx + ".dw_norm.weight", false);
        AudioEncoderSource dw = audio_encoder_source(gf, pfx + ".dw_conv.weight");  // [D, 1, K]
        const int64_t      K = dw.ne[0], D = dw.ne[2];
        std::vector<float> taps((size_t) (K * D));
        for (int64_t c = 0; c < D; c++) {
            for (int64_t k = 0; k < K; k++) {
                taps[(size_t) (k * D + c)] = dw.data[(size_t) (c * K + k)];
            }
        }
        audio_decoder_stage(stages, &L.dw_w, GGML_TYPE_F32, D, K, 1, 1, taps);
        audio_encoder_stage_vec(stages, &L.dw_b, gf, pfx + ".dw_conv.bias", false);
        AudioEncoderSource w = audio_encoder_source(gf, pfx + ".dw_pw1.weight");
        audio_encoder_stage_linear(stages, &L.pw1w, w, 0, w.ne[1]);
        audio_encoder_stage_vec(stages, &L.pw1b, gf, pfx + ".dw_pw1.bias", false);
        w = audio_encoder_source(gf, pfx + ".dw_pw2.weight");
        audio_encoder_stage_linear(stages, &L.pw2w, w, 0, w.ne[1]);
        audio_encoder_stage_vec(stages, &L.pw2b, gf, pfx + ".dw_pw2.bias", false);
        audio_encoder_stage_vec(stages, &L.g_conv, gf, pfx + ".gamma_conv", false);
        audio_encoder_stage_vec(stages, &L.attn_norm, gf, pfx + ".attn_norm.weight", false);
        w = audio_encoder_source(gf, pfx + ".qkv.weight");
        audio_encoder_stage_linear(stages, &L.wq, w, 0, m->dim);
        audio_encoder_stage_linear(stages, &L.wk, w, m->dim, m->dim);
        audio_encoder_stage_linear(stages, &L.wv, w, 2 * m->dim, m->dim);
        w = audio_encoder_source(gf, pfx + ".o_proj.weight");
        audio_encoder_stage_linear(stages, &L.wo, w, 0, w.ne[1]);
        audio_encoder_stage_vec(stages, &L.g_attn, gf, pfx + ".gamma_attn", false);
        audio_encoder_stage_vec(stages, &L.ffn_norm, gf, pfx + ".ffn_norm.weight", false);
        w                   = audio_encoder_source(gf, pfx + ".w12.weight");
        const int64_t inner = w.ne[1] / 2;
        audio_encoder_stage_linear(stages, &L.w1, w, 0, inner);
        audio_encoder_stage_linear(stages, &L.w2, w, inner, inner);
        w = audio_encoder_source(gf, pfx + ".w3.weight");
        audio_encoder_stage_linear(stages, &L.w3, w, 0, w.ne[1]);
        audio_encoder_stage_vec(stages, &L.g_ffn, gf, pfx + ".gamma_ffn", false);
    }
    audio_encoder_stage_vec(stages, &m->out_norm, gf, "z0_norm.weight", false);
    AudioEncoderSource head = audio_encoder_source(gf, "z0_head.weight");
    audio_encoder_stage_linear(stages, &m->outw, head, 0, head.ne[1]);
    audio_encoder_stage_vec(stages, &m->outb, gf, "z0_head.bias", false);
    gf_close(&gf);

    // Phase 2: create tensor metadata (no_alloc context), allocate backend buffer
    struct ggml_init_params p = { ggml_tensor_overhead() * stages.size(), NULL, true };
    m->weight_ctx             = ggml_init(p);
    for (AudioDecoderStage & s : stages) {
        *s.slot = ggml_new_tensor(m->weight_ctx, s.type, 4, s.ne);
    }
    BackendPair bp = backend_init("AudioEncoder", BACKEND_LANE_AUDIO);
    m->backend     = bp.backend;
    m->cpu_backend = bp.cpu_backend;
    m->sched       = backend_sched_new(bp, AUDIO_ENCODER_GRAPH_NODES);
    m->buf         = ggml_backend_alloc_ctx_tensors(m->weight_ctx, m->backend);
    if (!m->buf) {
        fprintf(stderr, "[AudioEncoder] FATAL: failed to allocate weight buffer\n");
        exit(1);
    }
    ggml_backend_buffer_set_usage(m->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fprintf(stderr, "[AudioEncoder] Backend: %s, Weight buffer: %.1f MB\n", ggml_backend_name(m->backend),
            (float) ggml_backend_buffer_get_size(m->buf) / (1024 * 1024));

    // Phase 3: upload
    for (AudioDecoderStage & s : stages) {
        ggml_backend_tensor_set(*s.slot, s.data.data(), 0, s.data.size());
    }
    m->graph_ctx = NULL;
    m->graph_T   = 0;
    fprintf(stderr, "[AudioEncoder] Loaded: 2 streams, %d layers of %d, window %d every %d frames\n", m->layers, m->dim,
            m->window, m->stride);
    return true;
}

// Graph building
// Conv2d + bias: data [T, F, IC] -> [T_out, F_out, OC]
static struct ggml_tensor * audio_encoder_conv(struct ggml_context * ctx,
                                               struct ggml_tensor *  w,  // [KT, KF, IC, OC] F16
                                               struct ggml_tensor *  b,  // [1, 1, OC]
                                               struct ggml_tensor *  x,
                                               int                   stride_t,
                                               int                   stride_f,
                                               int                   pad_t,
                                               int                   pad_f) {
    struct ggml_tensor * y = ggml_conv_2d_direct(ctx, w, x, stride_t, stride_f, pad_t, pad_f, 1, 1);
    return ggml_add(ctx, y, b);
}

// Down block: [T, F, IC] -> [T / stride_t, F / stride_f, OC]
static struct ggml_tensor * audio_encoder_block(struct ggml_context * ctx,
                                                AudioEncoderBlock *   b,
                                                struct ggml_tensor *  x) {
    struct ggml_tensor * skip = b->pw ? audio_encoder_conv(ctx, b->pw, b->pb, x, b->stride_t, b->stride_f, 0, 0) : x;
    x                         = audio_decoder_snake(ctx, x, b->sa1, b->sb1);
    x                         = audio_encoder_conv(ctx, b->c1w, b->c1b, x, 1, 1, 1, 1);
    x                         = audio_decoder_snake(ctx, x, b->sa2, b->sb2);
    if (b->pad_t[0] == b->pad_t[1] && b->pad_f[0] == b->pad_f[1]) {
        x = audio_encoder_conv(ctx, b->c2w, b->c2b, x, b->stride_t, b->stride_f, b->pad_t[0], b->pad_f[0]);
    } else {
        x = ggml_pad_ext(ctx, x, b->pad_t[0], b->pad_t[1], b->pad_f[0], b->pad_f[1], 0, 0, 0, 0);
        x = audio_encoder_conv(ctx, b->c2w, b->c2b, x, b->stride_t, b->stride_f, 0, 0);
    }
    return ggml_add(ctx, x, skip);
}

// Stream: planes [4*T, bins, 10] -> features [dim, T]
static struct ggml_tensor * audio_encoder_stream(struct ggml_context * ctx,
                                                 AudioEncoderStream *  s,
                                                 struct ggml_tensor *  x) {
    x = audio_encoder_conv(ctx, s->inw, s->inb, x, 1, 1, 2, 2);
    for (int i = 0; i < s->n_blk; i++) {
        x = audio_encoder_block(ctx, &s->blk[i], x);
    }
    // feature f + F*c of frame t, the release order c * F + f
    x = ggml_reshape_2d(ctx, x, x->ne[0], x->ne[1] * x->ne[2]);
    x = ggml_cont(ctx, ggml_transpose(ctx, x));
    return ggml_add(ctx, ggml_mul_mat(ctx, s->projw, x), s->projb);
}

static struct ggml_tensor * audio_encoder_norm(struct ggml_context * ctx,
                                               struct ggml_tensor *  x,
                                               struct ggml_tensor *  w) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
}

// Sequence block on [D, T]
static struct ggml_tensor * audio_encoder_layer(struct ggml_context * ctx,
                                                AudioEncoder *        m,
                                                AudioEncoderLayer *   L,
                                                struct ggml_tensor *  x,
                                                struct ggml_tensor *  pos) {
    const int64_t D = x->ne[0], T = x->ne[1], H = m->heads, hd = D / H;

    // depthwise conv over time: sum of the K shifted frames, zero padded
    struct ggml_tensor * h    = audio_encoder_norm(ctx, x, L->dw_norm);
    const int            K    = (int) L->dw_w->ne[1];
    struct ggml_tensor * hp   = ggml_pad_ext(ctx, h, 0, 0, K / 2, K / 2, 0, 0, 0, 0);
    struct ggml_tensor * conv = NULL;
    for (int i = 0; i < K; i++) {
        struct ggml_tensor * tap  = ggml_view_1d(ctx, L->dw_w, D, (size_t) i * L->dw_w->nb[1]);
        struct ggml_tensor * term = ggml_mul(ctx, ggml_view_2d(ctx, hp, D, T, hp->nb[1], (size_t) i * hp->nb[1]), tap);
        conv                      = conv ? ggml_add(ctx, conv, term) : term;
    }
    h = ggml_add(ctx, conv, L->dw_b);
    h = ggml_silu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, L->pw1w, h), L->pw1b));
    h = ggml_add(ctx, ggml_mul_mat(ctx, L->pw2w, h), L->pw2b);
    x = ggml_add(ctx, x, ggml_mul(ctx, h, L->g_conv));

    // bidirectional attention, rotate half RoPE
    h                      = audio_encoder_norm(ctx, x, L->attn_norm);
    struct ggml_tensor * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L->wq, h), hd, H, T);
    struct ggml_tensor * k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L->wk, h), hd, H, T);
    struct ggml_tensor * v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L->wv, h), hd, H, T);
    q = ggml_rope_ext(ctx, q, pos, NULL, (int) hd, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, pos, NULL, (int) hd, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    q = ggml_permute(ctx, q, 0, 2, 1, 3);                                        // [hd, T, H]
    k = ggml_permute(ctx, k, 0, 2, 1, 3);                                        // [hd, T, H]
    struct ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [T, hd, H]
    struct ggml_tensor * kq = ggml_mul_mat(ctx, k, q);                           // [T_k, T_q, H]
    kq                      = ggml_soft_max_ext(ctx, kq, NULL, 1.0f / std::sqrt((float) hd), 0.0f);
    struct ggml_tensor * o  = ggml_mul_mat(ctx, vt, kq);                         // [hd, T, H]
    o                       = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));  // [hd, H, T]
    o                       = ggml_mul_mat(ctx, L->wo, ggml_reshape_2d(ctx, o, D, T));
    x                       = ggml_add(ctx, x, ggml_mul(ctx, o, L->g_attn));

    // SwiGLU
    h = audio_encoder_norm(ctx, x, L->ffn_norm);
    h = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, L->w1, h), ggml_mul_mat(ctx, L->w2, h));
    h = ggml_mul_mat(ctx, L->w3, h);
    return ggml_add(ctx, x, ggml_mul(ctx, h, L->g_ffn));
}

// Full graph: the input planes of both streams of a window of T latent frames -> latents [128, T]
static struct ggml_tensor * audio_encoder_build_graph(struct ggml_context * ctx,
                                                      AudioEncoder *        m,
                                                      struct ggml_tensor ** planes,
                                                      struct ggml_tensor *  pos) {
    struct ggml_tensor * x = ggml_concat(ctx, audio_encoder_stream(ctx, &m->stream[0], planes[0]),
                                         audio_encoder_stream(ctx, &m->stream[1], planes[1]), 0);
    for (int l = 0; l < m->layers; l++) {
        x = audio_encoder_layer(ctx, m, &m->layer[l], x, pos);
    }
    x = audio_encoder_norm(ctx, x, m->out_norm);
    return ggml_add(ctx, ggml_mul_mat(ctx, m->outw, x), m->outb);
}

// log(sqrt(|z|^2 + 1e-8) + 1e-4) / 5
static float audio_encoder_log_mag(AudioEncoderComplex z) {
    return (float) (std::log(std::sqrt(std::norm(z) + 1e-8) + 1e-4) * 0.2);
}

// Input planes of frames [first, last) of a stream, from planar stereo of N
// samples a channel: frame t starts at t * hop - n_fft / 2, the signal zero
// outside [0, N), as stft_aligned of the reference (n_fft / 2 zeros before,
// n_fft / 2 - hop / 2 after), the Nyquist bin dropped. out: [frames, bins, 10]
static void audio_encoder_planes(const AudioEncoderStream & s,
                                 const float *              audio,
                                 int64_t                    channel_stride,
                                 int                        N,
                                 int                        frames,
                                 int                        first,
                                 int                        last,
                                 float *                    out) {
    const int                        n = s.n_fft, B = s.bins;
    const double                     k = 0.70710678;
    std::vector<AudioEncoderComplex> in((size_t) n), spec[2];
    spec[0].resize((size_t) n);
    spec[1].resize((size_t) n);
    for (int t = first; t < last; t++) {
        const int start = t * AUDIO_ENCODER_HOP - n / 2;
        for (int c = 0; c < 2; c++) {
            const float * x = audio + (size_t) c * channel_stride;
            for (int j = 0; j < n; j++) {
                const int i    = start + j;
                in[(size_t) j] = i >= 0 && i < N ? x[i] * s.fft.window[(size_t) j] : 0.0;
            }
            audio_encoder_fft_run(s.fft, in.data(), 1, spec[c].data(), n, 0);
        }
        for (int f = 0; f < B; f++) {
            const AudioEncoderComplex l = spec[0][(size_t) f], r = spec[1][(size_t) f];
            const AudioEncoderComplex md = (l + r) * k, sd = (l - r) * k;
            const float               v[AUDIO_ENCODER_PLANES] = {
                (float) l.real(),          (float) l.imag(),          (float) r.real(),  (float) r.imag(),
                (float) md.real(),         (float) md.imag(),         (float) sd.real(), (float) sd.imag(),
                audio_encoder_log_mag(md), audio_encoder_log_mag(sd),
            };
            for (int p = 0; p < AUDIO_ENCODER_PLANES; p++) {
                out[((size_t) p * B + f) * frames + t] = v[p];
            }
        }
    }
}

// One window of T latent frames starting at sample `first` of planar stereo
// with `channel_stride` samples a channel -> latents [T, 128] time major in out
static bool audio_encoder_compute(AudioEncoder * m,
                                  const float *  audio,
                                  int64_t        channel_stride,
                                  int64_t        first,
                                  int            T,
                                  float *        out) {
    const int frames = 4 * T;
    if (m->graph_T != T) {
        if (m->graph_ctx) {
            ggml_backend_sched_reset(m->sched);
            ggml_free(m->graph_ctx);
        }
        m->graph_buf.resize(ggml_tensor_overhead() * AUDIO_ENCODER_GRAPH_NODES +
                            ggml_graph_overhead_custom(AUDIO_ENCODER_GRAPH_NODES, false));
        struct ggml_init_params p   = { m->graph_buf.size(), m->graph_buf.data(), true };
        struct ggml_context *   ctx = ggml_init(p);
        for (int s = 0; s < AUDIO_ENCODER_STREAMS; s++) {
            m->graph_planes[s] =
                ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, m->stream[s].bins, AUDIO_ENCODER_PLANES);
            ggml_set_input(m->graph_planes[s]);
        }
        m->graph_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_set_input(m->graph_pos);
        m->graph_output = audio_encoder_build_graph(ctx, m, m->graph_planes, m->graph_pos);
        ggml_set_output(m->graph_output);
        m->graph = ggml_new_graph_custom(ctx, AUDIO_ENCODER_GRAPH_NODES, false);
        ggml_build_forward_expand(m->graph, m->graph_output);
        if (m->graph_output->ne[0] != m->latent_channels || m->graph_output->ne[1] != T ||
            !ggml_backend_sched_alloc_graph(m->sched, m->graph)) {
            fprintf(stderr, "[AudioEncoder] FATAL: graph of output [%lld, %lld] failed for T=%d\n",
                    (long long) m->graph_output->ne[0], (long long) m->graph_output->ne[1], T);
            ggml_free(ctx);
            m->graph_ctx = NULL;
            m->graph_T   = 0;
            return false;
        }
        m->graph_ctx = ctx;
        m->graph_T   = T;
        fprintf(stderr, "[AudioEncoder] Graph: %d nodes, T_latent=%d\n", ggml_graph_n_nodes(m->graph), T);
    }

    // the frames split over the CPU threads
    const int                N       = T * m->samples_per_latent;
    const int                threads = std::max(1, std::min(backend_cpu_n_threads(), frames));
    std::vector<std::thread> workers;
    for (int s = 0; s < AUDIO_ENCODER_STREAMS; s++) {
        m->scratch_planes[s].resize((size_t) frames * m->stream[s].bins * AUDIO_ENCODER_PLANES);
        for (int i = 0; i < threads; i++) {
            workers.emplace_back(audio_encoder_planes, std::cref(m->stream[s]), audio + first, channel_stride, N,
                                 frames, frames * i / threads, frames * (i + 1) / threads, m->scratch_planes[s].data());
        }
    }
    for (std::thread & w : workers) {
        w.join();
    }
    for (int s = 0; s < AUDIO_ENCODER_STREAMS; s++) {
        ggml_backend_tensor_set(m->graph_planes[s], m->scratch_planes[s].data(), 0,
                                m->scratch_planes[s].size() * sizeof(float));
    }
    std::vector<int32_t> pos((size_t) T);
    for (int t = 0; t < T; t++) {
        pos[(size_t) t] = t;
    }
    ggml_backend_tensor_set(m->graph_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
    ggml_backend_sched_graph_compute(m->sched, m->graph);
    ggml_backend_tensor_get(m->graph_output, out, 0, ggml_nbytes(m->graph_output));
    return true;
}

// Soft limiter of the reference: where the louder channel passes 0.98, the gain
// 0.98 / |x| is spread as its minimum over +-10 ms, then averaged over +-10 ms
static void audio_encoder_limit(float * audio, int64_t channel_stride, int N) {
    float peak = 0.0f;
    for (int c = 0; c < 2; c++) {
        for (int i = 0; i < N; i++) {
            peak = std::max(peak, std::fabs(audio[(size_t) c * channel_stride + i]));
        }
    }
    if (peak <= AUDIO_ENCODER_PEAK) {
        return;
    }
    const int          r = AUDIO_ENCODER_PEAK_RADIUS;
    std::vector<float> need((size_t) N), low((size_t) N);
    for (int i = 0; i < N; i++) {
        const float env  = std::max(std::fabs(audio[i]), std::fabs(audio[(size_t) channel_stride + i]));
        need[(size_t) i] = std::min(AUDIO_ENCODER_PEAK / std::max(env, 1e-9f), 1.0f);
    }
    // sliding minimum over [i - r, i + r]
    std::deque<int> q;
    for (int i = 0, j = 0; i < N; i++) {
        for (; j < N && j <= i + r; j++) {
            while (!q.empty() && need[(size_t) q.back()] >= need[(size_t) j]) {
                q.pop_back();
            }
            q.push_back(j);
        }
        while (q.front() < i - r) {
            q.pop_front();
        }
        low[(size_t) i] = need[(size_t) q.front()];
    }
    // mean over the same window, the samples outside the signal left out
    std::vector<double> sum((size_t) N + 1, 0.0);
    for (int i = 0; i < N; i++) {
        sum[(size_t) i + 1] = sum[(size_t) i] + low[(size_t) i];
    }
    for (int i = 0; i < N; i++) {
        const int   a = std::max(0, i - r), b = std::min(N, i + r + 1);
        const float g = (float) ((sum[(size_t) b] - sum[(size_t) a]) / (b - a));
        audio[i] *= g;
        audio[(size_t) channel_stride + i] *= g;
    }
}

// Encode API: planar stereo [2, T_audio] at 48 kHz -> latents [T_latent, 128]
// time major, T_latent = ceil(T_audio / 1920), the last frame zero padded.
// Windows of `window` frames every `stride`, the last aligned to the end; the
// frames two windows share are crossfaded with linear weights, the first
// window owning its head and the last its tail. Returns T_latent or -1.
static int audio_encoder_encode(AudioEncoder * m,
                                const float *  audio,       // [2, T_audio] planar
                                int            T_audio,
                                float *        latent_out,  // [ceil(T_audio / 1920), 128] (caller allocs)
                                bool (*cancelled)(void *) = nullptr,
                                void * cancel_data        = nullptr) {
    Timer              timer;
    const int          spl   = m->samples_per_latent;
    const int          C     = m->latent_channels;
    const int          total = std::max(1, (T_audio + spl - 1) / spl);
    const int64_t      N     = (int64_t) total * spl;
    std::vector<float> x((size_t) (2 * N), 0.0f);
    for (int c = 0; c < 2; c++) {
        memcpy(x.data() + (size_t) (c * N), audio + (size_t) c * T_audio, (size_t) T_audio * sizeof(float));
    }
    audio_encoder_limit(x.data(), N, T_audio);

    if (total <= m->window) {
        if (!audio_encoder_compute(m, x.data(), N, 0, total, latent_out)) {
            return -1;
        }
    } else {
        const int          overlap = m->window - m->stride;
        std::vector<float> z((size_t) m->window * C), weight((size_t) total, 0.0f);
        memset(latent_out, 0, (size_t) total * C * sizeof(float));
        for (int start = 0;; start += m->stride) {
            if (cancelled && cancelled(cancel_data)) {
                return -1;
            }
            start           = std::min(start, total - m->window);
            const bool last = start + m->window == total;
            if (!audio_encoder_compute(m, x.data(), N, (int64_t) start * spl, m->window, z.data())) {
                return -1;
            }
            for (int t = 0; t < m->window; t++) {
                float w = 1.0f;
                if (t < overlap && start > 0) {
                    w = (float) (t + 1) / (float) (overlap + 1);
                } else if (t >= m->window - overlap && !last) {
                    w = (float) (m->window - t) / (float) (overlap + 1);
                }
                float * dst = latent_out + (size_t) (start + t) * C;
                for (int c = 0; c < C; c++) {
                    dst[c] += w * z[(size_t) t * C + c];
                }
                weight[(size_t) (start + t)] += w;
            }
            if (last) {
                break;
            }
        }
        for (int t = 0; t < total; t++) {
            const float inv = 1.0f / std::max(weight[(size_t) t], 1e-6f);
            for (int c = 0; c < C; c++) {
                latent_out[(size_t) t * C + c] *= inv;
            }
        }
    }
    fprintf(stderr, "[AudioEncoder] Encoded: T_audio=%d (%.2fs) -> T_latent=%d, %.0f ms\n", T_audio,
            (float) T_audio / (float) AUDIO_DECODER_SAMPLE_RATE, total, timer.ms());
    return total;
}

// Free
static void audio_encoder_free(AudioEncoder * m) {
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
