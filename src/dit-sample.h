// dit-sample.h: flow sampling of one DiT window
//
// Integrates the flow ODE from t = 1 (noise) to t = 0 (latent) on the grid
//   u = linspace(1, 0, steps + 1), t = shift * u / (1 + (shift - 1) * u)
// The state is the pair (x0, eps) whose model input is (1 - t) * x0 + t * eps.
// AB3: third order Adams-Bashforth with variable steps, one midpoint step to
// seed the history then AB2: steps + 1 evaluations. Euler: steps evaluations.
//
// A continuation passes the latent of the frames it overlaps (reference): its
// first rows are locked to the reference along the whole trajectory, its last
// `redo` rows are generated again and blended linearly from the reference.
//
// The noise is the float32 normal of MLX: Threefry2x32-20 on a split counter,
// uniform to normal through erfinv.
//
// Adapted from acemusic/backend/pytorch/dit.py, dit_sampling.py and dit_noise.py
// of ACE-Music/ACE-Music-V1-Flash (Apache-2.0, see ACE-Music-V1-Flash.LICENSE).

#pragma once
#include "dit.h"
#include "timer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static const int      DIT_WINDOW_FRAMES            = 768;  // longest window outside full context
static const int      DIT_HISTORY                  = 3;    // velocities AB3 extrapolates from
static const uint32_t DIT_THREEFRY_PARITY          = 0x1BD11BDA;
static const int      DIT_THREEFRY_BLOCKS          = 5;    // 20 rounds, a key injection every 4
static const int      DIT_THREEFRY_ROTATIONS[2][4] = {
    { 13, 15, 26, 6  },
    { 17, 29, 16, 24 }
};

enum DiTSampler {
    DIT_SAMPLER_AB3,
    DIT_SAMPLER_EULER,
};

static const int DIT_MAX_STEPS = 100;

// The evaluated recipes: 16 evaluations either way, the midpoint start of AB3 costs one
static int dit_default_steps(DiTSampler sampler) {
    return sampler == DIT_SAMPLER_AB3 ? 15 : 16;
}

// Noise
// Inverse error function: rational approximation, then two Newton steps
static float dit_erfinv(float value) {
    static const double a[4]    = { 0.886226899, -1.645349621, 0.914624893, -0.140543331 };
    static const double b[4]    = { -2.118377725, 1.442710462, -0.329097515, 0.012229801 };
    static const double c[4]    = { -1.970840454, -1.624906493, 3.429567803, 1.641345311 };
    static const double d[2]    = { 3.543889200, 1.637067800 };
    static const double central = 0.7;
    const double        y       = value;
    double              x;
    if (fabs(y) <= central) {
        const double z = y * y;
        x = y * (((a[3] * z + a[2]) * z + a[1]) * z + a[0]) / ((((b[3] * z + b[2]) * z + b[1]) * z + b[0]) * z + 1.0);
    } else {
        const double z = sqrt(-log((1.0 - fabs(y)) / 2.0));
        x              = copysign((((c[3] * z + c[2]) * z + c[1]) * z + c[0]) / ((d[1] * z + d[0]) * z + 1.0), y);
    }
    const double slope = 2.0 / sqrt(acos(-1.0));
    x -= (erf(x) - y) / (slope * exp(-x * x));
    x -= (erf(x) - y) / (slope * exp(-x * x));
    return (float) x;
}

// Seeded normal noise [rows, channels] flat. The counter is split in two halves, each
// keyed by one half of the seed: the values depend on rows * channels.
static void dit_noise(uint64_t seed, int rows, int channels, float * noise) {
    const size_t   half = (size_t) rows * channels / 2;
    const uint32_t hi = (uint32_t) (seed >> 32), lo = (uint32_t) seed;
    const uint32_t keys[3] = { hi, lo, hi ^ lo ^ DIT_THREEFRY_PARITY };
    const float    upper   = nextafterf(1.0f, 0.0f);
    for (size_t i = 0; i < half; i++) {
        uint32_t word[2] = { (uint32_t) i + hi, (uint32_t) (half + i) + lo };
        for (int block = 0; block < DIT_THREEFRY_BLOCKS; block++) {
            for (int shift : DIT_THREEFRY_ROTATIONS[block % 2]) {
                word[0] += word[1];
                word[1] = word[0] ^ ((word[1] << shift) | (word[1] >> (32 - shift)));
            }
            word[0] += keys[(block + 1) % 3];
            word[1] += keys[(block + 2) % 3] + (uint32_t) block + 1;
        }
        for (int side = 0; side < 2; side++) {
            // uniform in [0, 1) to (-1, 1), then normal
            float u                = (float) word[side] * 0x1p-32f;
            u                      = (u < upper ? u : upper) * 2.0f - upper;
            noise[side * half + i] = dit_erfinv(u) * sqrtf(2.0f);
        }
    }
}

// Solver
// Weights w_j of the polynomial extrapolation over [end, start]: (start - end) * sum(w_j * f_j)
// integrates the polynomial through (nodes[j], f_j). Two-point Gauss-Legendre quadrature of
// the Lagrange basis, exact for the at most quadratic bases of AB3.
static void dit_extrapolation_weights(const double * nodes, int n, double start, double end, double * weights) {
    const double middle = (start + end) / 2, half = (start - end) / 2;
    const double points[2] = { middle - half / sqrt(3.0), middle + half / sqrt(3.0) };
    for (int j = 0; j < n; j++) {
        weights[j] = 0.0;
        for (double x : points) {
            double basis = 1.0;
            for (int other = 0; other < n; other++) {
                if (other != j) {
                    basis *= (x - nodes[other]) / (nodes[j] - nodes[other]);
                }
            }
            weights[j] += basis / 2;
        }
    }
}

// Generate API: T music codes and the two text conditions -> latent [T, latent] flat.
// reference: the R < T latent rows a continuation overlaps (R = 0 without one), the last
// `redo` of them are generated again. Outside full context T is at most DIT_WINDOW_FRAMES
// and the noise is the head of a whole window's; full context pads an odd T with one frame.
// Returns false on error.
static bool dit_generate(DiT *           m,
                         const float *   prompt,     // [P, text H] flat
                         int             P,
                         const float *   lyric,      // [L, text H] flat
                         int             L,
                         const int32_t * codes,      // [T]
                         int             T,
                         const float *   reference,  // [R, latent] flat
                         int             R,
                         int             redo,
                         uint64_t        seed,
                         int             steps,
                         DiTSampler      sampler,
                         bool            full_context,
                         float *         latent) {
    if (steps < 1 || redo < 0 || redo > R || R >= T || (!full_context && T > DIT_WINDOW_FRAMES)) {
        fprintf(stderr, "[DiT] Invalid generation: T=%d, R=%d, redo=%d, steps=%d\n", T, R, redo, steps);
        return false;
    }
    Timer        timer;
    const int    C      = (int) m->target_w->ne[0];
    const int    padded = T + (full_context ? T % 2 : 0);
    const size_t n = (size_t) padded * C, real = (size_t) T * C, locked = (size_t) (R - redo) * C;

    // source: the silence latent repeated; a padding frame repeats the last code and is masked
    std::vector<float>   source(n), noise((size_t) (full_context ? T : DIT_WINDOW_FRAMES) * C);
    std::vector<int32_t> padded_codes(padded), mask(padded);
    for (int i = 0; i < padded; i++) {
        memcpy(source.data() + (size_t) i * C, m->silence + (size_t) (i % m->silence_rows) * C,
               (size_t) C * sizeof(float));
        padded_codes[i] = codes[i < T ? i : T - 1];
        mask[i]         = i < T;
    }
    dit_noise(seed, (int) (noise.size() / C), C, noise.data());
    if (!dit_set_window(m, prompt, P, lyric, L, source.data(), padded_codes.data(), mask.data(), padded)) {
        return false;
    }

    // velocity of the state pair at flow time t
    std::vector<float> value(n);
    auto predict = [&](const std::vector<float> & x0, const std::vector<float> & eps, double t, float * out) {
        const float a = (float) (1.0 - t), b = (float) t;
        for (size_t i = 0; i < real; i++) {
            value[i] = i < locked ? a * reference[i] + b * noise[i] : a * x0[i] + b * eps[i];
        }
        memcpy(value.data() + real, source.data() + real, (n - real) * sizeof(float));
        dit_velocity(m, value.data(), b, out);
    };

    std::vector<double> times(steps + 1);
    for (int i = 0; i <= steps; i++) {
        const float u = 1.0f - (float) i / (float) steps;
        times[i]      = (float) (m->shift * u / (1.0f + (m->shift - 1.0f) * u));
    }

    std::vector<float> x0(n, 0.0f), eps(source), state(n), increment(n), midpoint[2];
    std::vector<float> history[DIT_HISTORY];     // velocities, newest first
    double             nodes[DIT_HISTORY] = {};  // their times
    memcpy(eps.data(), noise.data(), real * sizeof(float));
    for (std::vector<float> & h : history) {
        h.resize(n);
    }
    for (int index = 0; index < steps; index++) {
        const double time = times[index], step = time - times[index + 1];
        const float  a = (float) (1.0 - time), b = (float) time;
        for (int j = DIT_HISTORY - 1; j > 0; j--) {
            history[j].swap(history[j - 1]);
            nodes[j] = nodes[j - 1];
        }
        nodes[0] = time;
        predict(x0, eps, time, history[0].data());
        for (size_t i = 0; i < n; i++) {
            state[i] = a * x0[i] + b * eps[i];
        }
        if (sampler == DIT_SAMPLER_EULER) {
            increment = history[0];
        } else if (index == 0) {
            // the midpoint pair evaluates to state - (step / 2) * velocity
            midpoint[0].resize(n);
            midpoint[1].resize(n);
            for (size_t i = 0; i < n; i++) {
                midpoint[0][i] = state[i] - b * history[0][i];
                midpoint[1][i] = state[i] + a * history[0][i];
            }
            predict(midpoint[0], midpoint[1], time - step / 2, increment.data());
        } else {
            const int count = index < DIT_HISTORY ? index + 1 : DIT_HISTORY;
            double    weights[DIT_HISTORY];
            dit_extrapolation_weights(nodes, count, time, time - step, weights);
            for (size_t i = 0; i < n; i++) {
                float sum = 0.0f;
                for (int j = 0; j < count; j++) {
                    sum += (float) weights[j] * history[j][i];
                }
                increment[i] = sum;
            }
        }
        for (size_t i = 0; i < n; i++) {
            x0[i]  = state[i] - b * increment[i];
            eps[i] = state[i] + a * increment[i];
        }
    }

    // the locked rows are the reference, the redone rows fade from it
    memcpy(latent, x0.data(), real * sizeof(float));
    memcpy(latent, reference, locked * sizeof(float));
    for (int i = 0; i < redo; i++) {
        const float   blend = redo > 1 ? (float) i / (float) (redo - 1) : 0.0f;
        const float * ref   = reference + locked + (size_t) i * C;
        float *       row   = latent + locked + (size_t) i * C;
        for (int c = 0; c < C; c++) {
            row[c] = ref[c] + blend * (row[c] - ref[c]);
        }
    }
    fprintf(stderr, "[DiT] Generated: T=%d, %d evaluations, %.0f ms\n", T, steps + (sampler == DIT_SAMPLER_AB3 ? 1 : 0),
            timer.ms());
    return true;
}
