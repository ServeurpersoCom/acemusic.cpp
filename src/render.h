// render.h: the music codes and the text conditions of a song -> latent and audio
//
// A song renders whole, one DiT pass over every frame and one decode, or in
// windows of RENDER_CONTEXT + RENDER_HOP frames. Every window after the first
// starts with the last RENDER_CONTEXT frames already rendered. The
// DiT locks the frames a window shares with the previous one, except the
// last `redo`, which it generates again. Each window decodes by itself: its
// audio is final up to its last RENDER_CONTEXT frames, which stay pending
// and fade linearly into the audio the next window decodes for them.
// Every window of a song draws its noise from the seed of the song.
#pragma once

#include "audio-decoder.h"
#include "dit-sample.h"
#include "prompt.h"
#include "timer.h"

#include <cstdio>
#include <vector>

static const int RENDER_CONTEXT = 256;  // frames a window shares with the previous one
static const int RENDER_HOP     = 512;  // new frames of a window

// The numbers of shared frames a window may generate again
static bool render_redo_valid(int redo) {
    return redo == 12 || redo == 16 || redo == 32;
}

struct RenderParams {
    uint64_t   seed;
    int        steps;
    DiTSampler sampler;
    int        redo;   // shared frames a window generates again
    bool       whole;  // one pass over the whole song
};

// The two text conditions of a song, encoded
struct RenderConditions {
    std::vector<float> prompt, lyric;  // [P, text H], [L, text H] flat
    int                P, L;
};

static bool render_conditions(DiT * dit, const BPETokenizer * tok, const DiTCondition & c, RenderConditions * out) {
    Timer            timer;
    const int        H      = dit->prompt.cfg.hidden_size;
    std::vector<int> prompt = dit_condition_ids(tok, dit_prompt_text(c), DIT_PROMPT_LIMIT);
    std::vector<int> lyric  = dit_condition_ids(tok, dit_lyric_text(c, dit->langid), DIT_LYRIC_LIMIT);
    out->P                  = (int) prompt.size();
    out->L                  = (int) lyric.size();
    out->prompt.resize((size_t) out->P * H);
    out->lyric.resize((size_t) out->L * H);
    if (!dit_encode_prompt(dit, prompt.data(), out->P, out->prompt.data()) ||
        !dit_encode_lyric(dit, lyric.data(), out->L, out->lyric.data())) {
        return false;
    }
    fprintf(stderr, "[Render] Conditions: prompt %d tokens, lyric %d tokens, %.0f ms\n", out->P, out->L, timer.ms());
    return true;
}

// Render API: n music codes -> latent [n, latent] flat and audio planar [2, n * samples
// per frame]. Returns false on error.
static bool render_song(DiT *                    dit,
                        AudioDecoder *           dec,
                        const RenderConditions & c,
                        const int32_t *          codes,
                        int                      n,
                        const RenderParams &     p,
                        std::vector<float> *     latent,
                        std::vector<float> *     audio) {
    Timer        timer;
    const int    C   = dec->latent_channels;
    const size_t spl = (size_t) dec->samples_per_latent;
    latent->assign((size_t) n * C, 0.0f);
    audio->assign(AUDIO_DECODER_SIDES * (size_t) n * spl, 0.0f);
    if (p.whole) {
        if (!dit_generate(dit, c.prompt.data(), c.P, c.lyric.data(), c.L, codes, n, NULL, 0, 0, p.seed, p.steps,
                          p.sampler, true, latent->data()) ||
            audio_decoder_decode(dec, latent->data(), n, audio->data()) < 0) {
            return false;
        }
        fprintf(stderr, "[Render] Song: %d frames whole, %.0f ms\n", n, timer.ms());
        return true;
    }

    std::vector<float> window, pcm, pending[AUDIO_DECODER_SIDES];
    size_t             committed = 0;  // samples of the song that are final
    int                windows   = 0;
    for (int previous = 0; previous < n; windows++) {
        const int    overlap = previous < RENDER_CONTEXT ? previous : RENDER_CONTEXT;
        const int    start   = previous - overlap;
        const int    target  = start + RENDER_CONTEXT + RENDER_HOP;
        const int    end     = target < n ? target : n;
        const int    length  = end - start;
        const int    redo    = overlap < p.redo ? overlap : p.redo;
        const size_t samples = (size_t) length * spl;
        window.resize((size_t) length * C);
        pcm.resize(AUDIO_DECODER_SIDES * samples);
        if (!dit_generate(dit, c.prompt.data(), c.P, c.lyric.data(), c.L, codes + start, length,
                          latent->data() + (size_t) start * C, overlap, redo, p.seed, p.steps, p.sampler, false,
                          window.data()) ||
            audio_decoder_decode(dec, window.data(), length, pcm.data()) < 0) {
            return false;
        }
        memcpy(latent->data() + (size_t) start * C, window.data(), window.size() * sizeof(float));

        // the audio of the window from the first sample that is not final yet
        const size_t offset = committed - (size_t) start * spl;
        const size_t stable = (size_t) (end == n ? end : (end > RENDER_CONTEXT ? end - RENDER_CONTEXT : 0)) * spl;
        const size_t count  = stable > committed ? stable - committed : 0;
        for (int side = 0; side < AUDIO_DECODER_SIDES; side++) {
            float *      continuation = pcm.data() + (size_t) side * samples + offset;
            const size_t available    = samples - offset;
            const size_t fade         = pending[side].size() < available ? pending[side].size() : available;
            for (size_t i = 0; i < fade; i++) {
                const float weight = fade > 1 ? (float) ((double) i / (double) (fade - 1)) : 0.0f;
                continuation[i]    = (1.0f - weight) * pending[side][i] + weight * continuation[i];
            }
            memcpy(audio->data() + (size_t) side * n * spl + committed, continuation, count * sizeof(float));
            pending[side].assign(continuation + count, continuation + available);
        }
        committed += count;
        previous = end;
    }
    fprintf(stderr, "[Render] Song: %d frames in %d windows, %.0f ms\n", n, windows, timer.ms());
    return true;
}
