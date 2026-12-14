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
//
// A window renders as soon as its codes exist, so a song can render while
// the language model still writes it: a RenderStream holds what is rendered
// and the audio that is final.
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
    int        redo;  // shared frames a window generates again
};

// A song as it renders
struct RenderStream {
    std::vector<float> latent;                        // [frames, latent] flat, the frames rendered
    std::vector<float> audio[AUDIO_DECODER_SIDES];    // the samples that are final
    std::vector<float> pending[AUDIO_DECODER_SIDES];  // decoded samples the next window fades into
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

// Whether the next window of a song can render: `available` of its codes exist, closed
// when no more will come.
static bool render_window_due(const RenderStream & s, const AudioDecoder * dec, int available, bool closed) {
    const int previous = (int) (s.latent.size() / (size_t) dec->latent_channels);
    const int overlap  = previous < RENDER_CONTEXT ? previous : RENDER_CONTEXT;
    return available > previous && (closed || available >= previous - overlap + RENDER_CONTEXT + RENDER_HOP);
}

// Window API: render the next window of a song, which has to be due. The stream grows by
// the frames of the window and by the samples it makes final. Returns false on error.
static bool render_window(DiT *                    dit,
                          AudioDecoder *           dec,
                          const RenderConditions & c,
                          const int32_t *          codes,
                          int                      available,
                          bool                     closed,
                          const RenderParams &     p,
                          RenderStream *           s) {
    Timer              timer;
    const int          C         = dec->latent_channels;
    const size_t       spl       = (size_t) dec->samples_per_latent;
    const int          previous  = (int) (s->latent.size() / (size_t) C);
    const int          overlap   = previous < RENDER_CONTEXT ? previous : RENDER_CONTEXT;
    const int          start     = previous - overlap;
    const int          target    = start + RENDER_CONTEXT + RENDER_HOP;
    const int          end       = target < available ? target : available;
    const int          length    = end - start;
    const int          redo      = overlap < p.redo ? overlap : p.redo;
    const bool         last      = closed && end == available;
    const size_t       samples   = (size_t) length * spl;
    const size_t       committed = s->audio[0].size();
    std::vector<float> window((size_t) length * C), pcm(AUDIO_DECODER_SIDES * samples);
    if (!dit_generate(dit, c.prompt.data(), c.P, c.lyric.data(), c.L, codes + start, length,
                      s->latent.data() + (size_t) start * C, overlap, redo, p.seed, p.steps, p.sampler, false,
                      window.data()) ||
        audio_decoder_decode(dec, window.data(), length, pcm.data()) < 0) {
        return false;
    }
    s->latent.resize((size_t) end * C);
    memcpy(s->latent.data() + (size_t) start * C, window.data(), window.size() * sizeof(float));

    // the audio of the window from the first sample that is not final yet
    const size_t offset = committed - (size_t) start * spl;
    const size_t stable = (size_t) (last ? end : (end > RENDER_CONTEXT ? end - RENDER_CONTEXT : 0)) * spl;
    const size_t count  = stable > committed ? stable - committed : 0;
    for (int side = 0; side < AUDIO_DECODER_SIDES; side++) {
        float *              continuation  = pcm.data() + (size_t) side * samples + offset;
        const size_t         available_pcm = samples - offset;
        std::vector<float> & pending       = s->pending[side];
        const size_t         fade          = pending.size() < available_pcm ? pending.size() : available_pcm;
        for (size_t i = 0; i < fade; i++) {
            const float weight = fade > 1 ? (float) ((double) i / (double) (fade - 1)) : 0.0f;
            continuation[i]    = (1.0f - weight) * pending[i] + weight * continuation[i];
        }
        s->audio[side].insert(s->audio[side].end(), continuation, continuation + count);
        pending.assign(continuation + count, continuation + available_pcm);
    }
    fprintf(stderr, "[Render] Window: frames %d to %d%s, %.0f ms\n", start, end, last ? ", last" : "", timer.ms());
    return true;
}

// Whole API: n music codes -> the stream of a song rendered in one pass. Returns false on
// error.
static bool render_whole(DiT *                    dit,
                         AudioDecoder *           dec,
                         const RenderConditions & c,
                         const int32_t *          codes,
                         int                      n,
                         const RenderParams &     p,
                         RenderStream *           s) {
    Timer              timer;
    const size_t       samples = (size_t) n * dec->samples_per_latent;
    std::vector<float> pcm(AUDIO_DECODER_SIDES * samples);
    s->latent.resize((size_t) n * dec->latent_channels);
    if (!dit_generate(dit, c.prompt.data(), c.P, c.lyric.data(), c.L, codes, n, NULL, 0, 0, p.seed, p.steps, p.sampler,
                      true, s->latent.data()) ||
        audio_decoder_decode(dec, s->latent.data(), n, pcm.data()) < 0) {
        return false;
    }
    for (int side = 0; side < AUDIO_DECODER_SIDES; side++) {
        s->audio[side].assign(pcm.begin() + (size_t) side * samples, pcm.begin() + (size_t) (side + 1) * samples);
    }
    fprintf(stderr, "[Render] Song: %d frames whole, %.0f ms\n", n, timer.ms());
    return true;
}
