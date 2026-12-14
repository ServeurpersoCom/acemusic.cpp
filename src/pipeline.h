#pragma once
// pipeline.h: ACE Music generation pipeline
//
// Turns one request into tracks: the language model writes a plan, a score
// when asked for one and the music codes of every song of the batch, the DiT
// renders each song under its text conditions for every noise variation, and
// the audio decoder turns the latents into 48 kHz stereo.
//
// The modules come from a ModelStore: the language model for the token
// stages, the DiT and the decoder for the synthesis, required per stage and
// released after it, so the store can keep one group in VRAM at a time. A
// request that carries its plan and its music codes never loads the language
// model.

#include "debug.h"
#include "model-store.h"
#include "render.h"
#include "request.h"
#include "stages.h"
#include "task-types.h"
#include "timer.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const float PIPELINE_DURATION_MIN = 0.08f;  // seconds, two music codes
static const float PIPELINE_BPM_MIN      = 0.08f;
static const float PIPELINE_BPM_MAX      = 300.0f;

// VRAM and compatibility knobs. The store policy decides which group stays
// resident.
struct AcePipelineParams {
    int  max_batch  = 1;              // song batch limit, one cache set of the language model per song
    bool no_fa      = false;          // disable flash attention
    bool clamp_fp16 = false;          // clamp what the attention reads in F16 on sub-Ampere CUDA

    const char * dump_dir = nullptr;  // probe dumps of the first track for the cossim harness
};

struct AcePipeline {
    ModelStore *      store = nullptr;   // borrowed, owned by the tool
    std::string       lm_path;           // the language model GGUF and its tokenizer
    std::string       dit_path;          // the DiT GGUF, its tokenizer and the language identification
    std::string       decoder_path;
    std::string       transcriber_path;  // the SheetSage2 GGUF, empty without one
    AcePipelineParams params;
    DebugDumper       dumper;
};

struct AceSong {
    std::string        plan;     // the fields of the plan, without the tags around them
    std::string        score;    // ABC without its closing tag, empty without one
    std::vector<int>   codes;    // music codes, one per frame
    std::vector<float> latents;  // [T_lat, 128] time major
    std::vector<float> audio;    // planar stereo, [2, T_audio]
    int                T_audio;  // samples per channel
    int                T_lat;    // frames
};

// Parses the CSV interchange of the music codes
static bool pipeline_parse_tokens(const std::string & csv, int n_codes, std::vector<int> * out) {
    out->clear();
    const char * p = csv.c_str();
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') {
            p++;
        }
        if (!*p) {
            break;
        }
        char * end   = nullptr;
        long   value = strtol(p, &end, 10);
        if (end == p || value < 0 || value >= n_codes) {
            fprintf(stderr, "[Pipeline] FATAL: music code outside [0, %d)\n", n_codes);
            return false;
        }
        out->push_back((int) value);
        p = end;
    }
    return !out->empty();
}

// Writes the CSV interchange of the music codes
static std::string pipeline_format_tokens(const std::vector<int> & tokens) {
    std::string csv;
    for (size_t i = 0; i < tokens.size(); i++) {
        csv += (i ? "," : "") + std::to_string(tokens[i]);
    }
    return csv;
}

// Record the paths and the knobs and load the two tokenizers. No GPU module
// loads here, the first generate requires them.
static bool pipeline_configure(AcePipeline *             p,
                               const char *              lm_path,
                               const char *              dit_path,
                               const char *              decoder_path,
                               const AcePipelineParams & params) {
    p->lm_path      = lm_path;
    p->dit_path     = dit_path;
    p->decoder_path = decoder_path;
    p->params       = params;
    debug_init(&p->dumper, params.dump_dir);
    if (params.no_fa) {
        fprintf(stderr, "[Pipeline] Flash attention disabled\n");
    }
    if (params.clamp_fp16) {
        fprintf(stderr, "[Pipeline] FP16 clamp enabled\n");
    }
    return store_bpe(p->store, lm_path) && store_bpe(p->store, dit_path);
}

// Require helpers: one place builds the store key of each module from the
// configured paths and applies the runtime knobs after every require
// (idempotent on cache hits). The towers bake them into their graphs at
// build time, and a module builds its first graph after its require.
static void pipeline_knobs(const AcePipeline * p, Qwen35Tower * t) {
    t->use_flash_attn = t->use_flash_attn && !p->params.no_fa;
    t->clamp_fp16     = p->params.clamp_fp16;
}

static LM * require_lm(AcePipeline * p) {
    LM * m = store_require_lm(p->store, { MODEL_LM, p->lm_path });
    if (m) {
        pipeline_knobs(p, &m->tower);
    }
    return m;
}

static DiT * require_dit(AcePipeline * p) {
    DiT * m = store_require_dit(p->store, { MODEL_DIT, p->dit_path });
    if (m) {
        pipeline_knobs(p, &m->backbone);
        pipeline_knobs(p, &m->prompt);
        pipeline_knobs(p, &m->lyric);
    }
    return m;
}

static AudioDecoder * require_decoder(AcePipeline * p) {
    return store_require_decoder(p->store, { MODEL_DECODER, p->decoder_path });
}

static SheetSage2 * require_ss2(AcePipeline * p) {
    if (p->transcriber_path.empty()) {
        fprintf(stderr, "[Pipeline] FATAL: no transcriber configured\n");
        return nullptr;
    }
    SheetSage2 * m = store_require_ss2(p->store, { MODEL_SS2, p->transcriber_path });
    if (m) {
        m->use_flash_attn = m->use_flash_attn && !p->params.no_fa;
    }
    return m;
}

// Latents [T_lat, 128] time major to 48 kHz planar stereo [2, T_audio]
static bool pipeline_decode(AcePipeline *        p,
                            const float *        latents,
                            int                  T_lat,
                            std::vector<float> * audio,
                            int *                T_audio) {
    AudioDecoder * dec = require_decoder(p);
    if (!dec) {
        return false;
    }
    ModelHandle handle(p->store, dec);
    audio->resize(AUDIO_DECODER_SIDES * (size_t) T_lat * dec->samples_per_latent);
    *T_audio = audio_decoder_decode(dec, latents, T_lat, audio->data());
    return *T_audio > 0;
}

// A recording to the ABC score of its lead sheet, or of its melody alone
static bool pipeline_transcribe(AcePipeline * p,
                                const float * audio,
                                int           n_samples,
                                bool          melody_only,
                                std::string * abc,
                                std::string * error) {
    SheetSage2 * m = require_ss2(p);
    if (!m) {
        *error = "transcriber unavailable";
        return false;
    }
    ModelHandle handle(p->store, m);
    return ss2_transcribe(m, audio, n_samples, melody_only, abc, error, &p->dumper);
}

// The request checked against what the pipeline renders. False names the field at fault.
static bool pipeline_validate(const AcePipeline * p, const AceRequest & r, DiTSampler * sampler, int * steps) {
    if (r.sampler == SAMPLER_AB3) {
        *sampler = DIT_SAMPLER_AB3;
    } else if (r.sampler == SAMPLER_EULER) {
        *sampler = DIT_SAMPLER_EULER;
    } else {
        fprintf(stderr, "[Pipeline] FATAL: unknown sampler %s\n", r.sampler.c_str());
        return false;
    }
    *steps = r.steps < 0 ? dit_default_steps(*sampler) : r.steps;
    if (*steps < 1 || *steps > DIT_MAX_STEPS) {
        fprintf(stderr, "[Pipeline] FATAL: steps must be 1 to %d\n", DIT_MAX_STEPS);
        return false;
    }
    if (!render_redo_valid(r.redo)) {
        fprintf(stderr, "[Pipeline] FATAL: redo must be 12, 16 or 32 frames\n");
        return false;
    }
    if (r.lm_batch_size < 1 || r.lm_batch_size > p->params.max_batch || r.synth_batch_size < 1) {
        fprintf(stderr, "[Pipeline] FATAL: batch of %d songs and %d variations outside the limit of %d songs\n",
                r.lm_batch_size, r.synth_batch_size, p->params.max_batch);
        return false;
    }
    if ((r.duration >= 0 && r.duration < PIPELINE_DURATION_MIN) ||
        (r.bpm >= 0 && (r.bpm < PIPELINE_BPM_MIN || r.bpm > PIPELINE_BPM_MAX))) {
        fprintf(stderr, "[Pipeline] FATAL: duration must be at least %.2f s and bpm %.2f to %.0f\n",
                PIPELINE_DURATION_MIN, PIPELINE_BPM_MIN, PIPELINE_BPM_MAX);
        return false;
    }
    if (!r.music_tokens.empty() && r.plan.empty()) {
        fprintf(stderr, "[Pipeline] FATAL: music codes come with the plan they were written under\n");
        return false;
    }
    return lm_sampling_valid(r.plan_sampling, "plan") && lm_sampling_valid(r.abc_sampling, "abc") &&
           lm_sampling_valid(r.music_sampling, "music");
}

// What the request asks of the language model. The texts are stripped, a length above
// the longest song counts as the longest, the plan gets back the tags the model writes
// around it, and a given score is cut to its complete bars and gives the plan its key, its
// metre and its tempo where the request does not. False on a caption and lyrics too long
// together or a score without a complete bar.
static bool pipeline_job(const AceRequest & r, LMJob * job) {
    *job                          = {};
    job->caption                  = text_strip(r.caption);
    job->lyrics                   = text_strip(r.lyrics);
    job->abc                      = r.abc;
    job->music                    = true;
    job->plan                     = r.plan.empty() ? "" : lm_plan_wrap(r.plan);
    job->bpm                      = r.bpm < 0 ? "" : text_float(r.bpm);
    job->keyscale                 = text_strip(r.keyscale);
    job->timesignature            = text_strip(r.timesignature);
    job->duration                 = r.duration < 0 ? 0 : atof(text_float(r.duration).c_str());
    job->duration                 = job->duration > LM_DURATION_MAX ? LM_DURATION_MAX : job->duration;
    job->max_duration             = LM_DURATION_MAX;
    job->seed                     = r.lm_seed;
    job->sampling[LM_STAGE_PLAN]  = r.plan_sampling;
    job->sampling[LM_STAGE_ABC]   = r.abc_sampling;
    job->sampling[LM_STAGE_MUSIC] = r.music_sampling;
    if (text_head(job->caption + job->lyrics, LM_USER_PROMPT_MAX) != job->caption + job->lyrics) {
        fprintf(stderr, "[Pipeline] FATAL: caption and lyrics together must fit %d characters\n", LM_USER_PROMPT_MAX);
        return false;
    }
    std::string score = text_strip(r.score);
    if (!score.empty()) {
        job->score = lm_score_complete_prefix(score + "\n");
        if (job->score.empty()) {
            fprintf(stderr, "[Pipeline] FATAL: the score needs a K: header and at least one complete bar\n");
            return false;
        }
        std::string bpm, keyscale, timesignature;
        lm_score_metas(job->score, &bpm, &keyscale, &timesignature);
        job->abc           = true;
        job->bpm           = job->bpm.empty() ? bpm : job->bpm;
        job->keyscale      = job->keyscale.empty() ? keyscale : job->keyscale;
        job->timesignature = job->timesignature.empty() ? timesignature : job->timesignature;
    }
    return true;
}

// Generate API: one request to its tracks, song-major. Returns false on error
// or cancellation; a song that fails alone is dropped with a log line.
static bool pipeline_generate(AcePipeline *          p,
                              const AceRequest &     r,
                              std::vector<AceSong> * out,
                              bool (*cancelled)(void *) = nullptr,
                              void * cancel_data        = nullptr) {
    Timer      timer;
    DiTSampler sampler;
    int        steps;
    if (!pipeline_validate(p, r, &sampler, &steps)) {
        return false;
    }
    LMJob job;
    if (!pipeline_job(r, &job)) {
        return false;
    }
    std::vector<LMSong> songs;
    if (!r.music_tokens.empty()) {
        // the plan and the codes are given: the conditions read from the plan, no token loop
        LMSong      song;
        std::string forced;
        if (!lm_close_plan(job, LMPlan(), job.plan, false, &song, &forced) || !song.error.empty()) {
            fprintf(stderr, "[Pipeline] FATAL: the plan of the request cannot be read\n");
            return false;
        }
        if (!pipeline_parse_tokens(r.music_tokens, LM_MUSIC_CODES, &song.codes)) {
            return false;
        }
        song.score = job.score;
        songs.assign((size_t) r.lm_batch_size, song);
    } else {
        LM * lm = require_lm(p);
        if (!lm) {
            return false;
        }
        ModelHandle          handle(p->store, lm);
        const BPETokenizer * tok = store_bpe(p->store, p->lm_path.c_str());
        LMTokens             tokens;
        if (!lm_tokens_load(tok, &tokens) ||
            !lm_run_stages(lm, tok, tokens, job, r.lm_batch_size, &songs, cancelled, cancel_data)) {
            return false;
        }
    }

    DiT *          dit = require_dit(p);
    AudioDecoder * dec = dit ? require_decoder(p) : nullptr;
    ModelHandle    dit_handle(p->store, dit), dec_handle(p->store, dec);
    if (!dit || !dec) {
        return false;
    }
    const BPETokenizer * tok = store_bpe(p->store, p->dit_path.c_str());
    out->clear();
    for (size_t i = 0; i < songs.size(); i++) {
        const LMSong & song = songs[i];
        if (!song.error.empty()) {
            fprintf(stderr, "[Pipeline] Song %zu dropped: %s\n", i, song.error.c_str());
            continue;
        }
        RenderConditions conditions;
        if (!render_conditions(dit, tok, song.condition, &conditions)) {
            return false;
        }
        for (int j = 0; j < r.synth_batch_size; j++) {
            if (cancelled && cancelled(cancel_data)) {
                fprintf(stderr, "[Pipeline] Cancelled at song %zu variation %d\n", i, j);
                return false;
            }
            AceSong      track;
            RenderParams params = { (uint64_t) (r.seed + j), steps, sampler, r.redo, !r.streaming };
            track.plan          = lm_plan_body(song.plan);
            track.score         = song.score;
            track.codes         = song.codes;
            track.T_lat         = (int) song.codes.size();
            track.T_audio       = track.T_lat * dec->samples_per_latent;
            if (!render_song(dit, dec, conditions, song.codes.data(), track.T_lat, params, &track.latents,
                             &track.audio)) {
                return false;
            }
            if (out->empty() && p->dumper.enabled) {
                debug_dump_1d(&p->dumper, "music_codes", debug_ids(track.codes).data(), track.T_lat);
                debug_dump_2d(&p->dumper, "dit_prompt", conditions.prompt.data(), conditions.P,
                              (int) conditions.prompt.size() / conditions.P);
                debug_dump_2d(&p->dumper, "dit_lyric", conditions.lyric.data(), conditions.L,
                              (int) conditions.lyric.size() / conditions.L);
                debug_dump_2d(&p->dumper, "dit_latent", track.latents.data(), track.T_lat, dec->latent_channels);
                // Interleaved [T_audio, 2] like the torch reference dump
                std::vector<float> interleaved((size_t) track.T_audio * AUDIO_DECODER_SIDES);
                for (int s = 0; s < track.T_audio; s++) {
                    for (int side = 0; side < AUDIO_DECODER_SIDES; side++) {
                        interleaved[(size_t) s * AUDIO_DECODER_SIDES + side] =
                            track.audio[(size_t) side * track.T_audio + s];
                    }
                }
                debug_dump_2d(&p->dumper, "decoder_audio", interleaved.data(), track.T_audio, AUDIO_DECODER_SIDES);
            }
            out->push_back(std::move(track));
        }
    }
    if (out->empty()) {
        fprintf(stderr, "[Pipeline] FATAL: no song went through its stages\n");
        return false;
    }
    fprintf(stderr, "[Pipeline] Generated: %zu tracks, %.1f s\n", out->size(), timer.ms() / 1000.0);
    return true;
}
