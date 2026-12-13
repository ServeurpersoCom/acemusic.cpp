// test-stages.cpp: language model stage chaining parity harness
//
// Runs the stages of a job read from JSON on two songs, with the release
// recipe of every stage cut to top_k 1: the draw is then the best candidate
// whatever the seed, and both songs must agree. Writes the plan, the
// condition, the score and the music codes of the song as JSON, for
// comparison against the torch reference.

#include "backend.h"
#include "stages.h"
#include "yyjson.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static std::string field(yyjson_val * c, const char * key) {
    yyjson_val * v = yyjson_obj_get(c, key);
    return v && yyjson_is_str(v) ? std::string(yyjson_get_str(v), yyjson_get_len(v)) : std::string();
}

static void add(yyjson_mut_doc * doc, yyjson_mut_val * obj, const char * key, const std::string & s) {
    yyjson_mut_obj_add_val(doc, obj, key, yyjson_mut_strncpy(doc, s.data(), s.size()));
}

int main(int argc, char ** argv) {
    // A leading --device <name> picks the device, the positional arguments follow
    if (argc > 2 && !strcmp(argv[1], "--device")) {
        if (!backend_set_device(argv[2])) {
            return 1;
        }
        for (int i = 3; i <= argc; i++) {
            argv[i - 2] = argv[i];
        }
        argc -= 2;
    }
    if (argc != 4) {
        fprintf(stderr, "usage: %s [--device <name>] lm.gguf job.json song_out.json\n", argv[0]);
        return 1;
    }

    yyjson_doc * in = yyjson_read_file(argv[2], 0, NULL, NULL);
    if (!in) {
        fprintf(stderr, "[Test-Stages] cannot read %s\n", argv[2]);
        return 1;
    }
    yyjson_val * o    = yyjson_doc_get_root(in);
    LMJob        job  = {};
    job.caption       = field(o, "caption");
    job.lyrics        = field(o, "lyrics");
    job.abc           = yyjson_get_bool(yyjson_obj_get(o, "abc"));
    job.music         = yyjson_get_bool(yyjson_obj_get(o, "music"));
    job.score         = field(o, "score");
    job.bpm           = field(o, "bpm");
    job.keyscale      = field(o, "keyscale");
    job.timesignature = field(o, "timesignature");
    job.duration      = yyjson_get_num(yyjson_obj_get(o, "duration"));
    job.max_duration  = LM_DURATION_MAX;
    job.seed          = 1;
    for (int stage = 0; stage < 3; stage++) {
        job.sampling[stage]       = LM_SAMPLING_DEFAULTS[stage];
        job.sampling[stage].top_k = 1;
    }
    yyjson_doc_free(in);

    BPETokenizer tok;
    LMTokens     tokens;
    if (!load_bpe_from_gguf(&tok, argv[1]) || !lm_tokens_load(&tok, &tokens)) {
        return 1;
    }
    LM lm = {};
    if (!lm_load(&lm, argv[1])) {
        return 1;
    }
    std::vector<LMSong> songs;
    bool                ok = lm_run_stages(&lm, &tok, tokens, job, 2, &songs);
    lm_free(&lm);
    if (!ok) {
        return 1;
    }
    const LMSong & song = songs[0];
    if (song.error != songs[1].error || song.plan != songs[1].plan || song.score != songs[1].score ||
        song.codes != songs[1].codes) {
        fprintf(stderr, "[Test-Stages] the two songs disagree\n");
        return 1;
    }

    yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    add(doc, root, "error", song.error);
    add(doc, root, "plan", song.plan);
    add(doc, root, "score", song.score);
    add(doc, root, "caption", song.condition.caption);
    add(doc, root, "bpm", song.condition.bpm);
    add(doc, root, "timesignature", song.condition.timesignature);
    add(doc, root, "keyscale", song.condition.keyscale);
    add(doc, root, "language", song.condition.language);
    yyjson_mut_obj_add_real(doc, root, "duration", song.condition.duration);
    yyjson_mut_val * codes = yyjson_mut_arr(doc);
    for (int code : song.codes) {
        yyjson_mut_arr_add_int(doc, codes, code);
    }
    yyjson_mut_obj_add_val(doc, root, "codes", codes);
    bool wrote = yyjson_mut_write_file(argv[3], doc, 0, NULL, NULL);
    yyjson_mut_doc_free(doc);
    if (!wrote) {
        fprintf(stderr, "[Test-Stages] cannot write %s\n", argv[3]);
        return 1;
    }
    fprintf(stderr, "[Test-Stages] Wrote %s\n", argv[3]);
    return 0;
}
