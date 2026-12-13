// test-generate.cpp: language model stage generation parity harness
//
// Generates one stage from raw i32 prefix ids on two sequences of equal
// prefix and different seeds, with the release recipe of the stage cut to
// top_k 1: the draw is then the best candidate whatever the seed, and both
// sequences must agree. Writes the ids of the stage as raw i32, for
// comparison against the torch reference.

#include "backend.h"
#include "generate.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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
    if (argc != 6) {
        fprintf(stderr, "usage: %s [--device <name>] lm.gguf prefix.bin plan|abc|music limit ids_out.bin\n", argv[0]);
        return 1;
    }

    const char * gguf_path   = argv[1];
    const char * prefix_path = argv[2];
    const char * stage_name  = argv[3];
    int          limit       = atoi(argv[4]);
    const char * out_path    = argv[5];

    static const char * names[] = { "plan", "abc", "music" };
    int                 stage   = 0;
    while (stage < 3 && strcmp(stage_name, names[stage]) != 0) {
        stage++;
    }
    if (stage == 3 || limit < 1) {
        fprintf(stderr, "[Test-Generate] stage must be plan, abc or music and limit positive\n");
        return 1;
    }

    FILE * f = fopen(prefix_path, "rb");
    if (!f) {
        fprintf(stderr, "[Test-Generate] cannot read %s\n", prefix_path);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    std::vector<int> prefix((size_t) ftell(f) / sizeof(int32_t));
    fseek(f, 0, SEEK_SET);
    bool read = fread(prefix.data(), sizeof(int32_t), prefix.size(), f) == prefix.size();
    fclose(f);

    BPETokenizer tok;
    LMTokens     tokens;
    if (!read || !load_bpe_from_gguf(&tok, gguf_path) || !lm_tokens_load(&tok, &tokens)) {
        return 1;
    }

    LM lm = {};
    if (!lm_load(&lm, gguf_path)) {
        return 1;
    }

    LMSampling recipe            = LM_SAMPLING_DEFAULTS[stage];
    recipe.top_k                 = 1;
    std::vector<LMSequence> seqs = {
        { prefix, {}, limit, 1, 0, false },
        { prefix, {}, limit, 2, 1, false },
    };
    bool ok = lm_generate(&lm, &tok, tokens, (LMStage) stage, recipe, &seqs);
    lm_free(&lm);
    if (!ok) {
        return 1;
    }
    if (seqs[0].ids != seqs[1].ids) {
        fprintf(stderr, "[Test-Generate] the two sequences disagree\n");
        return 1;
    }

    FILE * out = fopen(out_path, "wb");
    if (!out || fwrite(seqs[0].ids.data(), sizeof(int32_t), seqs[0].ids.size(), out) != seqs[0].ids.size()) {
        fprintf(stderr, "[Test-Generate] cannot write %s\n", out_path);
        return 1;
    }
    fclose(out);

    fprintf(stderr, "[Test-Generate] Wrote %zu ids to %s\n", seqs[0].ids.size(), out_path);
    return 0;
}
