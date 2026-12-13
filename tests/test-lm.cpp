// test-lm.cpp: language model parity harness
//
// Teacher forces raw i32 token ids [n] through the cached decode path on two
// sequences of one batch. Sequence A prefills its first `prefill` tokens,
// sequence B its first prefill / 2, each in one call; then both decode one
// token per step in the same graph until A has read every id. Writes the
// logits A then B produced after each call, [steps + 1, vocab] each, as raw
// f32, for comparison against the torch reference dump.

#include "backend.h"
#include "lm.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    // Leading options, the positional arguments follow: --device <name> picks the device,
    // --no-fa disables flash attention, --clamp-fp16 clamps what the attention reads in F16
    bool no_fa = false, clamp_fp16 = false;
    while (argc > 1 && !strncmp(argv[1], "--", 2)) {
        int used = 1;
        if (!strcmp(argv[1], "--device") && argc > 2) {
            if (!backend_set_device(argv[2])) {
                return 1;
            }
            used = 2;
        } else if (!strcmp(argv[1], "--no-fa")) {
            no_fa = true;
        } else if (!strcmp(argv[1], "--clamp-fp16")) {
            clamp_fp16 = true;
        } else {
            fprintf(stderr, "unknown option %s\n", argv[1]);
            return 1;
        }
        for (int i = 1 + used; i <= argc; i++) {
            argv[i - used] = argv[i];
        }
        argc -= used;
    }
    if (argc != 6) {
        fprintf(stderr,
                "usage: %s [--device <name>] [--no-fa] [--clamp-fp16] lm.gguf ids.bin n prefill logits_out.bin\n",
                argv[0]);
        return 1;
    }

    const char * gguf_path = argv[1];
    const char * ids_path  = argv[2];
    int          n         = atoi(argv[3]);
    int          prefill   = atoi(argv[4]);
    const char * out_path  = argv[5];

    if (prefill < 2 || n <= prefill) {
        fprintf(stderr, "[Test-LM] expected 2 <= prefill < n\n");
        return 1;
    }

    std::vector<int32_t> ids((size_t) n);
    FILE *               f = fopen(ids_path, "rb");
    if (!f || fread(ids.data(), sizeof(int32_t), ids.size(), f) != ids.size()) {
        fprintf(stderr, "[Test-LM] cannot read ids %s\n", ids_path);
        return 1;
    }
    fclose(f);

    LM      lm    = {};
    LMCache cache = {};
    if (!lm_load(&lm, gguf_path)) {
        return 1;
    }
    lm.tower.use_flash_attn = lm.tower.use_flash_attn && !no_fa;
    lm.tower.clamp_fp16     = clamp_fp16;

    const int          vocab = (int) lm.embed->ne[1], steps = n - prefill, half = prefill / 2;
    std::vector<float> a((size_t) (steps + 1) * vocab), b(a.size()), pair((size_t) 2 * vocab);
    bool               ok = lm_cache_alloc(&lm, &cache, 2, n) &&
              lm_eval(&lm, &cache, ids.data(), prefill, 1, 0, 0, vocab, a.data()) &&
              lm_eval(&lm, &cache, ids.data(), half, 1, 1, 0, vocab, b.data());
    for (int step = 0; ok && step < steps; step++) {
        const int32_t next[2] = { ids[(size_t) prefill + step], ids[(size_t) half + step] };
        ok                    = lm_eval(&lm, &cache, next, 1, 2, 0, 0, vocab, pair.data());
        memcpy(a.data() + (size_t) (step + 1) * vocab, pair.data(), (size_t) vocab * sizeof(float));
        memcpy(b.data() + (size_t) (step + 1) * vocab, pair.data() + vocab, (size_t) vocab * sizeof(float));
    }
    lm_cache_free(&cache);
    lm_free(&lm);
    if (!ok) {
        return 1;
    }

    FILE * out = fopen(out_path, "wb");
    if (!out || fwrite(a.data(), sizeof(float), a.size(), out) != a.size() ||
        fwrite(b.data(), sizeof(float), b.size(), out) != b.size()) {
        fprintf(stderr, "[Test-LM] cannot write %s\n", out_path);
        return 1;
    }
    fclose(out);

    fprintf(stderr, "[Test-LM] Wrote %zu logits to %s\n", a.size() + b.size(), out_path);
    return 0;
}
