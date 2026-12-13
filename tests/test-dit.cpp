// test-dit.cpp: DiT parity harness
//
// Encodes the caption and lyric token ids with the two text encoders, runs one
// backbone evaluation on these conditions, then the generations listed in
// cases.txt. Reads raw files from a directory (prompt-ids.bin and
// lyric-ids.bin i32, value.bin and source.bin f32 [T, 128], codes.bin i32 [T],
// <label>-reference.bin f32 [R, 128] per case) and writes prompt.bin and
// lyric.bin [tokens, H], velocity.bin [T, 128], noise.bin (one window of the
// seed) and <label>.bin [frames, 128] per case as raw f32, for comparison
// against the torch reference dumps.
//
// A line of cases.txt: label sampler (ab3 or euler) steps frames redo full_context

#include "backend.h"
#include "dit-sample.h"
#include "dit.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

template <typename V> static bool read_file(const std::string & path, std::vector<V> & data) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "[Test-DiT] cannot read %s\n", path.c_str());
        return false;
    }
    fseek(f, 0, SEEK_END);
    data.resize((size_t) ftell(f) / sizeof(V));
    fseek(f, 0, SEEK_SET);
    bool ok = fread(data.data(), sizeof(V), data.size(), f) == data.size();
    fclose(f);
    return ok;
}

static bool write_file(const std::string & path, const std::vector<float> & data) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f || fwrite(data.data(), sizeof(float), data.size(), f) != data.size()) {
        fprintf(stderr, "[Test-DiT] cannot write %s\n", path.c_str());
        return false;
    }
    fclose(f);
    return true;
}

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
    if (argc != 5) {
        fprintf(stderr, "usage: %s [--device <name>] [--no-fa] [--clamp-fp16] dit.gguf dir time seed\n", argv[0]);
        return 1;
    }

    const char * gguf_path = argv[1];
    std::string  dir       = argv[2];
    float        time      = (float) atof(argv[3]);
    uint64_t     seed      = strtoull(argv[4], NULL, 10);

    std::vector<int32_t> prompt_ids, lyric_ids, codes;
    std::vector<float>   value, source;
    if (!read_file(dir + "/prompt-ids.bin", prompt_ids) || !read_file(dir + "/lyric-ids.bin", lyric_ids) ||
        !read_file(dir + "/codes.bin", codes) || !read_file(dir + "/value.bin", value) ||
        !read_file(dir + "/source.bin", source)) {
        return 1;
    }

    DiT dit = {};
    if (!dit_load(&dit, gguf_path)) {
        return 1;
    }
    for (Qwen35Tower * t : { &dit.backbone, &dit.prompt, &dit.lyric }) {
        t->use_flash_attn = t->use_flash_attn && !no_fa;
        t->clamp_fp16     = clamp_fp16;
    }

    int                  P = (int) prompt_ids.size(), L = (int) lyric_ids.size(), T = (int) codes.size();
    int                  H = dit.prompt.cfg.hidden_size;
    std::vector<float>   prompt((size_t) P * H), lyric((size_t) L * H), velocity(value.size());
    std::vector<int32_t> mask(T, 1);

    bool ok = dit_encode_prompt(&dit, prompt_ids.data(), P, prompt.data()) &&
              dit_encode_lyric(&dit, lyric_ids.data(), L, lyric.data()) &&
              dit_set_window(&dit, prompt.data(), P, lyric.data(), L, source.data(), codes.data(), mask.data(), T);
    if (ok) {
        dit_velocity(&dit, value.data(), time, velocity.data());
    }

    int                C = (int) dit.target_w->ne[0];
    std::vector<float> noise((size_t) DIT_WINDOW_FRAMES * C);
    dit_noise(seed, DIT_WINDOW_FRAMES, C, noise.data());
    ok = ok && write_file(dir + "/prompt.bin", prompt) && write_file(dir + "/lyric.bin", lyric) &&
         write_file(dir + "/velocity.bin", velocity) && write_file(dir + "/noise.bin", noise);

    FILE * cases = fopen((dir + "/cases.txt").c_str(), "r");
    char   label[64], sampler[16];
    int    steps, frames, redo, full_context, n_cases = 0;
    while (ok && cases &&
           fscanf(cases, "%63s %15s %d %d %d %d", label, sampler, &steps, &frames, &redo, &full_context) == 6) {
        std::vector<float> reference, latent((size_t) frames * C);
        ok = read_file(dir + "/" + label + "-reference.bin", reference) &&
             dit_generate(&dit, prompt.data(), P, lyric.data(), L, codes.data(), frames, reference.data(),
                          (int) reference.size() / C, redo, seed, steps,
                          strcmp(sampler, "euler") ? DIT_SAMPLER_AB3 : DIT_SAMPLER_EULER, full_context != 0,
                          latent.data()) &&
             write_file(dir + "/" + label + ".bin", latent);
        n_cases++;
    }
    if (cases) {
        fclose(cases);
    }
    dit_free(&dit);

    if (!ok || !cases) {
        return 1;
    }
    fprintf(stderr, "[Test-DiT] Wrote the conditions, the velocity, the noise and %d generations to %s\n", n_cases,
            dir.c_str());
    return 0;
}
