// test-render.cpp: song rendering parity harness
//
// Encodes the conditions of condition.json, then renders the songs listed in
// cases.txt from the head of codes.bin (raw i32). Writes <label>-latent.bin
// [frames, 128] and <label>-audio.bin planar [2, samples] as raw f32, for
// comparison against the torch reference.
//
// A line of cases.txt: label frames whole(0 or 1) redo seed

#include "backend.h"
#include "render.h"
#include "yyjson.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::string field(yyjson_val * c, const char * key) {
    yyjson_val * v = yyjson_obj_get(c, key);
    return v && yyjson_is_str(v) ? std::string(yyjson_get_str(v), yyjson_get_len(v)) : std::string();
}

static bool write_file(const std::string & path, const std::vector<float> & data) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f || fwrite(data.data(), sizeof(float), data.size(), f) != data.size()) {
        fprintf(stderr, "[Test-Render] cannot write %s\n", path.c_str());
        return false;
    }
    fclose(f);
    return true;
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
        fprintf(stderr, "usage: %s [--device <name>] dit.gguf decoder.gguf dir\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[3];

    yyjson_doc * in = yyjson_read_file((dir + "/condition.json").c_str(), 0, NULL, NULL);
    FILE *       f  = fopen((dir + "/codes.bin").c_str(), "rb");
    if (!in || !f) {
        fprintf(stderr, "[Test-Render] cannot read condition.json or codes.bin in %s\n", dir.c_str());
        return 1;
    }
    yyjson_val * o         = yyjson_doc_get_root(in);
    DiTCondition condition = { field(o, "caption"),
                               field(o, "lyrics"),
                               field(o, "bpm"),
                               field(o, "timesignature"),
                               field(o, "keyscale"),
                               field(o, "language"),
                               yyjson_get_num(yyjson_obj_get(o, "duration")) };
    yyjson_doc_free(in);
    fseek(f, 0, SEEK_END);
    std::vector<int32_t> codes((size_t) ftell(f) / sizeof(int32_t));
    fseek(f, 0, SEEK_SET);
    bool read = fread(codes.data(), sizeof(int32_t), codes.size(), f) == codes.size();
    fclose(f);

    BPETokenizer tok;
    if (!read || !load_bpe_from_gguf(&tok, argv[1])) {
        return 1;
    }
    DiT          dit = {};
    AudioDecoder dec = {};
    if (!dit_load(&dit, argv[1])) {
        return 1;
    }
    if (!audio_decoder_load(&dec, argv[2])) {
        return 1;
    }

    RenderConditions   conditions;
    bool               ok    = render_conditions(&dit, &tok, condition, &conditions);
    FILE *             cases = fopen((dir + "/cases.txt").c_str(), "r");
    char               label[64];
    int                frames, whole, redo;
    unsigned long long seed;
    while (ok && cases && fscanf(cases, "%63s %d %d %d %llu", label, &frames, &whole, &redo, &seed) == 5) {
        RenderParams params = { seed, 15, DIT_SAMPLER_AB3, redo };
        RenderStream song;
        ok = frames <= (int) codes.size();
        if (whole) {
            ok = ok && render_whole(&dit, conditions, codes.data(), frames, params, &song);
        }
        while (ok && !whole && render_window_due(song, frames, true)) {
            ok = render_window(&dit, conditions, codes.data(), frames, true, params, &song);
        }
        while (ok && !song.waiting.empty()) {
            ok = render_audio(&dec, &song);
        }
        // planar [2, samples] like the reference dump
        std::vector<float> audio = song.audio[0];
        audio.insert(audio.end(), song.audio[1].begin(), song.audio[1].end());
        ok = ok && write_file(dir + "/" + label + "-latent.bin", song.latent) &&
             write_file(dir + "/" + label + "-audio.bin", audio);
    }
    if (cases) {
        fclose(cases);
    }
    audio_decoder_free(&dec);
    dit_free(&dit);
    return ok && cases ? 0 : 1;
}
