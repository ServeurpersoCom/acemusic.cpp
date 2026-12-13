// test-decoder.cpp: audio decoder parity harness
//
// Decodes a raw f32 latent [T, 128] time-major through the GGML decoder and
// writes the planar stereo waveform [2, T_audio] as raw f32, for comparison
// against the torch reference dump.

#include "audio-decoder.h"
#include "backend.h"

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
    if (argc != 5) {
        fprintf(stderr, "usage: %s [--device <name>] decoder.gguf latent.bin T_latent audio_out.bin\n", argv[0]);
        return 1;
    }

    const char * gguf_path   = argv[1];
    const char * latent_path = argv[2];
    int          T           = atoi(argv[3]);
    const char * out_path    = argv[4];

    if (T < 1) {
        fprintf(stderr, "[Test-Decoder] T_latent must be positive\n");
        return 1;
    }

    AudioDecoder dec = {};
    if (!audio_decoder_load(&dec, gguf_path)) {
        return 1;
    }

    std::vector<float> latent((size_t) dec.latent_channels * (size_t) T);
    FILE *             f = fopen(latent_path, "rb");
    if (!f || fread(latent.data(), sizeof(float), latent.size(), f) != latent.size()) {
        fprintf(stderr, "[Test-Decoder] cannot read latent %s\n", latent_path);
        audio_decoder_free(&dec);
        return 1;
    }
    fclose(f);

    std::vector<float> audio((size_t) 2 * T * dec.samples_per_latent);

    int T_audio = audio_decoder_decode(&dec, latent.data(), T, audio.data());
    audio_decoder_free(&dec);
    if (T_audio < 0) {
        return 1;
    }

    size_t n   = (size_t) 2 * T_audio;
    FILE * out = fopen(out_path, "wb");
    if (!out || fwrite(audio.data(), sizeof(float), n, out) != n) {
        fprintf(stderr, "[Test-Decoder] cannot write %s\n", out_path);
        return 1;
    }
    fclose(out);

    fprintf(stderr, "[Test-Decoder] Wrote %zu samples to %s\n", n, out_path);
    return 0;
}
