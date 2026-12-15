// test-encoder.cpp: audio encoder parity harness
//
// Encodes a raw f32 planar stereo waveform [2, T_audio] at 48 kHz through the
// GGML encoder and writes the latents [T_latent, 128] time major as raw f32,
// for comparison against the torch reference dump.

#include "audio-encoder.h"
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
        fprintf(stderr, "usage: %s [--device <name>] encoder.gguf audio.bin T_audio latent_out.bin\n", argv[0]);
        return 1;
    }

    const char * gguf_path  = argv[1];
    const char * audio_path = argv[2];
    int          T_audio    = atoi(argv[3]);
    const char * out_path   = argv[4];

    if (T_audio < 1) {
        fprintf(stderr, "[Test-Encoder] T_audio must be positive\n");
        return 1;
    }

    AudioEncoder enc = {};
    if (!audio_encoder_load(&enc, gguf_path)) {
        return 1;
    }

    std::vector<float> audio((size_t) 2 * T_audio);
    FILE *             f = fopen(audio_path, "rb");
    if (!f || fread(audio.data(), sizeof(float), audio.size(), f) != audio.size()) {
        fprintf(stderr, "[Test-Encoder] cannot read audio %s\n", audio_path);
        audio_encoder_free(&enc);
        return 1;
    }
    fclose(f);

    const int          max_T = (T_audio + enc.samples_per_latent - 1) / enc.samples_per_latent;
    std::vector<float> latent((size_t) max_T * enc.latent_channels);

    int T_latent = audio_encoder_encode(&enc, audio.data(), T_audio, latent.data());
    audio_encoder_free(&enc);
    if (T_latent < 0) {
        return 1;
    }

    FILE * out = fopen(out_path, "wb");
    if (!out || fwrite(latent.data(), sizeof(float), latent.size(), out) != latent.size()) {
        fprintf(stderr, "[Test-Encoder] cannot write %s\n", out_path);
        return 1;
    }
    fclose(out);

    fprintf(stderr, "[Test-Encoder] Wrote %d frames to %s\n", T_latent, out_path);
    return 0;
}
