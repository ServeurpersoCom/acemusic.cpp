#pragma once
// audio-io.h: unified audio read/write for WAV and MP3.
// Reads any WAV (PCM16/float32, mono/stereo, any rate) or MP3.
// Normalizes by percentile peak clip, encodes WAV (16/24-bit PCM, float32)
// in memory or to file, and MP3 via mp3enc.
// All functions use planar stereo float: [L: T samples][R: T samples].

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

// wav.h: WAV reader (returns interleaved, we deinterleave below)
#include "task-types.h"
#include "wav.h"

// audio-resample.h: sample rate conversion
#include "audio-resample.h"

// minimp3 (CC0): MP3 decoder. Guard against double-implementation.
#ifndef AUDIO_IO_MP3DEC_IMPL
#    define AUDIO_IO_MP3DEC_IMPL
#    define MINIMP3_IMPLEMENTATION
#    ifdef _MSC_VER
#        pragma warning(push, 0)
#    elif defined(__GNUC__)
#        pragma GCC diagnostic push
#        pragma GCC diagnostic ignored "-Wconversion"
#        pragma GCC diagnostic ignored "-Wsign-conversion"
#    endif
#    include "vendor/minimp3/minimp3.h"
#    ifdef _MSC_VER
#        pragma warning(pop)
#    elif defined(__GNUC__)
#        pragma GCC diagnostic pop
#    endif
#    undef MINIMP3_IMPLEMENTATION
#endif

// mp3enc: MP3 encoder
#include "mp3/mp3enc.h"

// case-insensitive extension check
static bool audio_io_ends_with(const char * str, const char * suffix) {
    int slen = (int) strlen(str);
    int xlen = (int) strlen(suffix);
    if (slen < xlen) {
        return false;
    }
    for (int i = 0; i < xlen; i++) {
        char a = str[slen - xlen + i];
        char b = suffix[i];
        if (a >= 'A' && a <= 'Z') {
            a += 32;
        }
        if (b >= 'A' && b <= 'Z') {
            b += 32;
        }
        if (a != b) {
            return false;
        }
    }
    return true;
}

// Load entire file into memory. Caller must free() the returned pointer.
static uint8_t * audio_io_load_file(const char * path, size_t * size_out) {
    *size_out = 0;
    FILE * fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[Audio] Cannot open %s\n", path);
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    long fsize = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    uint8_t * buf = (uint8_t *) malloc((size_t) fsize);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    size_t nr = fread(buf, 1, (size_t) fsize, fp);
    fclose(fp);
    if (nr != (size_t) fsize) {
        free(buf);
        return NULL;
    }

    *size_out = (size_t) fsize;
    return buf;
}

// Decode MP3 from memory buffer. Returns planar stereo float [L:T][R:T].
static float * audio_io_read_mp3_buf(const uint8_t * data, size_t size, int * T_out, int * sr_out) {
    *T_out  = 0;
    *sr_out = 0;

    mp3dec_t dec;
    mp3dec_init(&dec);

    short * pcm_buf   = NULL;
    int     pcm_cap   = 0;
    int     pcm_count = 0;
    int     out_sr    = 0;
    int     out_nch   = 0;

    size_t offset = 0;
    while (offset < size) {
        mp3dec_frame_info_t info;
        short               pcm[MINIMP3_MAX_SAMPLES_PER_FRAME];
        int                 samples = mp3dec_decode_frame(&dec, data + offset, (int) (size - offset), pcm, &info);
        if (info.frame_bytes == 0) {
            break;
        }
        offset += (size_t) info.frame_bytes;

        if (samples > 0) {
            if (out_sr == 0) {
                out_sr  = info.hz;
                out_nch = info.channels;
            }
            int need = pcm_count + samples * out_nch;
            if (need > pcm_cap) {
                pcm_cap         = (need < 65536) ? 65536 : need * 2;
                short * new_buf = (short *) realloc(pcm_buf, (size_t) pcm_cap * sizeof(short));
                if (!new_buf) {
                    fprintf(stderr, "[Audio] OOM while decoding MP3 frames\n");
                    free(pcm_buf);
                    return NULL;
                }
                pcm_buf = new_buf;
            }
            memcpy(pcm_buf + pcm_count, pcm, (size_t) samples * (size_t) out_nch * sizeof(short));
            pcm_count += samples * out_nch;
        }
    }

    if (pcm_count == 0 || out_sr == 0) {
        fprintf(stderr, "[Audio] No audio decoded from buffer\n");
        free(pcm_buf);
        return NULL;
    }

    int T = pcm_count / out_nch;

    float * planar = (float *) malloc((size_t) T * 2 * sizeof(float));
    if (!planar) {
        free(pcm_buf);
        return NULL;
    }
    for (int t = 0; t < T; t++) {
        float l       = (float) pcm_buf[t * out_nch + 0] / 32768.0f;
        float r       = (out_nch >= 2) ? (float) pcm_buf[t * out_nch + 1] / 32768.0f : l;
        planar[t]     = l;
        planar[T + t] = r;
    }
    free(pcm_buf);

    *T_out  = T;
    *sr_out = out_sr;
    fprintf(stderr, "[MP3] Read buffer: %d samples, %d Hz, %d ch\n", T, out_sr, out_nch);
    return planar;
}

// Decode WAV from memory buffer. Returns planar stereo float [L:T][R:T].
static float * audio_io_read_wav_buf(const uint8_t * data, size_t size, int * T_out, int * sr_out) {
    *T_out  = 0;
    *sr_out = 0;

    int     T = 0, sr = 0;
    float * interleaved = read_wav_buf(data, size, &T, &sr);
    if (!interleaved) {
        return NULL;
    }

    float * planar = (float *) malloc((size_t) T * 2 * sizeof(float));
    if (!planar) {
        free(interleaved);
        return NULL;
    }
    for (int t = 0; t < T; t++) {
        planar[t]     = interleaved[t * 2 + 0];
        planar[T + t] = interleaved[t * 2 + 1];
    }
    free(interleaved);

    *T_out  = T;
    *sr_out = sr;
    return planar;
}

// File-based wrappers: load file into memory, delegate to buffer functions.
// Used by CLI tools that take file paths as arguments.

static float * audio_io_read_mp3(const char * path, int * T_out, int * sr_out) {
    size_t    size = 0;
    uint8_t * buf  = audio_io_load_file(path, &size);
    if (!buf) {
        return NULL;
    }
    float * result = audio_io_read_mp3_buf(buf, size, T_out, sr_out);
    free(buf);
    return result;
}

static float * audio_io_read_wav(const char * path, int * T_out, int * sr_out) {
    size_t    size = 0;
    uint8_t * buf  = audio_io_load_file(path, &size);
    if (!buf) {
        return NULL;
    }
    float * result = audio_io_read_wav_buf(buf, size, T_out, sr_out);
    free(buf);
    return result;
}

// Decode WAV or MP3 from a memory buffer, the RIFF magic telling them apart.
// Returns planar stereo float [L: T][R: T]. Caller frees.
static float * audio_read_buf(const uint8_t * data, size_t size, int * T_out, int * sr_out) {
    if (size >= 4 && memcmp(data, "RIFF", 4) == 0) {
        return audio_io_read_wav_buf(data, size, T_out, sr_out);
    }
    return audio_io_read_mp3_buf(data, size, T_out, sr_out);
}

// Read WAV or MP3 (auto-detect from extension).
// Returns planar stereo float [L: T][R: T]. Caller frees.
static float * audio_read(const char * path, int * T_out, int * sr_out) {
    if (audio_io_ends_with(path, ".mp3")) {
        return audio_io_read_mp3(path, T_out, sr_out);
    }
    return audio_io_read_wav(path, T_out, sr_out);
}

// WAV output format
enum WavFormat {
    WAV_S16,  // 16-bit signed integer PCM (classic RIFF, default)
    WAV_S24,  // 24-bit signed integer PCM (classic RIFF)
    WAV_F32,  // 32-bit IEEE 754 float (classic RIFF, fmt_tag=3)
};

// Parse the JSON output_format string into container type and WAV subformat.
// Accepts: mp3, wav16, wav24, wav32. Returns false on unknown format.
// Also accepts NULL and "mp3" as default (is_mp3 = true).
static bool audio_parse_format(const char * s, bool & is_mp3, WavFormat & wav_fmt) {
    if (!s || !strcmp(s, OUTPUT_FORMAT_MP3)) {
        is_mp3 = true;
        return true;
    }
    if (!strcmp(s, OUTPUT_FORMAT_WAV16)) {
        is_mp3  = false;
        wav_fmt = WAV_S16;
        return true;
    }
    if (!strcmp(s, OUTPUT_FORMAT_WAV24)) {
        is_mp3  = false;
        wav_fmt = WAV_S24;
        return true;
    }
    if (!strcmp(s, OUTPUT_FORMAT_WAV32)) {
        is_mp3  = false;
        wav_fmt = WAV_F32;
        return true;
    }
    return false;
}

// Byte-level write helpers (endian-safe)

static void wav_write_u16le(char *& p, uint16_t x) {
    *p++ = (char) (x & 0xff);
    *p++ = (char) ((x >> 8) & 0xff);
}

static void wav_write_u24le(char *& p, uint32_t x) {
    *p++ = (char) (x & 0xff);
    *p++ = (char) ((x >> 8) & 0xff);
    *p++ = (char) ((x >> 16) & 0xff);
}

static void wav_write_u32le(char *& p, uint32_t x) {
    *p++ = (char) (x & 0xff);
    *p++ = (char) ((x >> 8) & 0xff);
    *p++ = (char) ((x >> 16) & 0xff);
    *p++ = (char) ((x >> 24) & 0xff);
}

static float wav_clamp1(float x) {
    return x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x);
}

static float wav_sanitize(float x) {
    return std::isfinite(x) ? x : 0.0f;
}

// Classic RIFF header: fmt_tag 1 (PCM int) or 3 (IEEE float), 16-byte fmt chunk
static void wav_write_header_basic(char *& p, int T_audio, int sr, int n_channels, int bits, uint16_t fmt_tag) {
    uint32_t bytes_per_sample = (uint32_t) bits / 8;
    uint32_t byte_rate        = (uint32_t) sr * (uint32_t) n_channels * bytes_per_sample;
    uint16_t block_align      = (uint16_t) (n_channels * (int) bytes_per_sample);
    uint32_t data_size        = (uint32_t) T_audio * (uint32_t) n_channels * bytes_per_sample;
    uint32_t file_size        = 36 + data_size;

    memcpy(p, "RIFF", 4);
    p += 4;
    wav_write_u32le(p, file_size);
    memcpy(p, "WAVE", 4);
    p += 4;

    memcpy(p, "fmt ", 4);
    p += 4;
    wav_write_u32le(p, 16);
    wav_write_u16le(p, fmt_tag);
    wav_write_u16le(p, (uint16_t) n_channels);
    wav_write_u32le(p, (uint32_t) sr);
    wav_write_u32le(p, byte_rate);
    wav_write_u16le(p, block_align);
    wav_write_u16le(p, (uint16_t) bits);

    memcpy(p, "data", 4);
    p += 4;
    wav_write_u32le(p, data_size);
}

// Encode planar stereo to WAV 16-bit signed integer PCM in memory.
// 44-byte classic RIFF header (fmt_tag=1) + interleaved int16 samples.
// Clamps to [-1, +1], coerces NaN/Inf to zero.
static std::string audio_encode_wav_s16(const float * audio, int T_audio, int sr) {
    int n_channels = 2;
    int data_size  = T_audio * n_channels * 2;

    std::string out;
    out.resize(44 + (size_t) data_size);
    char * p = &out[0];

    wav_write_header_basic(p, T_audio, sr, n_channels, 16, 1);

    const float * L = audio;
    const float * R = audio + T_audio;

    for (int t = 0; t < T_audio; t++) {
        int16_t l = (int16_t) (wav_clamp1(wav_sanitize(L[t])) * 32767.0f);
        int16_t r = (int16_t) (wav_clamp1(wav_sanitize(R[t])) * 32767.0f);
        wav_write_u16le(p, (uint16_t) l);
        wav_write_u16le(p, (uint16_t) r);
    }

    return out;
}

// Encode planar stereo to WAV 24-bit signed integer PCM in memory.
// 44-byte classic RIFF header (fmt_tag=1) + interleaved int24 samples.
// Clamps to [-1, +1], coerces NaN/Inf to zero.
static std::string audio_encode_wav_s24(const float * audio, int T_audio, int sr) {
    int n_channels = 2;
    int data_size  = T_audio * n_channels * 3;

    std::string out;
    out.resize(44 + (size_t) data_size);
    char * p = &out[0];

    wav_write_header_basic(p, T_audio, sr, n_channels, 24, 1);

    const float * L = audio;
    const float * R = audio + T_audio;

    for (int t = 0; t < T_audio; t++) {
        int32_t l = (int32_t) (wav_clamp1(wav_sanitize(L[t])) * 8388607.0f);
        int32_t r = (int32_t) (wav_clamp1(wav_sanitize(R[t])) * 8388607.0f);
        wav_write_u24le(p, (uint32_t) l);
        wav_write_u24le(p, (uint32_t) r);
    }

    return out;
}

// Encode planar stereo to WAV 32-bit IEEE 754 float in memory.
// 44-byte classic RIFF header (fmt_tag=3) + interleaved float32 samples.
// Coerces NaN/Inf to zero. No clamping: output may exceed [-1, +1].
static std::string audio_encode_wav_f32(const float * audio, int T_audio, int sr) {
    int n_channels = 2;
    int data_size  = T_audio * n_channels * 4;

    std::string out;
    out.resize(44 + (size_t) data_size);
    char * p = &out[0];

    wav_write_header_basic(p, T_audio, sr, n_channels, 32, 3);

    const float * L = audio;
    const float * R = audio + T_audio;

    for (int t = 0; t < T_audio; t++) {
        float    lf = wav_sanitize(L[t]);
        float    rf = wav_sanitize(R[t]);
        uint32_t lu, ru;
        memcpy(&lu, &lf, 4);
        memcpy(&ru, &rf, 4);
        wav_write_u32le(p, lu);
        wav_write_u32le(p, ru);
    }

    return out;
}

// Encode planar stereo to WAV in memory in the requested format.
// audio is planar [L0..LN, R0..RN].
// NaN and Inf are coerced to zero. S16/S24 clamp to [-1, +1].
// Returns empty string on failure.
static std::string audio_encode_wav(const float * audio, int T_audio, int sr, WavFormat fmt = WAV_S16) {
    switch (fmt) {
        case WAV_S16:
            return audio_encode_wav_s16(audio, T_audio, sr);
        case WAV_S24:
            return audio_encode_wav_s24(audio, T_audio, sr);
        case WAV_F32:
            return audio_encode_wav_f32(audio, T_audio, sr);
    }
    return audio_encode_wav_s16(audio, T_audio, sr);
}

// Write planar stereo audio to WAV file. Thin wrapper around audio_encode_wav.
static bool audio_write_wav(const char * path, const float * audio, int T_audio, int sr, WavFormat fmt = WAV_S16) {
    std::string wav = audio_encode_wav(audio, T_audio, sr, fmt);
    if (wav.empty()) {
        return false;
    }

    FILE * fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "[Audio] Cannot open %s for writing\n", path);
        return false;
    }
    fwrite(wav.data(), 1, wav.size(), fp);
    fclose(fp);

    fprintf(stderr, "[WAV] Wrote %s: %d samples, %d Hz, stereo\n", path, T_audio, sr);
    return true;
}

static const int MP3_FRAME_SAMPLES = 1152;
// frames an encoder reads before the first one it writes, to prime its
// filterbank, its MDCT overlap and its psy state
static const int MP3_WARMUP_FRAMES = 3;

// Encode planar stereo float to MP3.
// sr must be 32000, 44100, or 48000 (MP3 MPEG1 rates).
// If sr is unsupported, resamples to 44100 first.
// audio_encode_mp3 is the core: encode planar stereo to MP3 in memory.
// lead: samples at the head, whole frames at a valid rate, that only prime
// the encoder: the piece of a file that follows audio already encoded.
// Returns empty string on failure.
static std::string audio_encode_mp3(const float * audio,
                                    int           T_audio,
                                    int           sr,
                                    int           kbps,
                                    bool (*cancel)(void *) = nullptr,
                                    void * cancel_data     = nullptr,
                                    int    lead            = 0) {
    const float * enc_audio = audio;
    int           enc_T     = T_audio;
    int           enc_sr    = sr;
    float *       resampled = NULL;

    // resample to 44100 if sr is not a valid MPEG1 rate
    if (sr != 32000 && sr != 44100 && sr != 48000) {
        int T_rs  = 0;
        resampled = audio_resample(audio, T_audio, sr, 44100, 2, &T_rs);
        if (!resampled) {
            fprintf(stderr, "[Audio-Resample] Resample failed\n");
            return "";
        }
        fprintf(stderr, "[Audio-Resample] %d Hz -> 44100 Hz (%d -> %d samples)\n", sr, T_audio, T_rs);
        enc_audio = resampled;
        enc_T     = T_rs;
        enc_sr    = 44100;
    }

    float duration = (float) (enc_T - lead) / (float) enc_sr;
    fprintf(stderr, "[MP3] Encoding %.1fs @ %d kbps, %d Hz stereo\n", duration, kbps, enc_sr);

    // thread count: all logical cores. MP3 is ALU-bound with small working set,
    // hyperthreads help (unlike GGML GEMM which shares SIMD units).
    // minimum ~2s per chunk so filter warmup at boundaries is negligible.
    int n_threads = (int) std::thread::hardware_concurrency();
    if (n_threads < 1) {
        n_threads = 1;
    }
    int total_frames = (enc_T - lead + 1151) / 1152;
    int min_frames   = (enc_sr * 2 + 1151) / 1152;  // ~2s worth of frames
    int max_threads  = total_frames / (min_frames > 0 ? min_frames : 1);
    if (max_threads < 1) {
        max_threads = 1;
    }
    if (n_threads > max_threads) {
        n_threads = max_threads;
    }

    // per-thread sample ranges, aligned to 1152 (MP3 frame boundary).
    // each thread gets its own encoder instance. a range with audio before
    // it pre-encodes warmup frames from before its start to prime the
    // filterbank, MDCT overlap, and psy state. the warmup output is
    // discarded via flush.
    // after flush, pending_bytes=0 so the first real frame naturally gets
    // main_data_begin=0 (self-contained, no reservoir reference). cost:
    // one frame of lost reservoir per boundary (~26ms of slightly lower
    // quality), but filter/MDCT/psy are fully primed = no audible gap.
    struct chunk_range {
        int start;
        int end;
    };

    std::vector<chunk_range> ranges(n_threads);
    {
        int base = total_frames / n_threads;
        int rem  = total_frames % n_threads;
        int f    = 0;
        for (int t = 0; t < n_threads; t++) {
            int nf          = base + (t < rem ? 1 : 0);
            ranges[t].start = lead + f * 1152;
            f += nf;
            ranges[t].end = (t == n_threads - 1) ? enc_T : lead + f * 1152;
        }
    }

    auto t_start = std::chrono::steady_clock::now();

    std::vector<std::string> results(n_threads);

    // worker: encode one chunk with a private encoder instance.
    // feeds 1-second sub-chunks for cancel responsiveness.
    auto worker = [&](int tid) {
        int chunk_start = ranges[tid].start;
        int chunk_end   = ranges[tid].end;
        if (chunk_end <= chunk_start) {
            return;
        }

        mp3enc_t * e = mp3enc_init(enc_sr, 2, kbps);
        if (!e) {
            return;
        }

        // warmup: encode frames from before chunk_start to prime encoder
        // state (filter, sb_prev, psy). output is discarded via flush.
        // warmup length is exact multiple of 1152 so pcm_fill=0 after.
        if (chunk_start > 0) {
            int n_warm = MP3_WARMUP_FRAMES;
            if (n_warm > chunk_start / 1152) {
                n_warm = chunk_start / 1152;
            }
            if (n_warm > 0) {
                int warm_len   = n_warm * 1152;
                int warm_start = chunk_start - warm_len;

                float * buf = (float *) malloc((size_t) warm_len * 2 * sizeof(float));
                if (!buf) {
                    fprintf(stderr, "[MP3] OOM allocating warmup buffer, skipping tid=%d\n", tid);
                    mp3enc_free(e);
                    return;
                }
                memcpy(buf, enc_audio + warm_start, (size_t) warm_len * sizeof(float));
                memcpy(buf + warm_len, enc_audio + enc_T + warm_start, (size_t) warm_len * sizeof(float));

                int sz = 0;
                mp3enc_encode(e, buf, warm_len, &sz);
                free(buf);
            }

            // flush: output and discard warmup frames. after this,
            // pending_bytes=0 so next frame gets main_data_begin=0
            // naturally. filter and sb_prev state are preserved.
            int flush_sz = 0;
            mp3enc_flush(e, &flush_sz);
            e->out_written = 0;
        }

        // encode real chunk
        int chunk_len = chunk_end - chunk_start;
        int sub       = enc_sr;  // ~1 second
        for (int p = 0; p < chunk_len; p += sub) {
            if (cancel && cancel(cancel_data)) {
                break;
            }
            int len = (p + sub <= chunk_len) ? sub : (chunk_len - p);

            float * buf = (float *) malloc((size_t) len * 2 * sizeof(float));
            if (!buf) {
                fprintf(stderr, "[MP3] OOM allocating chunk buffer tid=%d, aborting this chunk\n", tid);
                break;
            }
            memcpy(buf, enc_audio + chunk_start + p, (size_t) len * sizeof(float));
            memcpy(buf + len, enc_audio + enc_T + chunk_start + p, (size_t) len * sizeof(float));

            int             sz  = 0;
            const uint8_t * mp3 = mp3enc_encode(e, buf, len, &sz);
            results[tid].append((const char *) mp3, (size_t) sz);
            free(buf);
        }

        int             flush_sz = 0;
        const uint8_t * flush    = mp3enc_flush(e, &flush_sz);
        results[tid].append((const char *) flush, (size_t) flush_sz);
        mp3enc_free(e);
    };

    // fork-join: main thread takes chunk 0, spawn threads for the rest
    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        for (int t = 1; t < n_threads; t++) {
            threads.emplace_back(worker, t);
        }
        worker(0);
        for (auto & th : threads) {
            th.join();
        }
    }

    auto  t_end     = std::chrono::steady_clock::now();
    float encode_ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();

    free(resampled);

    if (cancel && cancel(cancel_data)) {
        fprintf(stderr, "[MP3] Cancelled\n");
        return "";
    }

    // concatenate thread outputs (order = chunk order = correct MP3 stream)
    size_t total_bytes = 0;
    for (auto & r : results) {
        total_bytes += r.size();
    }
    std::string out;
    out.reserve(total_bytes);
    for (auto & r : results) {
        out.append(r);
    }

    float realtime = (encode_ms > 0.0f) ? (duration * 1000.0f / encode_ms) : 0.0f;
    float ratio    = (enc_T > lead) ? (float) ((enc_T - lead) * 2 * 2) / (float) out.size() : 0.0f;
    fprintf(stderr, "[MP3] %zu bytes (%.1f:1), %.0f ms (%.2fx realtime), %d threads\n", out.size(), ratio, encode_ms,
            realtime, n_threads);
    return out;
}

// Write planar stereo audio to MP3 file. Thin wrapper around audio_encode_mp3.
static bool audio_write_mp3(const char * path, const float * audio, int T_audio, int sr, int kbps) {
    std::string mp3 = audio_encode_mp3(audio, T_audio, sr, kbps);
    if (mp3.empty()) {
        return false;
    }

    FILE * fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "[Audio] Cannot open %s for writing\n", path);
        return false;
    }
    fwrite(mp3.data(), 1, mp3.size(), fp);
    fclose(fp);

    fprintf(stderr, "[MP3] Wrote %s\n", path);
    return true;
}

// A file encoded as its samples arrive, MP3 or WAV: every call appends to
// the file, which is whole once closed. The file stays empty until its
// first samples, and until closed the header of a WAV announces an unknown
// length.
static const uint32_t WAV_LENGTH_UNKNOWN = 0xFFFFFFFF;
static const size_t   WAV_HEADER_BYTES   = 44;
static const size_t   WAV_RIFF_SIZE_AT   = 4;   // offset of the RIFF chunk size
static const size_t   WAV_DATA_SIZE_AT   = 40;  // offset of the data chunk size

struct AudioStream {
    bool               is_mp3;
    WavFormat          wav_fmt;
    int                sr, kbps;
    // MP3: the last frames encoded, which prime the next piece, then the
    // samples short of a frame
    std::vector<float> held[2];
    size_t             lead;   // samples of held that are encoded
    bool               begun;  // WAV: the header is written
};

static void audio_stream_wav_sizes(std::string * file, uint32_t riff, uint32_t data) {
    char * p = &(*file)[WAV_RIFF_SIZE_AT];
    wav_write_u32le(p, riff);
    p = &(*file)[WAV_DATA_SIZE_AT];
    wav_write_u32le(p, data);
}

// Start an empty file. sr of an MP3 must be 32000, 44100 or 48000. Returns false on error.
static bool audio_stream_open(AudioStream * s, bool is_mp3, WavFormat wav_fmt, int sr, int kbps) {
    s->is_mp3  = is_mp3;
    s->wav_fmt = wav_fmt;
    s->sr      = sr;
    s->kbps    = kbps;
    s->lead    = 0;
    s->begun   = false;
    s->held[0].clear();
    s->held[1].clear();
    return !is_mp3 || sr == 32000 || sr == 44100 || sr == 48000;
}

// Encode the held samples of an MP3 after the lead: the whole frames, or the rest of
// the file when last. The frames encoded last become the lead.
static void audio_stream_mp3(AudioStream * s, bool last, std::string * out) {
    const size_t body = s->held[0].size() - s->lead;
    const size_t n    = last ? body : body / MP3_FRAME_SAMPLES * MP3_FRAME_SAMPLES;
    if (n == 0) {
        return;
    }
    const size_t       T = s->lead + n;
    std::vector<float> planar(s->held[0].begin(), s->held[0].begin() + T);
    planar.insert(planar.end(), s->held[1].begin(), s->held[1].begin() + T);
    out->append(audio_encode_mp3(planar.data(), (int) T, s->sr, s->kbps, nullptr, nullptr, (int) s->lead));
    const size_t warmup = (size_t) MP3_WARMUP_FRAMES * MP3_FRAME_SAMPLES;
    s->lead             = T < warmup ? T : warmup;
    for (std::vector<float> & side : s->held) {
        side.erase(side.begin(), side.begin() + (T - s->lead));
    }
}

// Append what n samples per channel encode to. out may be a piece of the file that the
// caller appends to it.
static void audio_stream_feed(AudioStream * s, const float * left, const float * right, size_t n, std::string * out) {
    if (s->is_mp3) {
        s->held[0].insert(s->held[0].end(), left, left + n);
        s->held[1].insert(s->held[1].end(), right, right + n);
        audio_stream_mp3(s, false, out);
        return;
    }
    std::vector<float> planar(left, left + n);
    planar.insert(planar.end(), right, right + n);
    std::string wav = audio_encode_wav(planar.data(), (int) n, s->sr, s->wav_fmt);
    if (s->begun) {
        out->append(wav, WAV_HEADER_BYTES, std::string::npos);
        return;
    }
    audio_stream_wav_sizes(&wav, WAV_LENGTH_UNKNOWN, WAV_LENGTH_UNKNOWN);
    out->append(wav);
    s->begun = true;
}

// Finish the file, given whole: the last samples of an MP3, the lengths of a WAV
static void audio_stream_close(AudioStream * s, std::string * file) {
    if (s->is_mp3) {
        audio_stream_mp3(s, true, file);
        return;
    }
    if (!s->begun) {
        return;
    }
    const uint32_t data = (uint32_t) (file->size() - WAV_HEADER_BYTES);
    audio_stream_wav_sizes(file, data + (uint32_t) (WAV_HEADER_BYTES - 8), data);
}

// Write planar stereo audio in the requested output format.
static bool audio_write(const char *  path,
                        const float * audio,
                        int           T_audio,
                        int           sr,
                        bool          is_mp3,
                        WavFormat     wav_fmt = WAV_S16,
                        int           kbps    = 128) {
    if (is_mp3) {
        return audio_write_mp3(path, audio, T_audio, sr, kbps);
    }
    return audio_write_wav(path, audio, T_audio, sr, wav_fmt);
}
