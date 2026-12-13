#pragma once
// istft.h: inverse short-time Fourier transform of the audio decoder spectrum
//
// The decoder predicts the frames of a centered STFT (periodic Hann window)
// without the Nyquist bin. Same result as torch.istft(center=True): inverse
// real FFT of each frame, window, overlap-add, division by the summed squared
// window, the first fft_size / 2 samples dropped.
//
// Same definition as src/cpp/src/istft.h of ACE-Music/ACE-Music-V1-Flash
// (Apache-2.0, see ACE-Music-V1-Flash.LICENSE). The transform is this
// project's: the real signal of fft_size samples comes out of one complex FFT
// of half that size (even samples in the real part, odd samples in the
// imaginary part), and the window envelope is cached per frame count.

#include <cmath>
#include <vector>

struct ISTFT {
    int                fft_size, hop;
    std::vector<float> window;              // periodic Hann / fft_size [fft_size]
    std::vector<float> twist_re, twist_im;  // exp(2 pi i k / fft_size) [fft_size / 2]
    std::vector<float> stage_re, stage_im;  // FFT twiddles, stage of span h at offset h - 1
    std::vector<int>   reversed;            // bit reversal of the half size FFT
    int                frames;              // frame count of the cached envelope
    std::vector<float> inverse_envelope;    // 1 / sum of squared windows [frames * hop]
};

static void istft_init(ISTFT * s, int fft_size, int hop) {
    const int    half = fft_size / 2;
    const double tau  = 2.0 * std::acos(-1.0);
    s->fft_size       = fft_size;
    s->hop            = hop;
    s->frames         = 0;
    s->window.resize(fft_size);
    for (int n = 0; n < fft_size; n++) {
        s->window[n] = (float) ((0.5 - 0.5 * std::cos(tau * n / fft_size)) / fft_size);
    }
    s->twist_re.resize(half);
    s->twist_im.resize(half);
    for (int k = 0; k < half; k++) {
        s->twist_re[k] = (float) std::cos(tau * k / fft_size);
        s->twist_im[k] = (float) std::sin(tau * k / fft_size);
    }
    s->stage_re.resize(half - 1);
    s->stage_im.resize(half - 1);
    for (int h = 1; h < half; h *= 2) {
        for (int j = 0; j < h; j++) {
            s->stage_re[h - 1 + j] = (float) std::cos(tau * j / (2 * h));
            s->stage_im[h - 1 + j] = (float) std::sin(tau * j / (2 * h));
        }
    }
    s->reversed.resize(half);
    for (int k = 0, r = 0; k < half; k++) {
        s->reversed[k] = r;
        int bit        = half / 2;
        for (; bit && (r & bit); bit /= 2) {
            r ^= bit;
        }
        r |= bit;
    }
}

// Cache the envelope of the frames * hop samples kept from `frames` frames.
static void istft_set_frames(ISTFT * s, int frames) {
    const int           n = s->fft_size;
    std::vector<double> envelope((size_t) n + (size_t) s->hop * (frames - 1), 0.0);
    for (int t = 0; t < frames; t++) {
        double * e = envelope.data() + (size_t) t * s->hop;
        for (int i = 0; i < n; i++) {
            const double w = (double) s->window[i] * n;
            e[i] += w * w;
        }
    }
    s->frames = frames;
    s->inverse_envelope.resize((size_t) frames * s->hop);
    for (size_t i = 0; i < s->inverse_envelope.size(); i++) {
        s->inverse_envelope[i] = (float) (1.0 / envelope[n / 2 + i]);
    }
}

// spectrum: [bins, frames, 2] with bins = fft_size / 2, the bin index fastest,
// then the frame, then real / imaginary. Writes the samples [begin, end) of
// the frames * hop signal to out. Reads only the ISTFT: safe to run on several
// threads at once.
static void istft_run(const ISTFT & s, const float * spectrum, int begin, int end, float * out) {
    const int          n = s.fft_size, half = n / 2, frames = s.frames;
    const float *      real = spectrum;
    const float *      imag = spectrum + (size_t) half * frames;
    std::vector<float> sum((size_t) n + (size_t) s.hop * (frames - 1), 0.0f);
    std::vector<float> zr(half), zi(half);

    for (int t = 0; t < frames; t++) {
        const float * re = real + (size_t) t * half;
        const float * im = imag + (size_t) t * half;
        // Z[k] = (X[k] + conj(X[half - k])) + i * (X[k] - conj(X[half - k])) * twist[k]
        // The imaginary part of bin 0 is ignored and the Nyquist bin X[half] is zero.
        zr[0]            = re[0];
        zi[0]            = re[0];
        for (int k = 1; k < half; k++) {
            const float ar = re[k] + re[half - k], ai = im[k] - im[half - k];
            const float dr = re[k] - re[half - k], di = im[k] + im[half - k];
            const int   r = s.reversed[k];
            zr[r]         = ar - (dr * s.twist_im[k] + di * s.twist_re[k]);
            zi[r]         = ai + (dr * s.twist_re[k] - di * s.twist_im[k]);
        }
        // Inverse FFT without the 1 / half factor (radix 2, decimation in time)
        for (int h = 1; h < half; h *= 2) {
            const float * wr = s.stage_re.data() + h - 1;
            const float * wi = s.stage_im.data() + h - 1;
            for (int start = 0; start < half; start += 2 * h) {
                float *ar = zr.data() + start, *ai = zi.data() + start;
                float *br = ar + h, *bi = ai + h;
                for (int j = 0; j < h; j++) {
                    const float tr = br[j] * wr[j] - bi[j] * wi[j];
                    const float ti = br[j] * wi[j] + bi[j] * wr[j];
                    br[j]          = ar[j] - tr;
                    bi[j]          = ai[j] - ti;
                    ar[j] += tr;
                    ai[j] += ti;
                }
            }
        }
        float * target = sum.data() + (size_t) t * s.hop;
        for (int m = 0; m < half; m++) {
            target[2 * m] += zr[m] * s.window[2 * m];
            target[2 * m + 1] += zi[m] * s.window[2 * m + 1];
        }
    }
    const float * centered = sum.data() + half;
    for (int i = begin; i < end; i++) {
        out[i - begin] = centered[i] * s.inverse_envelope[i];
    }
}
