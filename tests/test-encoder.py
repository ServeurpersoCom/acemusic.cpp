#!/usr/bin/env python3
"""Parity of the audio encoder, one window and a tiled track.

Owns both sides: builds the torch reference from ace_spec_encoder_v2.py, which
checkpoints.sh downloads beside the weights, runs the GGML harness, compares,
exits non zero on failure. The tiled case crosses several window boundaries
and passes the limiter threshold, so the crossfade and the soft limiter are
validated against the reference ones.
Run from the tests/ directory.

Usage:
    ./test-encoder.py
    ./test-encoder.py --device CPU
"""
import os
import subprocess
import sys

import numpy as np
import torch

BIN = "../build/test-encoder"
# A leading "--device <name>" is forwarded to the harness
DEVICE = ["--device", sys.argv[2]] if sys.argv[1:2] == ["--device"] else []
CKPT = "../checkpoints/ACE-Music-V1-Flash/encoder"
GGUF = "../models/ACE-Music-V1-Flash-encoder-BF16.gguf"
TMP = "tmp"
SAMPLE_RATE = 48000
MIN_COS = 0.9999
MAX_REL = 2e-2

# label, samples, peak
CASES = [("encoder", 3 * SAMPLE_RATE + 1000, 0.5), ("encoder-tiled", 15 * SAMPLE_RATE, 1.2)]


def report(label, ref, got):
    if ref.size != got.size:
        print("[Parity] %s FAIL size %d vs %d" % (label, ref.size, got.size))
        return False
    cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-20))
    rel = float(np.sqrt(((ref - got) ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-20))
    mx = float(np.abs(ref - got).max())
    ok = cos >= MIN_COS and rel <= MAX_REL
    print("[Parity] %s: cos %.6f rel rms %.3e max abs %.3e %s" % (label, cos, rel, mx, "OK" if ok else "FAIL"))
    return ok


def signal(n, peak):
    """A few decaying tones over pink-ish noise, louder on the left, scaled to the peak."""
    g = torch.Generator().manual_seed(42)
    t = torch.arange(n) / SAMPLE_RATE
    noise = torch.randn(2, n, generator=g)
    noise = torch.cumsum(noise, dim=1) * 0.01
    noise = noise - noise.mean(dim=1, keepdim=True)
    x = 0.3 * noise
    for f, start in ((110.0, 0.0), (440.0, 0.7), (1760.0, 1.9), (5000.0, 2.4)):
        env = torch.exp(-3.0 * torch.clamp(t - start, min=0)) * (t >= start)
        x += env * torch.sin(2 * torch.pi * f * t) * torch.tensor([[1.0], [0.6]])
    return (x * (peak / x.abs().max())).float()


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(TMP, exist_ok=True)

    sys.path.insert(0, CKPT)
    from ace_spec_encoder_v2 import AceSpecEncoderV2

    model = AceSpecEncoderV2.from_pretrained(CKPT + "/ace_spec_encoder_v2.safetensors", device="cpu")

    ok = True
    for label, n, peak in CASES:
        audio = signal(n, peak)
        ref = model.encode_track(audio, spec_decoder=None, device="cpu")

        # audio planar [2, T_audio], latents time-major [T, 128]
        audio.contiguous().numpy().astype("float32").tofile(TMP + "/audio.bin")
        ref = ref.contiguous().numpy().astype("float64").ravel()

        args = [BIN] + DEVICE + [GGUF, TMP + "/audio.bin", str(n), TMP + "/latent.bin"]
        subprocess.run(args, check=True)

        got = np.fromfile(TMP + "/latent.bin", dtype="float32").astype("float64")
        ok = report(label, ref, got) and ok

    sys.exit(0 if ok else 1)


main()
