#!/usr/bin/env python3
"""Parity of the audio decoder, one chunk and a chunked decode.

Owns both sides: builds the torch reference from the ACE-Music-V1-Flash code
cloned next to this repository, runs the GGML harness, compares, exits non
zero on failure. The chunked case crosses several chunk boundaries, so the
chunk ownership rule is validated against the reference one.
Run from the tests/ directory.

Usage:
    ./test-decoder.py
    ./test-decoder.py --device CPU
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

BIN = "../build/test-decoder"
# A leading "--device <name>" is forwarded to the harness
DEVICE = ["--device", sys.argv[2]] if sys.argv[1:2] == ["--device"] else []
REFERENCE = "../../ACE-Music-V1-Flash"
CKPT = "../checkpoints/ACE-Music-V1-Flash/decoder"
GGUF = "../models/ACE-Music-V1-Flash-decoder-F32.gguf"
TMP = "tmp"
LATENT_CHANNELS = 128
MIN_COS = 0.9999
MAX_REL = 1e-2

# label, latent frames
CASES = [("decoder", 64), ("decoder-chunked", 300)]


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


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(TMP, exist_ok=True)

    sys.path.insert(0, REFERENCE)
    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

    model = AceMusicFlashAudioDecoder(Path(CKPT), "cpu")

    ok = True
    for label, t_latent in CASES:
        torch.manual_seed(42)
        latent = torch.randn(t_latent, LATENT_CHANNELS)
        audio = model.decode(latent)

        # latent time-major [T, 128], audio [T_audio, 2] to planar [2, T_audio]
        latent.contiguous().numpy().astype("float32").tofile(TMP + "/latent.bin")
        ref = audio.T.contiguous().numpy().astype("float64").ravel()

        args = [BIN] + DEVICE + [GGUF, TMP + "/latent.bin", str(t_latent), TMP + "/audio.bin"]
        subprocess.run(args, check=True)

        got = np.fromfile(TMP + "/audio.bin", dtype="float32").astype("float64")
        ok = report(label, ref, got) and ok

    sys.exit(0 if ok else 1)


main()
