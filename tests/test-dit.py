#!/usr/bin/env python3
"""Parity of the DiT: the two text encoders, one backbone evaluation, the seeded
noise and whole generations (AB3, a continuation, Euler, full context).

Owns both sides: builds the torch reference from the ACE-Music-V1-Flash code
and the transformers clone next to this repository, runs the GGML harness,
compares, exits non zero on failure. The release weights are bfloat16; the
reference runs them in float32, where every weight keeps its exact value, so
the comparison measures the implementation and not the rounding of bfloat16
activations. The backbone evaluation runs on the conditions each side encoded.
Run from the tests/ directory.

Usage:
    ./test-dit.py
    ./test-dit.py --device CPU
    ./test-dit.py --device CUDA0 --no-fa --clamp-fp16
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

BIN = "../build/test-dit"
# The options are forwarded to the harness: --device <name>, --no-fa, --clamp-fp16
DEVICE = sys.argv[1:]
REFERENCE = "../../ACE-Music-V1-Flash"
TRANSFORMERS = "../../transformers/src"
CKPT = "../checkpoints/ACE-Music-V1-Flash/dit"
GGUF = "../models/ACE-Music-V1-Flash-dit-BF16.gguf"
TMP = "tmp"
FRAMES = 48
LATENT_CHANNELS = 128
MUSIC_CODES = 32768
FLOW_TIME = 0.7
SEED = 1311768467294899695
WINDOW_FRAMES = 768

# label, reference sampler, harness sampler, steps, frames, reference rows, redo, full context
CASES = [
    ("generate", "ab3", "ab3", 15, FRAMES, 0, 0, False),
    ("generate-continue", "ab3", "ab3", 15, FRAMES, 16, 8, False),
    ("generate-euler", "euler16", "euler", 8, FRAMES, 0, 0, False),
    ("generate-full", "ab3", "ab3", 15, FRAMES - 1, 0, 0, True),
]
MIN_COS = 0.9999
MAX_REL = 1e-2

REQUEST = {
    "caption": "An upbeat synth pop song with a driving bass line and bright female vocals",
    "lyrics": "[verse]\nNeon lights are calling out my name\n[chorus]\nWe run, we run into the night",
    "duration_seconds": 30.0,
    "bpm": 120,
    "timesignature": "4",
    "keyscale": "C major",
    "vocal_language": "en",
}


def report(label, ref, got):
    ref = ref.contiguous().numpy().astype("float64").ravel()
    got = np.fromfile(got, dtype="float32").astype("float64")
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
    sys.path.insert(0, TRANSFORMERS)
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT
    from acemusic.backend.pytorch.dit_noise import seeded_noise
    from acemusic.lm.conditions import Condition, format_condition

    dit = AceMusicFlashDiT(Path(CKPT), "cpu")
    dit.model.float()

    with torch.inference_mode():
        hidden = {}
        for name, text in zip(("prompt", "lyric"), format_condition(Condition(**REQUEST))):
            embed, tower = dit.encoders[name]
            tower.float()
            ids = dit.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
            tokens = embed(ids).float()
            hidden[name] = tower(tokens, tower.positions(ids.shape[1], tokens.dtype))
            ids[0].numpy().astype("int32").tofile("%s/%s-ids.bin" % (TMP, name))
            # generate() below reads the float32 conditions from the cache
            dit.text_cache[name][text] = hidden[name]

        torch.manual_seed(42)
        value = torch.randn(FRAMES, LATENT_CHANNELS)
        source = dit.silence[:FRAMES].clone()
        codes = torch.randint(0, MUSIC_CODES, (FRAMES,))
        mask = torch.ones(FRAMES, dtype=torch.long)
        velocity = dit.model(value, source, mask, codes, torch.tensor([FLOW_TIME]), hidden["prompt"], hidden["lyric"])

        latents = {}
        with open(TMP + "/cases.txt", "w") as f:
            for label, sampler, harness_sampler, steps, frames, rows, redo, full in CASES:
                reference = torch.randn(rows, LATENT_CHANNELS)
                reference.numpy().astype("float32").tofile("%s/%s-reference.bin" % (TMP, label))
                latents[label], _ = dit.generate(codes[:frames], REQUEST, reference, seed=SEED, redo=redo, steps=steps,
                                                 sampler=sampler, full_context=full)
                f.write("%s %s %d %d %d %d\n" % (label, harness_sampler, steps, frames, redo, full))

    value.numpy().astype("float32").tofile(TMP + "/value.bin")
    source.numpy().astype("float32").tofile(TMP + "/source.bin")
    codes.numpy().astype("int32").tofile(TMP + "/codes.bin")

    subprocess.run([BIN] + DEVICE + [GGUF, TMP, str(FLOW_TIME), str(SEED)], check=True)

    ok = report("prompt-encoder", hidden["prompt"][0], TMP + "/prompt.bin")
    ok = report("lyric-encoder", hidden["lyric"][0], TMP + "/lyric.bin") and ok
    ok = report("velocity", velocity.float(), TMP + "/velocity.bin") and ok
    ok = report("noise", seeded_noise(WINDOW_FRAMES, SEED), TMP + "/noise.bin") and ok
    for label, latent in latents.items():
        ok = report(label, latent.float(), "%s/%s.bin" % (TMP, label)) and ok
    sys.exit(0 if ok else 1)


main()
