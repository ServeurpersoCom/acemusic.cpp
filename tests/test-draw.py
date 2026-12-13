#!/usr/bin/env python3
"""Parity of the token draw against torch.multinomial at equal seed.

Owns both sides: rebuilds a peaked and a flat music distribution of the
released sampler, draws a run of tokens on the CUDA generator the release targets, runs the
GGML harness on the same probability vector, and requires the same ids.
Needs a CUDA build of torch.
Run from the tests/ directory.

Usage:
    ./test-draw.py
"""
import os
import subprocess
import sys

import numpy as np
import torch

BIN = "../build/test-draw"
REFERENCE = "../../ACE-Music-V1-Flash"
TRANSFORMERS = "../../transformers/src"
TOKENIZER = "../checkpoints/ACE-Music-V1-Flash/lm/tokenizer.json"
TMP = "tmp"
SEED = 831001
DRAWS = 512
MUSIC_CODES = 32768
PEAKS = [40.0, 40.0, 39.0, 39.0, 39.0, 38.0, 37.0, 36.0, 35.0, 34.0, 33.0, 32.0]
PEAK_STRIDE = 5


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(TMP, exist_ok=True)

    sys.path.insert(0, REFERENCE)
    sys.path.insert(0, TRANSFORMERS)
    from tokenizers import Tokenizer
    from acemusic.backend.pytorch.lm_transformers import penalize, truncate
    from acemusic.options import SAMPLING_DEFAULTS

    # The same music distribution the sampling test checks, drawn from here
    tokenizer = Tokenizer.from_file(TOKENIZER)
    eos, im_end, first = (tokenizer.token_to_id(t) for t in ("<|endoftext|>", "<|im_end|>", "<|00000|>"))
    recipe = SAMPLING_DEFAULTS["music"]
    ok = True
    for label, peaked in (("draw-peaked", True), ("draw-flat", False)):
        torch.manual_seed(7)
        logits = (torch.randn(tokenizer.get_vocab_size()) * 3.0).round()
        if peaked:
            logits[first + PEAK_STRIDE * torch.arange(len(PEAKS))] = torch.tensor(PEAKS)
        generator = torch.Generator().manual_seed(11)
        history = (torch.randint(0, 64, (160,), generator=generator) + first).tolist()
        allowed = torch.zeros_like(logits, dtype=torch.bool)
        allowed[first : first + MUSIC_CODES] = True
        allowed[[eos, im_end]] = True
        scores = penalize(logits.masked_fill(~allowed, float("-inf")), history, recipe["penalty"], recipe["window"])
        scores = scores / max(float(recipe["temperature"]), 1e-5)
        probs = truncate(torch.softmax(scores, dim=-1), top_p=recipe["top_p"], top_k=recipe["top_k"])
        probs.numpy().astype("float32").tofile(TMP + "/draw_probs.bin")

        cuda_probs = probs.cuda()
        cuda_gen = torch.Generator(device="cuda").manual_seed(SEED)
        ref = [int(torch.multinomial(cuda_probs, 1, generator=cuda_gen)[0]) for _ in range(DRAWS)]

        subprocess.run([BIN, TMP + "/draw_probs.bin", str(SEED), str(DRAWS), TMP + "/draw.bin"], check=True)
        got = np.fromfile(TMP + "/draw.bin", dtype="float32").astype("int64").tolist()

        if len(ref) != len(got):
            print("[Parity] %s FAIL size %d vs %d" % (label, len(ref), len(got)))
            ok = False
            continue
        diff = [i for i in range(len(ref)) if ref[i] != got[i]]
        print("[Parity] %s: %d draws, %d distinct ids, %d differing %s"
              % (label, len(ref), len(set(ref)), len(diff), "OK" if not diff else "FAIL"))
        ok = ok and not diff
    sys.exit(0 if ok else 1)


main()
