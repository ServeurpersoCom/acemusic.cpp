#!/usr/bin/env python3
"""Parity of the stage sampling distribution.

Owns both sides: applies the mask, the window penalty and the truncation of
the released sampler to random logits, runs the GGML harness on the same
logits and history, and compares the dense probability vectors: same
support, same values.
Run from the tests/ directory.

Usage:
    ./test-sampling.py
"""
import os
import subprocess
import sys

import numpy as np
import torch

BIN = "../build/test-sampling"
REFERENCE = "../../ACE-Music-V1-Flash"
TRANSFORMERS = "../../transformers/src"
TOKENIZER = "../checkpoints/ACE-Music-V1-Flash/lm/tokenizer.json"
GGUF = "../models/ACE-Music-V1-Flash-lm-BF16.gguf"
TMP = "tmp"
MAX_REL = 1e-4
MUSIC_CODES = 32768
PEAKS = [40.0, 40.0, 39.0, 39.0, 39.0, 38.0, 37.0, 36.0, 35.0, 34.0, 33.0, 32.0]
PEAK_STRIDE = 5

STAGES = ("plan", "abc", "music")


def report(label, ref, got, max_rel):
    if ref.size != got.size:
        print("[Parity] %s FAIL size %d vs %d" % (label, ref.size, got.size))
        return False
    rel = float(np.sqrt(((ref - got) ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-20))
    mx = float(np.abs(ref - got).max())
    support = bool(((ref > 0) == (got > 0)).all())
    ok = rel <= max_rel and support
    print("[Parity] %s: %d candidates, rel rms %.3e max abs %.3e %s"
          % (label, int((ref > 0).sum()), rel, mx, "OK" if ok else "FAIL"))
    return ok


# The distribution of one stage plus the inputs it ran on, shared with the
# draw test which draws from the peaked music one
def distribution_case(stage, peaked):
    sys.path.insert(0, REFERENCE)
    sys.path.insert(0, TRANSFORMERS)
    from tokenizers import Tokenizer
    from acemusic.backend.pytorch.lm_transformers import penalize, truncate
    from acemusic.options import SAMPLING_DEFAULTS

    tokenizer = Tokenizer.from_file(TOKENIZER)
    vocab = tokenizer.get_vocab_size()
    eos, im_end, first = (tokenizer.token_to_id(t) for t in ("<|endoftext|>", "<|im_end|>", "<|00000|>"))
    recipe = SAMPLING_DEFAULTS[stage]

    # Rounded logits tie at the top-k cut. Peaked: a few peaks, some equal, among the ids
    # of the history hold the mass the nucleus cuts, where the penalty reorders them.
    base = first if stage == "music" else 0
    torch.manual_seed(7)
    logits = (torch.randn(vocab) * 3.0).round()
    if peaked:
        logits[base + PEAK_STRIDE * torch.arange(len(PEAKS))] = torch.tensor(PEAKS)
    # A history dense enough to fire the frequency penalty inside its window
    generator = torch.Generator().manual_seed(11)
    history = (torch.randint(0, 64, (160,), generator=generator) + base).tolist()

    # The mask of the released stages
    allowed = torch.ones(vocab, dtype=torch.bool)
    if stage == "plan":
        allowed[first : first + MUSIC_CODES] = False
    elif stage == "abc":
        allowed[eos:] = False
    else:
        allowed[:] = False
        allowed[first : first + MUSIC_CODES] = True
        allowed[[eos, im_end]] = True
    scores = logits.masked_fill(~allowed, float("-inf"))
    scores = penalize(scores, history, recipe["penalty"], recipe["window"])
    scores = scores / max(float(recipe["temperature"]), 1e-5)
    probs = truncate(torch.softmax(scores, dim=-1), top_p=recipe["top_p"], top_k=recipe["top_k"])
    return logits.numpy().astype("float32"), np.asarray(history, dtype="int32"), probs.numpy().astype("float32")


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(TMP, exist_ok=True)

    ok = True
    for stage, peaked in [(stage, peaked) for stage in STAGES for peaked in (False, True)]:
        logits, history, ref = distribution_case(stage, peaked)
        logits.tofile(TMP + "/sampling_logits.bin")
        history.tofile(TMP + "/sampling_history.bin")
        subprocess.run([BIN, GGUF, TMP + "/sampling_logits.bin", TMP + "/sampling_history.bin", stage,
                        TMP + "/sampling.bin"], check=True)
        got = np.fromfile(TMP + "/sampling.bin", dtype="float32")
        ok = report("sampling-%s-%s" % (stage, "peaked" if peaked else "flat"), ref, got, MAX_REL) and ok
    sys.exit(0 if ok else 1)


main()
