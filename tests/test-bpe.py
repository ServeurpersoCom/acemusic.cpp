#!/usr/bin/env python3
"""Parity of the text BPE.

Owns both sides: rebuilds the tokenizer of the reference from the checkpoint
tokenizer.json, encodes the torture corpus, runs the GGML harness on the same
file, and requires an exact id stream. The plain mode drops the added tokens
of the reference (the text of a user never matches one), the special mode
keeps them and adds lines that hold some to the corpus.
Run from the tests/ directory.

Usage:
    ./test-bpe.py
"""
import json
import os
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

BIN = "../build/test-bpe"
CKPT = "../checkpoints/ACE-Music-V1-Flash"
MODELS = "../models/ACE-Music-V1-Flash"
# label, tokenizer.json of the checkpoint, GGUF: the two pre-tokenizer patterns
CASES = [("bpe-dit", "/dit/tokenizer/tokenizer.json", "-dit-BF16.gguf"), ("bpe-lm", "/lm/tokenizer.json", "-lm-BF16.gguf")]
TEXT = "bpe-text.txt"
SPECIAL = (
    "<|im_start|>system\nA<|im_end|>\n<|im_start|>assistant\n<think>\nbpm: 120\n</think>\n<abc>\nX:1\n</abc>\n\n"
    "<|00000|><|32767|><|0000|><||im_end|><think<think>> <|endoftext|>\n <|endoftext|><|endoftext|>"
)
TMP = "tmp"


def reference(tokenizer_json, mode, text):
    with open(CKPT + tokenizer_json, encoding="utf-8") as f:
        spec = json.load(f)
    if mode == "plain":
        spec["added_tokens"] = []
    return Tokenizer.from_str(json.dumps(spec)).encode(text, add_special_tokens=False).ids


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(TMP, exist_ok=True)

    ok = True
    corpus = open(TEXT, encoding="utf-8").read()
    for label, tokenizer_json, gguf, mode in [case + (mode,) for case in CASES for mode in ("plain", "special")]:
        label += "-" + mode
        text = corpus if mode == "plain" else corpus + SPECIAL + corpus
        with open(TMP + "/bpe.txt", "w", encoding="utf-8", newline="") as f:
            f.write(text)
        ref = reference(tokenizer_json, mode, text)
        subprocess.run([BIN, MODELS + gguf, TMP + "/bpe.txt", TMP + "/bpe.bin", mode], check=True)
        got = np.fromfile(TMP + "/bpe.bin", dtype="float32").astype("int64").tolist()

        if len(ref) != len(got):
            print("[Parity] %s FAIL size %d vs %d" % (label, len(ref), len(got)))
            ok = False
            continue
        diff = [i for i in range(len(ref)) if ref[i] != got[i]]
        print("[Parity] %s: %d ids, %d differing %s" % (label, len(ref), len(diff), "OK" if not diff else "FAIL"))
        if diff:
            i = diff[0]
            print("[Parity] first difference at %d: ref %d, got %d" % (i, ref[i], got[i]))
            ok = False
    sys.exit(0 if ok else 1)


main()
