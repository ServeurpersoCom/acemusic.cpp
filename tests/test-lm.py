#!/usr/bin/env python3
"""Parity of the looped language model: the logits of the cached decode path.

Owns both sides: builds the torch reference from the ACE-Music-V1-Flash code
and the transformers clone next to this repository, runs the GGML harness,
compares, exits non zero on failure. The release weights are bfloat16; the
reference runs them in float32, where every weight keeps its exact value, on
the whole sequence at once. The harness teacher forces the same ids through
its cache: two sequences of one batch, prefilled to different lengths, then
decoded token by token. The sequence mixes text and music codes. Two near tied tokens may swap under the
float16 rounding of the GEMM inputs: the argmax is required only where the
reference decides by a clear margin.
Run from the tests/ directory.

Usage:
    ./test-lm.py
    ./test-lm.py --device CPU
    ./test-lm.py --device CUDA0 --no-fa --clamp-fp16
"""
import os
import subprocess
import sys

import numpy as np
import torch

BIN = "../build/test-lm"
# The options are forwarded to the harness: --device <name>, --no-fa, --clamp-fp16
DEVICE = sys.argv[1:]
REFERENCE = "../../ACE-Music-V1-Flash"
TRANSFORMERS = "../../transformers/src"
CKPT = "../checkpoints/ACE-Music-V1-Flash/lm"
GGUF = "../models/ACE-Music-V1-Flash-lm-BF16.gguf"
TMP = "tmp"
TEXT = "# Caption\nAn upbeat synth pop song with a driving bass line and bright female vocals\n\n# Lyric\n[verse]\nNeon lights"
FIRST_MUSIC_CODE = "<|00000|>"
MUSIC_CODES = 32768
N_CODES = 24
PREFILL = 20
MIN_COS = 0.9999
MAX_REL = 1e-2
# The argmax has to match wherever the reference margin between its two best
# tokens exceeds this many times the largest error of the row
MARGIN_FACTOR = 2.0


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(TMP, exist_ok=True)

    sys.path.insert(0, REFERENCE)
    sys.path.insert(0, TRANSFORMERS)
    from tokenizers import Tokenizer
    from acemusic.backend.pytorch.lm_transformers import load_looped_model

    tokenizer = Tokenizer.from_file(CKPT + "/tokenizer.json")
    torch.manual_seed(42)
    codes = tokenizer.token_to_id(FIRST_MUSIC_CODE) + torch.randint(0, MUSIC_CODES, (N_CODES,))
    ids = torch.cat((torch.tensor(tokenizer.encode(TEXT, add_special_tokens=False).ids), codes))[None]
    ids[0].numpy().astype("int32").tofile(TMP + "/ids.bin")

    model, _ = load_looped_model(CKPT, device="cpu", dtype=torch.float32)
    with torch.inference_mode():
        ref = model(input_ids=ids).logits[0].float().numpy()

    n, steps, half = ids.shape[1], ids.shape[1] - PREFILL, PREFILL // 2
    args = [BIN] + DEVICE + [GGUF, TMP + "/ids.bin", str(n), str(PREFILL), TMP + "/logits.bin"]
    subprocess.run(args, check=True)
    got = np.fromfile(TMP + "/logits.bin", dtype="float32").reshape(2, steps + 1, ref.shape[1])

    # label, first reference position of the logits the harness wrote
    ok = True
    for index, (label, first) in enumerate((("lm-prefill-%d" % PREFILL, PREFILL - 1), ("lm-prefill-%d" % half, half - 1))):
        want, have = ref[first : first + steps + 1], got[index]
        a, b = want.astype("float64").ravel(), have.astype("float64").ravel()
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20))
        rel = float(np.sqrt(((a - b) ** 2).mean()) / (np.sqrt((a ** 2).mean()) + 1e-20))
        best = np.sort(want, -1)[:, -2:]
        decided = (best[:, 1] - best[:, 0]) > MARGIN_FACTOR * np.abs(want - have).max(-1)
        agree = want.argmax(-1) == have.argmax(-1)
        passed = cos >= MIN_COS and rel <= MAX_REL and bool(agree[decided].all())
        print("[Parity] %s: %d positions, cos %.6f rel rms %.3e argmax %d/%d (%d/%d decided) %s"
              % (label, steps + 1, cos, rel, agree.sum(), agree.size, agree[decided].sum(), decided.sum(),
                 "OK" if passed else "FAIL"))
        ok = ok and passed
    sys.exit(0 if ok else 1)


main()
