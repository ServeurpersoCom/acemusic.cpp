#!/usr/bin/env python3
"""Parity of the stage generation of the language model: plan, score, music.

Owns both sides: builds the torch reference from the ACE-Music-V1-Flash code
and the transformers clone next to this repository, runs the GGML harness,
compares, exits non zero on failure. Both sides run the release recipe of the
stage cut to top_k 1, which makes the draw the best candidate whatever the
generator. The reference runs in float32. The ids have to match up to the
first position the reference decides by less than MIN_MARGIN between its two
best candidates, where the float16 rounding of the GEMM inputs may pick the
other one; every stage has to match on at least MIN_MATCHED positions.
Each stage starts from the prefix the reference built for it.
Run from the tests/ directory.

Usage:
    ./test-generate.py
    ./test-generate.py --device CPU
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

BIN = "../build/test-generate"
# A leading "--device <name>" is forwarded to the harness
DEVICE = ["--device", sys.argv[2]] if sys.argv[1:2] == ["--device"] else []
REFERENCE = "../../ACE-Music-V1-Flash"
TRANSFORMERS = "../../transformers/src"
CKPT = "../checkpoints/ACE-Music-V1-Flash/lm"
GGUF = "../models/ACE-Music-V1-Flash-lm-BF16.gguf"
TMP = "tmp"
CAPTION = "An upbeat synth pop song with a driving bass line and bright female vocals"
LYRICS = "[verse]\nNeon lights are calling out my name\n[chorus]\nWe run, we run into the night"
MIN_MARGIN = 0.5
MIN_MATCHED = 16

# stage, token budget: the plan has room to reach its stop
CASES = [("plan", 512), ("abc", 128), ("music", 48)]


class NeverCancelled:
    def exists(self):
        return False


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(TMP, exist_ok=True)

    sys.path.insert(0, REFERENCE)
    sys.path.insert(0, TRANSFORMERS)
    from acemusic.backend.pytorch import lm_transformers
    from acemusic.lm import contract
    from acemusic.options import SAMPLING_DEFAULTS

    lm = lm_transformers.AceMusicFlashTransformersLM(Path(CKPT), device="cpu", dtype="float32")
    lm.sampling = {stage: dict(recipe, top_k=1) for stage, recipe in SAMPLING_DEFAULTS.items()}

    # Record, at every draw, the margin between the two best candidates of the stage
    margins = []
    pick = lm.pick

    def recorded(logits, stage, recipe, history, generator):
        scores = logits.masked_fill(lm.mask(stage), float("-inf"))
        best = lm_transformers.penalize(scores, history, recipe["penalty"], recipe["window"]).topk(2).values
        margins.append(float(best[0] - best[1]))
        return pick(logits, stage, recipe, history, generator)

    lm.pick = recorded

    chat = contract.build_chat_prompt(contract.prepare_user_prompt(CAPTION, LYRICS))
    plan = None
    ok = True
    for stage, limit in CASES:
        # the prefixes of the release: the chat, then the plan and the opening of the stage
        text = chat if stage == "plan" else chat + plan + ("\n<abc>\n" if stage == "abc" else "\n\n")
        state = {"stage": stage, "prefix": lm.encode(text), "ids": [], "music_tokens": []}
        margins.clear()
        lm.sample(state, seed=1, limit=limit, cancel=NeverCancelled(), emit=lambda *args, **fields: None)
        ref = state["ids"]
        if stage == "plan":
            plan = lm.decode(ref)

        np.asarray(state["prefix"], dtype="int32").tofile(TMP + "/prefix.bin")
        args = [BIN] + DEVICE + [GGUF, TMP + "/prefix.bin", stage, str(limit), TMP + "/ids.bin"]
        subprocess.run(args, check=True)
        got = np.fromfile(TMP + "/ids.bin", dtype="int32").tolist()

        same = 0
        while same < min(len(ref), len(got)) and ref[same] == got[same]:
            same += 1
        complete = same == len(ref) == len(got)
        close = same < len(margins) and margins[same] < MIN_MARGIN
        passed = complete or (close and same >= MIN_MATCHED)
        print("[Parity] generate-%s: %d reference ids, %d matched%s %s"
              % (stage, len(ref), same,
                 "" if complete else ", then a margin of %.5f" % margins[same] if same < len(margins) else ", then extra ids",
                 "OK" if passed else "FAIL"))
        ok = ok and passed
    sys.exit(0 if ok else 1)


main()
