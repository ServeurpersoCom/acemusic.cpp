#!/usr/bin/env python3
"""Parity of the stage chaining of the language model: plan, given values, score, music codes.

Owns both sides: runs the stages of the ACE-Music-V1-Flash code next to this
repository on the torch model, runs the GGML harness on the same job,
compares the plan, the condition, the score and the music codes, exits non
zero on failure. Both sides run the release recipe of every stage cut to
top_k 1, which makes the draw the best candidate whatever the generator, and
the reference runs in float32. A case is only conclusive while the reference
decides every draw by a clear margin between its two best candidates: the
smallest one is printed with a failure.
Run from the tests/ directory.

Usage:
    ./test-stages.py
    ./test-stages.py --device CPU
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

BIN = "../build/test-stages"
# A leading "--device <name>" is forwarded to the harness
DEVICE = ["--device", sys.argv[2]] if sys.argv[1:2] == ["--device"] else []
REFERENCE = "../../ACE-Music-V1-Flash"
TRANSFORMERS = "../../transformers/src"
CKPT = "../checkpoints/ACE-Music-V1-Flash/lm"
GGUF = "../models/ACE-Music-V1-Flash-lm-BF16.gguf"
TMP = "tmp"
CAPTION = "An upbeat synth pop song with a driving bass line and bright female vocals"
LYRICS = "[verse]\nNeon lights are calling out my name\n[chorus]\nWe run, we run into the night"
SCORE = 'X:1\nM:3/4\nL:1/8\nQ:1/4=96\nK:Am\n"Am"A2 c2 e2 | "F"f2 a2 c\'2 | "G"g6 |]'

# label, options of the job over the defaults below
CASES = [
    ("plan", {}),
    ("music", {"music": True, "duration": 2}),
    ("score", {"music": True, "abc": True, "duration": 2}),
    ("cover", {"music": True, "abc": True, "duration": 2, "score": SCORE, "bpm": 96, "keyscale": "A minor",
               "timesignature": "3"}),
]
DEFAULTS = {"caption": CAPTION, "lyrics": LYRICS, "abc": False, "music": False, "seed": 1}


class NeverCancelled:
    def exists(self):
        return False


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(TMP, exist_ok=True)

    sys.path.insert(0, REFERENCE)
    sys.path.insert(0, TRANSFORMERS)
    from acemusic.backend.pytorch import lm_transformers
    from acemusic.options import SAMPLING_DEFAULTS

    lm = lm_transformers.AceMusicFlashTransformersLM(Path(CKPT), device="cpu", dtype="float32")
    greedy = {stage: dict(recipe, top_k=1) for stage, recipe in SAMPLING_DEFAULTS.items()}

    # Record, at every draw, the margin between the two best candidates of the stage
    margins = []
    pick = lm.pick

    def recorded(logits, stage, recipe, history, generator):
        scores = logits.masked_fill(lm.mask(stage), float("-inf"))
        best = lm_transformers.penalize(scores, history, recipe["penalty"], recipe["window"]).topk(2).values
        margins.append(float(best[0] - best[1]))
        return pick(logits, stage, recipe, history, generator)

    lm.pick = recorded

    ok = True
    for label, changes in CASES:
        options = dict(DEFAULTS, sampling=greedy, **changes)
        state = {}
        margins.clear()

        def emit(event, **fields):
            if event == "checkpoint":
                state.update(fields["state"])

        lm.run_stages({"options": options}, NeverCancelled(), emit)
        condition = state["condition"]
        ref = {
            "error": "",
            "plan": state["plan"],
            "score": state.get("abc", ""),
            "caption": condition["caption"],
            "bpm": "" if condition["bpm"] is None else str(condition["bpm"]),
            "timesignature": "" if condition["timesignature"] is None else str(condition["timesignature"]),
            "keyscale": "" if condition["keyscale"] is None else str(condition["keyscale"]),
            "language": "" if condition["vocal_language"] is None else str(condition["vocal_language"]),
            "duration": float(condition["duration_seconds"]),
            "codes": state["music_tokens"],
        }

        job = {key: value for key, value in options.items() if key != "sampling"}
        if "bpm" in job:
            job["bpm"] = str(job["bpm"])
        with open(TMP + "/job.json", "w", encoding="utf-8") as f:
            json.dump(job, f)
        subprocess.run([BIN] + DEVICE + [GGUF, TMP + "/job.json", TMP + "/song.json"], check=True)
        with open(TMP + "/song.json", encoding="utf-8") as f:
            got = json.load(f)

        wrong = [key for key in ref if ref[key] != got[key]]
        print("[Parity] stages-%s: %d draws, %d plan characters, %d codes, %d fields differing %s"
              % (label, len(margins), len(ref["plan"]), len(ref["codes"]), len(wrong), "FAIL" if wrong else "OK"))
        for key in wrong:
            print("[Parity] %s\n  ref %r\n  got %r" % (key, ref[key], got[key]))
        if wrong:
            print("[Parity] smallest margin of the reference: %.5f" % min(margins))
        ok = ok and not wrong
    sys.exit(0 if ok else 1)


main()
