#!/usr/bin/env python3
"""Parity of the text protocol: prompts of the language model, plan, score, conditions of the DiT.

Owns both sides: computes every case with the functions of the ACE-Music-V1-Flash
code next to this repository and the tokenizers of the checkpoint, runs the GGML
harness on the same cases, and requires equal results. No case writes an added token in the text of a
user: the reference matches it there, the protocol here does not.
Run from the tests/ directory.

Usage:
    ./test-prompt.py
"""
import json
import os
import subprocess
import sys

from tokenizers import Tokenizer

BIN = "../build/test-prompt"
REFERENCE = "../../ACE-Music-V1-Flash"
CKPT = "../checkpoints/ACE-Music-V1-Flash"
MODELS = "../models/ACE-Music-V1-Flash"
TMP = "tmp"

PLAN = (
    "<think>\nbpm: 120\ncaption: An upbeat synth pop track with a driving bass line, bright female vocals\n"
    "  and shimmering pads, building to an anthemic chorus\nduration: 184\nkeyscale: C major\nlanguage: en\n"
    "timesignature: 4\n</think>"
)
SCORE = (
    'X:1\nT:Neon\nM:4/4\nL:1/8\nQ:1/4=120\nK:C\n%%MIDI program 81\nV:1\n"C"c2 e2 g2 e2 | "F|G"f2 a2 c\'2 a2 |\n'
    'w: Ne-on lights | are call-ing\n"G"g4 z4 |: "Am"a2 c\'2 e\'2 c\'2 :| % a bar | in a comment\n[| c8 |] d2 e2'
)
TEXT = "bpe-text.txt"
# Lines for the language identification, with the torture corpus of the BPE
SENTENCES = [
    "",
    "la la la",
    "12345 !!! ...",
    "\U0001f3b6\U0001f3b5",
    "Neon lights are calling out my name, we run into the night",
    "Les lumi\u00e8res de la ville m'appellent, on court dans la nuit",
    "Las luces de la ciudad me llaman, corremos hacia la noche",
    "Die Lichter der Stadt rufen meinen Namen, wir laufen in die Nacht",
    "Le luci della citt\u00e0 chiamano il mio nome, corriamo nella notte",
    "As luzes da cidade chamam o meu nome, corremos para a noite",
    "\u041e\u0433\u043d\u0438 \u0433\u043e\u0440\u043e\u0434\u0430 \u0437\u043e\u0432\u0443\u0442 \u043c\u0435\u043d\u044f \u043f\u043e \u0438\u043c\u0435\u043d\u0438",
    "\u8857\u306e\u660e\u304b\u308a\u304c\u79c1\u306e\u540d\u524d\u3092\u547c\u3093\u3067\u3044\u308b",
    "\ub3c4\uc2dc\uc758 \ubd88\ube5b\uc774 \ub0b4 \uc774\ub984\uc744 \ubd80\ub974\uace0 \uc788\uc5b4",
    "\u57ce\u5e02\u7684\u706f\u5149\u5728\u547c\u5524\u6211\u7684\u540d\u5b57",
    "\u0623\u0636\u0648\u0627\u0621 \u0627\u0644\u0645\u062f\u064a\u0646\u0629 \u062a\u0646\u0627\u062f\u064a \u0628\u0627\u0633\u0645\u064a",
    "\u0936\u0939\u0930 \u0915\u0940 \u0930\u094b\u0936\u0928\u0940 \u092e\u0947\u0930\u093e \u0928\u093e\u092e \u092a\u0941\u0915\u093e\u0930\u0924\u0940 \u0939\u0948",
    "Kaupungin valot kutsuvat nime\u00e4ni, juoksemme y\u00f6h\u00f6n",
    "\u015eehrin \u0131\u015f\u0131klar\u0131 ad\u0131m\u0131 \u00e7a\u011f\u0131r\u0131yor, geceye ko\u015fuyoruz",
    "Stadens ljus ropar mitt namn, vi springer in i natten",
    "Kimi no na wa, yoru ni kakeru, hikari no naka de",
    "NEON LIGHTS " * 3000,
]
# Captions a plan takes as given
CAPTIONS = [
    "New: words #1, 'quoted'",
    "synth pop",
    "A slow acoustic folk ballad with a male voice, fingerpicked guitar and a soft cello, recorded close and dry, "
    "that opens up into a wide chorus with stacked harmonies before it fades on a single held note",
    "It's a rock song: loud guitars, it's all about the singer's voice, and it doesn't stop until the drummer's fill, "
    "it's a rock song: loud guitars, it's all about the singer's voice",
    "  Two   spaces,\ta tab\nand a line\u3000break\u00a0here  ",
    "Une ballade d\u00e9sesp\u00e9r\u00e9e, \u00e9l\u00e9gante et \u00e9th\u00e9r\u00e9e, port\u00e9e par une voix \u00e9raill\u00e9e et des ch\u0153urs \u00e0 l'arri\u00e8re-plan",
    "\u660e\u308b\u3044\u30b7\u30f3\u30bb\u30dd\u30c3\u30d7 " * 20,
    "\U0001f3b6 " * 60,
    "w" * 79 + " next " + "w" * 90 + " last",
    "123",
    "4.5",
    "true",
    "- a dash", "-dash", "? what", "[tag] pop", "{pop}", "& pop", "* pop", "! pop", "| pop", "> pop", "% pop", "@pop",
    "`pop`", "\"pop\"", "'pop'", ", pop", "#pop", "rock #1", "rock#1", "ends with a colon:", "a:b", ": pop", ":pop", "?", "-",
]
LYRICS = "[verse]\nNeon lights are calling out my name\n\n[chorus]\nWe run, we run into the night\n"


def plan(**changes):
    """PLAN with fields rewritten, or dropped when None."""
    lines = PLAN.split("\n")
    for key, value in changes.items():
        at = next(i for i, line in enumerate(lines) if line.startswith(key + ":"))
        end = at + 1
        while lines[end].startswith(" "):
            end += 1
        lines[at:end] = [] if value is None else ["%s: %s" % (key, value)]
    return "\n".join(lines)


def cases():
    out = []
    for caption, lyrics in [
        ("  Synth pop \n", LYRICS),
        ("Synth pop", ""),
        ("Synth pop", "[verse]\n[00:12] [chorus]\n [ * ] \n"),
        ("Synth pop", "[verse]\n[]\nla"),
        ("Synth pop", "\r\n\r\n  line one \r\tline two\u2028line three \n\n"),
        ("Synth pop", "[verse] words after a tag"),
        ("Synth　", "été " * 1500),
        (" \n", LYRICS),
        ("\ufeff\ufeff Synth pop", "\ufeff[verse]\n\u200f[chorus]\u200e\n \u202b \n"),
        ("\u200fSynth pop\ufeff", "\ufeff\ufeff\u202a\u0633\u0644\u0627\u0645\u202c\n[verse]"),
        ("\ufeff", LYRICS),
    ]:
        out.append({"op": "user", "caption": caption, "lyrics": lyrics})
    user = "# Caption\nSynth pop, 120 bpm\n\n# Lyric\n\n\n[verse]\n  Café au lait \U0001f3b6\n"
    for abc, written in [
        (True, ""),
        (False, PLAN + "\n\n"),
        (True, PLAN + "\n<abc>\n" + SCORE + "\n</abc>\n\n"),
        (True, "no tag first " + PLAN + "<|im_end|>"),
        (True, "<think>\nbpm: 96\n"),
    ]:
        out.append({"op": "chat", "user": user, "abc": abc, "written": written})
    for text in [PLAN + "\n<abc>", "<think>\nbpm: 120\n", PLAN + PLAN]:
        out.append({"op": "extract", "text": text})
    plans = [
        PLAN,
        plan(duration="12"),
        plan(duration="900.5"),
        plan(duration=None),
        plan(duration="about three minutes"),
        plan(duration="'184'"),
        plan(duration="yes"),
        plan(caption="'It''s a song: with a colon'"),
        plan(caption='"A \\"quoted\\" caption"  # a comment'),
        plan(caption="A song: with a colon"),
        plan(caption="N/A"),
        plan(caption="None"),
        plan(caption="123"),
        plan(caption="Rock # not a comment"),
        plan(caption="Line one\n\n  line three\n  line four"),
        plan(caption=None),
        plan(keyscale="N/A", bpm="~"),
        plan(keyscale=""),
        plan(language="no"),
        plan(language="unknown"),
        plan(timesignature="4/4"),
        plan(timesignature="time signature 3"),
        PLAN.replace("duration: 184", "duration: 184\nduration: 200"),
        PLAN.replace("keyscale", "not a field\nkeyscale"),
        PLAN.replace("language: en", "# a comment\nlanguage: en, fr\nmood: happy"),
        "<think>\n</think>",
        "<think>\njust text\n</think>",
        "<think>\n  bpm: 120\n</think>",
    ]
    for text in plans:
        out.append({"op": "parse", "plan": text})
        out.append({"op": "duration", "plan": text})
    for text, given in [
        (PLAN, {"bpm": "120", "keyscale": "C major", "timesignature": "4", "duration": "184"}),
        (PLAN, {"bpm": "96"}),
        (PLAN, {"bpm": "120", "duration": "60"}),
        (PLAN, {"keyscale": "A minor", "timesignature": "3"}),
        (PLAN, {"timesignature": "3"}),
        (plan(bpm=None), {"bpm": "96"}),
        (plan(duration=None), {"duration": "60"}),
        (plan(keyscale=None), {"keyscale": "A minor"}),
        (plan(timesignature=None), {"timesignature": "3"}),
        (plan(keyscale=None, language=None, timesignature=None), {"keyscale": "A minor"}),
        (plan(bpm="  120  "), {"bpm": "120"}),
        (PLAN, {"language": "fr"}),
        (plan(language="'no'"), {"language": "'no'"}),
        (plan(language=None), {"language": "en", "timesignature": "3"}),
    ]:
        out.append({"op": "force", "plan": text, "given": given})
    for text, seconds in [
        (PLAN, 30), (PLAN, 600), (PLAN, 600.5), (PLAN, 0.05), (PLAN, 123.456), (plan(duration=None), 45),
        (plan(duration="184   "), 60), (plan(duration="184  # long"), 60),
        (PLAN.replace("duration: 184", "duration: 184\nduration: 200"), 60),
    ]:
        out.append({"op": "set_duration", "plan": text, "seconds": seconds})
    for caption in CAPTIONS:
        out.append({"op": "set_caption", "plan": PLAN, "caption": caption})
    for text in [
        plan(caption="A song"),
        plan(caption=""),
        plan(caption=None),
        plan(caption="|\n  wrapped\n  block"),
        plan(caption='"q: x"'),
        plan(caption="'It''s a song: with a colon\n  over two lines'"),
        plan(caption="Line one\n\n  line three\n  line four"),
        PLAN.replace("duration", "caption: twice\nduration"),
    ]:
        out.append({"op": "set_caption", "plan": text, "caption": CAPTIONS[0]})
    for text in ["en", "no", "yes", "on", "off", "ko", "yue"]:
        out.append({"op": "language", "text": text})
    for text, score, given in [
        (PLAN, "X:1\nM:2/4\nQ:1/4=86\nL:1/8\nK:Bb\nCDEF|\n", {}),
        (PLAN, "X:1\nM:2/4\nQ:1/4=86\nL:1/8\nK:Bb\nCDEF|\n", {"bpm": "120"}),
        (PLAN, SCORE, {}),
        (PLAN, "X:1\nM:6/8\nQ:3/8=60\nL:1/8\nK:F#m\nCDE|\n", {"keyscale": "C major"}),
        (PLAN, "X:1\nM:3/4\nL:1/8\nK:Dmix\nCDE|\n", {}),
        (plan(bpm=None, keyscale=None, timesignature=None), "X:1\nM:3/4\nQ:1/4=72\nL:1/8\nK:Ebm\nCDE|\n", {}),
        (plan(bpm="120  # fast"), "X:1\nM:4/4\nQ:1/4=90\nL:1/8\nK:C\nCDE|\n", {}),
    ]:
        out.append({"op": "follow", "plan": text, "score": score, "given": given})
    for text in [
        SCORE,
        SCORE + "\n</abc>",
        SCORE.replace("K:C\n", ""),
        "X:1\nK:C\n",
        "X:1\nK:C\nc2 e2 g2",
        "X:1\nK:C\n| \"C|\" |",
        "X:1\nK:C\nz4 | c",
        "X:1\nK:C\n\n  w: a | b\nc2 | d2 :|: e2\n   % x | y\n\"unclosed | chord\nf2",
        "X:1\nK:C",
        "",
    ]:
        out.append({"op": "score", "text": text})
    for header in [
        "K:C\nM:4/4\nQ:1/4=120\n", "K:F#m\nM:6/8\nQ:3/8=80\n", "K: Bb\nM: 3/4 \nQ: 1/4 = 112.5\n", "K:Ebmin\nQ:1/8=200\n",
        "K:G major\nM:C\nQ:120\n", "K:Dmix\nM:4/4\n", "K:Amaj\nK:C\nQ:1/2=45.25\n", "K:Hm\nM:x/4\nQ:1/4=abc\n", "X:1\n",
        "K:Cminor\nM:12/8\nQ:1/4=96.0\n", "K:B\nQ:1/3=100\n",
    ]:
        out.append({"op": "metas", "text": "X:1\n" + header + "c2 e2 | g4 |\n"})
    base = {"caption": "An upbeat synth pop track", "lyrics": LYRICS, "bpm": "120", "timesignature": "4",
            "keyscale": "C major", "language": "en", "duration": 184}
    for changes in [
        {},
        {"language": "fr, en", "duration": 183.2, "timesignature": "time signature 3"},
        {"language": "", "lyrics": "[verse]\n[chorus]\n"},
        {"language": "", "lyrics": ""},
        {"language": "unknown"},
        {"language": ""},
        {"bpm": "", "timesignature": " time signature ", "keyscale": "N/A"},
        {"bpm": "-1", "timesignature": "None", "keyscale": "null"},
        {"caption": "word " * 700, "lyrics": "la la la\n" * 1200},
        {"lyrics": "[verse\nla]\nwords [tag]"},
    ]:
        out.append(dict(base, op="dit", **changes))
    for text in SENTENCES + open(TEXT, encoding="utf-8").read().splitlines():
        out.append({"op": "langid", "text": text})
        if "<|" not in text:
            out.append(dict(base, op="dit", language="", lyrics="[verse]\n" + text))
    return out


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(TMP, exist_ok=True)

    sys.path.insert(0, REFERENCE)
    from acemusic import options
    from acemusic.lm import conditions, contract, stages

    # the identifier the reference builds for the lyrics of a plan without a language
    from py3langid.langid import MODEL_FILE, LanguageIdentifier

    identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
    identifier.set_languages(list(conditions.TRAINING_LANGUAGES))
    lm = Tokenizer.from_file(CKPT + "/lm/tokenizer.json")
    dit = Tokenizer.from_file(CKPT + "/dit/tokenizer/tokenizer.json")

    def reference(c):
        op = c["op"]
        if op == "user":
            return contract.prepare_user_prompt(c["caption"], c["lyrics"])
        if op == "chat":
            chat = contract.build_chat_prompt(c["user"] + "\n\n# Reference\nnone\nuse_abc: %s" % str(c["abc"]).lower())
            return lm.encode(chat + c["written"], add_special_tokens=False).ids
        if op == "extract":
            text, complete = contract.extract_cot(c["text"])
            return text if complete else None
        if op in ("parse", "duration"):
            meta = contract.parse_cot_metadata(c["plan"])
            if op == "duration":
                return contract.inferred_duration_seconds(meta, units_per_second=1)
            # the DiT reads a language the YAML resolves to false as none
            return {key: str(value) for key, value in meta.items() if not (key == "language" and value is False)}
        if op == "force":
            return stages.given_plan_prefix(c["plan"], c["given"])
        if op == "follow":
            return stages.plan_following_score(c["plan"], c["score"], c["given"]) or c["plan"]
        if op == "set_duration":
            return contract.replace_cot_duration(c["plan"], c["seconds"], units_per_second=1)
        if op == "set_caption":
            return contract.replace_cot_caption(c["plan"], " ".join(c["caption"].split()))
        if op == "language":
            return contract.plan_language_text(c["text"])
        if op == "score":
            return stages.completed_abc_prefix(c["text"])
        if op == "metas":
            return {key: str(value) for key, value in options.score_metas(c["text"]).items()}
        if op == "langid":
            return identifier.classify(c["text"])[0]
        fields = {key: c[key] or None for key in ("bpm", "timesignature", "keyscale")}
        condition = conditions.Condition(
            caption=c["caption"], lyrics=c["lyrics"], duration_seconds=c["duration"], vocal_language=c["language"], **fields
        )
        prompt, lyric = conditions.format_condition(condition)
        return {"prompt": dit.encode(prompt).ids[:512], "lyric": dit.encode(lyric).ids[:2048]}

    todo = cases()
    with open(TMP + "/cases.json", "w", encoding="utf-8") as f:
        json.dump(todo, f)
    subprocess.run([BIN, MODELS + "-lm-BF16.gguf", MODELS + "-dit-BF16.gguf", TMP + "/cases.json", TMP + "/results.json"],
                   check=True)
    with open(TMP + "/results.json", encoding="utf-8") as f:
        got = json.load(f)

    failed = {}
    counts = {}
    for index, (c, result) in enumerate(zip(todo, got)):
        try:
            ref = reference(c)
        except (ValueError, TypeError):
            ref = None
        counts[c["op"]] = counts.get(c["op"], 0) + 1
        if ref != result:
            failed.setdefault(c["op"], []).append(index)
            print("[Parity] case %d (%s)\n  ref %r\n  got %r" % (index, c["op"], ref, result))
    for op, count in counts.items():
        wrong = len(failed.get(op, []))
        print("[Parity] prompt-%s: %d cases, %d differing %s" % (op, count, wrong, "FAIL" if wrong else "OK"))
    sys.exit(1 if failed or len(got) != len(todo) else 0)


main()
