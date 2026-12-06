"""Usage: python tests/test_evaluate.py

Checks the scoring rules of src/evaluate.py on hand-made cases, so a change to
normalization, parsing or matching cannot silently change how answers are graded.
Exits with code 1 if any case fails. No test framework needed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import parse_answer, score_question  # noqa: E402


# gold(label, aliases)
# Input:  label - gold answer text; aliases - other accepted forms.
# Output: a gold answer dict in the eval/qa.jsonl format.
def gold(label, aliases=()):
    return {"uri": None, "label": label, "aliases": list(aliases)}


# single(*answers)
# Input:  gold answer dicts.
# Output: a minimal single-answer question dict (only the first prediction counts).
def single(*answers):
    return {"answer_type": "single", "answers": list(answers)}


# set_(*answers)
# Input:  gold answer dicts.
# Output: a minimal set-answer question dict (scored with set F1).
# Notes:  named set_ because "set" is a Python built-in.
def set_(*answers):
    return {"answer_type": "set", "answers": list(answers)}


# Each case: (description, question, raw model answer, lenient?, expected score)
CASES = [
    ("exact", single(gold("Roshar")), "Roshar", False, 1.0),
    ("case and final dot", single(gold("Roshar")), "roshar.", False, 1.0),
    ("verbose answer, strict", single(gold("Roshar")), "Roshar, the planet of storms", False, 0.0),
    ("verbose answer, lenient", single(gold("Roshar")), "Roshar, the planet of storms", True, 1.0),
    ("single: only first item counts", single(gold("Roshar")), "Scadrial ; Roshar", True, 0.0),
    ("alias accepted", single(gold("Mistborn: The Well of Ascension", ["The Well of Ascension"])),
     "The Well of Ascension", False, 1.0),
    ("series prefix + article removed", single(gold("Mistborn: The Well of Ascension")),
     "Well of Ascension", False, 1.0),
    ("first name, strict", single(gold("Shallan Davar")), "Shallan", False, 0.0),
    ("first name, lenient", single(gold("Shallan Davar")), "Shallan", True, 1.0),
    ("family name never accepted", single(gold("Dalinar Kholin")), "Kholin", True, 0.0),
    ("disambiguation alias", single(gold("Trell (Taldain)", ["Trell"])), "Trell", False, 1.0),
    ("abstention scores 0", single(gold("Roshar")), "unknown", True, 0.0),
    ("set, all correct", set_(gold("Hesina"), gold("Lirin")), "Lirin ; Hesina", False, 1.0),
    ("set, comma fallback", set_(gold("Hesina"), gold("Lirin")), "Lirin, Hesina", False, 1.0),
    ("set, half recall", set_(gold("Hesina"), gold("Lirin")), "Lirin", False, 2 * 1 * 0.5 / 1.5),
    ("set, duplicate not double counted", set_(gold("Hesina"), gold("Lirin")),
     "Lirin ; Lirin ; Hesina", False, 2 * (2 / 3) * 1 / ((2 / 3) + 1)),
    ("set, numbered lines", set_(gold("Hesina"), gold("Lirin")), "1. Lirin\n2. Hesina", False, 1.0),
    ("set, stray 'unknown' dropped", set_(gold("Hesina"), gold("Lirin")), "Lirin ; Hesina ; unknown", False, 1.0),
]

# (raw answer, expected abstained?)
ABSTAIN_CASES = [
    ("Unknown.", True),
    ("I don't know", True),
    ("I'm not familiar with a character named Holmes in the Cosmere.", True),
    ("Roshar", False),
    ("Roshar; unknown", False),       # an answer plus "unknown" is still an answer
]


# main()
# Input:  none.
# Output: none; prints one line per case and exits with 1 if any case fails.
def main():
    failures = 0
    for desc, q, raw, lenient, expected in CASES:
        got = score_question(q, raw, lenient)["score"]
        ok = abs(got - expected) < 1e-9
        failures += not ok
        print(f"{'OK ' if ok else 'BAD'} {desc:36} {raw!r:34} -> {got:.3f} (expected {expected:.3f})")
    for raw, expected in ABSTAIN_CASES:
        got = parse_answer(raw, "single")[1]
        ok = got == expected
        failures += not ok
        print(f"{'OK ' if ok else 'BAD'} abstain={expected!s:5} {raw!r}")
    print(f"\n{failures} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
