"""Usage: python tests/test_evaluate.py

Checks the scoring rules of src/evaluate.py on hand-made cases, so a change to
normalization, parsing or matching cannot silently change how answers are graded.
Exits with code 1 if any case fails. No test framework needed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import parse_answer, score_question, context_metrics, relevant_entities, evidence_recall  # noqa: E402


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


# (description, question, record, lenient score row, expected metrics subset)
# Covers the retrieval / grounding metrics used for B1 and S1.
_Q = {"answer_type": "single", "topic": ["res:X"], "answers": [gold("Roshar") | {"uri": "res:Roshar"}],
      "evidence": [["res:X", "memberOf", "res:Org"], ["res:Org", "inWorld", "res:Roshar"]]}
CONTEXT_CASES = [
    ("answer present, model right",
     _Q, {"context": "[1] Org (Organization): based on Roshar.", "retrieved": ["res:Org"]},
     {"score": 1.0, "abstained": False, "parsed": ["Roshar"]},
     {"retrieval_hit": 1, "answer_in_context": 1.0, "unsupported": 0, "reader_error": 0, "retrieval_error": 0}),
    ("answer present, model wrong -> reader error",
     _Q, {"context": "[1] Org (Organization): based on Roshar.", "retrieved": ["res:Org"]},
     {"score": 0.0, "abstained": False, "parsed": ["Scadrial"]},
     {"answer_in_context": 1.0, "unsupported": 1, "reader_error": 1, "retrieval_error": 0}),
    ("answer absent, model abstains -> retrieval error, not unsupported",
     _Q, {"context": "[1] Someone (Character): a farmer.", "retrieved": ["res:Someone"]},
     {"score": 0.0, "abstained": True, "parsed": []},
     {"retrieval_hit": 0, "answer_in_context": 0.0, "unsupported": 0, "reader_error": 0, "retrieval_error": 1}),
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
    for desc, q, rec, row, expected in CONTEXT_CASES:
        got = context_metrics(q, rec, row)
        ok = all(got[k] == v for k, v in expected.items())
        failures += not ok
        print(f"{'OK ' if ok else 'BAD'} context: {desc}" + ("" if ok else f"  got {got}"))
    rel = relevant_entities(_Q)
    ok = rel == {"res:X", "res:Org"}
    failures += not ok
    print(f"{'OK ' if ok else 'BAD'} relevant entities exclude the answer: {sorted(rel)}")
    ev = [evidence_recall(_Q, {"triples": [_Q["evidence"][0]]}),        # S1, half the evidence
          evidence_recall(_Q, {"context": "..."}),                    # B1: no triples saved
          evidence_recall({**_Q, "evidence": []}, {"triples": []})]   # text question: no evidence
    ok = ev == [0.5, None, None]
    failures += not ok
    print(f"{'OK ' if ok else 'BAD'} evidence recall: half / undefined for B1 / undefined without evidence {ev}")
    print(f"\n{failures} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
