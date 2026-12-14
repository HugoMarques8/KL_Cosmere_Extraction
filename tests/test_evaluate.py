"""Tests for the scoring rules of src/evaluate.py.

Usage
-----
    python tests/test_evaluate.py

No test framework is needed: the script runs every case, prints one
"OK" / "BAD" line per case and a failure count, and exits with code 1 if any
case fails.

Why these tests exist
---------------------
Every number in the report goes through evaluate.py. A small change to
normalization, parsing or matching could silently change how answers are
graded, and so change every result. These hand-made cases pin down the
intended behaviour.

What is covered
---------------
- ``CASES``: scoring of single and set answers, strict vs lenient matching,
  aliases, series prefixes, first names vs family names, and the set-answer
  parsing fallbacks (commas, numbered lines, duplicates, a stray "unknown").
- ``ABSTAIN_CASES``: which answers count as "I don't know".
- ``CONTEXT_CASES``: the retrieval/grounding diagnosis (reader error vs
  retrieval error vs unsupported answer).
- In ``main``: ``relevant_entities`` excludes the answer, and
  ``evidence_recall`` is defined only when it makes sense.

The questions are minimal dicts with only the fields the scorer reads, built
by the small helpers ``gold``, ``single`` and ``set_``.
"""
import sys
from pathlib import Path

# Make src/ importable without installing anything.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import parse_answer, score_question, context_metrics, relevant_entities, evidence_recall  # noqa: E402


def gold(label, aliases=()):
    """Build a gold answer in the eval/qa.jsonl format.

    Parameters
    ----------
    label : str
        The gold answer text.
    aliases : iterable of str, optional
        Other accepted forms.

    Returns
    -------
    dict
        ``{"uri": None, "label": label, "aliases": [...]}``.
    """
    return {"uri": None, "label": label, "aliases": list(aliases)}


def single(*answers):
    """Build a minimal single-answer question.

    Parameters
    ----------
    *answers : dict
        Gold answers (from ``gold``).

    Returns
    -------
    dict
        A question where only the first predicted item counts.
    """
    return {"answer_type": "single", "answers": list(answers)}


def set_(*answers):
    """Build a minimal set-answer question.

    Parameters
    ----------
    *answers : dict
        Gold answers (from ``gold``).

    Returns
    -------
    dict
        A question scored with set F1.

    Notes
    -----
    Named ``set_`` because ``set`` is a Python built-in.
    """
    return {"answer_type": "set", "answers": list(answers)}


# Each case: (description, question, raw model answer, lenient?, expected score).
# Set-F1 expectations are written as formulas so the arithmetic is visible:
# "half recall" = precision 1, recall 0.5 -> 2*1*0.5/1.5 = 0.667.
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
    # 3 items, 2 right (the second "Lirin" cannot reuse the same gold answer):
    # precision 2/3, recall 1.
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
# _Q is a 2-hop question: X -> memberOf -> Org -> inWorld -> Roshar (the answer).
# Its relevant entities are X and Org (the answer Roshar is excluded).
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


def main():
    """Run every test case, print the results and exit with the outcome.

    Returns
    -------
    None
        Exits the process: code 0 if every case passes, 1 otherwise.

    Notes
    -----
    ``failures += not ok`` adds 1 for each failed case (True counts as 1).
    Scores are compared with a 1e-9 tolerance because F1 is a float.
    """
    failures = 0
    # 1. Scores.
    for desc, q, raw, lenient, expected in CASES:
        got = score_question(q, raw, lenient)["score"]
        ok = abs(got - expected) < 1e-9
        failures += not ok
        print(f"{'OK ' if ok else 'BAD'} {desc:36} {raw!r:34} -> {got:.3f} (expected {expected:.3f})")
    # 2. Abstention detection (parse_answer returns (items, abstained)).
    for raw, expected in ABSTAIN_CASES:
        got = parse_answer(raw, "single")[1]
        ok = got == expected
        failures += not ok
        print(f"{'OK ' if ok else 'BAD'} abstain={expected!s:5} {raw!r}")
    # 3. Context metrics: only the keys listed in each case are checked.
    for desc, q, rec, row, expected in CONTEXT_CASES:
        got = context_metrics(q, rec, row)
        ok = all(got[k] == v for k, v in expected.items())
        failures += not ok
        print(f"{'OK ' if ok else 'BAD'} context: {desc}" + ("" if ok else f"  got {got}"))
    # 4. Relevant entities: topic + evidence nodes, minus the answer.
    rel = relevant_entities(_Q)
    ok = rel == {"res:X", "res:Org"}
    failures += not ok
    print(f"{'OK ' if ok else 'BAD'} relevant entities exclude the answer: {sorted(rel)}")
    # 5. Evidence recall: a value only when the system saved triples AND the
    # question has gold evidence.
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
