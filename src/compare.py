"""Print one table comparing every scored system side by side.

Usage
-----
    python src/compare.py [--split test|dev] [--mode strict|lenient]

How it fits in
--------------
evaluate.py writes one summary report per run
(reports/<run>/eval_<run>_<split>.json). This script reads the report of the
final run of each system (see ``SYSTEMS``), picks the same rows from each
(see ``ROWS``) and prints them as columns. It computes nothing new; it only
lays out numbers evaluate.py already computed. Run src/evaluate.py on each
results file first; a missing report is shown as "-".

What a report looks like (the parts used here)
----------------------------------------------
    report["strict"]["overall"]                     -> {"n": 95, "score": 0.718, ...}  (S1, test)
    report["strict"]["source"]["kg"]                -> the same metrics, KG questions
    report["strict"]["kg_only"]["hops"]["2"]        -> KG questions with 2 hops
    report["lenient"]["overall"]["abstain_rate"]    -> share of "I don't know"

Output
------
Two tables on stdout: the score per group (one column per system), and the
abstain and wrong rates of every system overall.
"""
import argparse
import json
from pathlib import Path

# Project folders and files (paths are built from this file's location, so
# the script works from any working directory).
ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"

# The final (frozen) run of each system that is compared, as (column title,
# run name). Prompt-tuning runs (e.g. b0-v1, b1 with other k) stay in
# results/ but are not listed here.
SYSTEMS = [
    ("B0 (no retrieval)", "b0-v2_llama3.1-8b"),
    ("B1 (BM25 text, k=10)", "b1-v1-k10_llama3.1-8b"),
    ("S1 (KG, n=60)", "s1-v1-n60_llama3.1-8b"),
    ("S1 gold-linked", "s1-v1-n60-gold_llama3.1-8b"),
]

# Rows of the table: (label, group field or None for overall, group value,
# KG questions only?). The difficulty rows (hops, answer type, popularity) use
# KG questions only: all 16 text-only questions are 1-hop/single, so mixing
# them in would make those rows reflect where the answer is (text vs graph)
# rather than how hard the question is. Text-only questions keep their own row.
ROWS = [
    ("overall", None, None, False),
    ("KG questions", "source", "kg", False),
    ("text-only questions", "source", "text", False),
    ("1-hop", "hops", "1", True),
    ("2-hop", "hops", "2", True),
    ("single answer", "answer_type", "single", True),
    ("set answer", "answer_type", "set", True),
    ("popularity: head", "popularity", "head", True),
    ("popularity: torso", "popularity", "torso", True),
    ("popularity: tail", "popularity", "tail", True),
]


def load_report(run: str, split: str):
    """Load the summary report evaluate.py wrote for one run and split.

    Parameters
    ----------
    run : str
        A results name without extension, e.g. ``"s1-v1-n60_llama3.1-8b"``
        (see ``SYSTEMS``).
    split : str
        ``"test"`` or ``"dev"``.

    Returns
    -------
    dict or None
        The summary dict, or None if that report does not exist yet (the
        system is then shown as "-" in every row).
    """
    path = REPORTS_DIR / run / f"eval_{run}_{split}.json"
    return json.loads(path.read_text()) if path.exists() else None


def group(report, mode: str, field, value, kg_only: bool = False):
    """Pick the aggregate metrics of one group out of a report.

    Parameters
    ----------
    report : dict or None
        A summary dict from ``load_report``.
    mode : str
        ``"strict"`` or ``"lenient"`` (which scoring to read).
    field : str or None
        The grouping field (``"source"``, ``"hops"``, ``"answer_type"``,
        ``"popularity"``), or None for the overall numbers.
    value : str or None
        The group within that field, e.g. ``"2"`` for 2-hop questions.
    kg_only : bool, optional
        If True, read the group from the KG-questions-only tables.

    Returns
    -------
    dict or None
        The metrics of that group (``n``, ``score``, ``abstain_rate``, ...),
        or None if unavailable: there is no report, or the report was written
        before ``kg_only`` existed (re-run evaluate.py to fix that).

    Notes
    -----
    The chained ``.get(..., {})`` calls return None instead of raising a
    KeyError when a level is missing.
    """
    if report is None:
        return None
    t = report[mode]
    if field is None:
        return t["overall"]
    if kg_only:
        t = t.get("kg_only", {})
    return t.get(field, {}).get(value)


def cell(report, mode: str, field, value, key: str, kg_only: bool = False) -> str:
    """Format one metric of one group as a table cell.

    Parameters
    ----------
    report, mode, field, value, kg_only
        As in ``group``.
    key : str
        Which metric to show, e.g. ``"score"`` or ``"abstain_rate"``.

    Returns
    -------
    str
        The metric with 3 decimals, or ``"-"`` if it is unavailable.
    """
    t = group(report, mode, field, value, kg_only)
    return "-" if not t or key not in t else f"{t[key]:.3f}"


def main():
    """Parse the arguments and print the two comparison tables.

    Returns
    -------
    None

    Notes
    -----
    Command-line arguments: ``--split`` (default test) and ``--mode``
    (default strict). The first table has one row per entry in ``ROWS`` and
    one column per system; a "-- KG questions only --" line is printed before
    the first KG-only row. The second table always uses lenient scoring and
    shows the abstain and wrong rates overall.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--mode", default="strict", choices=["strict", "lenient"])
    args = ap.parse_args()

    # One (column title, report) pair per system; the column width fits the longest title.
    reports = [(name, load_report(run, args.split)) for name, run in SYSTEMS]
    width = max(len(n) for n, _ in reports) + 2
    print(f"Score ({args.mode}), split={args.split}\n")
    print(f"  {'':28}" + "".join(f"{n:>{width}}" for n, _ in reports))
    shown_header = False
    for label, field, value, kg_only in ROWS:
        if kg_only and not shown_header:
            print("  -- KG questions only --")
            shown_header = True
        # n (number of questions in the row) is taken from the first system
        # that has a report; all systems are scored on the same questions.
        n = next(((group(r, args.mode, field, value, kg_only) or {}).get("n", 0)
                  for _, r in reports if r), 0)
        print(f"  {label + f' (n={n})':28}" +
              "".join(f"{cell(r, args.mode, field, value, 'score', kg_only):>{width}}"
                      for _, r in reports))
    # Second table: how often each system abstains vs answers wrongly.
    print("\nOverall behaviour (lenient)\n")
    print(f"  {'':28}" + "".join(f"{n:>{width}}" for n, _ in reports))
    for label, key in (("abstained", "abstain_rate"), ("wrong (hallucinated)", "wrong_rate")):
        print(f"  {label:28}" +
              "".join(f"{cell(r, 'lenient', None, None, key):>{width}}" for _, r in reports))


if __name__ == "__main__":
    main()
