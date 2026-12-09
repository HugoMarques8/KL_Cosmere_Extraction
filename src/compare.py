"""Usage:
    python src/compare.py [--split test|dev] [--mode strict|lenient]

Prints one table comparing every scored system side by side, from the summary
reports written by src/evaluate.py (reports/<run>/eval_<run>_<split>.json).
Run src/evaluate.py on each results file first.
"""
import argparse
import json
from pathlib import Path

# Project folders and files (paths are built from this file's location, so
# the script works from any working directory).
ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"

# The final (frozen) run of each system that is compared. Prompt-tuning runs
# (e.g. b0-v1, b1 with other k) stay in results/ but are not listed here.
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


# load_report(run, split)
# Input:  run - a results file name without extension (see SYSTEMS);
#         split - "test" or "dev".
# Output: the summary dict saved by evaluate.py, or None if that report does
#         not exist yet (the system is then shown as "-").
def load_report(run: str, split: str):
    path = REPORTS_DIR / run / f"eval_{run}_{split}.json"
    return json.loads(path.read_text()) if path.exists() else None


# group(report, mode, field, value, kg_only)
# Input:  report - a summary dict (or None); mode - "strict"/"lenient";
#         field/value - the group (None for overall); kg_only - take the group
#         from the KG-questions-only tables.
# Output: the aggregate dict of that group, or None if unavailable (no report,
#         or a report written before "kg_only" existed: re-run evaluate.py).
def group(report, mode: str, field, value, kg_only: bool = False):
    if report is None:
        return None
    t = report[mode]
    if field is None:
        return t["overall"]
    if kg_only:
        t = t.get("kg_only", {})
    return t.get(field, {}).get(value)


# cell(report, mode, field, value, key, kg_only)
# Input:  as group(), plus key - which metric.
# Output: str - the metric formatted with 3 decimals, or "-" if unavailable.
def cell(report, mode: str, field, value, key: str, kg_only: bool = False) -> str:
    t = group(report, mode, field, value, kg_only)
    return "-" if not t or key not in t else f"{t[key]:.3f}"


# main()
# Input:  command-line arguments --split (default test) and --mode (default strict).
# Output: none; prints a score table (one column per system; the hop, answer
#         type and popularity rows on KG questions only, see ROWS) and a
#         second table with the abstain and wrong rates of every system, overall.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--mode", default="strict", choices=["strict", "lenient"])
    args = ap.parse_args()

    reports = [(name, load_report(run, args.split)) for name, run in SYSTEMS]
    width = max(len(n) for n, _ in reports) + 2
    print(f"Score ({args.mode}), split={args.split}\n")
    print(f"  {'':28}" + "".join(f"{n:>{width}}" for n, _ in reports))
    shown_header = False
    for label, field, value, kg_only in ROWS:
        if kg_only and not shown_header:
            print("  -- KG questions only --")
            shown_header = True
        n = next(((group(r, args.mode, field, value, kg_only) or {}).get("n", 0)
                  for _, r in reports if r), 0)
        print(f"  {label + f' (n={n})':28}" +
              "".join(f"{cell(r, args.mode, field, value, 'score', kg_only):>{width}}"
                      for _, r in reports))
    print("\nOverall behaviour (lenient)\n")
    print(f"  {'':28}" + "".join(f"{n:>{width}}" for n, _ in reports))
    for label, key in (("abstained", "abstain_rate"), ("wrong (hallucinated)", "wrong_rate")):
        print(f"  {label:28}" +
              "".join(f"{cell(r, 'lenient', None, None, key):>{width}}" for _, r in reports))


if __name__ == "__main__":
    main()
