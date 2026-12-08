"""Usage:
    python src/compare.py [--split test|dev] [--mode strict|lenient]

Prints one table comparing every scored system side by side, from the summary
reports written by src/evaluate.py (reports/<run>/eval_<run>_<split>.json).
Run src/evaluate.py on each results file first.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"

# The final (frozen) run of each system that is compared. Prompt-tuning runs
# (e.g. b0-v1, b1 with other k) stay in results/ but are not listed here.
SYSTEMS = [
    ("B0 (no retrieval)", "b0-v2_llama3.1-8b"),
    ("B1 (BM25 text, k=10)", "b1-v1-k10_llama3.1-8b"),
]

# Rows of the table: (label, group field or None for overall, group value).
ROWS = [
    ("overall", None, None),
    ("KG questions", "source", "kg"),
    ("text-only questions", "source", "text"),
    ("1-hop", "hops", "1"),
    ("2-hop", "hops", "2"),
    ("single answer", "answer_type", "single"),
    ("set answer", "answer_type", "set"),
    ("popularity: head", "popularity", "head"),
    ("popularity: torso", "popularity", "torso"),
    ("popularity: tail", "popularity", "tail"),
]


# load_report(run, split)
# Input:  run - a results file name without extension (see SYSTEMS);
#         split - "test" or "dev".
# Output: the summary dict saved by evaluate.py, or None if that report does
#         not exist yet (the system is then shown as "-").
def load_report(run: str, split: str):
    path = REPORTS_DIR / run / f"eval_{run}_{split}.json"
    return json.loads(path.read_text()) if path.exists() else None


# cell(report, mode, field, value, key)
# Input:  report - a summary dict (or None); mode - "strict"/"lenient";
#         field/value - the group (None for overall); key - which metric.
# Output: str - the metric formatted with 3 decimals, or "-" if unavailable.
def cell(report, mode: str, field, value, key: str) -> str:
    if report is None:
        return "-"
    t = report[mode]["overall"] if field is None else report[mode][field].get(value)
    return "-" if not t or key not in t else f"{t[key]:.3f}"


# main()
# Input:  command-line arguments --split (default test) and --mode (default strict).
# Output: none; prints a score table (one column per system) and a second
#         table with the abstain and wrong rates of every system, overall.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--mode", default="strict", choices=["strict", "lenient"])
    args = ap.parse_args()

    reports = [(name, load_report(run, args.split)) for name, run in SYSTEMS]
    width = max(len(n) for n, _ in reports) + 2
    print(f"Score ({args.mode}), split={args.split}\n")
    print(f"  {'':28}" + "".join(f"{n:>{width}}" for n, _ in reports))
    for label, field, value in ROWS:
        n = next((r[args.mode]["overall"]["n"] if field is None else
                  r[args.mode][field].get(value, {}).get("n", 0)) for _, r in reports if r)
        print(f"  {label + f' (n={n})':28}" +
              "".join(f"{cell(r, args.mode, field, value, 'score'):>{width}}" for _, r in reports))
    print("\nOverall behaviour (lenient)\n")
    print(f"  {'':28}" + "".join(f"{n:>{width}}" for n, _ in reports))
    for label, key in (("abstained", "abstain_rate"), ("wrong (hallucinated)", "wrong_rate")):
        print(f"  {label:28}" +
              "".join(f"{cell(r, 'lenient', None, None, key):>{width}}" for _, r in reports))


if __name__ == "__main__":
    main()
