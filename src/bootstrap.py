"""Usage:
    python src/bootstrap.py [--split test|dev] [--mode strict|lenient] [--b 10000] [--seed 0]

Uncertainty analysis of the system comparison by bootstrap resampling of the
questions. Works only from the per-question scores already saved by
src/evaluate.py (results/<run>/<run>.<split>.scored.jsonl), so it needs no new
LLM runs.

Three analyses:
  1. a 95% confidence interval for the score of every system in every row of
     the comparison table (same rows as src/compare.py);
  2. paired comparisons between systems (S1 vs B1, ...): the same resampled
     questions are used for both systems, giving a CI for the difference and a
     two-sided bootstrap p-value;
  3. within-system contrasts between difficulty groups (1-hop vs 2-hop, ...),
     on KG questions only, with each group resampled on its own.

Writes reports/bootstrap/bootstrap_<split>_<mode>.json and prints the tables.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare import ROWS, SYSTEMS

# Project folders (built from this file's location, so the script works from
# any working directory).
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "reports" / "bootstrap"

# Paired system comparisons: (label, system A, system B); the difference is
# A - B. Names are the labels of compare.SYSTEMS.
PAIRS = [
    ("S1 - B1", "S1 (KG, n=60)", "B1 (BM25 text, k=10)"),
    ("S1 - B0", "S1 (KG, n=60)", "B0 (no retrieval)"),
    ("B1 - B0", "B1 (BM25 text, k=10)", "B0 (no retrieval)"),
    ("S1 gold - S1", "S1 gold-linked", "S1 (KG, n=60)"),
]

# Groups smaller than this are flagged ("!") in the printed tables and
# marked "small": true in the JSON. With so few questions, and scores that are
# often all 0 or all 1, the bootstrap interval collapses to zero width, which
# is false certainty, not evidence; such rows must not support claims.
MIN_N = 10

# Within-system contrasts between two difficulty groups of KG questions:
# (label, field, value A, value B); the difference is A - B.
CONTRASTS = [
    ("1-hop - 2-hop", "hops", "1", "2"),
    ("single - set", "answer_type", "single", "set"),
    ("head - tail", "popularity", "head", "tail"),
    ("head - torso", "popularity", "head", "torso"),
]


# load_scores(run, split, mode)
# Input:  run - a run name (see compare.SYSTEMS); split - "test"/"dev";
#         mode - "strict"/"lenient".
# Output: dict question id -> scored record, with the chosen mode's score
#         copied to record["s"] for convenience.
# Notes:  raises FileNotFoundError if evaluate.py has not been run on that
#         run and split yet.
def load_scores(run: str, split: str, mode: str) -> dict:
    path = RESULTS_DIR / run / f"{run}.{split}.scored.jsonl"
    recs = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        r["s"] = r[mode]["score"]
        recs[r["id"]] = r
    return recs


# in_row(rec, field, value, kg_only)
# Input:  rec - a scored record; field/value - a group as in compare.ROWS
#         (field None means every question); kg_only - keep KG questions only.
# Output: bool - whether the question belongs to that row.
# Notes:  values are compared as strings because hops is stored as an int.
def in_row(rec: dict, field, value, kg_only: bool) -> bool:
    if kg_only and rec["source"] != "kg":
        return False
    return field is None or str(rec.get(field)) == value


# boot_means(scores, idx)
# Input:  scores - array (systems x questions) or (questions,);
#         idx - array (B x n) of resampled question positions.
# Output: array of B bootstrap means (per system if 2-D: systems x B).
def boot_means(scores: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return scores[..., idx].mean(axis=-1)


# ci(samples)
# Input:  samples - 1-D array of bootstrap statistics.
# Output: (low, high) - the 95% percentile interval.
def ci(samples: np.ndarray) -> tuple:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


# p_value(diffs)
# Input:  diffs - 1-D array of bootstrap differences (A - B).
# Output: float - two-sided bootstrap p-value for "no difference": twice the
#         share of resamples on the far side of zero, capped at 1.
# Notes:  resolution is 1/B; a 0 means "< 1/B", reported as such.
def p_value(diffs: np.ndarray) -> float:
    return float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))


# fmt_p(p, b)
# Input:  p - a p-value; b - number of resamples.
# Output: str - the p-value with 4 decimals, or "<1/B" form when it is 0.
def fmt_p(p: float, b: int) -> str:
    return f"<{1 / b:.4f}" if p == 0 else f"{p:.4f}"


# main()
# Input:  command-line arguments --split (default test), --mode (default
#         strict), --b (resamples, default 10000), --seed (default 0).
# Output: none; prints the three tables and writes the JSON report.
# Notes:  the seed is fixed so the numbers in the paper are reproducible.
#         All systems must have scored the same questions (checked).
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--mode", default="strict", choices=["strict", "lenient"])
    ap.add_argument("--b", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    names = [n for n, _ in SYSTEMS]
    data = {n: load_scores(run, args.split, args.mode) for n, run in SYSTEMS}
    ids = sorted(data[names[0]])
    for n in names:
        assert sorted(data[n]) == ids, f"{n} scored a different set of questions"
    meta = [data[names[0]][i] for i in ids]                 # group fields
    scores = np.array([[data[n][i]["s"] for i in ids] for n in names])
    out = {"split": args.split, "mode": args.mode, "B": args.b, "seed": args.seed,
           "rows": [], "pairs": [], "contrasts": []}

    # 1 + 2: per-row CIs and paired differences. One set of resampled
    # question positions per row, shared by all systems (that is what makes
    # the comparison paired).
    print(f"95% bootstrap CIs, score ({args.mode}), split={args.split}, B={args.b}\n")
    for label, field, value, kg_only in ROWS:
        pos = np.array([k for k, r in enumerate(meta) if in_row(r, field, value, kg_only)])
        idx = pos[rng.integers(0, len(pos), size=(args.b, len(pos)))]
        means = boot_means(scores, idx)                     # systems x B
        row = {"row": label, "kg_only": kg_only, "n": len(pos), "small": len(pos) < MIN_N,
               "systems": {}, "pairs": {}}
        cells = []
        for s, n in enumerate(names):
            lo, hi = ci(means[s])
            m = float(scores[s, pos].mean())
            row["systems"][n] = {"score": m, "ci": [lo, hi]}
            cells.append(f"{m:.3f} [{lo:.2f},{hi:.2f}]")
        for plabel, a, b in PAIRS:
            d = means[names.index(a)] - means[names.index(b)]
            lo, hi = ci(d)
            obs = float(scores[names.index(a), pos].mean() - scores[names.index(b), pos].mean())
            row["pairs"][plabel] = {"diff": obs, "ci": [lo, hi], "p": p_value(d)}
        out["rows"].append(row)
        tag = ("! " if row["small"] else "") + ("KG " if kg_only else "")
        print(f"  {tag + label + f' (n={len(pos)})':30}" + "  ".join(f"{c:>20}" for c in cells))
    print("  columns: " + " | ".join(names))

    print(f"\nPaired differences (A - B), 95% CI and two-sided p\n")
    print(f"  {'':30}" + "".join(f"{p:>32}" for p, _, _ in PAIRS))
    for row in out["rows"]:
        tag = ("! " if row["small"] else "") + ("KG " if row["kg_only"] else "")
        n_q = row["n"]
        print(f"  {tag + row['row'] + f' (n={n_q})':30}" + "".join(
            f"{v['diff']:+.3f} [{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}] p={fmt_p(v['p'], args.b):>7}"
            .rjust(32) for v in row["pairs"].values()))

    # 3: within-system contrasts. The two groups are disjoint sets of
    # questions, so each is resampled independently (unpaired).
    print(f"\nWithin-system contrasts on KG questions (A - B), 95% CI and p\n")
    print(f"  {'':22}" + "".join(f"{n:>34}" for n in names))
    for label, field, va, vb in CONTRASTS:
        pa = np.array([k for k, r in enumerate(meta) if in_row(r, field, va, True)])
        pb = np.array([k for k, r in enumerate(meta) if in_row(r, field, vb, True)])
        ia = pa[rng.integers(0, len(pa), size=(args.b, len(pa)))]
        ib = pb[rng.integers(0, len(pb), size=(args.b, len(pb)))]
        d_all = boot_means(scores, ia) - boot_means(scores, ib)
        small = min(len(pa), len(pb)) < MIN_N
        entry = {"contrast": label, "n_a": len(pa), "n_b": len(pb), "small": small,
                 "systems": {}}
        cells = []
        for s, n in enumerate(names):
            obs = float(scores[s, pa].mean() - scores[s, pb].mean())
            lo, hi = ci(d_all[s])
            p = p_value(d_all[s])
            entry["systems"][n] = {"diff": obs, "ci": [lo, hi], "p": p}
            cells.append(f"{obs:+.3f} [{lo:+.2f},{hi:+.2f}] p={fmt_p(p, args.b)}")
        out["contrasts"].append(entry)
        print(f"  {('! ' if small else '') + label + f' ({len(pa)}/{len(pb)})':22}" + "".join(f"{c:>34}" for c in cells))

    print(f"\n  ! = a group has fewer than {MIN_N} questions: interval not reliable")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"bootstrap_{args.split}_{args.mode}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
