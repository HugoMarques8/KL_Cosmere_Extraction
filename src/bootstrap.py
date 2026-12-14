"""Uncertainty analysis of the system comparison, by bootstrap resampling of the questions.

Usage
-----
    python src/bootstrap.py [--split test|dev] [--mode strict|lenient] [--b 10000] [--seed 0]

Input
    The per-question scores already saved by src/evaluate.py
    (results/<run>/<run>.<split>.scored.jsonl) for every system in
    ``compare.SYSTEMS``. No new LLM runs are needed.
Output
    reports/bootstrap/bootstrap_<split>_<mode>.json, and three printed tables.

The idea of the bootstrap
-------------------------
The test split has only 95 questions. With another 95 questions drawn the
same way, the scores would come out a bit different. The bootstrap estimates
how much, using only the questions we have:

1. Draw 95 questions *with replacement* from the 95 (some appear twice, some
   not at all) and compute the mean score. That is one "resample".
2. Repeat B = 10,000 times, giving 10,000 plausible means.
3. The middle 95% of those means (from the 2.5th to the 97.5th percentile)
   is the 95% confidence interval (``ci``).

For a difference between two systems (e.g. S1 - B1), each resample uses the
SAME questions for both systems ("paired"), so question difficulty cancels
out. The p-value (``p_value``) asks how often the resampled difference falls
on the other side of zero. If S1 - B1 is above zero in every one of the 10,000
resamples, p < 0.0001.

The three analyses
------------------
1. A 95% confidence interval for the score of every system in every row of
   the comparison table (the same rows as src/compare.py).
2. Paired comparisons between systems (``PAIRS``: S1 vs B1, ...), giving a CI
   for the difference and a two-sided p-value.
3. Within-system contrasts between difficulty groups (``CONTRASTS``: 1-hop vs
   2-hop, ...), on KG questions only. The two groups are different questions,
   so each is resampled on its own (unpaired).

Limits
------
This only measures the uncertainty that comes from WHICH questions were
sampled. It does not cover a different reader model, different prompts, or
repeated LLM runs. Groups with fewer than ``MIN_N`` questions are flagged
and must not support claims.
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


def load_scores(run: str, split: str, mode: str) -> dict:
    """Load one run's per-question scores.

    Parameters
    ----------
    run : str
        A run name (see ``compare.SYSTEMS``).
    split : str
        ``"test"`` or ``"dev"``.
    mode : str
        ``"strict"`` or ``"lenient"``: which score to use.

    Returns
    -------
    dict of str -> dict
        Question id -> scored record, with the chosen mode's score copied to
        ``record["s"]`` for convenience.

    Raises
    ------
    FileNotFoundError
        If evaluate.py has not been run on that run and split yet.
    """
    path = RESULTS_DIR / run / f"{run}.{split}.scored.jsonl"
    recs = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        r["s"] = r[mode]["score"]
        recs[r["id"]] = r
    return recs


def in_row(rec: dict, field, value, kg_only: bool) -> bool:
    """Decide whether a question belongs to a row of the comparison table.

    Parameters
    ----------
    rec : dict
        A scored record (it has the group fields: source, hops, ...).
    field : str or None
        The grouping field, as in ``compare.ROWS``; None means every question.
    value : str or None
        The group value, e.g. ``"2"`` for 2-hop.
    kg_only : bool
        If True, keep KG questions only.

    Returns
    -------
    bool
        True if the question belongs to that row.

    Notes
    -----
    Values are compared as strings because hops is stored as an int (2) while
    the row value is the string "2".
    """
    if kg_only and rec["source"] != "kg":
        return False
    return field is None or str(rec.get(field)) == value


def boot_means(scores: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Compute the mean score of every resample.

    Parameters
    ----------
    scores : numpy.ndarray
        Either (systems x questions) or (questions,): the per-question scores.
    idx : numpy.ndarray
        (B x n) array of question positions; row b is resample b.

    Returns
    -------
    numpy.ndarray
        The B resample means: shape (systems x B) for 2-D ``scores``, or (B,)
        for 1-D.

    Notes
    -----
    ``scores[..., idx]`` uses numpy fancy indexing: it picks, for every
    system at once, the scores of the resampled questions, giving shape
    (systems x B x n). Averaging over the last axis gives one mean per
    resample. Using the same ``idx`` for all systems is what makes the
    comparison paired.
    """
    return scores[..., idx].mean(axis=-1)


def ci(samples: np.ndarray) -> tuple:
    """Return the 95% percentile interval of bootstrap statistics.

    Parameters
    ----------
    samples : numpy.ndarray
        1-D array of bootstrap statistics (means or differences).

    Returns
    -------
    tuple of (float, float)
        (low, high): the 2.5th and 97.5th percentiles.
    """
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def p_value(diffs: np.ndarray) -> float:
    """Two-sided bootstrap p-value for "no difference".

    Parameters
    ----------
    diffs : numpy.ndarray
        1-D array of bootstrap differences (A - B).

    Returns
    -------
    float
        Twice the share of resamples on the less common side of zero, capped
        at 1. For example, if 3% of the differences are <= 0 and 97% are
        >= 0, p = 2 x 0.03 = 0.06.

    Notes
    -----
    The resolution is 1/B: p = 0 means "below 1/B" (no resample crossed
    zero), and is printed that way by ``fmt_p``. Resamples exactly at 0 count
    on both sides, which makes the test conservative.
    """
    return float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))


def fmt_p(p: float, b: int) -> str:
    """Format a p-value for printing.

    Parameters
    ----------
    p : float
        A p-value from ``p_value``.
    b : int
        Number of resamples.

    Returns
    -------
    str
        The p-value with 4 decimals, or ``"<0.0001"`` (i.e. ``<1/B``) when it
        is 0, because 0 only means "smaller than the resolution".
    """
    return f"<{1 / b:.4f}" if p == 0 else f"{p:.4f}"


def main():
    """Run the three bootstrap analyses, print them, and write the JSON report.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the systems did not score the same set of questions (the paired
        comparison would be meaningless).
    FileNotFoundError
        From ``load_scores`` if a system has not been scored on the split.

    Notes
    -----
    Command-line arguments: ``--split`` (default test), ``--mode`` (default
    strict), ``--b`` (resamples, default 10000), ``--seed`` (default 0). The
    seed is fixed so the numbers in the paper are reproducible. One random
    generator is shared by every step, so changing the order of ``ROWS`` or
    ``CONTRASTS`` changes the exact resamples (but not the conclusions).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--mode", default="strict", choices=["strict", "lenient"])
    ap.add_argument("--b", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    # Load every system's scores and line them up in one matrix:
    # scores[system, question], with questions in sorted-id order.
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
        # pos: positions (in the scores matrix) of this row's questions.
        pos = np.array([k for k, r in enumerate(meta) if in_row(r, field, value, kg_only)])
        # idx: B resamples, each len(pos) positions drawn with replacement from pos.
        idx = pos[rng.integers(0, len(pos), size=(args.b, len(pos)))]
        means = boot_means(scores, idx)                     # systems x B
        row = {"row": label, "kg_only": kg_only, "n": len(pos), "small": len(pos) < MIN_N,
               "systems": {}, "pairs": {}}
        cells = []
        # Each system: the observed mean on the real questions, plus its CI.
        for s, n in enumerate(names):
            lo, hi = ci(means[s])
            m = float(scores[s, pos].mean())
            row["systems"][n] = {"score": m, "ci": [lo, hi]}
            cells.append(f"{m:.3f} [{lo:.2f},{hi:.2f}]")
        # Each pair: subtract the two systems' resample means resample by
        # resample (same questions), then CI and p-value of that difference.
        for plabel, a, b in PAIRS:
            d = means[names.index(a)] - means[names.index(b)]
            lo, hi = ci(d)
            obs = float(scores[names.index(a), pos].mean() - scores[names.index(b), pos].mean())
            row["pairs"][plabel] = {"diff": obs, "ci": [lo, hi], "p": p_value(d)}
        out["rows"].append(row)
        tag = ("! " if row["small"] else "") + ("KG " if kg_only else "")
        print(f"  {tag + label + f' (n={len(pos)})':30}" + "  ".join(f"{c:>20}" for c in cells))
    print("  columns: " + " | ".join(names))

    # Print the paired differences computed above, one row per table row.
    print("\nPaired differences (A - B), 95% CI and two-sided p\n")
    print(f"  {'':30}" + "".join(f"{p:>32}" for p, _, _ in PAIRS))
    for row in out["rows"]:
        tag = ("! " if row["small"] else "") + ("KG " if row["kg_only"] else "")
        n_q = row["n"]
        print(f"  {tag + row['row'] + f' (n={n_q})':30}" + "".join(
            f"{v['diff']:+.3f} [{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}] p={fmt_p(v['p'], args.b):>7}"
            .rjust(32) for v in row["pairs"].values()))

    # 3: within-system contrasts. The two groups are disjoint sets of
    # questions, so each is resampled independently (unpaired).
    print("\nWithin-system contrasts on KG questions (A - B), 95% CI and p\n")
    print(f"  {'':22}" + "".join(f"{n:>34}" for n in names))
    for label, field, va, vb in CONTRASTS:
        # Positions of group A and group B, each resampled on its own.
        pa = np.array([k for k, r in enumerate(meta) if in_row(r, field, va, True)])
        pb = np.array([k for k, r in enumerate(meta) if in_row(r, field, vb, True)])
        ia = pa[rng.integers(0, len(pa), size=(args.b, len(pa)))]
        ib = pb[rng.integers(0, len(pb), size=(args.b, len(pb)))]
        # Difference of group means, per system and per resample (systems x B).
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

    # Footnote for the "!" flag, then save everything as JSON.
    print(f"\n  ! = a group has fewer than {MIN_N} questions: interval not reliable")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"bootstrap_{args.split}_{args.mode}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
