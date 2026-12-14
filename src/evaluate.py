"""Score a system's answers against the gold answers, and summarise by group.

Usage
-----
    python src/evaluate.py results/b0-v2_llama3.1-8b/b0-v2_llama3.1-8b.jsonl [--split test|dev|all] [--show-errors N]

Input
    A results file written by run_b0.py / run_b1.py / run_s1.py (one JSON line
    per question with at least "id" and "raw", the model's raw answer), and
    the benchmark eval/qa.jsonl (gold answers and question metadata).
Output (one folder per run, named after the results file)
    results/<run>/<run>.<split>.scored.jsonl   per-question scores (for error analysis)
    reports/<run>/eval_<run>_<split>.json      summary tables (read by compare.py
                                               and bootstrap.py)

The same code scores every system, so B0, B1 and S1 are measured identically.

How one answer is scored
------------------------
1. Parse (``parse_answer``): split the raw text into answer items
   ("Words of Radiance; The Way of Kings" -> two items), strip bullets and
   "Answer:", and detect "I don't know" (an abstention).
2. Match (``matches``): compare each item with the gold label and aliases,
   after ``normalize`` on both sides (lowercase, no accents, no "The ", ...).
   Strict = equal after normalising. Lenient also accepts a gold name inside
   a longer answer, or a first name alone.
3. Score (``score_question``):
   - single-answer question: 1 if the FIRST item matches, else 0;
   - set question: F1 of precision and recall.

   Real example (kg-065, S1): "In which book(s) were the parents of Shallan
   Davar first introduced?". Gold: [Words of Radiance]. Answer: "Words of
   Radiance; The Way of Kings". 1 of 2 items is right (precision 0.5) and
   1 of 1 gold is found (recall 1.0), so F1 = 0.667.
4. Classify: an answer is "abstained" (said unknown), "wrong" (answered, but
   nothing correct, i.e. a hallucination), or at least partly right.

Every question is scored twice, strict and lenient; both are reported.

Context metrics (only for B1 and S1, which save their context)
--------------------------------------------------------------
``context_metrics`` asks where a failure came from: was the gold answer in
the retrieved context at all (if not, a retrieval error), or was it there and
the model still missed it (a reader error)? It also asks whether the model's
answer appears in the context (if not, the answer is "unsupported"). For S1,
``evidence_recall`` checks how many of the gold evidence triples were
retrieved.

Summary tables
--------------
``evaluate`` averages the per-question rows (``aggregate``) overall and per
group (source, hops, answer_type, popularity, template), plus a ``kg_only``
copy of the groups computed on KG questions only.
"""
import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

# Project folders and files (paths are built from this file's location, so
# the script works from any working directory).
ROOT = Path(__file__).resolve().parent.parent
QA_PATH = ROOT / "eval" / "qa.jsonl"
REPORTS_DIR = ROOT / "reports"

# Answers that mean "I don't know". They count as wrong (score 0) but are
# reported separately as abstentions, not as hallucinations.
# (Already normalized: "I don't know" becomes "i don t know".)
ABSTAIN = {"unknown", "i don t know", "i do not know", "not known", "none",
           "no answer", "not mentioned", "not specified", "cannot determine"}
# Sentences that also mean "I don't know" when the model ignores the requested
# format, e.g. "I'm not familiar with a character named Holmes in the Cosmere."
ABSTAIN_PATTERNS = re.compile(
    r"\b(not familiar with|no information|not aware of|don t have (any )?information"
    r"|do not have (any )?information|i m not sure|i am not sure|cannot find|can t find"
    r"|no record of|not enough information)\b")

# Breakdowns reported in the summary tables, in this order.
GROUP_FIELDS = ["source", "hops", "answer_type", "popularity", "template"]


def normalize(text: str) -> str:
    """Normalize an answer so equivalent spellings compare equal.

    Parameters
    ----------
    text : str
        An answer string, predicted or gold.

    Returns
    -------
    str
        The text lowercased, with accents removed, bracketed parts removed,
        a series prefix removed ("Mistborn: ..."), punctuation turned into
        spaces, whitespace collapsed, and a leading article (the/a/an)
        removed.

    Notes
    -----
    Applied to BOTH sides before comparing, so "The Way of Kings" and "way of
    kings" match, and so do "Trell (Taldain)" and "Trell". The order of the
    steps matters: brackets and the series prefix are removed before
    punctuation becomes spaces, and the article is removed last, once the
    text is clean.
    """
    # Remove accents (NFKD splits "é" into "e" + accent mark) and lowercase.
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    # Curly apostrophes -> straight, so "Dalinar’s" and "Dalinar's" agree.
    t = t.replace("’", "'").replace("‘", "'")
    # "(...)" disambiguation and the book-series prefix.
    t = re.sub(r"\(.*?\)", " ", t)
    t = re.sub(r"^\s*(mistborn|the stormlight archive)\s*:\s*", "", t)
    # Punctuation -> spaces, collapse spaces, drop a leading article.
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(the|a|an) ", "", t)
    return t


def parse_answer(raw: str, answer_type: str) -> tuple:
    """Split a raw model answer into answer items and detect abstentions.

    Parameters
    ----------
    raw : str
        The model's raw answer text.
    answer_type : str
        ``"single"`` or ``"set"`` (from the question).

    Returns
    -------
    tuple of (list of str, bool)
        ``(items, abstained)``: the answer items in the order given, and True
        if the model said it does not know (then ``items`` is empty).

    Notes
    -----
    The prompt asks for answers separated by ' ; '. The parser also accepts
    one answer per line, and strips bullets, numbering and an "Answer:"
    prefix. Only for set questions, and only when no ';' or newline is used,
    it also splits on commas and " and ", because small models often ignore
    the requested separator.

    An answer counts as an abstention if every item is "unknown"-like
    (``ABSTAIN``) or a refusal sentence (``ABSTAIN_PATTERNS``). If only SOME
    items are like that ("Roshar; unknown"), those items are dropped and the
    rest is the answer, so a stray "unknown" does not lower the precision of
    a list answer.

    Parsing happens here, not in the runners, so it can be improved without
    asking the model again.
    """
    # Drop a leading "Answer:" or "Final answer:" (any case).
    text = re.sub(r"^\s*(final\s+)?answer\s*:\s*", "", raw.strip(), flags=re.I)
    # Choose the separator: ';' or newlines if present, otherwise commas and
    # "and" for set questions, otherwise the whole text is one item.
    if ";" in text or "\n" in text:
        parts = re.split(r"[;\n]", text)
    elif answer_type == "set":
        parts = re.split(r",|\band\b", text)
    else:
        parts = [text]
    # Clean each part: remove a bullet ("-", "*", "•") or a number ("1.", "2)"),
    # then surrounding spaces and full stops. Empty parts are skipped.
    items = []
    for p in parts:
        p = re.sub(r"^\s*([-*•]|\d+[.)])\s*", "", p).strip().strip(".").strip()
        if p:
            items.append(p)
    # Keep the real answers; if none is left, the whole answer is an abstention.
    answers = [i for i in items if not is_abstention(i)]
    return answers, not answers


def is_abstention(item: str) -> bool:
    """Decide whether one answer item means "I don't know".

    Parameters
    ----------
    item : str
        One parsed answer item.

    Returns
    -------
    bool
        True if, once normalized, the item is a phrase from ``ABSTAIN``,
        starts with "unknown", or contains a refusal from ``ABSTAIN_PATTERNS``.
    """
    n = normalize(item)
    return n in ABSTAIN or n.startswith("unknown") or bool(ABSTAIN_PATTERNS.search(n))


def surface_forms(gold: dict) -> set:
    """Return every normalized spelling that counts as one gold answer.

    Parameters
    ----------
    gold : dict
        One gold answer, ``{"uri", "label", "aliases"}``.

    Returns
    -------
    set of str
        The normalized label and aliases, without empty strings.
    """
    return {normalize(s) for s in [gold["label"], *gold.get("aliases", [])] if normalize(s)}


def matches(pred: str, gold: dict, lenient: bool) -> bool:
    """Decide whether one predicted item counts as one gold answer.

    Parameters
    ----------
    pred : str
        One predicted answer item.
    gold : dict
        One gold answer, ``{"uri", "label", "aliases"}``.
    lenient : bool
        False for strict matching, True for lenient matching.

    Returns
    -------
    bool
        True if the prediction counts as this gold answer.

    Notes
    -----
    Strict: the normalized prediction equals the label or an alias.

    Lenient also accepts:

    (a) a longer prediction that contains a gold form as whole words
        ("Roshar, the planet" -> Roshar);
    (b) a person's first name alone ("Shallan" -> "Shallan Davar"), only when
        it is the FIRST word of a multi-word gold name and has at least 4
        letters. Family names ("Kholin") are NOT accepted, because they would
        match several characters.

    Results are always reported under both strict and lenient matching.
    """
    p = normalize(pred)
    if not p:
        return False
    forms = surface_forms(gold)
    if p in forms:
        return True
    if not lenient:
        return False
    for f in forms:
        # (a) f appears in p as whole words: preceded by start-or-space and
        # followed by space-or-end, so "roshar" does not match "rosharan".
        if re.search(rf"(^| ){re.escape(f)}( |$)", p):
            return True
        # (b) p is the first word of a multi-word gold name, 4+ letters.
        words = f.split()
        if len(words) > 1 and p == words[0] and len(p) >= 4:
            return True
    return False


def score_question(question: dict, raw: str, lenient: bool) -> dict:
    """Score one raw answer against one question's gold answers.

    Parameters
    ----------
    question : dict
        One question record from eval/qa.jsonl.
    raw : str
        The system's raw answer.
    lenient : bool
        Matching mode (see ``matches``).

    Returns
    -------
    dict
        ``score`` (the main metric, 0..1), ``precision``, ``recall``, ``hit``
        (at least one gold answer found), ``abstained``, ``wrong`` (answered,
        but nothing correct), and ``parsed`` (the predicted items).

    Notes
    -----
    Single-answer questions: only the FIRST predicted item counts, so listing
    several guesses is not rewarded (score = exact match, 0 or 1).

    Set questions: each prediction can match at most one gold answer, and each
    gold answer at most one prediction (greedy one-to-one), so repeating a
    right answer does not count twice. Then the score is the F1 of precision
    (right items / items given) and recall (gold found / gold total).

    An abstention scores 0 but is counted as "abstained", not "wrong".
    """
    items, abstained = parse_answer(raw, question["answer_type"])
    gold = question["answers"]
    if abstained:
        return {"score": 0.0, "precision": 0.0, "recall": 0.0, "hit": False,
                "abstained": True, "wrong": False, "parsed": []}
    if question["answer_type"] == "single":
        ok = any(matches(items[0], g, lenient) for g in gold)
        s = 1.0 if ok else 0.0
        return {"score": s, "precision": s, "recall": s, "hit": ok,
                "abstained": False, "wrong": not ok, "parsed": items}
    # Set question: greedy one-to-one matching. "used" holds the indexes of
    # gold answers already claimed; tp counts the true positives.
    used, tp = set(), 0
    for it in items:
        for gi, g in enumerate(gold):
            if gi not in used and matches(it, g, lenient):
                used.add(gi)
                tp += 1
                break
    prec = tp / len(items)
    rec = tp / len(gold)
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return {"score": f1, "precision": prec, "recall": rec, "hit": tp > 0,
            "abstained": False, "wrong": tp == 0, "parsed": items}


def aggregate(rows: list) -> dict:
    """Average per-question scores into one summary row.

    Parameters
    ----------
    rows : list of dict
        Per-question score dicts from ``score_question``.

    Returns
    -------
    dict
        ``n`` and the means ``score``, ``hit_rate``, ``abstain_rate`` and
        ``wrong_rate`` (fractions 0..1, rounded to 3 decimals). Only ``n``
        (0) when ``rows`` is empty.

    Notes
    -----
    ``wrong_rate`` (answered, but no correct item) is the hallucination
    measure: the model gave an answer instead of saying "unknown", and the
    answer was false. Booleans are averaged as 1/0 via ``float``.
    """
    n = len(rows)
    if n == 0:
        return {"n": 0}
    mean = lambda k: round(sum(float(r[k]) for r in rows) / n, 3)
    return {"n": n, "score": mean("score"), "hit_rate": mean("hit"),
            "abstain_rate": mean("abstained"), "wrong_rate": mean("wrong")}


def contains(text_norm: str, phrase: str) -> bool:
    """Check whether a phrase occurs in a normalized text as whole words.

    Parameters
    ----------
    text_norm : str
        An already normalized text (e.g. a retrieved context).
    phrase : str
        Any string; it is normalized here.

    Returns
    -------
    bool
        True if the normalized phrase occurs in ``text_norm`` as whole words.
        False for an empty phrase.
    """
    p = normalize(phrase)
    return bool(p) and re.search(rf"(^| ){re.escape(p)}( |$)", text_norm) is not None


def relevant_entities(question: dict) -> set:
    """Return the entities whose retrieval helps answer a question.

    Parameters
    ----------
    question : dict
        One question record.

    Returns
    -------
    set of str
        The question's topic entities plus every node on the gold evidence
        path, EXCEPT the answers themselves. For "On which world is the
        organization that X belongs to based?" these are X and X's
        organization.

    Notes
    -----
    For text-only questions this is just the topic, whose description holds
    the evidence sentence. Answers are excluded because retrieving a document
    ABOUT the answer (e.g. the planet Roshar) does not say that it is the
    answer.
    """
    answers = {a["uri"] for a in question["answers"] if a["uri"]}
    nodes = set(question["topic"])
    for s, _, o in question.get("evidence", []):
        nodes.update((s, o))
    return nodes - answers


def context_metrics(question: dict, record: dict, lenient_row: dict) -> dict:
    """Diagnose one answer against the context the system retrieved.

    Parameters
    ----------
    question : dict
        One question record.
    record : dict
        The system's saved record. It must contain ``context`` (the text
        given to the model) and ``retrieved`` (entity URIs).
    lenient_row : dict
        ``score_question`` output with lenient matching for this question.

    Returns
    -------
    dict
        - ``retrieval_hit``: 1 if any relevant entity (``relevant_entities``)
          was retrieved, else 0.
        - ``answer_in_context``: share of gold answers whose label or an alias
          appears in the context (0..1). This is an upper bound: the reader
          cannot be expected to give an answer that is not in its context.
        - ``unsupported``: 1 if the model answered but NONE of its answer
          items appears in the context, i.e. it answered from memory or made
          it up despite the "use only the context" instruction.
        - ``reader_error``: 1 if the answer was wrong although a gold answer
          WAS in the context (the model failed).
        - ``retrieval_error``: 1 if the answer was wrong (or abstained) and no
          gold answer was in the context (retrieval failed).
        - ``evidence_recall``: see ``evidence_recall``; None when undefined.

    Notes
    -----
    Only computed for systems that retrieve (B1, S1); B0 has no context.
    Presence is checked with whole-word matching on normalized text.
    "Wrong" here means lenient score 0, so reader_error + retrieval_error is
    the share of failed questions.
    """
    ctx = normalize(record.get("context", ""))
    retrieved = set(record.get("retrieved", []))
    gold = question["answers"]
    # How many gold answers appear in the context under any of their names.
    found = sum(any(contains(ctx, f) for f in [g["label"], *g.get("aliases", [])]) for g in gold)
    in_ctx = found / len(gold)
    answered = not lenient_row["abstained"]
    unsupported = answered and not any(contains(ctx, it) for it in lenient_row["parsed"])
    failed = lenient_row["score"] == 0
    return {
        "retrieval_hit": int(bool(retrieved & relevant_entities(question))),
        "answer_in_context": round(in_ctx, 3),
        "unsupported": int(unsupported),
        "reader_error": int(failed and in_ctx > 0),
        "retrieval_error": int(failed and in_ctx == 0),
        "evidence_recall": evidence_recall(question, record),
    }


def evidence_recall(question: dict, record: dict):
    """Share of a question's gold evidence triples that the system retrieved.

    Parameters
    ----------
    question : dict
        One question record (its ``evidence`` field holds the gold triples).
    record : dict
        A saved system record.

    Returns
    -------
    float or None
        Share (0..1) of the gold triples found in ``record["triples"]``.
        None if the record has no ``triples`` (B0 and B1 do not save facts)
        or the question has no evidence (text-only questions).

    Notes
    -----
    Triples are compared as exact (s, p, o) URI tuples. S1 saves symmetric
    facts in both directions, so the gold triple's direction does not matter.
    """
    gold = question.get("evidence") or []
    if "triples" not in record or not gold:
        return None
    got = {tuple(t) for t in record["triples"]}
    return round(sum(tuple(t) in got for t in gold) / len(gold), 3)


def aggregate_context(rows: list) -> dict:
    """Average per-question context metrics into one summary row.

    Parameters
    ----------
    rows : list of dict
        ``context_metrics`` outputs.

    Returns
    -------
    dict
        ``n`` and the mean of each metric. ``evidence_recall`` is the mean
        over the rows where it is defined, or None if it never is.
    """
    n = len(rows)
    if n == 0:
        return {"n": 0}
    out = {"n": n, **{k: round(sum(r[k] for r in rows) / n, 3)
                      for k in ("retrieval_hit", "answer_in_context", "unsupported",
                                "reader_error", "retrieval_error")}}
    ev = [r["evidence_recall"] for r in rows if r.get("evidence_recall") is not None]
    out["evidence_recall"] = round(sum(ev) / len(ev), 3) if ev else None
    return out


def evaluate(results_path: Path, split: str) -> tuple:
    """Score every question of a split and build the summary tables.

    Parameters
    ----------
    results_path : pathlib.Path
        A results JSONL file (``{"id", "raw", ...}`` per line).
    split : str
        ``"dev"``, ``"test"`` or ``"all"``.

    Returns
    -------
    tuple of (dict, list of dict)
        ``(summary, scored)``. ``summary`` has the overall and per-group
        tables for strict and lenient matching, each with a ``kg_only`` copy
        of the groups computed on KG questions only, and, for systems that
        retrieve, a ``context`` table from ``context_metrics``. ``scored`` is
        the per-question list.

    Notes
    -----
    A question of the chosen split with no answer in the results file is
    scored as an empty answer and counted in ``missing``, so an unfinished run
    cannot look better than it is. If a question id appears twice in the
    results file, the last line wins.
    """
    # The gold questions of this split, and the system's answers by id.
    questions = [json.loads(l) for l in QA_PATH.read_text().splitlines() if l.strip()]
    if split != "all":
        questions = [q for q in questions if q["split"] == split]
    results = {}
    for line in results_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            results[r["id"]] = r

    # One row per question: metadata for grouping, then strict and lenient
    # scores, then the context diagnosis if the system saved a context.
    scored, missing = [], 0
    for q in questions:
        raw = results.get(q["id"], {}).get("raw")
        if raw is None:
            missing += 1
            raw = ""
        row = {"id": q["id"], "question": q["question"], "raw": raw,
               "gold": [g["label"] for g in q["answers"]],
               **{f: q[f] for f in GROUP_FIELDS}}
        for mode in ("strict", "lenient"):
            row[mode] = score_question(q, raw, lenient=(mode == "lenient"))
        rec = results.get(q["id"], {})
        if "context" in rec:
            row["context"] = context_metrics(q, rec, row["lenient"])
        scored.append(row)

    summary = {"results_file": str(results_path.relative_to(ROOT)), "split": split,
               "questions": len(questions), "missing": missing}
    for mode in ("strict", "lenient"):
        # Overall, then one sub-table per grouping field: group value -> averages.
        # Group values are stored as strings (hops 1 -> "1") so they are valid JSON keys.
        table = {"overall": aggregate([r[mode] for r in scored])}
        for field in GROUP_FIELDS:
            groups = defaultdict(list)
            for r in scored:
                groups[str(r[field])].append(r[mode])
            table[field] = {k: aggregate(v) for k, v in sorted(groups.items())}
        # the same groups restricted to KG questions: the text-only questions
        # are all 1-hop/single, so mixing them in would make the hop and
        # answer-type groups measure the answer's source, not the difficulty
        table["kg_only"] = {}
        for field in GROUP_FIELDS:
            if field == "source":
                continue
            groups = defaultdict(list)
            for r in scored:
                if r["source"] == "kg":
                    groups[str(r[field])].append(r[mode])
            table["kg_only"][field] = {k: aggregate(v) for k, v in sorted(groups.items())}
        summary[mode] = table
    # Context table, only when every row has a context (i.e. B1 or S1).
    if scored and all("context" in r for r in scored):
        table = {"overall": aggregate_context([r["context"] for r in scored])}
        for field in GROUP_FIELDS:
            groups = defaultdict(list)
            for r in scored:
                groups[str(r[field])].append(r["context"])
            table[field] = {k: aggregate_context(v) for k, v in sorted(groups.items())}
        summary["context"] = table
    return summary, scored


def print_summary(summary: dict) -> None:
    """Print the summary tables of one run.

    Parameters
    ----------
    summary : dict
        The summary returned by ``evaluate``.

    Returns
    -------
    None

    Notes
    -----
    One line overall and one per group, with the strict and lenient scores
    side by side, and the abstain and wrong rates (lenient). For systems that
    retrieve, six more columns: retrieval hit (ret), answer in context
    (inctx), unsupported answers (unsup), reader errors (rdErr), retrieval
    errors (rtErr) and evidence recall (evid; "-" when undefined, e.g. for
    B1). The ``kg_only`` groups are not printed; they are in the JSON.
    """
    print(f"{summary['results_file']}  split={summary['split']}  "
          f"questions={summary['questions']}  missing={summary['missing']}\n")
    has_ctx = "context" in summary
    # Column layouts: fmt for the score columns, cfmt for the context columns.
    fmt = "  {:<32} {:>4}  {:>7} {:>8}  {:>7} {:>6}"
    cfmt = "  {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}"
    head = fmt.format("group", "n", "strict", "lenient", "abstain", "wrong")
    if has_ctx:
        head += cfmt.format("ret", "inctx", "unsup", "rdErr", "rtErr", "evid")
    print(head)
    # Every row to print: ("overall", None), then (field, group value) pairs.
    keys = [("overall", None)] + [(f, k) for f in GROUP_FIELDS for k in summary["strict"][f]]
    for field, k in keys:
        # pick(table) fetches this row's entry from any of the three tables.
        pick = (lambda t: t["overall"]) if field == "overall" else (lambda t: t[field][k])
        s, l = pick(summary["strict"]), pick(summary["lenient"])
        name = "overall" if field == "overall" else f"{field}={k}"
        line = fmt.format(name, s["n"], f"{s['score']:.3f}", f"{l['score']:.3f}",
                          f"{l['abstain_rate']:.2f}", f"{l['wrong_rate']:.2f}")
        if has_ctx:
            c = pick(summary["context"])
            line += cfmt.format(*(f"{c[x]:.2f}" for x in ("retrieval_hit", "answer_in_context",
                                                          "unsupported", "reader_error",
                                                          "retrieval_error")),
                                "-" if c.get("evidence_recall") is None else f"{c['evidence_recall']:.2f}")
        print(line)


def main():
    """Score one results file, print the summary and write the output files.

    Returns
    -------
    None

    Notes
    -----
    Command-line arguments: the results file (required), ``--split`` (default
    test) and ``--show-errors N`` (also print the first N answers that are
    not fully right under lenient matching). The default split is "test",
    because results are reported on test; dev is for tuning. Writes
    results/<run>/<run>.<split>.scored.jsonl (next to the results file) and
    reports/<run>/eval_<run>_<split>.json, overwriting earlier versions.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--show-errors", type=int, default=0)
    args = ap.parse_args()

    path = Path(args.results).resolve()
    summary, scored = evaluate(path, args.split)
    print_summary(summary)

    # The run name is the results file name without ".jsonl".
    name = path.stem
    report_dir = REPORTS_DIR / name                 # one reports folder per run
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"eval_{name}_{args.split}.json").write_text(json.dumps(summary, indent=2))
    # the split is part of BOTH file names, so scoring dev never overwrites test
    (path.parent / f"{name}.{args.split}.scored.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in scored) + "\n")

    if args.show_errors:
        print("\nWrong or partial answers (lenient):")
        for r in [r for r in scored if r["lenient"]["score"] < 1][: args.show_errors]:
            print(f"  {r['id']} [{r['template']}] {r['question']}\n"
                  f"      gold: {r['gold']}\n      raw:  {r['raw']!r}")


if __name__ == "__main__":
    main()
