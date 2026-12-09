"""Usage:
    python src/evaluate.py results/b0-v2_llama3.1-8b/b0-v2_llama3.1-8b.jsonl [--split test|dev|all] [--show-errors N]

Scores a results file (one JSON line per question with at least "id" and "raw")
against eval/qa.jsonl. The same code scores every system, so B0, B1 and S1 are
measured identically.

Writes (one folder per run, named after the results file):
    results/<run>/<run>.<split>.scored.jsonl   per-question scores (for error analysis)
    reports/<run>/eval_<run>_<split>.json      summary tables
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


# normalize(text)
# Input:  text - an answer string (predicted or gold).
# Output: str - lowercase, accents removed, bracketed parts removed, series
#         prefixes removed ("Mistborn: ..."), leading articles removed (the/a/an),
#         punctuation turned into spaces, whitespace collapsed.
# Notes:  applied to BOTH sides before comparing, so "The Way of Kings" and
#         "way of kings" match, and so do "Trell (Taldain)" and "Trell".
def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    t = t.replace("’", "'").replace("‘", "'")
    t = re.sub(r"\(.*?\)", " ", t)
    t = re.sub(r"^\s*(mistborn|the stormlight archive)\s*:\s*", "", t)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(the|a|an) ", "", t)
    return t


# parse_answer(raw, answer_type)
# Input:  raw - the model's raw answer text; answer_type - "single" or "set".
# Output: (items, abstained) - items is a list of answer strings in the order
#         given; abstained is True if the model said it does not know.
# Notes:  the prompt asks for answers separated by ' ; '. The parser also accepts
#         one answer per line, and strips bullets, numbering and an "Answer:"
#         prefix. Only for set questions, and only when no ';' or newline is
#         used, it also splits on commas and " and ", because small models often
#         ignore the requested separator. An answer counts as an abstention if
#         every item is "unknown"-like (ABSTAIN) or a refusal sentence
#         (ABSTAIN_PATTERNS). If only SOME items are like that ("Roshar; unknown"),
#         those items are dropped and the rest is the answer, so a stray
#         "unknown" does not lower the precision of a list answer.
#         Parsing happens here, not in the runners, so it can be improved
#         without asking the model again.
def parse_answer(raw: str, answer_type: str) -> tuple:
    text = re.sub(r"^\s*(final\s+)?answer\s*:\s*", "", raw.strip(), flags=re.I)
    if ";" in text or "\n" in text:
        parts = re.split(r"[;\n]", text)
    elif answer_type == "set":
        parts = re.split(r",|\band\b", text)
    else:
        parts = [text]
    items = []
    for p in parts:
        p = re.sub(r"^\s*([-*•]|\d+[.)])\s*", "", p).strip().strip(".").strip()
        if p:
            items.append(p)
    answers = [i for i in items if not is_abstention(i)]
    return answers, not answers


# is_abstention(item)
# Input:  item - one parsed answer item.
# Output: bool - True if the item means "I don't know" (exact phrase from
#         ABSTAIN, starts with "unknown", or matches ABSTAIN_PATTERNS).
def is_abstention(item: str) -> bool:
    n = normalize(item)
    return n in ABSTAIN or n.startswith("unknown") or bool(ABSTAIN_PATTERNS.search(n))


# surface_forms(gold)
# Input:  gold - one gold answer dict {"uri", "label", "aliases"}.
# Output: set of normalized strings that count as this answer (label + aliases).
def surface_forms(gold: dict) -> set:
    return {normalize(s) for s in [gold["label"], *gold.get("aliases", [])] if normalize(s)}


# matches(pred, gold, lenient)
# Input:  pred - one predicted answer string; gold - one gold answer dict;
#         lenient - False for strict matching, True for lenient matching.
# Output: bool - True if the prediction counts as this gold answer.
# Notes:  strict: the normalized prediction equals the label or an alias.
#         lenient also accepts:
#           (a) a longer prediction that contains a gold form as whole words
#               ("Roshar, the planet" -> Roshar);
#           (b) a person's first name alone ("Shallan" -> "Shallan Davar"),
#               only when it is the FIRST word of a multi-word gold name and has
#               at least 4 letters. Family names ("Kholin") are NOT accepted,
#               because they would match several characters.
#         Results are always reported under both strict and lenient matching.
def matches(pred: str, gold: dict, lenient: bool) -> bool:
    p = normalize(pred)
    if not p:
        return False
    forms = surface_forms(gold)
    if p in forms:
        return True
    if not lenient:
        return False
    for f in forms:
        if re.search(rf"(^| ){re.escape(f)}( |$)", p):
            return True
        words = f.split()
        if len(words) > 1 and p == words[0] and len(p) >= 4:
            return True
    return False


# score_question(question, raw, lenient)
# Input:  question - one question dict from eval/qa.jsonl;
#         raw - the system's raw answer; lenient - matching mode (see matches).
# Output: dict with "score" (the main metric, 0..1), "precision", "recall",
#         "hit" (at least one gold answer found), "abstained", "wrong"
#         (answered but nothing correct), and the parsed predictions.
# Notes:  single-answer questions: only the FIRST predicted item counts, so
#         listing several guesses is not rewarded (score = exact match 0/1).
#         Set questions: each prediction can match at most one gold answer
#         (greedy one-to-one), then score = F1 of precision and recall.
#         An abstention scores 0 but is counted as "abstained", not "wrong".
def score_question(question: dict, raw: str, lenient: bool) -> dict:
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


# aggregate(rows)
# Input:  rows - list of per-question score dicts (from score_question).
# Output: dict {"n", "score", "hit_rate", "abstain_rate", "wrong_rate"}, as
#         means over the rows (percentages as fractions 0..1).
# Notes:  "wrong_rate" (answered, but no correct item) is the hallucination
#         measure for B0: the model gave an answer instead of saying "unknown",
#         and the answer was false.
def aggregate(rows: list) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    mean = lambda k: round(sum(float(r[k]) for r in rows) / n, 3)
    return {"n": n, "score": mean("score"), "hit_rate": mean("hit"),
            "abstain_rate": mean("abstained"), "wrong_rate": mean("wrong")}


# contains(text_norm, phrase)
# Input:  text_norm - an already normalized text; phrase - any string.
# Output: bool - True if the normalized phrase occurs in text_norm as whole words.
def contains(text_norm: str, phrase: str) -> bool:
    p = normalize(phrase)
    return bool(p) and re.search(rf"(^| ){re.escape(p)}( |$)", text_norm) is not None


# relevant_entities(question)
# Input:  question - one question dict.
# Output: set of entity URIs whose retrieval helps answer it: the question's
#         topic entities plus every node on the gold evidence path EXCEPT the
#         answers themselves (e.g. for "Which world is the organization that X
#         belongs to on?": X and X's organization).
# Notes:  for text-only questions this is the topic, whose biography holds the
#         evidence sentence. Answers are excluded because retrieving a document
#         ABOUT the answer (e.g. the planet Roshar) does not say it is the answer.
def relevant_entities(question: dict) -> set:
    answers = {a["uri"] for a in question["answers"] if a["uri"]}
    nodes = set(question["topic"])
    for s, _, o in question.get("evidence", []):
        nodes.update((s, o))
    return nodes - answers


# context_metrics(question, record, lenient_row)
# Input:  question - one question dict; record - the system's saved record,
#         which must contain "context" (the text given to the model) and
#         "retrieved" (entity URIs); lenient_row - score_question() output with
#         lenient matching for this question.
# Output: dict with
#         "retrieval_hit"      - 1 if any relevant entity (relevant_entities)
#                                was retrieved, else 0;
#         "answer_in_context"  - fraction of gold answers whose label or an
#                                alias appears in the context (0..1). This is
#                                an upper bound: the reader cannot be expected
#                                to give an answer that is not in its context;
#         "unsupported"        - 1 if the model answered but NONE of its
#                                answer items appears in the context, i.e. it
#                                answered from memory or made it up despite the
#                                "use only the context" instruction;
#         "reader_error"       - 1 if the answer was wrong although a gold
#                                answer WAS in the context (the model failed);
#         "retrieval_error"    - 1 if the answer was wrong (or abstained) and
#                                no gold answer was in the context (retrieval
#                                failed);
#         "evidence_recall"    - only for systems that save the graph facts they
#                                used ("triples", i.e. S1) and questions with
#                                gold evidence triples: the fraction of those
#                                triples that were in the context. None otherwise.
# Notes:  only computed for systems that retrieve (B1, S1); B0 has no context.
#         Presence is checked with whole-word matching on normalized text.
def context_metrics(question: dict, record: dict, lenient_row: dict) -> dict:
    ctx = normalize(record.get("context", ""))
    retrieved = set(record.get("retrieved", []))
    gold = question["answers"]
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


# evidence_recall(question, record)
# Input:  question - one question dict; record - a saved system record.
# Output: float 0..1 - share of the question's gold evidence triples found in
#         record["triples"]; None if the record has no "triples" (B1) or the
#         question has no evidence (text-only questions).
def evidence_recall(question: dict, record: dict):
    gold = question.get("evidence") or []
    if "triples" not in record or not gold:
        return None
    got = {tuple(t) for t in record["triples"]}
    return round(sum(tuple(t) in got for t in gold) / len(gold), 3)


# aggregate_context(rows)
# Input:  rows - list of context_metrics() dicts.
# Output: dict of their means (same keys, plus "n"). "evidence_recall" is the
#         mean over the rows where it is defined, or None if it never is.
def aggregate_context(rows: list) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    out = {"n": n, **{k: round(sum(r[k] for r in rows) / n, 3)
                      for k in ("retrieval_hit", "answer_in_context", "unsupported",
                                "reader_error", "retrieval_error")}}
    ev = [r["evidence_recall"] for r in rows if r.get("evidence_recall") is not None]
    out["evidence_recall"] = round(sum(ev) / len(ev), 3) if ev else None
    return out


# evaluate(results_path, split)
# Input:  results_path - a results JSONL ({"id", "raw", ...} per line);
#         split - "dev", "test" or "all".
# Output: (summary, scored) - summary holds the overall and per-group tables
#         for strict and lenient matching, each also with a "kg_only" copy of
#         the groups computed on KG questions only (and, for systems that retrieve, a
#         "context" table from context_metrics); scored is the per-question list.
# Notes:  a question of the chosen split with no answer in the results file is
#         scored as an empty answer and counted in "missing", so an unfinished
#         run cannot look better than it is.
def evaluate(results_path: Path, split: str) -> tuple:
    questions = [json.loads(l) for l in QA_PATH.read_text().splitlines() if l.strip()]
    if split != "all":
        questions = [q for q in questions if q["split"] == split]
    results = {}
    for line in results_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            results[r["id"]] = r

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
    if scored and all("context" in r for r in scored):
        table = {"overall": aggregate_context([r["context"] for r in scored])}
        for field in GROUP_FIELDS:
            groups = defaultdict(list)
            for r in scored:
                groups[str(r[field])].append(r["context"])
            table[field] = {k: aggregate_context(v) for k, v in sorted(groups.items())}
        summary["context"] = table
    return summary, scored


# print_summary(summary)
# Input:  summary - the dict returned by evaluate().
# Output: none; prints the overall line and one row per group, with the strict
#         and lenient scores side by side. For systems that retrieve, five more
#         columns: retrieval hit, answer in context, unsupported answers, reader
#         errors, retrieval errors and evidence recall ("-" when not defined,
#         e.g. for B1; see context_metrics).
def print_summary(summary: dict) -> None:
    print(f"{summary['results_file']}  split={summary['split']}  "
          f"questions={summary['questions']}  missing={summary['missing']}\n")
    has_ctx = "context" in summary
    fmt = "  {:<32} {:>4}  {:>7} {:>8}  {:>7} {:>6}"
    cfmt = "  {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}"
    head = fmt.format("group", "n", "strict", "lenient", "abstain", "wrong")
    if has_ctx:
        head += cfmt.format("ret", "inctx", "unsup", "rdErr", "rtErr", "evid")
    print(head)
    keys = [("overall", None)] + [(f, k) for f in GROUP_FIELDS for k in summary["strict"][f]]
    for field, k in keys:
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


# main()
# Input:  command-line arguments: the results file, --split, --show-errors N.
# Output: none. Prints the summary, writes results/<run>/<run>.<split>.scored.jsonl
#         (next to the results file) and reports/<run>/eval_<run>_<split>.json,
#         and optionally prints N wrong answers.
# Notes:  the default split is "test", because results are reported on test;
#         dev is for tuning. "abstain" and "wrong" in the printed table use
#         lenient matching.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--show-errors", type=int, default=0)
    args = ap.parse_args()

    path = Path(args.results).resolve()
    summary, scored = evaluate(path, args.split)
    print_summary(summary)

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
