"""Usage:
    python src/evaluate.py results/b0-v2_llama3.1-8b.jsonl [--split test|dev|all] [--show-errors N]

Scores a results file (one JSON line per question with at least "id" and "raw")
against eval/qa.jsonl. The same code scores every system, so B0, B1 and S1 are
measured identically.

Writes:
    results/<name>.<split>.scored.jsonl per-question scores (for error analysis)
    reports/eval_<name>_<split>.json    summary tables
"""
import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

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


# evaluate(results_path, split)
# Input:  results_path - a results JSONL ({"id", "raw", ...} per line);
#         split - "dev", "test" or "all".
# Output: (summary, scored) - summary holds the overall and per-group tables
#         for strict and lenient matching; scored is the per-question list.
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
        summary[mode] = table
    return summary, scored


# print_summary(summary)
# Input:  summary - the dict returned by evaluate().
# Output: none; prints the overall line and one table per group field, with the
#         strict and lenient scores side by side.
def print_summary(summary: dict) -> None:
    print(f"{summary['results_file']}  split={summary['split']}  "
          f"questions={summary['questions']}  missing={summary['missing']}\n")
    fmt = "  {:<26} {:>4}  {:>7} {:>8}  {:>7} {:>7}"
    print(fmt.format("group", "n", "strict", "lenient", "abstain", "wrong"))
    rows = [("overall", summary["strict"]["overall"], summary["lenient"]["overall"])]
    for field in GROUP_FIELDS:
        for k in summary["strict"][field]:
            rows.append((f"{field}={k}", summary["strict"][field][k], summary["lenient"][field][k]))
    for name, s, l in rows:
        print(fmt.format(name, s["n"], f"{s['score']:.3f}", f"{l['score']:.3f}",
                         f"{l['abstain_rate']:.2f}", f"{l['wrong_rate']:.2f}"))


# main()
# Input:  command-line arguments: the results file, --split, --show-errors N.
# Output: none. Prints the summary, writes results/<name>.<split>.scored.jsonl and
#         reports/eval_<name>_<split>.json, and optionally prints N wrong answers.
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
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"eval_{name}_{args.split}.json").write_text(json.dumps(summary, indent=2))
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
