"""Usage:
    python src/run_b0.py [--split dev|test|all] [--model llama3.1:8b] [--limit N]

Baseline B0: the LLM answers from its own knowledge, with NO retrieved context.
Raw answers are saved in one folder per run, results/<run>/<run>.jsonl, where
<run> = <prompt version>_<model> (e.g. results/b0-v2_llama3.1-8b/b0-v2_llama3.1-8b.jsonl),
and scored by src/evaluate.py.
"""
import argparse
import json
from pathlib import Path

from llm import chat, DEFAULT_MODEL

# Project folders and files (paths are built from this file's location, so
# the script works from any working directory).
ROOT = Path(__file__).resolve().parent.parent
QA_PATH = ROOT / "eval" / "qa.jsonl"
RESULTS_DIR = ROOT / "results"

# The answer-format instructions are shared by all systems (B1 and S1 will add
# retrieved context to the user message but keep this format), so differences in
# scores come from the context, not from the wording of the instructions.
# Abstaining ("unknown") is allowed on purpose: it lets us separate
# "the model did not know" from "the model made something up" (hallucination).
# Prompt history (tuned on the dev split only):
#   b0-v1: "If there are several answers, separate them with ' ; '" -> the model
#          listed 2+ guesses for almost every question ("Nalthis; Unknown"),
#          dev score 0.12.
#   b0-v2: one answer unless the question asks for several; never mix an
#          answer with "unknown".
ANSWER_FORMAT = (
    "Answer with only the answer: a name, place, book title or short phrase. "
    "Do not explain. Give exactly ONE answer, unless the question asks for "
    "several things (for example 'Which organizations...', 'Who are the "
    "parents...'); only then list all of them, separated by ' ; '. "
    "If you do not know, answer exactly: unknown. "
    "Never combine an answer with 'unknown'."
)

SYSTEM_PROMPT_B0 = (
    "You are an expert on the Cosmere, the shared fictional universe of "
    "Brandon Sanderson's novels. Answer the question from your own knowledge. "
    + ANSWER_FORMAT
)
PROMPT_VERSION = "b0-v2"


# load_questions(split)
# Input:  split - "dev", "test" or "all".
# Output: list of question dicts from eval/qa.jsonl, in file order.
def load_questions(split: str) -> list:
    items = [json.loads(l) for l in QA_PATH.read_text().splitlines() if l.strip()]
    return items if split == "all" else [it for it in items if it["split"] == split]


# load_done(path, model)
# Input:  path - an existing results file (JSONL), or a path that does not exist yet;
#         model - the model tag of the current run.
# Output: dict {question id -> saved record} of questions already answered.
# Notes:  makes runs resumable: if a run is interrupted, re-running the same
#         command only asks the remaining questions. Records from a different
#         prompt version or model are ignored, so a changed prompt is never
#         silently mixed with old answers.
def load_done(path: Path, model: str) -> dict:
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("prompt_version") == PROMPT_VERSION and r.get("model") == model:
                done[r["id"]] = r
    return done


# answer_b0(question, model)
# Input:  question - one question dict; model - Ollama model tag.
# Output: the record saved for this question: id, system, model, prompt
#         version, the raw answer, token counts, seconds and decoding options.
# Notes:  only the question text is sent. Nothing from the graph or the
#         biographies is used, which is what makes this the no-retrieval baseline.
def answer_b0(question: dict, model: str) -> dict:
    out = chat(SYSTEM_PROMPT_B0, f"Question: {question['question']}", model=model)
    return {
        "id": question["id"],
        "system": "B0",
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "raw": out["text"],
        "prompt_tokens": out["prompt_tokens"],
        "output_tokens": out["output_tokens"],
        "seconds": out["seconds"],
        "options": out["options"],
    }


# main()
# Input:  command-line arguments --split, --model, --limit (see the top of the file).
# Output: none. Appends one JSON line per answered question to
#         results/<run>/<run>.jsonl (run = <prompt version>_<model>) and prints
#         progress.
# Notes:  each answer is written (and flushed) as soon as it arrives, so an
#         interrupted run loses at most one question. --limit is for quick tests.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # one folder and file per run (prompt version + model), so different
    # prompts are never mixed and each run's files stay together
    run = f"{PROMPT_VERSION}_{args.model.replace(':', '-')}"
    out_path = RESULTS_DIR / run / f"{run}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path, args.model)
    todo = [q for q in load_questions(args.split) if q["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"B0 ({args.model}): {len(done)} already answered, {len(todo)} to go -> {out_path}")

    with out_path.open("a") as f:
        for i, q in enumerate(todo, 1):
            rec = answer_b0(q, args.model)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {q['id']} ({rec['seconds']}s) {q['question'][:60]!r} -> {rec['raw'][:60]!r}")


if __name__ == "__main__":
    main()
