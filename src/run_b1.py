"""Usage:
    python src/run_b1.py --k 5 [--split dev|test|all] [--model llama3.1:8b] [--limit N]

Baseline B1 (text-RAG): BM25 retrieves the k best entity descriptions for the
question, and the LLM answers from them. The graph's links are NOT given.
Results go to one folder per run, results/<run>/<run>.jsonl, where
<run> = <prompt version>-k<k>_<model> (e.g. results/b1-v1-k10_llama3.1-8b/b1-v1-k10_llama3.1-8b.jsonl),
and are scored by src/evaluate.py.
"""
import argparse
import json
from pathlib import Path

from llm import chat, DEFAULT_MODEL
from retrieve_text import load_index
from run_b0 import ANSWER_FORMAT, load_questions

# Project folders and files (paths are built from this file's location, so
# the script works from any working directory).
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

# The grounding instruction is the same one S1 will use, so B1 and S1 differ
# only in WHAT is retrieved (text passages vs graph facts). ANSWER_FORMAT is
# shared with B0 (one answer unless several are asked; "unknown" allowed).
SYSTEM_PROMPT_B1 = (
    "You are answering questions about the Cosmere, the shared fictional universe "
    "of Brandon Sanderson's novels. Use ONLY the information in the context given "
    "with the question. If the context does not contain the answer, answer unknown. "
    + ANSWER_FORMAT
)
PROMPT_VERSION = "b1-v1"


# format_context(hits)
# Input:  hits - list of (document dict, score) pairs from BM25.search.
# Output: str - the passages numbered [1], [2], ... one per line, ready to put
#         in the user message. "(no relevant passages found)" if hits is empty.
# Notes:  numbering lets a reader of the logs see which passage was used.
def format_context(hits: list) -> str:
    if not hits:
        return "(no relevant passages found)"
    return "\n".join(f"[{i}] {doc['text']}" for i, (doc, _) in enumerate(hits, 1))


# load_done(path, model)
# Input:  path - results file (may not exist yet); model - model tag of this run.
# Output: dict {question id -> saved record} already answered with the same
#         prompt version and model (makes runs resumable).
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


# answer_b1(question, index, k, model)
# Input:  question - one question dict; index - the BM25 index;
#         k - number of passages to retrieve; model - Ollama model tag.
# Output: the record saved for this question: the raw answer, plus what was
#         retrieved ("retrieved": entity URIs best first, "scores", "context"),
#         token counts, seconds and decoding options.
# Notes:  the query is the question text as-is (no rewriting), so retrieval is
#         simple and repeatable. The full context is saved, so the scorer can
#         check afterwards whether the answer was in it, without re-running.
def answer_b1(question: dict, index, k: int, model: str) -> dict:
    hits = index.search(question["question"], k)
    context = format_context(hits)
    user = f"Context:\n{context}\n\nQuestion: {question['question']}"
    out = chat(SYSTEM_PROMPT_B1, user, model=model)
    return {
        "id": question["id"],
        "system": "B1",
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "k": k,
        "raw": out["text"],
        "retrieved": [doc["id"] for doc, _ in hits],
        "scores": [s for _, s in hits],
        "context": context,
        "prompt_tokens": out["prompt_tokens"],
        "output_tokens": out["output_tokens"],
        "seconds": out["seconds"],
        "options": out["options"],
    }


# main()
# Input:  command-line arguments --k, --split, --model, --limit.
# Output: none. Appends one JSON line per answered question to
#         results/<run>/<run>.jsonl and prints progress.
# Notes:  one folder and file per (prompt version, k, model), so runs with
#         different k never mix. Each answer is flushed immediately.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    run = f"{PROMPT_VERSION}-k{args.k}_{args.model.replace(':', '-')}"
    out_path = RESULTS_DIR / run / f"{run}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path, args.model)
    todo = [q for q in load_questions(args.split) if q["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    index = load_index()
    print(f"B1 k={args.k} ({args.model}): {len(index.docs)} documents, "
          f"{len(done)} already answered, {len(todo)} to go -> {out_path}")

    with out_path.open("a") as f:
        for i, q in enumerate(todo, 1):
            rec = answer_b1(q, index, args.k, args.model)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {q['id']} ({rec['seconds']}s) {q['question'][:55]!r} -> {rec['raw'][:55]!r}")


if __name__ == "__main__":
    main()
