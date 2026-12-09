"""Usage:
    python src/run_s1.py --n 60 [--gold-entities] [--split dev|test|all] [--model llama3.1:8b] [--limit N]

System S1 (KG-RAG): find the entities the question mentions, retrieve the graph
links around them with SPARQL (2 hops), keep the n best-ranked facts, write
them as sentences, and let the LLM answer from them. No descriptions or other
text from the graph are given: links only.

--gold-entities is the "perfect linking" variant: it skips the entity linker
and starts from the question's gold topic entities, to measure how much is
lost by linking alone.

Results go to one folder per run, results/<run>/<run>.jsonl, where
<run> = <prompt version>-n<n>[-gold]_<model> (e.g. results/s1-v1-n60_llama3.1-8b/s1-v1-n60_llama3.1-8b.jsonl),
and are scored by src/evaluate.py.
"""
import argparse
import json
from pathlib import Path

from llm import chat, DEFAULT_MODEL
from retrieve_kg import load_retriever
from run_b0 import load_questions
from run_b1 import SYSTEM_PROMPT_B1

# Project folders and files (paths are built from this file's location, so
# the script works from any working directory).
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

# Exactly B1's system prompt (same grounding rule and answer format), so B1 and
# S1 differ only in what the context holds: text passages vs graph facts.
SYSTEM_PROMPT_S1 = SYSTEM_PROMPT_B1
PROMPT_VERSION = "s1-v1"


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


# answer_s1(question, retriever, n, model, gold_entities)
# Input:  question - one question dict; retriever - a KGRetriever;
#         n - maximum number of facts in the context; model - Ollama model tag;
#         gold_entities - True for the perfect-linking variant.
# Output: the record saved for this question: the raw answer, the linked
#         entities, the facts kept ("triples", as [s, p, o] URIs), every entity
#         in them ("retrieved"), the context text, token counts, seconds and
#         decoding options.
# Notes:  the gold topics are read from the question ONLY when gold_entities
#         is True; normal S1 sees just the question text.
def answer_s1(question: dict, retriever, n: int, model: str, gold_entities: bool) -> dict:
    entities = question["topic"] if gold_entities else None
    got = retriever.retrieve(question["question"], n, entities=entities)
    user = f"Context (facts from a knowledge graph):\n{got['context']}\n\nQuestion: {question['question']}"
    out = chat(SYSTEM_PROMPT_S1, user, model=model)
    return {
        "id": question["id"],
        "system": "S1-gold" if gold_entities else "S1",
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "n": n,
        "raw": out["text"],
        "entities": got["entities"],
        "triples": got["triples"],
        "retrieved": got["retrieved"],
        "context": got["context"],
        "prompt_tokens": out["prompt_tokens"],
        "output_tokens": out["output_tokens"],
        "seconds": out["seconds"],
        "options": out["options"],
    }


# main()
# Input:  command-line arguments --n, --gold-entities, --split, --model, --limit.
# Output: none. Appends one JSON line per answered question to
#         results/<run>/<run>.jsonl and prints progress.
# Notes:  one folder and file per (prompt version, n, linking variant, model),
#         so runs never mix. Each answer is flushed immediately.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--gold-entities", action="store_true")
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    gold = "-gold" if args.gold_entities else ""
    run = f"{PROMPT_VERSION}-n{args.n}{gold}_{args.model.replace(':', '-')}"
    out_path = RESULTS_DIR / run / f"{run}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path, args.model)
    todo = [q for q in load_questions(args.split) if q["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    retriever = load_retriever()
    print(f"S1{gold} n={args.n} ({args.model}): {len(done)} already answered, "
          f"{len(todo)} to go -> {out_path}")

    with out_path.open("a") as f:
        for i, q in enumerate(todo, 1):
            rec = answer_s1(q, retriever, args.n, args.model, args.gold_entities)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {q['id']} ({rec['seconds']}s) {q['question'][:55]!r} -> {rec['raw'][:55]!r}")


if __name__ == "__main__":
    main()
