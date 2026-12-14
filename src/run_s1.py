"""System S1 (KG-RAG): answer from the graph facts around the question's entities.

Usage
-----
    python src/run_s1.py --n 60 [--gold-entities] [--split dev|test|all] [--model llama3.1:8b] [--limit N]

How it works
------------
1. Build the retriever once (``retrieve_kg.load_retriever``): graph, entity
   linker and ontology labels.
2. For each question:
   a. ``retriever.retrieve``: link the entities in the question, collect every
      link fact within 2 hops with SPARQL, rank them, keep the n best and
      write them as sentences (see retrieve_kg.py);
   b. put those sentences in the user message::

          Context (facts from a knowledge graph):
          Gavinor Kholin — has parent — Elhokar Kholin.
          Elhokar Kholin — has parent — Gavilar Kholin.
          ...

          Question: Who are the grandparents of Gavinor Kholin?

   c. send it with exactly B1's system prompt to the LLM;
   d. save the answer and what was retrieved (linked entities, kept triples)
      for evaluate.py.

No descriptions or other text from the graph are given: links only. n = 60
was chosen on the dev split (n = 10, 30, 60, 100 were tried).

The gold-linking variant
------------------------
``--gold-entities`` skips the entity linker and starts from the question's
gold topic entities (from eval/qa.jsonl). It is an oracle: it shows how much
S1 loses because of linking alone. Its runs get "-gold" in their name.

Where the results go
--------------------
results/<run>/<run>.jsonl with ``<run> = <prompt version>-n<n>[-gold]_<model>``,
e.g. results/s1-v1-n60_llama3.1-8b/s1-v1-n60_llama3.1-8b.jsonl. Runs are
resumable, like run_b0.py. Scored afterwards by src/evaluate.py.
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
# Saved with every answer and used in the run name (see run_b0.py).
PROMPT_VERSION = "s1-v1"


def load_done(path: Path, model: str) -> dict:
    """Read the questions this run has already answered, so it can resume.

    Parameters
    ----------
    path : pathlib.Path
        The run's results file. It may not exist yet.
    model : str
        The model tag of the current run.

    Returns
    -------
    dict of str -> dict
        Question id -> saved record, for records with S1's
        ``PROMPT_VERSION`` and the given model.

    Notes
    -----
    Same as ``run_b0.load_done``, but checks this file's ``PROMPT_VERSION``.
    The normal and gold-linked runs write to different files, so they
    never mix even though both use "s1-v1".
    """
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("prompt_version") == PROMPT_VERSION and r.get("model") == model:
                done[r["id"]] = r
    return done


def answer_s1(question: dict, retriever, n: int, model: str, gold_entities: bool) -> dict:
    """Retrieve graph facts for one question, ask the LLM, and build the record to save.

    Parameters
    ----------
    question : dict
        One question record.
    retriever : retrieve_kg.KGRetriever
        The graph retriever.
    n : int
        Maximum number of facts in the context.
    model : str
        Ollama model tag.
    gold_entities : bool
        True for the gold-linking (oracle) variant.

    Returns
    -------
    dict
        ``id``, ``system`` ("S1" or "S1-gold"), ``model``,
        ``prompt_version``, ``n``, ``raw`` (the answer), ``entities`` (linked
        URIs), ``triples`` (kept facts as [s, p, o] URIs), ``retrieved``
        (every entity in them), ``context`` (the exact text given to the
        model), token counts, ``seconds`` and ``options``.

    Raises
    ------
    RuntimeError
        From ``llm.chat`` if Ollama is not running or returns an error.

    Notes
    -----
    The gold topics are read from the question ONLY when ``gold_entities``
    is True. Normal S1 sees just the question text (``entities=None`` makes
    the retriever run the linker).
    """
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


def main():
    """Answer every remaining question of the chosen split with S1 and append the results.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        From ``llm.chat`` if Ollama is not running.

    Notes
    -----
    Command-line arguments: ``--n`` (required; facts per question),
    ``--gold-entities`` (oracle linking), ``--split``, ``--model`` and
    ``--limit`` (as in run_b0.py). One folder and file per (prompt version,
    n, linking variant, model), so runs never mix. Each answer is flushed
    immediately.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--gold-entities", action="store_true")
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # Run name ("-gold" marks the oracle variant), output file, and the
    # questions still to answer (as in run_b0.py).
    gold = "-gold" if args.gold_entities else ""
    run = f"{PROMPT_VERSION}-n{args.n}{gold}_{args.model.replace(':', '-')}"
    out_path = RESULTS_DIR / run / f"{run}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path, args.model)
    todo = [q for q in load_questions(args.split) if q["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    # The retriever (graph + linker) is built once and reused for every question.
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
