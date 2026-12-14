"""Baseline B1 (text-RAG): BM25 finds the k best descriptions; the LLM answers from them.

Usage
-----
    python src/run_b1.py --k 10 [--split dev|test|all] [--model llama3.1:8b] [--limit N]

How it works
------------
1. Build the BM25 index once (``retrieve_text.load_index``): one document per
   entity description, 1,036 documents.
2. For each question:
   a. retrieve the k best documents for the question text (``index.search``);
   b. number them into a context block (``format_context``)::

          Context:
          [1] Dallet (Character): Dallet acts as Kaladin's second-in-command ...
          [2] Cenn (Character): Cenn is a young, darkeyed spearman ...

          Question: What is the homeworld of Dallet?

   c. send it with ``SYSTEM_PROMPT_B1`` to the LLM;
   d. save the answer AND what was retrieved, so evaluate.py can later check
      whether the answer was even in the context.

The graph's links (homeworld, memberOf, ...) are NOT given; only the text.
k = 10 was chosen on the dev split (k = 3, 5, 10, 20 were tried).

Where the results go
--------------------
results/<run>/<run>.jsonl with ``<run> = <prompt version>-k<k>_<model>``, e.g.
results/b1-v1-k10_llama3.1-8b/b1-v1-k10_llama3.1-8b.jsonl. Runs are resumable,
like run_b0.py. Scored afterwards by src/evaluate.py.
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

# The grounding instruction is the same one S1 uses, so B1 and S1 differ
# only in WHAT is retrieved (text passages vs graph facts). ANSWER_FORMAT is
# shared with B0 (one answer unless several are asked; "unknown" allowed).
SYSTEM_PROMPT_B1 = (
    "You are answering questions about the Cosmere, the shared fictional universe "
    "of Brandon Sanderson's novels. Use ONLY the information in the context given "
    "with the question. If the context does not contain the answer, answer unknown. "
    + ANSWER_FORMAT
)
# Saved with every answer and used in the run name (see run_b0.py).
PROMPT_VERSION = "b1-v1"


def format_context(hits: list) -> str:
    """Write the retrieved passages as a numbered block for the user message.

    Parameters
    ----------
    hits : list of (dict, float)
        (document, score) pairs from ``BM25.search``, best first.

    Returns
    -------
    str
        The passages as ``[1] <text>``, ``[2] <text>``, ... one per line, or
        ``"(no relevant passages found)"`` if ``hits`` is empty.

    Notes
    -----
    The numbering lets a reader of the logs see which passage was used.
    Scores are not shown to the model.
    """
    if not hits:
        return "(no relevant passages found)"
    return "\n".join(f"[{i}] {doc['text']}" for i, (doc, _) in enumerate(hits, 1))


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
        Question id -> saved record, for records with B1's
        ``PROMPT_VERSION`` and the given model.

    Notes
    -----
    Same as ``run_b0.load_done``, but checks this file's ``PROMPT_VERSION``
    (which is why it is copied rather than imported).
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


def answer_b1(question: dict, index, k: int, model: str) -> dict:
    """Retrieve passages for one question, ask the LLM, and build the record to save.

    Parameters
    ----------
    question : dict
        One question record.
    index : retrieve_text.BM25
        The BM25 index.
    k : int
        Number of passages to retrieve.
    model : str
        Ollama model tag.

    Returns
    -------
    dict
        ``id``, ``system`` ("B1"), ``model``, ``prompt_version``, ``k``,
        ``raw`` (the answer), ``retrieved`` (document entity URIs, best
        first), ``scores`` (their BM25 scores), ``context`` (the exact text
        given to the model), token counts, ``seconds`` and ``options``.

    Raises
    ------
    RuntimeError
        From ``llm.chat`` if Ollama is not running or returns an error.

    Notes
    -----
    The query is the question text as-is (no rewriting), so retrieval is
    simple and repeatable. The full context is saved, so the scorer can check
    afterwards whether the answer was in it without re-running anything.
    """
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


def main():
    """Answer every remaining question of the chosen split with B1 and append the results.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        From ``llm.chat`` if Ollama is not running.

    Notes
    -----
    Command-line arguments: ``--k`` (required; passages per question),
    ``--split``, ``--model``, ``--limit`` (as in run_b0.py). One folder and
    file per (prompt version, k, model), so runs with a different k never mix.
    Each answer is flushed immediately.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # Run name, output file and the list of questions still to answer (as in run_b0.py).
    run = f"{PROMPT_VERSION}-k{args.k}_{args.model.replace(':', '-')}"
    out_path = RESULTS_DIR / run / f"{run}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path, args.model)
    todo = [q for q in load_questions(args.split) if q["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    # The index is built once and reused for every question.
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
