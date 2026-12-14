"""Baseline B0 (closed book): the LLM answers from its own knowledge, with NO context.

Usage
-----
    python src/run_b0.py [--split dev|test|all] [--model llama3.1:8b] [--limit N]

How it works
------------
For each question in eval/qa.jsonl (``load_questions``):

1. send the system prompt ``SYSTEM_PROMPT_B0`` and the user message
   ``"Question: <question text>"`` to the LLM (``llm.chat``);
2. save the raw answer, with token counts and timing, as one JSON line.

The answers are NOT scored here; src/evaluate.py does that afterwards. Keeping
"ask" and "score" apart means scoring rules can change without paying for the
LLM calls again.

Where the results go
--------------------
One folder per run: results/<run>/<run>.jsonl, where
``<run> = <prompt version>_<model>``, e.g.
results/b0-v2_llama3.1-8b/b0-v2_llama3.1-8b.jsonl.

Runs are resumable: re-running the same command skips the questions already
in the file (``load_done``) and only asks the remaining ones.

Shared pieces
-------------
``ANSWER_FORMAT`` and ``load_questions`` are imported by run_b1.py and
run_s1.py, so all three systems use the same answer instructions and the
same questions.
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

# The answer-format instructions are shared by all systems (B1 and S1 add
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

# B0's system prompt: the role, "from your own knowledge", then the shared format.
SYSTEM_PROMPT_B0 = (
    "You are an expert on the Cosmere, the shared fictional universe of "
    "Brandon Sanderson's novels. Answer the question from your own knowledge. "
    + ANSWER_FORMAT
)
# Saved with every answer and used in the run name; change it whenever the
# prompt changes, so old and new answers are never mixed.
PROMPT_VERSION = "b0-v2"


def load_questions(split: str) -> list:
    """Load the benchmark questions of one split.

    Parameters
    ----------
    split : str
        ``"dev"``, ``"test"`` or ``"all"``.

    Returns
    -------
    list of dict
        The question records from eval/qa.jsonl, in file order (see
        build_qa.py for the fields).
    """
    items = [json.loads(l) for l in QA_PATH.read_text().splitlines() if l.strip()]
    return items if split == "all" else [it for it in items if it["split"] == split]


def load_done(path: Path, model: str) -> dict:
    """Read the questions a run has already answered, so it can resume.

    Parameters
    ----------
    path : pathlib.Path
        The run's results file (JSONL). It may not exist yet.
    model : str
        The model tag of the current run.

    Returns
    -------
    dict of str -> dict
        Question id -> saved record, for records with this file's
        ``PROMPT_VERSION`` and the given model. Empty if the file does not exist.

    Notes
    -----
    Makes runs resumable: if a run is interrupted, re-running the same
    command only asks the remaining questions. Records from a different prompt
    version or model are ignored, so a changed prompt is never silently mixed
    with old answers. run_b1.py and run_s1.py have their own copy, which checks
    their own ``PROMPT_VERSION``.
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


def answer_b0(question: dict, model: str) -> dict:
    """Ask the LLM one question with no context and build the record to save.

    Parameters
    ----------
    question : dict
        One question record.
    model : str
        Ollama model tag.

    Returns
    -------
    dict
        The record saved for this question: ``id``, ``system`` ("B0"),
        ``model``, ``prompt_version``, ``raw`` (the answer as the model wrote
        it), ``prompt_tokens``, ``output_tokens``, ``seconds`` and
        ``options`` (decoding settings).

    Raises
    ------
    RuntimeError
        From ``llm.chat`` if Ollama is not running or returns an error.

    Notes
    -----
    Only the question text is sent. Nothing from the graph or the
    descriptions is used, which is what makes this the no-retrieval baseline.
    """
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


def main():
    """Answer every remaining question of the chosen split and append the results.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        From ``llm.chat`` if Ollama is not running.

    Notes
    -----
    Command-line arguments: ``--split`` (default all), ``--model`` (default
    llama3.1:8b), ``--limit`` (answer at most N questions, for quick tests).
    Each answer is written and flushed as soon as it arrives, so an
    interrupted run loses at most one question.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # one folder and file per run (prompt version + model), so different
    # prompts are never mixed and each run's files stay together.
    # ":" is replaced because "llama3.1:8b" is not a safe folder name everywhere.
    run = f"{PROMPT_VERSION}_{args.model.replace(':', '-')}"
    out_path = RESULTS_DIR / run / f"{run}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Skip what is already answered; --limit trims the rest for quick tests.
    done = load_done(out_path, args.model)
    todo = [q for q in load_questions(args.split) if q["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"B0 ({args.model}): {len(done)} already answered, {len(todo)} to go -> {out_path}")

    # Append mode ("a"): new answers are added after the ones already saved.
    with out_path.open("a") as f:
        for i, q in enumerate(todo, 1):
            rec = answer_b0(q, args.model)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {q['id']} ({rec['seconds']}s) {q['question'][:60]!r} -> {rec['raw'][:60]!r}")


if __name__ == "__main__":
    main()
