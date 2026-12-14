"""Tests for the tokenizer and the BM25 ranking of src/retrieve_text.py.

Usage
-----
    python tests/test_retrieve_text.py

No test framework is needed: one "OK" / "BAD" line per check, then a failure
count; the exit code is 1 if any check fails.

How it works
------------
The real graph is not needed. ``DOCS`` is a 4-document corpus in the same
"Name (Type): text" format that ``build_corpus`` produces. The checks cover:

- ``tokenize``: stopwords and 1-letter tokens dropped, accents removed,
  hyphenated names split;
- ``BM25.search``: an entity's own document ranks first, documents with no
  shared word are never returned, a partial name finds the full-name
  document, no match gives an empty list, and more matching words give a
  higher score.
"""
import sys
from pathlib import Path

# Make src/ importable without installing anything.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from retrieve_text import BM25, tokenize  # noqa: E402

# A tiny hand-made corpus in the same format build_corpus produces
# ("Name (Type): text"); d3 repeats a word to test term frequency.
DOCS = [
    {"id": "d1", "text": "Dallet (Character): Dallet is killed by Helaran Davar."},
    {"id": "d2", "text": "Cenn (Character): Cenn is looked after by Dallet and Kaladin."},
    {"id": "d3", "text": "Roshar (Planet): a world of storms. Roshar Roshar Roshar."},
    {"id": "d4", "text": "Szeth-son-Neturo (Character): an assassin from Shinovar."},
]


def check(desc: str, ok: bool) -> int:
    """Print the result of one check.

    Parameters
    ----------
    desc : str
        What is being checked.
    ok : bool
        Whether it passed.

    Returns
    -------
    int
        0 if ok, 1 if not, so the results can be added up as a failure count.
    """
    print(f"{'OK ' if ok else 'BAD'} {desc}")
    return 0 if ok else 1


def main():
    """Run every check and exit with the outcome.

    Returns
    -------
    None
        Exits the process: code 0 if every check passes, 1 otherwise.
    """
    f = 0
    # --- tokenizer ---
    f += check("stopwords and 1-letter tokens dropped",
               tokenize("Who is the father of Vin?") == ["father", "vin"])
    f += check("accents removed, lowercase", tokenize("Élend") == ["elend"])
    f += check("hyphenated names split", tokenize("Szeth-son-Neturo") == ["szeth", "son", "neturo"])
    # --- BM25 ranking ---
    idx = BM25(DOCS)
    # "Dallet" is in d1 twice (name + text) and in d2 once, so d1 must win.
    top = [d["id"] for d, _ in idx.search("Who killed Dallet?", 3)]
    f += check(f"the entity's own document ranks first ({top})", top[0] == "d1")
    f += check("documents sharing no word are never returned",
               all(d["id"] != "d4" for d, _ in idx.search("Who killed Dallet?", 4)))
    f += check("a partial name finds the full-name document",
               idx.search("Szeth", 1)[0][0]["id"] == "d4")
    f += check("no match -> empty result", idx.search("zzzz", 3) == [])
    # Same top document (d3) for both queries; adding "storms" must raise its score.
    s1, s2 = idx.search("storms Roshar", 2)[0][1], idx.search("Roshar", 1)[0][1]
    f += check("more matching words -> higher score", s1 > s2)
    print(f"\n{f} failure(s)")
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
