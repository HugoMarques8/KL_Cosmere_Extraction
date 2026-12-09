"""Usage: python tests/test_retrieve_text.py

Checks the tokenizer and the BM25 ranking of src/retrieve_text.py on a tiny
hand-made corpus (the real graph is not needed). Exits with 1 on failure.
"""
import sys
from pathlib import Path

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


# check(desc, ok)
# Input:  desc - what is being checked; ok - whether it passed.
# Output: int - 0 if ok, 1 if not (added up as the failure count); prints a line.
def check(desc: str, ok: bool) -> int:
    print(f"{'OK ' if ok else 'BAD'} {desc}")
    return 0 if ok else 1


# main()
# Input:  none.
# Output: none; prints one line per check and exits with 1 if any fails.
def main():
    f = 0
    f += check("stopwords and 1-letter tokens dropped",
               tokenize("Who is the father of Vin?") == ["father", "vin"])
    f += check("accents removed, lowercase", tokenize("Élend") == ["elend"])
    f += check("hyphenated names split", tokenize("Szeth-son-Neturo") == ["szeth", "son", "neturo"])
    idx = BM25(DOCS)
    top = [d["id"] for d, _ in idx.search("Who killed Dallet?", 3)]
    f += check(f"the entity's own document ranks first ({top})", top[0] == "d1")
    f += check("documents sharing no word are never returned",
               all(d["id"] != "d4" for d, _ in idx.search("Who killed Dallet?", 4)))
    f += check("a partial name finds the full-name document",
               idx.search("Szeth", 1)[0][0]["id"] == "d4")
    f += check("no match -> empty result", idx.search("zzzz", 3) == [])
    s1, s2 = idx.search("storms Roshar", 2)[0][1], idx.search("Roshar", 1)[0][1]
    f += check("more matching words -> higher score", s1 > s2)
    print(f"\n{f} failure(s)")
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
