"""Entity linking for S1: find which graph entities a question mentions.

Usage (quick manual check):
    python src/link_entities.py "Who are the parents of Shallan Davar?"
    python src/link_entities.py --eval      # linking accuracy on the QA set
"""
import difflib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from rdflib import Graph, URIRef, OWL, RDF, RDFS
from rdflib.namespace import DCTERMS, FOAF

# Project folders and files (paths are built from this file's location, so
# the script works from any working directory).
ROOT = Path(__file__).resolve().parent.parent
KG_PATH = ROOT / "knowledge" / "cosmere_knowledge_graph.ttl"
QA_PATH = ROOT / "eval" / "qa.jsonl"
# schema.org namespace (schema:name, schema:text, schema:alternateName...).
S = "http://schema.org/"

# Predicates whose values are names of the subject. Biographies and other long
# text are NOT used: only names, so linking cannot peek at descriptions.
NAME_PREDICATES = [FOAF.name, URIRef(S + "name"), DCTERMS.title, URIRef(S + "alternateName")]

# Longest name (in words) the linker looks for. The longest names in the graph
# (book and organization titles) are shorter than this.
MAX_NAME_WORDS = 8

# A name shared by more entities than this is too generic to be useful (e.g. a
# title used by many characters); it is ignored rather than linking to all of them.
MAX_CANDIDATES = 3

# Minimum similarity (difflib ratio, 0..1) between a quoted sentence in the
# question and a stored quote text for the quote to be linked.
QUOTE_MIN_RATIO = 0.85


# norm(text)
# Input:  text - any string.
# Output: str - lowercase, accents removed, every non-alphanumeric character
#         turned into a space, spaces collapsed.
# Notes:  used for both names and questions, so "Szeth-son-Neturo" and
#         "szeth son neturo" are the same key.
def norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    return " ".join(re.split(r"[^a-z0-9]+", t)).strip()


# Linker
# Holds the name index of the graph and links questions to entity URIs.
class Linker:
    # __init__(g)
    # Input:  g - the knowledge graph.
    # Output: a linker with
    #         names        - {normalized name -> set of entity URIs},
    #         quotes       - [(normalized quote text, quote URI)],
    #         schema_words - words of the ontology's own vocabulary (property
    #                        labels and class names, e.g. "parent", "investiture").
    # Notes:  every name, title and alias is indexed. Names with no letters
    #         (e.g. quote ids "1") are skipped.
    def __init__(self, g: Graph):
        self.names = defaultdict(set)
        for p in NAME_PREDICATES:
            for s, o in g.subject_objects(p):
                key = norm(o)
                if re.search("[a-z]", key):
                    self.names[key].add(str(s))
        self.quotes = [(norm(t), str(s)) for s, t in g.subject_objects(URIRef(S + "text"))]
        self.schema_words = set()
        for kind in (OWL.ObjectProperty, OWL.DatatypeProperty, OWL.Class):
            for t in g.subjects(RDF.type, kind):
                label = g.value(t, RDFS.label) or str(t).split("#")[-1]
                camel = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(label))
                self.schema_words.update(norm(camel).split())

    # link_quotes(question)
    # Input:  question - the question text.
    # Output: list of quote URIs whose stored text matches a sentence written in
    #         double quotes in the question.
    # Notes:  similarity (not exact equality) so small punctuation differences
    #         do not break the match. A quote cut short with "..." is compared
    #         with the same-length beginning of each stored quote.
    def link_quotes(self, question: str) -> list:
        found = []
        for quoted in re.findall(r'"([^"]+)"', question):
            truncated = quoted.rstrip().endswith("...")
            q = norm(quoted)
            ratio = lambda x: difflib.SequenceMatcher(
                None, q, x[0][: len(q)] if truncated else x[0]).ratio()
            best = max(self.quotes, key=ratio, default=None)
            if best and ratio(best) >= QUOTE_MIN_RATIO:
                found.append(best[1])
        return found

    # link(question)
    # Input:  question - the question text.
    # Output: list of entity URIs mentioned in the question, in order of
    #         appearance (quotes first), without duplicates.
    # Notes:  greedy longest match over word spans: at each position the longest
    #         indexed name wins ("Shallan Davar" beats "Shallan"), and its words
    #         are not reused. A span is only accepted if it starts with a capital
    #         letter or a digit in the original question, because entity names
    #         are proper nouns: this keeps ordinary words ("world", "members")
    #         from matching entities that happen to share them. A single word
    #         from the ontology's vocabulary (schema_words, e.g. "Investiture" in
    #         "What forms of Investiture...") is not an entity mention: it names
    #         the relation asked about. Quoted sentences
    #         are linked to quotes and removed before name matching. Names
    #         shared by more than MAX_CANDIDATES entities are skipped; up to
    #         MAX_CANDIDATES entities are kept for an ambiguous name.
    def link(self, question: str) -> list:
        found = self.link_quotes(question)
        text = re.sub(r'"[^"]+"', " ", question)
        words = [w for w in re.split(r"[^\w]+", text) if w]   # original form
        keys = [norm(w) for w in words]
        i = 0
        while i < len(words):
            matched = 0
            if words[i][0].isupper() or words[i][0].isdigit():
                for n in range(min(MAX_NAME_WORDS, len(words) - i), 0, -1):
                    key = " ".join(keys[i:i + n])
                    if n == 1 and key in self.schema_words:
                        continue
                    uris = self.names.get(key)
                    if uris and len(uris) <= MAX_CANDIDATES:
                        found.extend(sorted(uris))
                        matched = n
                        break
            i += matched or 1
        return list(dict.fromkeys(found))


# load_linker()
# Input:  none (reads knowledge/cosmere_knowledge_graph.ttl).
# Output: (graph, Linker) - the parsed graph and a linker built on it.
def load_linker() -> tuple:
    g = Graph()
    g.parse(str(KG_PATH), format="turtle")
    return g, Linker(g)


# evaluate_linking(linker)
# Input:  linker - a Linker.
# Output: dict with, over all 120 questions, "all_topics_found" (every gold
#         topic entity linked), "any_topic_found" (at least one), "extra"
#         (mean number of linked entities that are not gold topics), plus the
#         list of failures for inspection.
# Notes:  the gold topics come from the QA file and are used ONLY here, to
#         measure the linker; S1 itself never sees them (only the oracle variant).
def evaluate_linking(linker) -> dict:
    qs = [json.loads(l) for l in QA_PATH.read_text().splitlines() if l.strip()]
    all_ok = any_ok = extra = 0
    failures = []
    for q in qs:
        got = set(linker.link(q["question"]))
        gold = set(q["topic"])
        all_ok += gold <= got
        any_ok += bool(gold & got)
        extra += len(got - gold)
        if not gold <= got:
            failures.append((q["id"], q["question"], q["topic_labels"], sorted(got)))
    n = len(qs)
    return {"questions": n, "all_topics_found": round(all_ok / n, 3),
            "any_topic_found": round(any_ok / n, 3), "extra_per_question": round(extra / n, 2),
            "failures": failures}


if __name__ == "__main__":
    _, linker = load_linker()
    if sys.argv[1:] == ["--eval"]:
        r = evaluate_linking(linker)
        print({k: v for k, v in r.items() if k != "failures"})
        for f in r["failures"]:
            print("  MISS", f)
    else:
        for u in linker.link(sys.argv[1]):
            print(u)
