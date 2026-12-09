"""Text retrieval for B1: one document per entity description, ranked with BM25.

Usage (quick manual check):
    python src/retrieve_text.py "Who killed Dallet?" [k]
"""
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from rdflib import Graph, RDF, URIRef
from rdflib.namespace import DCTERMS, FOAF

# Project folders and files (paths are built from this file's location, so
# the script works from any working directory).
ROOT = Path(__file__).resolve().parent.parent
KG_PATH = ROOT / "knowledge" / "cosmere_knowledge_graph.ttl"
# schema.org namespace (schema:name, schema:text, schema:alternateName...).
S = "http://schema.org/"

# Standard BM25 parameters (Robertson & Zaragoza). k1 controls how fast repeated
# words stop adding score; b controls how much long documents are penalized.
# Not tuned: the defaults are what a standard text-RAG baseline uses.
BM25_K1 = 1.5
BM25_B = 0.75

# Common English words that carry no meaning for search. Removing them stops
# "the", "of", "which" from deciding the ranking. Kept short on purpose: domain
# words in questions ("homeworld", "organization") are NOT removed.
STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "from",
    "and", "or", "is", "are", "was", "were", "be", "been", "it", "its", "as",
    "that", "this", "these", "those", "who", "whom", "what", "which", "where",
    "when", "how", "do", "does", "did", "has", "have", "had", "he", "she", "they",
    "his", "her", "their", "them", "him", "s", "first", "there",
}


# tokenize(text)
# Input:  text - any string (a question or a document).
# Output: list[str] - lowercase word tokens, accents removed, split on anything
#         that is not a letter or digit, stopwords and 1-character tokens dropped.
# Notes:  the same function is used for documents and queries, so they always
#         match the same way. Hyphenated names are split ("Szeth-son-Neturo" ->
#         "szeth", "son", "neturo"), so a question saying "Szeth" still matches.
def tokenize(text: str) -> list:
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    return [w for w in re.split(r"[^a-z0-9]+", t) if len(w) > 1 and w not in STOPWORDS]


# entity_name(g, uri)
# Input:  g - the graph; uri - an entity URI.
# Output: str - the entity's name (foaf:name, schema:name or dcterms:title),
#         or the end of the URI if it has none.
def entity_name(g: Graph, uri) -> str:
    for p in (FOAF.name, URIRef(S + "name"), DCTERMS.title):
        v = g.value(uri, p)
        if v is not None:
            return str(v)
    return str(uri).rsplit("/", 1)[-1].replace("_", " ")


# build_corpus(g)
# Input:  g - the knowledge graph.
# Output: list of document dicts {"id": entity URI, "title": name, "type":
#         class name, "text": "Name (Type): description"}, sorted by id.
# Notes:  ONE document per entity that has text:
#           - dcterms:description (biographies, book summaries, organization,
#             planet and magic descriptions, quote contexts);
#           - for quotes, schema:text (the quote itself) is added in front of the
#             context, so quote questions can be matched by their words.
#         The name and type are put in front of every document because many
#         descriptions do not repeat the entity's name.
#         B1 sees ONLY this text: none of the graph's links (memberOf,
#         homeworld, hasParent...) are included. That is the point of the
#         baseline: text without structure.
def build_corpus(g: Graph) -> list:
    docs = {}
    for s, d in g.subject_objects(DCTERMS.description):
        docs.setdefault(s, []).append(str(d))
    for s, t in g.subject_objects(URIRef(S + "text")):
        docs.setdefault(s, []).insert(0, f'"{t}"')
    out = []
    for uri in sorted(docs, key=str):
        types = sorted(str(t).split("#")[-1].split("/")[-1] for t in g.objects(uri, RDF.type))
        typ = types[0] if types else "Entity"
        # quotes have no name (their URI ends in a number); call them "Quote"
        name = "Quote" if typ == "Quote" else entity_name(g, uri)
        out.append({"id": str(uri), "title": name, "type": typ,
                    "text": f"{name} ({typ}): " + " ".join(docs[uri])})
    return out


# BM25
# A minimal Okapi BM25 index over the corpus (no external library).
class BM25:
    # __init__(docs, k1, b)
    # Input:  docs - list of document dicts from build_corpus;
    #         k1, b - BM25 parameters (defaults BM25_K1, BM25_B).
    # Output: an index object (term frequencies, document frequencies, lengths).
    # Notes:  IDF uses the "+1 inside the log" form (as in Lucene), so it is never
    #         negative, even for words that appear in more than half the documents.
    def __init__(self, docs: list, k1: float = BM25_K1, b: float = BM25_B):
        self.docs = docs
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d["text"])) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lens) / len(self.lens)
        df = Counter(w for tf in self.tfs for w in tf)
        n = len(docs)
        self.idf = {w: math.log((n - c + 0.5) / (c + 0.5) + 1) for w, c in df.items()}

    # score(query_tokens, i)
    # Input:  query_tokens - tokenized query; i - document index.
    # Output: float - the BM25 score of document i for this query (0 if no word matches).
    def score(self, query_tokens: list, i: int) -> float:
        tf, length, s = self.tfs[i], self.lens[i], 0.0
        for w in query_tokens:
            f = tf.get(w, 0)
            if f:
                norm = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                s += self.idf[w] * f * (self.k1 + 1) / norm
        return s

    # search(query, k)
    # Input:  query - question text; k - how many documents to return.
    # Output: list of up to k (document dict, score) pairs, best first. Documents
    #         with score 0 (no shared word) are never returned.
    # Notes:  ties are broken by document id, so results are deterministic.
    def search(self, query: str, k: int) -> list:
        q = tokenize(query)
        scored = [(self.score(q, i), self.docs[i]["id"], i) for i in range(len(self.docs))]
        scored = [x for x in scored if x[0] > 0]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(self.docs[i], round(s, 4)) for s, _, i in scored[:k]]


# load_index()
# Input:  none (reads knowledge/cosmere_knowledge_graph.ttl).
# Output: a BM25 index over build_corpus() of the current graph.
# Notes:  rebuilt from the graph on every run (about 1,000 short documents, so it
#         takes a few seconds); there is no separate index file that could go
#         out of date.
def load_index() -> BM25:
    g = Graph()
    g.parse(str(KG_PATH), format="turtle")
    return BM25(build_corpus(g))


if __name__ == "__main__":
    index = load_index()
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    print(f"{len(index.docs)} documents\n")
    for doc, score in index.search(sys.argv[1], k):
        print(f"{score:7.3f}  {doc['title']} ({doc['type']})\n         {doc['text'][:150]}...")
