"""Text retrieval for B1: one document per entity description, ranked with BM25.

Usage
-----
From another script (this is how run_b1.py uses it)::

    from retrieve_text import load_index
    index = load_index()
    for doc, score in index.search("What is the homeworld of Dallet?", k=10):
        print(doc["title"], score)

Quick manual check from the command line::

    python src/retrieve_text.py "Who killed Dallet?" [k]

How it works
------------
1. ``load_index`` parses the knowledge graph.
2. ``build_corpus`` makes ONE document per entity that has text (1,036
   documents): its name and type, then its description, e.g.
   ``"Dallet (Character): Dallet acts as Kaladin's second-in-command ..."``.
   Only text goes in; no graph links (homeworld, memberOf, ...) are used.
   That is the point of the B1 baseline: the same source, without structure.
3. ``BM25`` tokenizes every document (``tokenize``) and precomputes the word
   counts that BM25 needs.
4. ``BM25.search`` tokenizes the question the same way, scores every document,
   and returns the k best. For "What is the homeworld of Dallet?" the top two
   are Dallet (9.38) and Cenn (7.31), a character whose text mentions Dallet.

BM25 in one paragraph
---------------------
A document scores points for every question word it contains. Rare words are
worth more (IDF: "dallet" appears in few documents, "army" in many). Repeating
a word helps, but less and less (controlled by k1). Long documents are
penalised a little, because they contain many words just by being long
(controlled by b). The final score is the sum over the question's words.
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


def tokenize(text: str) -> list:
    """Split a text into the lowercase search words BM25 compares.

    Parameters
    ----------
    text : str
        Any string: a question or a document.

    Returns
    -------
    list of str
        Lowercase tokens with accents removed, split on anything that is not
        a letter or digit, with stopwords and 1-character tokens dropped.
        Example: ``"Which organizations is Szeth-son-Neturo a member of?"``
        gives ``['organizations', 'szeth', 'son', 'neturo', 'member']``.

    Notes
    -----
    The same function is used for documents and questions, so both sides are
    always cut the same way. Hyphenated names are split, so a question that
    only says "Szeth" still matches the document of "Szeth-son-Neturo".
    Accent removal: NFKD splits "é" into "e" + a combining accent mark, and
    the accent marks are then dropped.
    """
    # Separate accents from their letters, drop the accents, lowercase.
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    # Cut on every run of non-alphanumeric characters; keep the useful words.
    return [w for w in re.split(r"[^a-z0-9]+", t) if len(w) > 1 and w not in STOPWORDS]


def entity_name(g: Graph, uri) -> str:
    """Return an entity's human-readable name.

    Parameters
    ----------
    g : rdflib.Graph
        The knowledge graph.
    uri : rdflib.URIRef
        An entity URI.

    Returns
    -------
    str
        The first of foaf:name (characters), schema:name (planets,
        organizations, concepts) or dcterms:title (books) that exists; if
        none does, the end of the URI with "_" turned into spaces.
    """
    for p in (FOAF.name, URIRef(S + "name"), DCTERMS.title):
        v = g.value(uri, p)
        if v is not None:
            return str(v)
    return str(uri).rsplit("/", 1)[-1].replace("_", " ")


def build_corpus(g: Graph) -> list:
    """Turn the graph's text into the document collection B1 searches.

    Parameters
    ----------
    g : rdflib.Graph
        The knowledge graph.

    Returns
    -------
    list of dict
        One dict per entity that has text, sorted by URI, with keys
        ``id`` (entity URI), ``title`` (its name), ``type`` (its class name)
        and ``text`` (``"Name (Type): description"``).

    Notes
    -----
    What goes into a document:

    - dcterms:description: biographies, book summaries, and the descriptions
      of organizations, planets, magic systems, and quote contexts;
    - for quotes, schema:text (the quote itself) is put in front of the
      context, so a quote question can be matched by the quote's words.

    The name and type go in front of every document because many
    descriptions do not repeat the entity's name.

    B1 sees ONLY this text: none of the graph's links (memberOf, homeworld,
    hasParent...) are included. That is the point of the baseline: text
    without structure.
    """
    # Collect each entity's text pieces: descriptions appended, quote texts
    # inserted at position 0 so they come first.
    docs = {}
    for s, d in g.subject_objects(DCTERMS.description):
        docs.setdefault(s, []).append(str(d))
    for s, t in g.subject_objects(URIRef(S + "text")):
        docs.setdefault(s, []).insert(0, f'"{t}"')
    out = []
    for uri in sorted(docs, key=str):
        # The class name is the end of the type URI ("...ontology#Character" ->
        # "Character"); sorted so an entity with two types always gets the same one.
        types = sorted(str(t).split("#")[-1].split("/")[-1] for t in g.objects(uri, RDF.type))
        typ = types[0] if types else "Entity"
        # quotes have no name (their URI ends in a number); call them "Quote"
        name = "Quote" if typ == "Quote" else entity_name(g, uri)
        out.append({"id": str(uri), "title": name, "type": typ,
                    "text": f"{name} ({typ}): " + " ".join(docs[uri])})
    return out


class BM25:
    """A minimal Okapi BM25 index over the corpus (no external library).

    Attributes
    ----------
    docs : list of dict
        The documents from ``build_corpus``, in index order.
    k1, b : float
        The BM25 parameters.
    tfs : list of collections.Counter
        Per document, how many times each word appears (term frequency).
    lens : list of int
        Per document, its length in tokens.
    avg_len : float
        The average document length.
    idf : dict
        Word -> inverse document frequency (high for rare words).
    """

    def __init__(self, docs: list, k1: float = BM25_K1, b: float = BM25_B):
        """Precompute everything BM25 needs from the documents.

        Parameters
        ----------
        docs : list of dict
            Documents from ``build_corpus``.
        k1 : float, optional
            Term-frequency saturation. Default ``BM25_K1`` (1.5).
        b : float, optional
            Length normalisation. Default ``BM25_B`` (0.75).

        Returns
        -------
        None

        Notes
        -----
        The IDF uses the "+1 inside the log" form (as in Lucene),
        ``log((N - df + 0.5) / (df + 0.5) + 1)``, so it is never negative,
        even for words that appear in more than half the documents.
        """
        self.docs = docs
        self.k1, self.b = k1, b
        # Word counts and length of every document.
        self.tfs = [Counter(tokenize(d["text"])) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lens) / len(self.lens)
        # df[w] = number of documents containing w (each document counts once,
        # because iterating a Counter gives each word once).
        df = Counter(w for tf in self.tfs for w in tf)
        n = len(docs)
        self.idf = {w: math.log((n - c + 0.5) / (c + 0.5) + 1) for w, c in df.items()}

    def score(self, query_tokens: list, i: int) -> float:
        """Compute the BM25 score of one document for a query.

        Parameters
        ----------
        query_tokens : list of str
            The tokenized query.
        i : int
            Index of the document in ``self.docs``.

        Returns
        -------
        float
            The BM25 score; 0.0 if no query word is in the document.

        Notes
        -----
        For each query word w found f times in a document of length L:
        ``idf(w) * f * (k1 + 1) / (f + k1 * (1 - b + b * L / avg_len))``.
        The denominator makes repeated words count less and less, and makes
        a long document need more matches for the same score.
        """
        tf, length, s = self.tfs[i], self.lens[i], 0.0
        for w in query_tokens:
            f = tf.get(w, 0)
            if f:
                norm = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                s += self.idf[w] * f * (self.k1 + 1) / norm
        return s

    def search(self, query: str, k: int) -> list:
        """Return the k documents that best match a question.

        Parameters
        ----------
        query : str
            The question text (tokenized here).
        k : int
            How many documents to return.

        Returns
        -------
        list of (dict, float)
            Up to k (document, score rounded to 4 decimals) pairs, best first.
            Documents with score 0 (no shared word) are never returned, so the
            list can be shorter than k.

        Notes
        -----
        Every document is scored (1,036 of them, which is fast enough). Ties
        are broken by document id, so the results are deterministic.
        """
        q = tokenize(query)
        # (score, id, index) triples: the id is only there to break ties.
        scored = [(self.score(q, i), self.docs[i]["id"], i) for i in range(len(self.docs))]
        scored = [x for x in scored if x[0] > 0]
        # Highest score first (hence the minus), then alphabetical id.
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(self.docs[i], round(s, 4)) for s, _, i in scored[:k]]


def load_index() -> BM25:
    """Build the BM25 index from the current knowledge graph.

    Returns
    -------
    BM25
        An index over ``build_corpus`` of knowledge/cosmere_knowledge_graph.ttl.

    Notes
    -----
    Rebuilt from the graph on every run (about 1,000 short documents, so it
    takes a few seconds). There is no separate index file that could go out
    of date when the graph changes.
    """
    g = Graph()
    g.parse(str(KG_PATH), format="turtle")
    return BM25(build_corpus(g))


# Command line: search for argv[1] and print the top k (argv[2], default 5)
# documents with their score and the start of their text.
if __name__ == "__main__":
    index = load_index()
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    print(f"{len(index.docs)} documents\n")
    for doc, score in index.search(sys.argv[1], k):
        print(f"{score:7.3f}  {doc['title']} ({doc['type']})\n         {doc['text'][:150]}...")
