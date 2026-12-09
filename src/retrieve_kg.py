"""Graph retrieval for S1: the facts (links) around the entities of a question.

Usage (quick manual check):
    python src/retrieve_kg.py "Who are the grandparents of Gavinor Kholin?" [n]
"""
import re
import sys

from rdflib import Graph, URIRef, OWL, RDF, RDFS
from rdflib.plugins.sparql import prepareQuery
from rdflib.namespace import DCTERMS, FOAF

from link_entities import KG_PATH, Linker, norm

# schema.org namespace (schema:name for organizations and concepts, schema:text for quotes).
S = "http://schema.org/"

# The two SPARQL queries S1 retrieval is built from. Each runs with ?e bound
# to one entity (initBindings), so rdflib answers it from its indexes; the
# property filter is applied in Python against the ontology's
# owl:ObjectProperty list, so only links are kept: types, URLs, names and
# descriptions are never retrieved (S1 = graph links only).
# (One query with VALUES for all entities and properties gives the same
# result, but rdflib evaluates it ~100x slower: 30-60 s per question.)
OUT_QUERY = prepareQuery("SELECT ?p ?o WHERE { ?e ?p ?o . FILTER(isIRI(?o)) }")
IN_QUERY = prepareQuery("SELECT ?s ?p WHERE { ?s ?p ?e . }")

# Question words that name a relation with a different word than the
# ontology label. Small and hand-made; everything else is matched against the
# property labels themselves (see relation_words).
RELATION_SYNONYMS = {"said": "spoken", "says": "spoken", "belongs": "member",
                     "belong": "member", "based": "world"}

# Ranking weights (see KGRetriever.rank). Only their order matters:
# a fact on a path between two linked entities > a fact whose relation the
# question asks about > any other hop-1 fact > any other hop-2 fact.
W_BRIDGE, W_RELATION, W_HOP1 = 100, 10, 5


# relation_words(label, class_words)
# Input:  label - a property label, e.g. "practices investiture";
#         class_words - normalized class names of the ontology ("character", "book"...).
# Output: set of its normalized words of at least 4 letters that are not class
#         names ("practices", "investiture").
# Notes:  class names are dropped because they say what kind of thing is
#         involved, not which relation: "point-of-view character" must not
#         match "the character who said...".
def relation_words(label: str, class_words: set) -> set:
    return {w for w in norm(label).split() if len(w) >= 4 and w not in class_words}


# mentions_relation(question_words, rel_words)
# Input:  question_words - normalized words of the question (synonyms mapped);
#         rel_words - relation_words of one property.
# Output: bool - True if a question word and a relation word share a stem:
#         one contains the other ("parents"/"parent", "grandparents"/"parent",
#         "introduced"/"introduced") or they share their first 6 letters.
def mentions_relation(question_words: list, rel_words: set) -> bool:
    for q in question_words:
        for r in rel_words:
            if r in q or q in r or (len(q) >= 6 and q[:6] == r[:6]):
                return True
    return False


# KGRetriever
# Retrieves, ranks and writes out the facts around the entities of a question.
class KGRetriever:
    # __init__(g)
    # Input:  g - the knowledge graph.
    # Output: a retriever with the graph, a Linker, each link property's label,
    #         the set of symmetric properties and the class-name words (all
    #         read from the ontology).
    def __init__(self, g: Graph):
        self.g = g
        self.linker = Linker(g)
        self.props = {p: str(g.value(p, RDFS.label) or p.split("#")[-1])
                      for p in g.subjects(RDF.type, OWL.ObjectProperty)}
        self.symmetric = set(g.subjects(RDF.type, OWL.SymmetricProperty))
        self.class_words = {w for c in g.subjects(RDF.type, OWL.Class)
                            for w in norm(re.sub(r"([a-z])([A-Z])", r"\1 \2",
                                                 str(c).split("#")[-1].split("/")[-1])).split()}

    # name(uri)
    # Input:  uri - an entity URI.
    # Output: str - its name; quotes (which have no name) are written as
    #         'the quote "<first words>..."'.
    def name(self, uri) -> str:
        for p in (FOAF.name, URIRef(S + "name"), DCTERMS.title):
            v = self.g.value(uri, p)
            if v is not None:
                return str(v)
        text = self.g.value(uri, URIRef(S + "text"))
        if text is not None:
            words = str(text).split()
            return 'the quote "' + " ".join(words[:8]) + ('..."' if len(words) > 8 else '"')
        return str(uri).rsplit("/", 1)[-1].replace("_", " ")

    # out_links(e)
    # Input:  e - an entity URIRef.
    # Output: list of (s, p, o) link triples LEAVING e (OUT_QUERY, links only).
    def out_links(self, e) -> list:
        return [(e, p, o) for p, o in self.g.query(OUT_QUERY, initBindings={"e": e})
                if p in self.props]

    # in_links(e)
    # Input:  e - an entity URIRef.
    # Output: list of (s, p, o) link triples ARRIVING at e (IN_QUERY, links only).
    def in_links(self, e) -> list:
        return [(s, p, e) for s, p in self.g.query(IN_QUERY, initBindings={"e": e})
                if p in self.props]

    # candidates(entities)
    # Input:  entities - list of linked entity URIs (strings).
    # Output: dict {(s, p, o) URIRef triple -> hop (1 or 2)}, every link fact
    #         within 2 hops of a linked entity:
    #           hop 1 - links leaving or arriving at the entity;
    #           hop 2 - links LEAVING each hop-1 neighbour.
    # Notes:  hop 2 is outgoing only: incoming links of a neighbour such as
    #         Roshar (homeworld of 1,126 characters) would flood the result
    #         and are rarely needed. A fact found at both hops keeps hop 1.
    def candidates(self, entities: list) -> dict:
        facts, neighbours = {}, set()
        for e in map(URIRef, entities):
            for s, p, o in self.out_links(e) + self.in_links(e):
                facts[(s, p, o)] = 1
                neighbours.add(o if s == e else s)
        for n in neighbours:
            for t in self.out_links(n):
                facts.setdefault(t, 2)
        return facts

    # rank(question, entities, facts)
    # Input:  question - question text; entities - linked URIs; facts - from candidates().
    # Output: list of (s, p, o) triples, best first.
    # Notes:  score = W_BRIDGE if the fact lies on a path between two different
    #         linked entities (e.g. "Ulvlk member of Vriztl Guild" and "Ulvlk
    #         homeworld Roshar" when both the guild and Roshar are in the
    #         question), + W_RELATION if the question mentions the fact's
    #         relation ("homeworld", "parents", "member", "introduced"...),
    #         + W_HOP1 for hop-1 facts. Ties are broken by hop, then by the
    #         triple's text, so the order is deterministic.
    def rank(self, question: str, entities: list, facts: dict) -> list:
        linked = {URIRef(e) for e in entities}
        qwords = [RELATION_SYNONYMS.get(w, w) for w in norm(question).split()]
        asked = {p for p, label in self.props.items()
                 if mentions_relation(qwords, relation_words(label, self.class_words))}
        # a neighbour is a "bridge" if it connects to two different linked entities
        touches = {}
        for (s, p, o) in facts:
            for node, other in ((s, o), (o, s)):
                if node not in linked and other in linked:
                    touches.setdefault(node, set()).add(other)
        bridges = {n for n, ends in touches.items() if len(ends) >= 2}

        # score(t)
        # Input:  t - one candidate (s, p, o) triple.
        # Output: (points, -hop) - higher is better; see the Notes above.
        def score(t):
            s, p, o = t
            hop = facts[t]
            on_path = (s in bridges or o in bridges) or (s in linked and o in linked and s != o)
            return (W_BRIDGE * on_path + W_RELATION * (p in asked) + W_HOP1 * (hop == 1), -hop)
        return sorted(facts, key=lambda t: (tuple(-x for x in score(t)), str(t)))

    # retrieve(question, n, entities=None)
    # Input:  question - question text; n - maximum number of facts to keep;
    #         entities - linked URIs to use instead of the linker (the
    #         "perfect linking" variant passes the gold topics here).
    # Output: dict {"entities": linked URIs, "triples": kept facts as
    #         [s, p, o] strings (symmetric facts in both directions),
    #         "retrieved": every entity in the kept facts, "context": the facts
    #         written as text (see verbalize)}.
    def retrieve(self, question: str, n: int, entities: list = None) -> dict:
        if entities is None:
            entities = self.linker.link(question)
        facts = self.candidates(entities)
        kept = self.rank(question, entities, facts)[:n]
        triples = []
        for s, p, o in kept:
            triples.append([str(s), str(p), str(o)])
            if p in self.symmetric:
                triples.append([str(o), str(p), str(s)])
        nodes = list(dict.fromkeys(x for s, _, o in kept for x in (str(s), str(o))))
        return {"entities": entities, "triples": triples, "retrieved": nodes,
                "context": self.verbalize(kept)}

    # verbalize(kept)
    # Input:  kept - list of (s, p, o) triples in rank order.
    # Output: str - one fact per line, "Subject — relation label — Object.",
    #         grouped by subject (subjects in order of first appearance).
    #         A symmetric fact gets a second line in the other direction.
    #         "(no facts found)" if kept is empty.
    # Notes:  names, not URIs, so the model reads e.g.
    #         "Gavinor Kholin — has parent — Elhokar Kholin."
    def verbalize(self, kept: list) -> str:
        if not kept:
            return "(no facts found)"
        groups = {}
        for s, p, o in kept:
            groups.setdefault(s, []).append((s, p, o))
            if p in self.symmetric:
                groups.setdefault(o, []).append((o, p, s))
        lines = []
        for facts in groups.values():
            for s, p, o in facts:
                line = f"{self.name(s)} — {self.props[p]} — {self.name(o)}."
                if line not in lines:
                    lines.append(line)
        return "\n".join(lines)


# load_retriever()
# Input:  none (reads knowledge/cosmere_knowledge_graph.ttl).
# Output: a KGRetriever over the current graph.
def load_retriever() -> KGRetriever:
    g = Graph()
    g.parse(str(KG_PATH), format="turtle")
    return KGRetriever(g)


if __name__ == "__main__":
    r = load_retriever()
    out = r.retrieve(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30)
    print("linked:", out["entities"], "\n")
    print(out["context"])
