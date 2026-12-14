"""Graph retrieval for S1: the facts (links) around the entities of a question.

Usage
-----
From another script (this is how run_s1.py uses it)::

    from retrieve_kg import load_retriever
    r = load_retriever()
    out = r.retrieve("Who are the grandparents of Gavinor Kholin?", n=60)
    out["context"]      # the facts as text lines, given to the LLM

Quick manual check from the command line::

    python src/retrieve_kg.py "Who are the grandparents of Gavinor Kholin?" [n]

How it works (the four steps of S1 retrieval)
---------------------------------------------
1. Link (``Linker.link``, in link_entities.py): question -> entity URIs.
   "...Gavinor Kholin?" -> ``res:character/Gavinor_Kholin``.
2. Collect candidates (``KGRetriever.candidates``): with two small SPARQL
   queries, every link fact within 2 hops of a linked entity.
     - hop 1: links that leave or arrive at Gavinor
       (Gavinor -- has parent --> Elhokar);
     - hop 2: links that leave each hop-1 neighbour
       (Elhokar -- has parent --> Gavilar). This is where a grandparent
       question's answer lives.
3. Rank (``KGRetriever.rank``): sort the candidates so the useful facts come
   first. Facts that connect two linked entities beat facts whose relation the
   question names ("grandparents" ~ "has parent"), which beat other hop-1
   facts, which beat other hop-2 facts. Keep the top n (60 in the final runs).
4. Verbalize (``KGRetriever.verbalize``): write each kept fact as a line of
   text with names instead of URIs, grouped by subject::

       Gavinor Kholin — has parent — Elhokar Kholin.
       Elhokar Kholin — has parent — Gavilar Kholin.
       Elhokar Kholin — has parent — Navani Kholin.

The LLM then answers from these lines. Only links between entities are ever
retrieved: no descriptions, names-as-facts, types or URLs. "S1 = the graph's
structure only" is the point of the comparison with B1 (text only).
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
#   OUT_QUERY: "everything ?e points to"   (?e ?p ?o), objects that are URIs only
#   IN_QUERY:  "everything pointing to ?e" (?s ?p ?e)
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
# (100 > 10 + 5, and 10 > 5, so a higher tier can never be outscored by lower ones.)
W_BRIDGE, W_RELATION, W_HOP1 = 100, 10, 5


def relation_words(label: str, class_words: set) -> set:
    """Return the words of a property label that identify the relation.

    Parameters
    ----------
    label : str
        A property label, e.g. ``"practices investiture"``.
    class_words : set of str
        Normalized class names of the ontology ("character", "book", ...).

    Returns
    -------
    set of str
        The label's normalized words with at least 4 letters that are not
        class names, e.g. ``{"practices", "investiture"}``.

    Notes
    -----
    Class names are dropped because they say what kind of thing is involved,
    not which relation: "point-of-view character" must not match "the
    character who said...". Words shorter than 4 letters ("of", "in", "has")
    are too common to identify a relation.
    """
    return {w for w in norm(label).split() if len(w) >= 4 and w not in class_words}


def mentions_relation(question_words: list, rel_words: set) -> bool:
    """Decide whether a question talks about a given relation.

    Parameters
    ----------
    question_words : list of str
        Normalized words of the question, with ``RELATION_SYNONYMS`` applied.
    rel_words : set of str
        ``relation_words`` of one property.

    Returns
    -------
    bool
        True if any question word and any relation word share a stem: one
        contains the other ("parents" / "parent", "grandparents" / "parent")
        or they share their first 6 letters ("introduced" / "introduction").

    Notes
    -----
    A crude stand-in for stemming that needs no extra library. It only
    affects the ranking (the W_RELATION bonus), never which facts are
    candidates.
    """
    for q in question_words:
        for r in rel_words:
            if r in q or q in r or (len(q) >= 6 and q[:6] == r[:6]):
                return True
    return False


class KGRetriever:
    """Retrieves, ranks and writes out the facts around the entities of a question.

    Attributes
    ----------
    g : rdflib.Graph
        The knowledge graph.
    linker : Linker
        The entity linker built on the same graph.
    props : dict of URIRef -> str
        Every owl:ObjectProperty (the "link" properties) with its label,
        e.g. ``cosmere:hasParent -> "has parent"``. Facts whose predicate is
        not in here are never retrieved.
    symmetric : set of URIRef
        The owl:SymmetricProperty properties (hasSibling, hasRelative). They
        are stored in one direction only, so the retriever writes them in both.
    class_words : set of str
        Normalized words of every class name, used by ``relation_words``.
    """

    def __init__(self, g: Graph):
        """Read everything the retriever needs from the graph and its ontology.

        Parameters
        ----------
        g : rdflib.Graph
            The knowledge graph.

        Returns
        -------
        None
        """
        self.g = g
        self.linker = Linker(g)
        # Label of each link property; the end of its URI if it has no label.
        self.props = {p: str(g.value(p, RDFS.label) or p.split("#")[-1])
                      for p in g.subjects(RDF.type, OWL.ObjectProperty)}
        self.symmetric = set(g.subjects(RDF.type, OWL.SymmetricProperty))
        # Class names split into words: "InvestitureAbility" -> "investiture", "ability".
        self.class_words = {w for c in g.subjects(RDF.type, OWL.Class)
                            for w in norm(re.sub(r"([a-z])([A-Z])", r"\1 \2",
                                                 str(c).split("#")[-1].split("/")[-1])).split()}

    def name(self, uri) -> str:
        """Return the text used for an entity in the verbalized facts.

        Parameters
        ----------
        uri : rdflib.URIRef
            An entity URI.

        Returns
        -------
        str
            Its name (foaf:name, schema:name or dcterms:title). Quotes have no
            name, so they are written as ``'the quote "<first 8 words>..."'``.
            Otherwise, the end of the URI with "_" turned into spaces.
        """
        for p in (FOAF.name, URIRef(S + "name"), DCTERMS.title):
            v = self.g.value(uri, p)
            if v is not None:
                return str(v)
        text = self.g.value(uri, URIRef(S + "text"))
        if text is not None:
            words = str(text).split()
            return 'the quote "' + " ".join(words[:8]) + ('..."' if len(words) > 8 else '"')
        return str(uri).rsplit("/", 1)[-1].replace("_", " ")

    def out_links(self, e) -> list:
        """Return the link facts that leave an entity.

        Parameters
        ----------
        e : rdflib.URIRef
            An entity URI.

        Returns
        -------
        list of (URIRef, URIRef, URIRef)
            ``(e, p, o)`` triples where p is a link property (in ``props``).
        """
        return [(e, p, o) for p, o in self.g.query(OUT_QUERY, initBindings={"e": e})
                if p in self.props]

    def in_links(self, e) -> list:
        """Return the link facts that arrive at an entity.

        Parameters
        ----------
        e : rdflib.URIRef
            An entity URI.

        Returns
        -------
        list of (URIRef, URIRef, URIRef)
            ``(s, p, e)`` triples where p is a link property (in ``props``).
        """
        return [(s, p, e) for s, p in self.g.query(IN_QUERY, initBindings={"e": e})
                if p in self.props]

    def candidates(self, entities: list) -> dict:
        """Collect every link fact within 2 hops of the linked entities.

        Parameters
        ----------
        entities : list of str
            The linked entity URIs.

        Returns
        -------
        dict of (URIRef, URIRef, URIRef) -> int
            Each candidate fact with its hop:

            - 1: links leaving or arriving at a linked entity;
            - 2: links LEAVING a hop-1 neighbour.

        Notes
        -----
        Hop 2 is outgoing only. The incoming links of a neighbour such as
        Roshar (homeworld of 1,126 characters) would flood the result and are
        rarely needed. A fact found at both hops keeps hop 1: ``setdefault``
        does not overwrite an existing entry.
        """
        facts, neighbours = {}, set()
        # Hop 1: both directions; the neighbour is whichever end is not e.
        for e in map(URIRef, entities):
            for s, p, o in self.out_links(e) + self.in_links(e):
                facts[(s, p, o)] = 1
                neighbours.add(o if s == e else s)
        # Hop 2: outgoing links of every neighbour.
        for n in neighbours:
            for t in self.out_links(n):
                facts.setdefault(t, 2)
        return facts

    def rank(self, question: str, entities: list, facts: dict) -> list:
        """Sort the candidate facts from most to least useful for the question.

        Parameters
        ----------
        question : str
            The question text.
        entities : list of str
            The linked entity URIs.
        facts : dict
            The candidates from ``candidates`` (fact -> hop).

        Returns
        -------
        list of (URIRef, URIRef, URIRef)
            All candidate facts, best first.

        Notes
        -----
        Points per fact:

        - ``W_BRIDGE`` (100) if the fact lies on a path between two different
          linked entities. For "Which members of 'Vriztl Guild' have Roshar as
          their homeworld?", both "Ulvlk — member of — Vriztl Guild" and
          "Ulvlk — homeworld — Roshar" score this, because Ulvlk touches both
          linked entities (Ulvlk is a "bridge").
        - ``W_RELATION`` (10) if the question mentions the fact's relation
          ("homeworld", "parents", "member", "introduced", ...).
        - ``W_HOP1`` (5) for hop-1 facts.

        Ties are broken by hop (1 before 2), then by the triple's text, so the
        order is always the same.
        """
        linked = {URIRef(e) for e in entities}
        # The question's words with synonyms mapped ("belongs" -> "member"),
        # then the set of properties the question seems to ask about.
        qwords = [RELATION_SYNONYMS.get(w, w) for w in norm(question).split()]
        asked = {p for p, label in self.props.items()
                 if mentions_relation(qwords, relation_words(label, self.class_words))}
        # a neighbour is a "bridge" if it connects to two different linked entities.
        # touches[node] = the linked entities that node has a fact with.
        touches = {}
        for (s, p, o) in facts:
            for node, other in ((s, o), (o, s)):
                if node not in linked and other in linked:
                    touches.setdefault(node, set()).add(other)
        bridges = {n for n, ends in touches.items() if len(ends) >= 2}

        def score(t):
            """Score one candidate fact.

            Parameters
            ----------
            t : tuple of (URIRef, URIRef, URIRef)
                One candidate (s, p, o) fact.

            Returns
            -------
            tuple of (int, int)
                (points, -hop): higher is better on both. Points as described
                in ``rank``; -hop puts hop 1 before hop 2 on equal points.
            """
            s, p, o = t
            hop = facts[t]
            # On a path: touches a bridge, or directly joins two linked entities.
            on_path = (s in bridges or o in bridges) or (s in linked and o in linked and s != o)
            # True/False multiply as 1/0, so each bonus is either added or not.
            return (W_BRIDGE * on_path + W_RELATION * (p in asked) + W_HOP1 * (hop == 1), -hop)
        # Negating the score makes sorted() (ascending) put the best first;
        # str(t) breaks any remaining tie alphabetically.
        return sorted(facts, key=lambda t: (tuple(-x for x in score(t)), str(t)))

    def retrieve(self, question: str, n: int, entities: list = None) -> dict:
        """Run the full S1 retrieval for one question: link, collect, rank, verbalize.

        Parameters
        ----------
        question : str
            The question text.
        n : int
            Maximum number of facts to keep (60 in the final runs).
        entities : list of str, optional
            Linked URIs to use instead of running the linker. The "gold-linked"
            oracle variant passes the question's gold topics here.

        Returns
        -------
        dict
            ``entities`` (the linked URIs), ``triples`` (kept facts as
            [s, p, o] strings; symmetric facts appear in both directions),
            ``retrieved`` (every entity in the kept facts, in order) and
            ``context`` (the facts as text, see ``verbalize``).

        Notes
        -----
        ``triples`` and ``retrieved`` are saved with each result so that
        evaluate.py can compute evidence recall and grounding.
        """
        if entities is None:
            entities = self.linker.link(question)
        facts = self.candidates(entities)
        kept = self.rank(question, entities, facts)[:n]
        triples = []
        for s, p, o in kept:
            triples.append([str(s), str(p), str(o)])
            if p in self.symmetric:
                triples.append([str(o), str(p), str(s)])
        # Both ends of every kept fact, without duplicates, in first-seen order.
        nodes = list(dict.fromkeys(x for s, _, o in kept for x in (str(s), str(o))))
        return {"entities": entities, "triples": triples, "retrieved": nodes,
                "context": self.verbalize(kept)}

    def verbalize(self, kept: list) -> str:
        """Write the kept facts as plain text lines for the LLM.

        Parameters
        ----------
        kept : list of (URIRef, URIRef, URIRef)
            The kept facts, in rank order.

        Returns
        -------
        str
            One fact per line, ``"Subject — relation label — Object."``,
            grouped by subject (subjects in order of first appearance). A
            symmetric fact also gets a line in the other direction.
            ``"(no facts found)"`` if ``kept`` is empty.

        Notes
        -----
        Names are used instead of URIs, so the model reads e.g.
        "Gavinor Kholin — has parent — Elhokar Kholin.". Grouping by subject
        puts all facts about one entity together, which is easier to read than
        the raw rank order. Identical lines are written once.
        """
        if not kept:
            return "(no facts found)"
        # Group facts by subject; dicts keep insertion order, so groups appear
        # in the order their subject first shows up in the ranking.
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


def load_retriever() -> KGRetriever:
    """Load the knowledge graph and build a KGRetriever on it.

    Returns
    -------
    KGRetriever
        A retriever over knowledge/cosmere_knowledge_graph.ttl.
    """
    g = Graph()
    g.parse(str(KG_PATH), format="turtle")
    return KGRetriever(g)


# Command line: retrieve for argv[1], keeping argv[2] facts (default 30),
# and print the linked entities and the verbalized facts.
if __name__ == "__main__":
    r = load_retriever()
    out = r.retrieve(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30)
    print("linked:", out["entities"], "\n")
    print(out["context"])
