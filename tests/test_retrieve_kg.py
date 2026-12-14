"""Tests for the entity linker (src/link_entities.py) and the graph retriever (src/retrieve_kg.py).

Usage
-----
    python tests/test_retrieve_kg.py

No test framework is needed: one "OK" / "BAD" line per check, then a failure
count; the exit code is 1 if any check fails.

How it works
------------
The real graph is not needed. ``TTL`` is a tiny hand-made graph with the same
shape as the real one (ontology classes and labelled link properties, names,
an alias, a quote and a description), built so that each rule of the linker
and the retriever can be checked in isolation:

- linking: longest name wins ("Shallan Davar" over "Shallan"), aliases,
  lowercase words and ontology words are not entities, quotes are found by
  their text (also when cut short with "...");
- retrieval: hop-1 links in both directions, hop-2 links outgoing only,
  symmetric facts in both directions, descriptions never retrieved, and the
  ranking rules (asked relation first, path between two linked entities
  first, class words do not count as relation words);
- the gold-entity bypass and the empty-context message.

The family in the mini graph: Old -> parent of Lin -> parent of Shallan;
Jasnah is Shallan's sibling; Ghost and Other are both from Roshar, and Ghost
is in the Ghostbloods.
"""
import sys
from pathlib import Path

from rdflib import Graph

# Make src/ importable without installing anything.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from link_entities import Linker  # noqa: E402
from retrieve_kg import KGRetriever  # noqa: E402

# A miniature version of the real ontology and data: a few classes and link
# properties with labels (hasSibling symmetric), names, one alias, one quote,
# and one description that must never be retrieved (S1 = links only).
# Special entities: r:ShallanB ("Shallan") tests the longest match; r:Inv
# ("Investiture") tests ontology words; r:Book (with povCharacter) tests that
# the class word "character" does not count as a relation word.
TTL = """
@prefix c: <http://ex/o#> . @prefix r: <http://ex/r/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix foaf: <http://xmlns.com/foaf/0.1/> . @prefix schema: <http://schema.org/> .
@prefix dcterms: <http://purl.org/dc/terms/> .
c:Character a owl:Class . c:Planet a owl:Class . c:Organization a owl:Class .
c:homeworld a owl:ObjectProperty ; rdfs:label "homeworld" .
c:memberOf a owl:ObjectProperty ; rdfs:label "member of" .
c:hasParent a owl:ObjectProperty ; rdfs:label "has parent" .
c:hasSibling a owl:ObjectProperty, owl:SymmetricProperty ; rdfs:label "has sibling" .
c:spokenBy a owl:ObjectProperty ; rdfs:label "spoken by" .
c:povCharacter a owl:ObjectProperty ; rdfs:label "point-of-view character" .
c:practicesInvestiture a owl:ObjectProperty ; rdfs:label "practices investiture" .
r:Shallan a c:Character ; foaf:name "Shallan Davar" ; schema:alternateName "Veil" ;
    c:homeworld r:Roshar ; c:hasParent r:Lin ; dcterms:description "An artist from Jah Keved." .
r:ShallanB a c:Character ; foaf:name "Shallan" .
r:Lin a c:Character ; foaf:name "Lin Davar" ; c:hasParent r:Old .
r:Old a c:Character ; foaf:name "Old Davar" .
r:Jasnah a c:Character ; foaf:name "Jasnah" ; c:hasSibling r:Shallan .
r:Ghost a c:Character ; foaf:name "Ghost" ; c:memberOf r:Guild ; c:homeworld r:Roshar .
r:Other a c:Character ; foaf:name "Other" ; c:homeworld r:Roshar .
r:Roshar a c:Planet ; foaf:name "Roshar" .
r:Guild a c:Organization ; schema:name "Ghostbloods" .
r:Inv a c:Organization ; schema:name "Investiture" .
r:Book a c:Organization ; schema:name "Book" ; c:povCharacter r:Shallan .
r:Q1 schema:text "Life before death. Strength before weakness." ; c:spokenBy r:Shallan .
"""
# Namespace of the mini graph's entities, to write expected URIs briefly.
R = "http://ex/r/"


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
    """Build the mini graph, run every check, and exit with the outcome.

    Returns
    -------
    None
        Exits the process: code 0 if every check passes, 1 otherwise.
    """
    g = Graph()
    g.parse(data=TTL, format="turtle")
    L = Linker(g)
    f = 0
    # --- entity linking ---
    f += check("longest name wins over its prefix",
               L.link("Who are the parents of Shallan Davar?") == [R + "Shallan"])
    f += check("aliases are linked", L.link("What is the homeworld of Veil?") == [R + "Shallan"])
    f += check("lowercase words are not entity mentions",
               L.link("Which ghostbloods are there?") == [])
    f += check("ontology words are not entity mentions ('Investiture')",
               L.link("What forms of Investiture does Jasnah practice?") == [R + "Jasnah"])
    f += check("quote linked from its text",
               L.link('Who said: "Life before death. Strength before weakness."?') == [R + "Q1"])
    f += check("truncated quote linked",
               L.link('Who said: "Life before death. Strength..."?') == [R + "Q1"])

    # --- retrieval ---
    # One generous retrieval (n=50 keeps every candidate) to check what is collected.
    K = KGRetriever(g)
    out = K.retrieve("Who are the grandparents of Shallan Davar?", 50)
    trip = {tuple(t) for t in out["triples"]}
    P = "http://ex/o#"
    f += check("hop 1 outgoing found", (R + "Shallan", P + "hasParent", R + "Lin") in trip)
    f += check("hop 1 incoming found", (R + "Jasnah", P + "hasSibling", R + "Shallan") in trip)
    f += check("hop 2 outgoing found (grandparent)", (R + "Lin", P + "hasParent", R + "Old") in trip)
    # Other's only link is "Other homeworld Roshar", an INCOMING link of the
    # hop-1 neighbour Roshar, which hop 2 must not follow.
    f += check("hop 2 incoming NOT followed (other Roshar natives)",
               not any(t[0] == R + "Other" for t in trip))
    f += check("symmetric fact stored in both directions",
               (R + "Shallan", P + "hasSibling", R + "Jasnah") in trip)
    f += check("descriptions never retrieved (links only)", "artist" not in out["context"])
    f += check("facts written with names and labels",
               "Shallan Davar — has parent — Lin Davar." in out["context"])
    # Ranking checks: keep only the top 2 facts and see which ones they are.
    top = K.retrieve("Who are the grandparents of Shallan Davar?", 2)["triples"]
    f += check("relation asked about ranks first ('grandparents' -> has parent)",
               all(t[1] == P + "hasParent" for t in top))
    both = K.retrieve("Which members of Ghostbloods have Roshar as their homeworld?", 2)["triples"]
    f += check("facts on a path between two linked entities rank first",
               {t[0] for t in both} == {R + "Ghost"})
    q = K.retrieve('What is the homeworld of the character who said: "Life before death. Strength before weakness."?', 2)
    f += check("class words do not match relations ('character' vs point-of-view character)",
               all(t[1] != P + "povCharacter" for t in q["triples"]))
    # Oracle linking and the no-entity case.
    f += check("gold entities bypass the linker",
               K.retrieve("nothing to link here", 5, entities=[R + "Lin"])["entities"] == [R + "Lin"])
    f += check("no entity -> empty context", K.retrieve("nothing to link here", 5)["context"] == "(no facts found)")
    print(f"\n{f} failure(s)")
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
