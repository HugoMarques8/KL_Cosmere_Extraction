"""Usage: python tests/test_retrieve_kg.py

Checks the entity linker (src/link_entities.py) and the graph retriever
(src/retrieve_kg.py) on a tiny hand-made graph (the real graph is not needed).
Exits with 1 on failure.
"""
import sys
from pathlib import Path

from rdflib import Graph

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from link_entities import Linker  # noqa: E402
from retrieve_kg import KGRetriever  # noqa: E402

# A miniature version of the real ontology and data: a few classes and link
# properties with labels (hasSibling symmetric), names, one alias, one quote,
# and one description that must never be retrieved (S1 = links only).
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
R = "http://ex/r/"


# check(desc, ok)
# Input:  desc - what is being checked; ok - whether it passed.
# Output: int - 0 if ok, 1 if not; prints a line.
def check(desc: str, ok: bool) -> int:
    print(f"{'OK ' if ok else 'BAD'} {desc}")
    return 0 if ok else 1


# main()
# Input:  none.
# Output: none; prints one line per check and exits with 1 if any fails.
def main():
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
    K = KGRetriever(g)
    out = K.retrieve("Who are the grandparents of Shallan Davar?", 50)
    trip = {tuple(t) for t in out["triples"]}
    P = "http://ex/o#"
    f += check("hop 1 outgoing found", (R + "Shallan", P + "hasParent", R + "Lin") in trip)
    f += check("hop 1 incoming found", (R + "Jasnah", P + "hasSibling", R + "Shallan") in trip)
    f += check("hop 2 outgoing found (grandparent)", (R + "Lin", P + "hasParent", R + "Old") in trip)
    f += check("hop 2 incoming NOT followed (other Roshar natives)",
               not any(t[0] == R + "Other" for t in trip))
    f += check("symmetric fact stored in both directions",
               (R + "Shallan", P + "hasSibling", R + "Jasnah") in trip)
    f += check("descriptions never retrieved (links only)", "artist" not in out["context"])
    f += check("facts written with names and labels",
               "Shallan Davar — has parent — Lin Davar." in out["context"])
    top = K.retrieve("Who are the grandparents of Shallan Davar?", 2)["triples"]
    f += check("relation asked about ranks first ('grandparents' -> has parent)",
               all(t[1] == P + "hasParent" for t in top))
    both = K.retrieve("Which members of Ghostbloods have Roshar as their homeworld?", 2)["triples"]
    f += check("facts on a path between two linked entities rank first",
               {t[0] for t in both} == {R + "Ghost"})
    q = K.retrieve('What is the homeworld of the character who said: "Life before death. Strength before weakness."?', 2)
    f += check("class words do not match relations ('character' vs point-of-view character)",
               all(t[1] != P + "povCharacter" for t in q["triples"]))
    f += check("gold entities bypass the linker",
               K.retrieve("nothing to link here", 5, entities=[R + "Lin"])["entities"] == [R + "Lin"])
    f += check("no entity -> empty context", K.retrieve("nothing to link here", 5)["context"] == "(no facts found)")
    print(f"\n{f} failure(s)")
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
