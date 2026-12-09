"""Two example SPARQL queries over the knowledge graph (a quick sanity check).

Usage:
    python src/query_kb.py      (run from the project root)

Input:  knowledge/cosmere_knowledge_graph.ttl (made by src/lift_to_rdf.py).
Output: printed results of the two queries below.
Notes:  a demonstration that the graph loads and answers SPARQL; the QA
        systems do not use these queries.
"""
from rdflib import Graph

# Load the graph (path relative to the project root).
g = Graph()
print("Parsing TTL graph...")
g.parse("knowledge/cosmere_knowledge_graph.ttl", format="turtle")
print(f"Graph loaded successfully with {len(g)} triples.")

# Query 1: the 5 worlds that are the homeworld of the most characters
# (join Character -> homeworld -> planet name, grouped and counted).
query_1 = """
PREFIX cosmere: <http://example.org/cosmere/ontology#>
PREFIX schema: <http://schema.org/>

SELECT ?planetName (COUNT(?character) AS ?characterCount)
WHERE {
    ?character a cosmere:Character ;
                cosmere:homeworld ?planet .
    ?planet schema:name ?planetName .
}
GROUP BY ?planetName
ORDER BY DESC(?characterCount)
LIMIT 5
"""

# Query 2: 10 characters whose homeworld is Scadrial, with their species and
# worldhopper flag. OPTIONAL keeps characters that lack one of those values.
query_2 = """
PREFIX cosmere: <http://example.org/cosmere/ontology#>
PREFIX planet:  <http://example.org/cosmere/resource/planet/>
PREFIX foaf:    <http://xmlns.com/foaf/0.1/>

SELECT DISTINCT ?char ?name ?species ?worldhopper
WHERE {
  ?char a cosmere:Character ;
        cosmere:homeworld planet:Scadrial .
  OPTIONAL { ?char foaf:name ?name . }
  OPTIONAL { ?char cosmere:species ?species . }
  OPTIONAL { ?char cosmere:isWorldhopper ?worldhopper . }
}
ORDER BY LCASE(STR(?name))
LIMIT 10
"""

# Run both queries and print their rows.
print("\n 5 Homeworlds with the most characters:")
for row in g.query(query_1):
    print(f"Planet: {row.planetName}, Character Count: {row.characterCount}")

results = list(g.query(query_2))
print(f"Found {len(results)} characters on Scadrial:\n")

for row in results:
    print(f"- {row.name or row.char} | species: {row.species} | worldhopper: {row.worldhopper} | URI: {row.char}")
