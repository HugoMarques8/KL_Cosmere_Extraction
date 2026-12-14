"""Two example SPARQL queries over the knowledge graph (a quick sanity check).

Usage
-----
    python src/query_kb.py      # run from the project root

Input
    knowledge/cosmere_knowledge_graph.ttl (made by src/lift_to_rdf.py).
Output
    The printed results of the two queries below.

Notes
-----
- A demonstration that the graph loads and answers SPARQL. The QA systems do
  not use these queries (S1's retrieval queries are in src/retrieve_kg.py).
- The path is relative, so run it from the project root.
- There are no functions: the script loads the graph, then runs and prints
  each query in turn.

How to read the queries
-----------------------
``?character a cosmere:Character ; cosmere:homeworld ?planet .`` means "find
every ?character that has type Character AND has a homeworld ?planet"; the
``;`` repeats the same subject. Variables shared between lines (here
``?planet``) join the patterns, like a JOIN in SQL.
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
# worldhopper flag. OPTIONAL keeps characters that lack one of those values
# (the missing value is then None instead of the whole row disappearing).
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

# Run both queries and print their rows. Each row exposes the SELECT
# variables as attributes (row.planetName, row.char, ...).
print("\n 5 Homeworlds with the most characters:")
for row in g.query(query_1):
    print(f"Planet: {row.planetName}, Character Count: {row.characterCount}")

results = list(g.query(query_2))
print(f"Found {len(results)} characters on Scadrial:\n")

# "row.name or row.char": fall back to the URI when the character has no name.
for row in results:
    print(f"- {row.name or row.char} | species: {row.species} | worldhopper: {row.worldhopper} | URI: {row.char}")
