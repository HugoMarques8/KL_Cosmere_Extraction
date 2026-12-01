from rdflib import Graph

g = Graph()
print("Parsing TTL graph...")
g.parse("knowledge/cosmere_knowledge_graph.ttl", format="turtle")
print(f"Graph loaded successfully with {len(g)} triples.")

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

print("\n 5 Homewrolds with the most characters:")
for row in g.query(query_1):
    print(f"Planet: {row.planetName}, Character Count: {row.characterCount}")

results = list(g.query(query_2))
print(f"Found {len(results)} characters on Scadrial:\n")

for row in results:
    print(f"- {row.name or row.char} | species: {row.species} | worldhopper: {row.worldhopper} | URI: {row.char}")
