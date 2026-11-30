from rdflib import Graph

g = Graph()
print("Parsing TTL graph...")
g.parse("knowledge/cosmere_knowledge_graph.ttl", format="turtle")
print(f"Graph loaded successfully with {len(g)} triples.")

query = """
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

print("\n 5 Homewrolds with the most characters:")
for row in g.query(query):
    print(f"Planet: {row.planetName}, Character Count: {row.characterCount}")