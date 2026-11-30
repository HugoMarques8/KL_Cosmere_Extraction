import os
import re
import pandas as pd
from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL, XSD, URIRef
from rdflib.namespace import FOAF, DCTERMS
from pathlib import Path

g = Graph()
COSMERE = Namespace("http://example.org/cosmere/ontology#")
RES = Namespace("http://example.org/cosmere/resource/")
SCHEMA = Namespace("http://schema.org/")

g.bind("cosmere", COSMERE)
g.bind("res", RES)
g.bind("schema", SCHEMA)
g.bind("foaf", FOAF)
g.bind("dcterms", DCTERMS)

def mint_uri(category: str, identifier: str) -> URIRef:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", str(identifier).strip())
    clean = re.sub(r"_+", "_", clean).strip("_")
    return RES[f"{category}/{clean}"]

def is_valid(val) -> bool:
    return pd.notna(val) and str(val).strip() not in ("", "None", "nan", "[]")

def normalize_planet(name):
    if not is_valid(name):
        return None
    clean = str(name).strip()
    if clean.lower() in ("unknown", "cosmere", "silverlight", "cube"):
        return None
    return clean.capitalize()

def normalize_book_title(title):
    if not is_valid(title):
        return None
    clean = re.sub(r"\s*\(.*?\)", "", str(title))
    return clean.strip()

project_root = Path(__file__).resolve().parent.parent
base_csv = project_root / "dataset" / "csv"

print("Lifting planets...")
planets_df = pd.read_csv(os.path.join(base_csv, "cosmere_planets_systems.csv"))
for _, row in planets_df.iterrows():
    planet_name = normalize_planet(row["name"])
    if not planet_name:
        continue
    planet_uri = mint_uri("planet", planet_name)
    g.add((planet_uri, RDF.type, COSMERE.Planet))
    g.add((planet_uri, SCHEMA.name, Literal(planet_name, datatype=XSD.string)))
    if is_valid(row["description"]):
        g.add((planet_uri, DCTERMS.description, Literal(row["description"], lang="en")))
    
print("Lifting books...")
books_df = pd.read_csv(os.path.join(base_csv, "cosmere_books.csv"))
for _, row in books_df.iterrows():
    book_title = normalize_book_title(row["title"])
    if not book_title:
        continue
    book_uri = mint_uri("book", book_title)
    g.add((book_uri, RDF.type, SCHEMA.Book))
    g.add((book_uri, DCTERMS.title, Literal(book_title)))
    if is_valid(row.get("series_saga")):
        g.add((book_uri, SCHEMA.isPartOf, Literal(row["series_saga"])))
    if is_valid(row.get("word_count")):
        g.add((book_uri, SCHEMA.wordCount, Literal(int(row["word_count"]), datatype=XSD.integer)))
    
print("Lifting characters...")
characters_df = pd.read_csv(os.path.join(base_csv, "cosmere_characters.csv"))
for _, row in characters_df.iterrows():
    character_name = row["name"]
    character_uri = mint_uri("entity", character_name)
    g.add((character_uri, RDF.type, COSMERE.Character))
    g.add((character_uri, FOAF.name, Literal(character_name)))

    homeworld = normalize_planet(row.get("homeworld"))
    if homeworld:
        g.add((character_uri, COSMERE.homeworld, mint_uri("planet", homeworld)))

    if is_valid(row.get("species")):
        g.add((character_uri, COSMERE.species, Literal(row["species"])))
    if is_valid(row.get("is_worldhopper")):
        is_worldhopper = str(row["is_worldhopper"]).strip().lower() == "yes"
        g.add((character_uri, COSMERE.isWorldhopper, Literal(is_worldhopper, datatype=XSD.boolean)))

    intro_book = normalize_book_title(row.get("introduced_in"))
    if intro_book:
        g.add((character_uri, COSMERE.introducedIn, mint_uri("book", intro_book)))

print("Lifting connections graph...")
links_df = pd.read_csv(os.path.join(base_csv, "cosmere_connections_graph.csv"))
for _, row in links_df.iterrows():
    source_uri = mint_uri("entity", row["source"])

    target_type = str(row["target_type"])
    target_clean = row["target"]
    if "Planet" in target_type:
        norm_planet = normalize_planet(target_clean)
        if not norm_planet:
            continue
        target_uri = mint_uri("planet", norm_planet)
    else:
        target_uri = mint_uri("entity", target_clean)
    
    pred_clean = re.sub(r"[^a-zA-Z0-9_-]", "_", str(row["relation"]).strip())
    g.add((source_uri, COSMERE[pred_clean], target_uri))

output_path = "knowledge/cosmere_knowledge_graph.ttl"
g.serialize(destination=output_path, format="turtle")
print(f"Knowledge graph serialized to {output_path} with {len(g)} triples.")