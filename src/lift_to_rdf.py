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
g.bind("owl", OWL)
g.bind("rdfs",RDFS)

def strip_parentheses(text):
    if not is_valid(text):
        return None
    cleaned = re.sub(r"\s*\(.*?\)","",str(text)).strip()
    return cleaned if cleaned else None

def resolve_character_uri(raw_name):
    if not is_valid(raw_name):
        return None
    cleaned = strip_parentheses(raw_name) or str(raw_name).strip()
    if cleaned in known_characters:
        return mint_uri("character", cleaned)
    for known in known_characters:
        if cleaned == known or cleaned.startswith(known + " "):
            return mint_uri("character", known)
    return mint_uri("character", cleaned)

def mint_uri(category: str, identifier: str) -> URIRef:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", str(identifier).strip())
    clean = re.sub(r"_+", "_", clean).strip("_")
    return RES[f"{category}/{clean}"]

def mint_predicate(relation: str) -> URIRef:
    pred_clean = re.sub(r"[^a-zA-Z0-9_]", "_", str(relation).strip())
    pred_clean = re.sub(r"_+", "_", pred_clean).strip("_")
    return COSMERE[pred_clean]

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

print("Adding TBox definitions...")

g.add((COSMERE.Character, RDF.type, OWL.Class))
g.add((COSMERE.Character, RDFS.subClassOf, FOAF.Person))
g.add((COSMERE.Character, RDFS.label, Literal("Cosmere Character", lang="en")))

g.add((COSMERE.Planet, RDF.type, OWL.Class))
g.add((COSMERE.Planet, RDFS.subClassOf, SCHEMA.Place))
g.add((COSMERE.Planet, RDFS.label, Literal("Cosmere Planet", lang="en")))

g.add((SCHEMA.Book, RDF.type, OWL.Class))
g.add((SCHEMA.Book, RDFS.label, Literal("Book", lang="en")))

g.add((COSMERE.homeworld, RDF.type, OWL.ObjectProperty))
g.add((COSMERE.homeworld, RDFS.domain, COSMERE.Character))
g.add((COSMERE.homeworld, RDFS.range, COSMERE.Planet))
g.add((COSMERE.homeworld, RDFS.label, Literal("homeworld", lang="en")))

g.add((COSMERE.introducedIn, RDF.type, OWL.ObjectProperty))
g.add((COSMERE.introducedIn, RDFS.domain, COSMERE.Character))
g.add((COSMERE.introducedIn, RDFS.range, SCHEMA.Book))
g.add((COSMERE.introducedIn, RDFS.label, Literal("introduced in", lang="en")))

g.add((COSMERE.species, RDF.type, OWL.DatatypeProperty))
g.add((COSMERE.species, RDFS.domain, COSMERE.Character))
g.add((COSMERE.species, RDFS.range, XSD.string))
g.add((COSMERE.species, RDFS.label, Literal("species", lang="en")))

g.add((COSMERE.isWorldhopper, RDF.type, OWL.DatatypeProperty))
g.add((COSMERE.isWorldhopper, RDFS.domain, COSMERE.Character))
g.add((COSMERE.isWorldhopper, RDFS.range, XSD.boolean))
g.add((COSMERE.isWorldhopper, RDFS.label, Literal("is worldhopper", lang="en")))

g.add((COSMERE.wordCount, RDF.type, OWL.DatatypeProperty))
g.add((COSMERE.wordCount, RDFS.domain, SCHEMA.Book))
g.add((COSMERE.wordCount, RDFS.range, XSD.integer))
g.add((COSMERE.wordCount, RDFS.label, Literal("word count", lang="en")))

g.add((COSMERE.Organization, RDF.type, OWL.Class))
g.add((COSMERE.Organization, RDFS.subClassOf, SCHEMA.Organization))
g.add((COSMERE.Organization, RDFS.label, Literal("Cosmere Organization", lang="en")))

g.add((COSMERE.InvestitureConcept, RDF.type, OWL.Class))
g.add((COSMERE.InvestitureConcept, RDFS.label, Literal("Investiture Concept", lang="en")))

g.add((COSMERE.Quote, RDF.type, OWL.Class))
g.add((COSMERE.Quote, RDFS.subClassOf, SCHEMA.Quotation))
g.add((COSMERE.Quote, RDFS.label, Literal("Cosmere Quote", lang="en")))

g.add((COSMERE.inWorld, RDF.type, OWL.ObjectProperty))
g.add((COSMERE.inWorld, RDFS.domain, COSMERE.Organization))
g.add((COSMERE.inWorld, RDFS.range, COSMERE.Planet))
g.add((COSMERE.inWorld, RDFS.label, Literal("in world", lang="en")))

g.add((COSMERE.purposeIdeology, RDF.type, OWL.DatatypeProperty))
g.add((COSMERE.purposeIdeology, RDFS.domain, COSMERE.Organization))
g.add((COSMERE.purposeIdeology, RDFS.range, XSD.string))
g.add((COSMERE.purposeIdeology, RDFS.label, Literal("purpose or ideology", lang="en")))

g.add((COSMERE.realm, RDF.type, OWL.DatatypeProperty))
g.add((COSMERE.realm, RDFS.domain, COSMERE.InvestitureConcept))
g.add((COSMERE.realm, RDFS.range, XSD.string))
g.add((COSMERE.realm, RDFS.label, Literal("cosmere realm", lang="en")))

g.add((COSMERE.spokenBy, RDF.type, OWL.ObjectProperty))
g.add((COSMERE.spokenBy, RDFS.domain, COSMERE.Quote))
g.add((COSMERE.spokenBy, RDFS.range, COSMERE.Character))
g.add((COSMERE.spokenBy, RDFS.label, Literal("spoken by", lang="en")))

g.add((COSMERE.spokenInBook, RDF.type, OWL.ObjectProperty))
g.add((COSMERE.spokenInBook, RDFS.domain, COSMERE.Quote))
g.add((COSMERE.spokenInBook, RDFS.range, SCHEMA.Book))
g.add((COSMERE.spokenInBook, RDFS.label, Literal("spoken in book", lang="en")))

g.add((COSMERE.moment, RDF.type, OWL.DatatypeProperty))
g.add((COSMERE.moment, RDFS.domain, COSMERE.Quote))
g.add((COSMERE.moment, RDFS.range, XSD.string))
g.add((COSMERE.moment, RDFS.label, Literal("ideal or moment", lang="en")))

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
        g.add((book_uri, COSMERE.wordCount, Literal(int(row["word_count"]), datatype=XSD.integer)))
    
print("Lifting characters...")
known_characters = set()
characters_df = pd.read_csv(os.path.join(base_csv, "cosmere_characters.csv"))
for _, row in characters_df.iterrows():
    if not is_valid(row.get("name")):
        continue
    character_name = str(row["name"]).strip()
    known_characters.add(character_name)
    character_uri = mint_uri("character", character_name)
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
declared_relations = set()
for _, row in links_df.iterrows():
    if not is_valid(row.get("source")) or not is_valid(row.get("target")) or not is_valid(row.get("relation")):
        continue
    source_name = str(row["source"]).strip()
    source_uri = mint_uri("character", source_name) if source_name in known_characters else mint_uri("entity", source_name)

    target_type = str(row["target_type"])
    target_clean = row["target"]
    if "Planet" in target_type:
        norm_planet = normalize_planet(target_clean)
        if not norm_planet:
            continue
        target_uri = mint_uri("planet", norm_planet)
    elif "Book" in target_type:
        norm_book = normalize_book_title(target_clean)
        if not norm_book:
            continue
        target_uri = mint_uri("book", norm_book)
    elif target_clean in known_characters:
        target_uri = mint_uri("character", target_clean)
    else:
        target_uri = mint_uri("entity", target_clean)
    
    pred_uri = mint_predicate(row["relation"])
    if pred_uri not in declared_relations:
        g.add((pred_uri, RDF.type, OWL.ObjectProperty))
        g.add((pred_uri, RDFS.label, Literal(str(row["relation"]).strip())))
        declared_relations.add(pred_uri)
    
    g.add((source_uri, pred_uri, target_uri))

print("Lifting organizations...")
orgs_df = pd.read_csv(os.path.join(base_csv, "cosmere_organizations.csv"))
for _, row in orgs_df.iterrows():
    if not is_valid(row.get("name")):
        continue
    org_name = str(row["name"]).strip()
    org_uri = mint_uri("organization", org_name)
    g.add((org_uri, RDF.type, COSMERE.Organization))
    g.add((org_uri, SCHEMA.name, Literal(org_name, datatype=XSD.string)))
    
    world_val = normalize_planet(row.get("world"))
    if world_val:
        g.add((org_uri, COSMERE.inWorld, mint_uri("planet", world_val)))
    elif is_valid(row.get("world")):
        g.add((org_uri, COSMERE.realm, Literal(str(row["world"]).strip())))

    if is_valid(row.get("purpose_ideology")):
        g.add((org_uri, COSMERE.purposeIdeology, Literal(str(row["purpose_ideology"]).strip(), lang="en")))
    if is_valid(row.get("description")):
        g.add((org_uri, DCTERMS.description, Literal(str(row["description"]).strip(), lang="en")))
    if is_valid(row.get("coppermind_url")):
        g.add((org_uri, SCHEMA.url, URIRef(str(row["coppermind_url"]).strip())))

print("Lifting investiture glossary...")
glossary_df = pd.read_csv(os.path.join(base_csv, "cosmere_investiture_glossary.csv"))
for _, row in glossary_df.iterrows():
    concept_name = strip_parentheses(row.get("concept_term"))
    if not concept_name:
        continue
    concept_uri = mint_uri("concept", concept_name)
    g.add((concept_uri, RDF.type, COSMERE.InvestitureConcept))
    g.add((concept_uri, SCHEMA.name, Literal(concept_name, datatype=XSD.string)))

    if is_valid(row.get("cosmere_realm")):
        g.add((concept_uri, COSMERE.realm, Literal(str(row["cosmere_realm"]).strip())))
    if is_valid(row.get("definition")):
        g.add((concept_uri, DCTERMS.description, Literal(str(row["definition"]).strip(), lang="en")))

print("Lifting characters quotes and dialogues...")
quotes_df = pd.read_csv(os.path.join(base_csv, "cosmere_character_quotes_and_dialogues.csv"))
for _, row in quotes_df.iterrows():
    if not is_valid(row.get("quote_id")) or not is_valid(row.get("quote_text")):
        continue
    quote_id = str(row["quote_id"]).strip()
    quote_uri = mint_uri("quote", quote_id)
    g.add((quote_uri, RDF.type, COSMERE.Quote))
    g.add((quote_uri, SCHEMA.text, Literal(str(row["quote_text"]).strip(), lang="en")))

    if is_valid(row.get("ideal_or_moment")):
        g.add((quote_uri, COSMERE.moment, Literal(str(row["ideal_or_moment"]).strip(), lang="en")))
    if is_valid(row.get("context")):
        g.add((quote_uri, DCTERMS.description, Literal(str(row["context"]).strip(), lang="en")))
    
    char_uri = resolve_character_uri(row.get("character"))
    if char_uri:
        g.add((quote_uri, COSMERE.spokenBy, char_uri))
    
    book_title = normalize_book_title(row.get("book"))
    if book_title:
        g.add((quote_uri, COSMERE.spokenInBook, mint_uri("book", book_title)))

output_path = "knowledge/cosmere_knowledge_graph.ttl"
g.serialize(destination=output_path, format="turtle")
print(f"Knowledge graph serialized to {output_path} with {len(g)} triples.")