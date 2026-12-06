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
g.bind("rdfs", RDFS)

project_root = Path(__file__).resolve().parent.parent
base_csv = project_root / "dataset" / "csv"
output_path = project_root / "knowledge" / "cosmere_knowledge_graph.ttl"

# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def is_valid(val) -> bool:
    return pd.notna(val) and str(val).strip() not in ("", "None", "nan", "[]")

def strip_parentheses(text):
    """Remove '(...)' qualifiers, including unbalanced ones left by scraping."""
    if not is_valid(text):
        return None
    cleaned = re.sub(r"\s*\(.*?\)", "", str(text))
    cleaned = re.sub(r"\s*\(.*$", "", cleaned)      # 'Knights Radiant (Windrunner'
    cleaned = cleaned.replace(")", "").strip()        # 'Skybreaker)'
    return cleaned if cleaned else None

def strip_wiki_markup(text):
    """Drop infobox residue such as '|nation=Alethkar' or 'Category: Scholars'."""
    if not is_valid(text):
        return None
    cleaned = str(text).split("|")[0]
    cleaned = re.sub(r"Category:.*$", "", cleaned)
    cleaned = cleaned.strip()
    return cleaned if cleaned else None

def is_former(text) -> bool:
    return bool(re.search(r"\((former|formerly)\)|\bformerly\)", str(text), re.I))

def mint_uri(category: str, identifier: str) -> URIRef:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", str(identifier).strip())
    clean = re.sub(r"_+", "_", clean).strip("_")
    return RES[f"{category}/{clean}"]

def upper_first(text: str) -> str:
    """Capitalise only the first letter ('roshar' -> 'Roshar', 'First of the Sun' unchanged)."""
    return text[:1].upper() + text[1:]

# ---------------------------------------------------------------------------
# Entity resolvers (one registry per entity type, keyed by a normalised form)
# ---------------------------------------------------------------------------

NON_PLANETS = {"unknown", "cosmere", "silverlight", "cube", "cognitive realm"}
PLANET_ALIASES = {
    "Farkeeper the Bright": "Farkeeper",
    "Nightstar the Hidden": "Nightstar",
}

def normalize_planet(name):
    """Canonical planet/system name, or None for non-places."""
    clean = strip_parentheses(strip_wiki_markup(name))
    if not clean or clean.lower() in NON_PLANETS:
        return None
    clean = upper_first(clean)
    return PLANET_ALIASES.get(clean, clean)

def planet_class(name: str):
    return COSMERE.StarSystem if name.lower().endswith(" system") else COSMERE.Planet

def planet_uri(name):
    norm = normalize_planet(name)
    return mint_uri("planet", norm) if norm else None

# --- Books -----------------------------------------------------------------

BOOK_KEY_ALIASES = {
    "white sand": "white sand volume 1-3",
    "shadows for silence": "shadows for silence in the forests of hell",
    "stormlight stonewalkers": "stonewalkers",
}
book_registry = {}   # key -> URIRef

def book_key(title):
    t = strip_parentheses(title)
    if not t:
        return None
    t = t.lower()
    t = re.sub(r"^(mistborn|the stormlight archive):\s*", "", t)
    t = re.sub(r"^the\s+", "", t)
    t = re.sub(r"\bvol\.?\s", "volume ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return BOOK_KEY_ALIASES.get(t, t)

def resolve_book(title):
    """Return the book URI for any title variant; works not in the bibliography
    (novellas, comics, guides) are created on first sight so no link dangles."""
    key = book_key(title)
    if not key:
        return None
    if key not in book_registry:
        display = strip_parentheses(title)
        uri = mint_uri("book", display)
        book_registry[key] = uri
        g.add((uri, RDF.type, SCHEMA.Book))
        g.add((uri, DCTERMS.title, Literal(display)))
    return book_registry[key]

# --- Characters ------------------------------------------------------------

known_characters = set()

# Kinship words used as placeholders in relative lists ("Parents: Father").
# Without this, 'Father' was extended to the only name starting with it,
# 'Father Bin' (a Survivorist priest), and became Gavilar Kholin's parent.
KINSHIP_WORDS = {"father", "mother", "parent", "sister", "brother", "sibling",
                 "son", "daughter", "child", "wife", "husband", "spouse",
                 "uncle", "aunt", "cousin", "nephew", "niece",
                 "grandfather", "grandmother", "grandparent", "grandson", "granddaughter"}

def resolve_character_uri(raw_name):
    if not is_valid(raw_name):
        return None
    exact = str(raw_name).strip()
    if exact in known_characters:                 # 'Red (Scadrial)' is not 'Red'
        return mint_uri("character", exact)
    cleaned = strip_parentheses(raw_name) or exact
    if cleaned.lower() in KINSHIP_WORDS:
        return None
    if cleaned in known_characters:
        return mint_uri("character", cleaned)
    # 'Kaladin Stormblessed said' -> longest known name that prefixes it
    prefixes = [k for k in known_characters if cleaned.startswith(k + " ")]
    if prefixes:
        return mint_uri("character", max(prefixes, key=len))
    # 'Dalinar' -> 'Dalinar Kholin', but only when exactly one name fits
    extensions = [k for k in known_characters if k.startswith(cleaned + " ")]
    if len(extensions) == 1:
        return mint_uri("character", extensions[0])
    return None                                   # unresolved: never mint an untyped node

def split_list(val):
    """'a, b , c' -> ['a', 'b', 'c'] (empty and placeholder items dropped)."""
    if not is_valid(val):
        return []
    return [x.strip() for x in str(val).split(",") if is_valid(x.strip())]

# --- Organizations ---------------------------------------------------------

ORG_ALIASES = {
    "Diagram": "Diagram (group)",
    "Sons of Honour": "Sons of Honor",
    "Veristitalians": "Veristitalian",
    "The Mason's Guild": "Mason's Guild",
    "The Helm": "Helm",
    "Knight Radiant": "Knights Radiant",
}
GENERIC_ORG_TERMS = {"army"}
org_registry = {}    # exact name -> URIRef
curated_orgs = set() # names from organizations.csv (safe to substring-match)

def register_org(name: str) -> URIRef:
    name = ORG_ALIASES.get(name, name)
    if name not in org_registry:
        uri = mint_uri("organization", name)
        org_registry[name] = uri
        g.add((uri, RDF.type, COSMERE.Organization))
        g.add((uri, SCHEMA.name, Literal(name, datatype=XSD.string)))
    return org_registry[name]

def resolve_orgs(raw):
    """A MEMBER_OF cell may hold one org, an org with a qualifier, or several
    orgs glued together by the scraper. Returns a list of organization URIs."""
    if not is_valid(raw) or str(raw).strip().startswith("|"):
        return []
    text = re.sub(r"Category:.*$", "", str(raw)).strip()
    name = strip_parentheses(text)
    if not name or name.lower() in GENERIC_ORG_TERMS:
        return []
    name = ORG_ALIASES.get(name, name)
    if name in org_registry:
        return [org_registry[name]]
    # Glued values, e.g. "Ghostbloods Devotary of Insight", "army Dalinar's elites".
    # Only curated names are matched inside a string, so "Kholin army" stays whole.
    found, rest = [], name
    for known in sorted(curated_orgs, key=len, reverse=True):
        pattern = rf"(^|\s){re.escape(known)}(\s|$)"
        if re.search(pattern, rest):
            found.append(org_registry[known])
            rest = re.sub(pattern, " ", rest).strip()
    rest = re.sub(r"\b(\w+) \1\b", r"\1", rest)  # "Yeden's army army"
    if rest and not all(w.lower() in GENERIC_ORG_TERMS for w in rest.split()):
        found.append(register_org(rest))
    return found

# --- Investiture (magic systems, glossary concepts, practitioner abilities) -

concept_registry = {}  # lowercase name -> URIRef

def concept_key(name: str) -> str:
    k = name.lower().strip()
    k = re.sub(r"\s+magic$", "", k)          # 'Windrunner magic' == 'Windrunner'
    return k

def register_concept(name: str, cls) -> URIRef:
    key = concept_key(name)
    if key not in concept_registry:
        uri = mint_uri("concept", name)
        concept_registry[key] = uri
        g.add((uri, SCHEMA.name, Literal(name, datatype=XSD.string)))
    uri = concept_registry[key]
    g.add((uri, RDF.type, cls))
    return uri

def resolve_ability(raw):
    if not is_valid(raw) or str(raw).strip().startswith("|"):
        return None
    name = strip_parentheses(raw)
    if not name or len(name) < 3:
        return None
    name = upper_first(re.sub(r"\s+magic$", "", name, flags=re.I))
    return register_concept(name, COSMERE.InvestitureAbility)

# ---------------------------------------------------------------------------
# TBox
# ---------------------------------------------------------------------------
print("Adding TBox definitions...")

def add_class(cls, label, parent=None):
    g.add((cls, RDF.type, OWL.Class))
    g.add((cls, RDFS.label, Literal(label, lang="en")))
    if parent is not None:
        g.add((cls, RDFS.subClassOf, parent))

def add_property(prop, kind, domain, rng, label):
    g.add((prop, RDF.type, kind))
    g.add((prop, RDFS.domain, domain))
    g.add((prop, RDFS.range, rng))
    g.add((prop, RDFS.label, Literal(label, lang="en")))

add_class(COSMERE.Character, "Cosmere Character", FOAF.Person)
add_class(COSMERE.Planet, "Cosmere Planet", SCHEMA.Place)
add_class(COSMERE.StarSystem, "Cosmere Star System", SCHEMA.Place)
add_class(SCHEMA.Book, "Book")
add_class(COSMERE.Organization, "Cosmere Organization", SCHEMA.Organization)
add_class(COSMERE.InvestitureConcept, "Investiture Concept")
add_class(COSMERE.MagicSystem, "Magic System or Investiture Topic", COSMERE.InvestitureConcept)
add_class(COSMERE.InvestitureAbility, "Investiture Ability or Practitioner Type", COSMERE.InvestitureConcept)
add_class(COSMERE.Quote, "Cosmere Quote", SCHEMA.Quotation)

OP, DP = OWL.ObjectProperty, OWL.DatatypeProperty
add_property(COSMERE.homeworld, OP, COSMERE.Character, COSMERE.Planet, "homeworld")
add_property(COSMERE.introducedIn, OP, COSMERE.Character, SCHEMA.Book, "introduced in")
add_property(COSMERE.memberOf, OP, COSMERE.Character, COSMERE.Organization, "member of")
add_property(COSMERE.formerMemberOf, OP, COSMERE.Character, COSMERE.Organization, "former member of")
add_property(COSMERE.practicesInvestiture, OP, COSMERE.Character, COSMERE.InvestitureConcept, "practices investiture")
add_property(COSMERE.formerlyPracticedInvestiture, OP, COSMERE.Character, COSMERE.InvestitureConcept, "formerly practiced investiture")
add_property(COSMERE.inSystem, OP, COSMERE.Planet, COSMERE.StarSystem, "in star system")
add_property(COSMERE.inWorld, OP, COSMERE.Organization, COSMERE.Planet, "in world")
add_property(COSMERE.originWorld, OP, COSMERE.MagicSystem, COSMERE.Planet, "world of origin")
add_property(COSMERE.spokenBy, OP, COSMERE.Quote, COSMERE.Character, "spoken by")
add_property(COSMERE.spokenInBook, OP, COSMERE.Quote, SCHEMA.Book, "spoken in book")
add_property(COSMERE.species, DP, COSMERE.Character, XSD.string, "species")
add_property(COSMERE.isWorldhopper, DP, COSMERE.Character, XSD.boolean, "is worldhopper")
add_property(COSMERE.wordCount, DP, SCHEMA.Book, XSD.integer, "word count")
add_property(COSMERE.purposeIdeology, DP, COSMERE.Organization, XSD.string, "purpose or ideology")
add_property(COSMERE.realm, DP, COSMERE.InvestitureConcept, XSD.string, "cosmere realm")
add_property(COSMERE.investitureType, DP, COSMERE.MagicSystem, XSD.string, "type of investiture")
add_property(COSMERE.moment, DP, COSMERE.Quote, XSD.string, "ideal or moment")
add_property(COSMERE.hasParent, OP, COSMERE.Character, COSMERE.Character, "has parent")
add_property(COSMERE.hasSibling, OP, COSMERE.Character, COSMERE.Character, "has sibling")
add_property(COSMERE.hasRelative, OP, COSMERE.Character, COSMERE.Character, "has relative")
g.add((COSMERE.hasSibling, RDF.type, OWL.SymmetricProperty))
g.add((COSMERE.hasRelative, RDF.type, OWL.SymmetricProperty))
add_property(COSMERE.povCharacter, OP, SCHEMA.Book, COSMERE.Character, "point-of-view character")
add_property(COSMERE.setIn, OP, SCHEMA.Book, COSMERE.Planet, "set in")
add_property(COSMERE.isCosmere, DP, SCHEMA.Book, XSD.boolean, "is part of the Cosmere")
add_property(COSMERE.characterTitle, DP, COSMERE.Character, XSD.string, "title or epithet")
add_property(COSMERE.ethnicityNationality, DP, COSMERE.Character, XSD.string, "ethnicity or nationality")

# ---------------------------------------------------------------------------
# ABox
# ---------------------------------------------------------------------------
print("Lifting planets...")
planets_df = pd.read_csv(base_csv / "cosmere_planets_systems.csv")
for _, row in planets_df.iterrows():
    raw_name = strip_parentheses(row["name"])
    planet_name = normalize_planet(row["name"])
    if not planet_name:
        continue
    p_uri = mint_uri("planet", planet_name)
    g.add((p_uri, RDF.type, planet_class(planet_name)))
    g.add((p_uri, SCHEMA.name, Literal(planet_name, datatype=XSD.string)))
    if raw_name and raw_name != planet_name:
        g.add((p_uri, SCHEMA.alternateName, Literal(raw_name)))
    if is_valid(row["description"]):
        g.add((p_uri, DCTERMS.description, Literal(row["description"], lang="en")))
    if is_valid(row.get("system")):
        # values are scraped twice, e.g. "Drominad systemDrominad system"
        system = re.match(r"(.+? system)", str(row["system"]))
        if system and planet_class(planet_name) == COSMERE.Planet:
            sys_name = normalize_planet(system.group(1))
            sys_uri = mint_uri("planet", sys_name)
            g.add((sys_uri, RDF.type, COSMERE.StarSystem))
            g.add((sys_uri, SCHEMA.name, Literal(sys_name, datatype=XSD.string)))
            g.add((p_uri, COSMERE.inSystem, sys_uri))

def link_planet(subject, prop, raw):
    """Add subject-prop->planet, making sure the planet node is typed."""
    p_uri = planet_uri(raw)
    if p_uri is None:
        return
    if (p_uri, RDF.type, None) not in g:
        name = normalize_planet(raw)
        g.add((p_uri, RDF.type, planet_class(name)))
        g.add((p_uri, SCHEMA.name, Literal(name, datatype=XSD.string)))
    g.add((subject, prop, p_uri))

# Character names are needed before books (POV characters) and relatives.
characters_df = pd.read_csv(base_csv / "cosmere_characters.csv")
known_characters.update(str(n).strip() for n in characters_df["name"] if is_valid(n))

print("Lifting books...")
books_df = pd.read_csv(base_csv / "cosmere_books.csv")
for _, row in books_df.iterrows():
    b_uri = resolve_book(row["title"])
    if b_uri is None:
        continue
    if is_valid(row.get("series_saga")):
        g.add((b_uri, SCHEMA.isPartOf, Literal(row["series_saga"])))
    if is_valid(row.get("word_count")):
        g.add((b_uri, COSMERE.wordCount, Literal(int(row["word_count"]), datatype=XSD.integer)))
    if is_valid(row.get("is_cosmere")):
        g.add((b_uri, COSMERE.isCosmere, Literal(str(row["is_cosmere"]).strip().lower() == "yes", datatype=XSD.boolean)))
    if is_valid(row.get("release_date")):
        g.add((b_uri, SCHEMA.datePublished, Literal(str(row["release_date"]).strip(), datatype=XSD.date)))
    if is_valid(row.get("page_count")):
        g.add((b_uri, SCHEMA.numberOfPages, Literal(int(row["page_count"]), datatype=XSD.integer)))
    for genre in split_list(row.get("genres")):
        g.add((b_uri, SCHEMA.genre, Literal(genre)))
    if is_valid(row.get("summary")):
        g.add((b_uri, DCTERMS.description, Literal(str(row["summary"]).strip(), lang="en")))
    # Setting: only link worlds already declared as planets, so non-Cosmere
    # settings ("Earth (Modern)", "Detritus") do not become fake planets.
    if is_valid(row.get("world_setting")):
        for world in str(row["world_setting"]).split("/"):
            w_uri = planet_uri(world)
            if w_uri is not None and (w_uri, RDF.type, COSMERE.Planet) in g:
                g.add((b_uri, COSMERE.setIn, w_uri))
    for pov in split_list(row.get("pov_characters")):
        c_uri = resolve_character_uri(pov)
        if c_uri:
            g.add((b_uri, COSMERE.povCharacter, c_uri))

print("Lifting characters...")
for _, row in characters_df.iterrows():
    if not is_valid(row.get("name")):
        continue
    character_name = str(row["name"]).strip()
    c_uri = mint_uri("character", character_name)
    g.add((c_uri, RDF.type, COSMERE.Character))
    g.add((c_uri, FOAF.name, Literal(character_name)))
    link_planet(c_uri, COSMERE.homeworld, row.get("homeworld"))
    if is_valid(row.get("species")):
        g.add((c_uri, COSMERE.species, Literal(row["species"])))
    if is_valid(row.get("is_worldhopper")):
        is_worldhopper = str(row["is_worldhopper"]).strip().lower() == "yes"
        g.add((c_uri, COSMERE.isWorldhopper, Literal(is_worldhopper, datatype=XSD.boolean)))
    b_uri = resolve_book(row.get("introduced_in"))
    if b_uri:
        g.add((c_uri, COSMERE.introducedIn, b_uri))

    # Textual attributes: used by entity linking (aliases) and retrieval (biography)
    for alias in split_list(row.get("aliases")):
        g.add((c_uri, SCHEMA.alternateName, Literal(alias)))
    for title in split_list(row.get("titles")):
        g.add((c_uri, COSMERE.characterTitle, Literal(title)))
    if is_valid(row.get("profession")):
        g.add((c_uri, SCHEMA.jobTitle, Literal(str(row["profession"]).strip())))
    if is_valid(row.get("ethnicity_nationality")):
        g.add((c_uri, COSMERE.ethnicityNationality, Literal(str(row["ethnicity_nationality"]).strip())))
    if is_valid(row.get("biography_summary")):
        g.add((c_uri, DCTERMS.description, Literal(str(row["biography_summary"]).strip(), lang="en")))
    if is_valid(row.get("coppermind_url")):
        g.add((c_uri, SCHEMA.url, URIRef(str(row["coppermind_url"]).strip().replace(" ", "_"))))

    # "Parents: A, B | Siblings: C | Relatives: D" -> links to known characters only;
    # descriptive entries such as "mother" or unknown names are skipped.
    if is_valid(row.get("relatives")):
        for part in str(row["relatives"]).split("|"):
            label, _, values = part.partition(":")
            prop = {"parents": COSMERE.hasParent, "siblings": COSMERE.hasSibling,
                    "relatives": COSMERE.hasRelative}.get(label.strip().lower())
            if prop is None:
                continue
            for rel in split_list(values):
                r_uri = resolve_character_uri(rel)
                if r_uri and r_uri != c_uri:
                    g.add((c_uri, prop, r_uri))

print("Lifting organizations...")
orgs_df = pd.read_csv(base_csv / "cosmere_organizations.csv")
for _, row in orgs_df.iterrows():
    if not is_valid(row.get("name")):
        continue
    org_name = str(row["name"]).strip()
    if org_name.startswith("User:"):              # wiki draft page, e.g. 'User:Adamkarma/Synod'
        continue
    o_uri = register_org(org_name)
    curated_orgs.add(ORG_ALIASES.get(org_name, org_name))
    if planet_uri(row.get("world")):
        link_planet(o_uri, COSMERE.inWorld, row.get("world"))
    elif is_valid(row.get("world")) and str(row["world"]).strip().lower() != "unknown":
        g.add((o_uri, COSMERE.realm, Literal(str(row["world"]).strip())))
    if is_valid(row.get("purpose_ideology")):
        g.add((o_uri, COSMERE.purposeIdeology, Literal(str(row["purpose_ideology"]).strip(), lang="en")))
    if is_valid(row.get("description")):
        g.add((o_uri, DCTERMS.description, Literal(str(row["description"]).strip(), lang="en")))
    if is_valid(row.get("coppermind_url")):
        g.add((o_uri, SCHEMA.url, URIRef(str(row["coppermind_url"]).strip())))

print("Lifting magic systems...")
magic_df = pd.read_csv(base_csv / "cosmere_magic_systems.csv")
for _, row in magic_df.iterrows():
    if not is_valid(row.get("name")):
        continue
    name = str(row["name"]).strip()
    if name in known_characters:                  # e.g. 'Dalinar Kholin', 'Lift' are characters
        continue
    m_uri = register_concept(name, COSMERE.MagicSystem)
    if is_valid(row.get("world_of_origin")):
        for world in str(row["world_of_origin"]).split(","):
            link_planet(m_uri, COSMERE.originWorld, world)
    if is_valid(row.get("type_of_investiture")):
        g.add((m_uri, COSMERE.investitureType, Literal(str(row["type_of_investiture"]).strip())))
    if is_valid(row.get("description")):
        g.add((m_uri, DCTERMS.description, Literal(str(row["description"]).strip(), lang="en")))
    if is_valid(row.get("coppermind_url")):
        g.add((m_uri, SCHEMA.url, URIRef(str(row["coppermind_url"]).strip())))

print("Lifting investiture glossary...")
glossary_df = pd.read_csv(base_csv / "cosmere_investiture_glossary.csv")
for _, row in glossary_df.iterrows():
    concept_name = strip_parentheses(row.get("concept_term"))
    if not concept_name:
        continue
    c_uri = register_concept(concept_name, COSMERE.InvestitureConcept)
    if is_valid(row.get("cosmere_realm")):
        g.add((c_uri, COSMERE.realm, Literal(str(row["cosmere_realm"]).strip())))
    if is_valid(row.get("definition")):
        g.add((c_uri, DCTERMS.description, Literal(str(row["definition"]).strip(), lang="en")))

print("Lifting connections graph...")
# NATIVE_OF duplicates characters.homeworld and IS_WORLDHOPPER duplicates
# characters.is_worldhopper (all 66 rows agree), so both map onto existing
# properties instead of minting parallel predicates.
links_df = pd.read_csv(base_csv / "cosmere_connections_graph.csv")
for _, row in links_df.iterrows():
    if not (is_valid(row.get("source")) and is_valid(row.get("target")) and is_valid(row.get("relation"))):
        continue
    s_uri = resolve_character_uri(row["source"])
    if s_uri is None:
        continue
    relation, target = str(row["relation"]).strip(), row["target"]
    former = is_former(target)
    if relation == "NATIVE_OF":
        link_planet(s_uri, COSMERE.homeworld, target)
    elif relation == "MEMBER_OF":
        prop = COSMERE.formerMemberOf if former else COSMERE.memberOf
        for o_uri in resolve_orgs(target):
            g.add((s_uri, prop, o_uri))
    elif relation == "PRACTICES_INVESTITURE":
        a_uri = resolve_ability(target)
        if a_uri:
            prop = COSMERE.formerlyPracticedInvestiture if former else COSMERE.practicesInvestiture
            g.add((s_uri, prop, a_uri))
    elif relation == "IS_WORLDHOPPER":
        continue
    else:
        print(f"  ! unhandled relation {relation!r}")

print("Lifting characters quotes and dialogues...")
quotes_df = pd.read_csv(base_csv / "cosmere_character_quotes_and_dialogues.csv")
for _, row in quotes_df.iterrows():
    if not is_valid(row.get("quote_id")) or not is_valid(row.get("quote_text")):
        continue
    q_uri = mint_uri("quote", str(row["quote_id"]).strip())
    g.add((q_uri, RDF.type, COSMERE.Quote))
    g.add((q_uri, SCHEMA.text, Literal(str(row["quote_text"]).strip(), lang="en")))
    if is_valid(row.get("ideal_or_moment")):
        g.add((q_uri, COSMERE.moment, Literal(str(row["ideal_or_moment"]).strip(), lang="en")))
    if is_valid(row.get("context")):
        g.add((q_uri, DCTERMS.description, Literal(str(row["context"]).strip(), lang="en")))
    c_uri = resolve_character_uri(row.get("character"))
    if c_uri:
        g.add((q_uri, COSMERE.spokenBy, c_uri))
    b_uri = resolve_book(row.get("book"))
    if b_uri:
        g.add((q_uri, COSMERE.spokenInBook, b_uri))

g.serialize(destination=str(output_path), format="turtle")
print(f"Knowledge graph serialized to {output_path} with {len(g)} triples.")
