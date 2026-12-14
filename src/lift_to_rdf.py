"""Lift the Kaggle Cosmere CSV files (dataset/csv/) to an RDF/OWL knowledge graph.

Usage
-----
    python src/lift_to_rdf.py

Input
    The CSV files in dataset/csv/ (downloaded by src/data_set.py).
Output
    knowledge/cosmere_knowledge_graph.ttl (Turtle), about 22,600 triples.
    Check it afterwards with src/validate_kg.py.

What it builds
--------------
- T-Box (the ontology): 9 classes (Character, Planet, StarSystem, Book,
  Organization, InvestitureConcept and its two subclasses, Quote) and their
  properties, each with an rdfs:domain, rdfs:range and English label. FOAF,
  schema.org and Dublin Core are reused where they fit (foaf:name,
  schema:Book, dcterms:description, ...).
- A-Box (the data): one node per planet, book, character, organization,
  Investiture concept and quote, and the links between them.

How the script runs (top to bottom)
-----------------------------------
This is a script, not a library: the code runs in file order and every
helper adds to the one module-level graph ``g``.

1. Generic helpers: clean CSV cells (``is_valid``, ``strip_parentheses``,
   ``strip_wiki_markup``) and make URIs (``mint_uri``).
2. Entity resolvers: one per entity type. Each one turns the many raw
   spellings of a name into ONE node ("roshar", "Roshar (planet)" ->
   res:planet/Roshar). This is the core of the lifting, and the reason it is
   hand-written Python instead of a declarative mapping (RML).
3. T-Box: declare the classes and properties.
4. A-Box, one CSV file at a time:
   planets -> books -> characters -> organizations -> magic systems ->
   glossary -> connections -> quotes.
   The order matters. Planets come first, so that books only link to
   declared planets. All character names are loaded before books, relatives
   and connections, so that references to characters can be checked.
   Organizations from organizations.csv are registered before connections,
   so that glued names can be split.
5. Serialize the graph to Turtle.

Worked example: one row of cosmere_characters.csv
-------------------------------------------------
    name=Lirin, homeworld=Roshar, species=Human, ethnicity_nationality=Alethkar,
    profession=Surgeon, is_worldhopper=No, introduced_in=The Way of Kings, ...

becomes::

    res:character/Lirin  a cosmere:Character ;
        foaf:name "Lirin" ;
        cosmere:homeworld res:planet/Roshar ;             (link_planet)
        cosmere:introducedIn res:book/The_Way_of_Kings ;  (resolve_book)
        cosmere:species "Human" ;
        cosmere:isWorldhopper false ;
        cosmere:ethnicityNationality "Alethkar" ;
        schema:jobTitle "Surgeon" ;
        schema:url <https://coppermind.net/wiki/Lirin> .

A "relatives" cell such as "Parents: A, B | Siblings: C" adds hasParent and
hasSibling links, but only to names that ``resolve_character_uri`` can match
to a known character.

Design rule: never create a dangling link
-----------------------------------------
Every resolver either finds a node that exists, creates the node with its
type, or returns None (and the link is skipped). That is why validate_kg.py
reports 0 dangling references and 0 domain/range violations. See
decisions.md (sections 5 and 6) for the measured effect of each rule.
"""
import re
import pandas as pd
from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL, XSD, URIRef
from rdflib.namespace import FOAF, DCTERMS
from pathlib import Path

# The graph being built (module-level: every helper below adds to it).
g = Graph()
# Namespaces: COSMERE for our own ontology terms (T-Box), RES for instances
# (A-Box, one URI per entity: res:character/Kaladin), SCHEMA for schema.org.
COSMERE = Namespace("http://example.org/cosmere/ontology#")
RES = Namespace("http://example.org/cosmere/resource/")
SCHEMA = Namespace("http://schema.org/")

# Prefixes used when the graph is written as Turtle (only affects readability).
g.bind("cosmere", COSMERE)
g.bind("res", RES)
g.bind("schema", SCHEMA)
g.bind("foaf", FOAF)
g.bind("dcterms", DCTERMS)
g.bind("owl", OWL)
g.bind("rdfs", RDFS)

# Input folder (CSV files from src/data_set.py) and output file.
project_root = Path(__file__).resolve().parent.parent
base_csv = project_root / "dataset" / "csv"
output_path = project_root / "knowledge" / "cosmere_knowledge_graph.ttl"

# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def is_valid(val) -> bool:
    """Check whether a CSV cell holds a real value.

    Parameters
    ----------
    val : object
        A CSV cell (any type, possibly NaN).

    Returns
    -------
    bool
        False for missing values and the scraper's placeholders ("", "None",
        "nan", "[]"); True otherwise.

    Notes
    -----
    Every cell is checked with this before it is used.
    """
    return pd.notna(val) and str(val).strip() not in ("", "None", "nan", "[]")

def strip_parentheses(text):
    """Remove "(...)" qualifiers from a name.

    Parameters
    ----------
    text : object
        A name that may carry qualifiers, e.g. "Red (Scadrial)".

    Returns
    -------
    str or None
        The name without any "(...)" part, or None if nothing is left.

    Notes
    -----
    Also removes UNBALANCED brackets left by the scraper, such as
    "Knights Radiant (Windrunner" and "Skybreaker)".
    """
    if not is_valid(text):
        return None
    cleaned = re.sub(r"\s*\(.*?\)", "", str(text))
    cleaned = re.sub(r"\s*\(.*$", "", cleaned)      # 'Knights Radiant (Windrunner'
    cleaned = cleaned.replace(")", "").strip()        # 'Skybreaker)'
    return cleaned if cleaned else None

def strip_wiki_markup(text):
    """Remove wiki infobox residue from a cell.

    Parameters
    ----------
    text : object
        A cell that may contain wiki markup.

    Returns
    -------
    str or None
        The text before the first "|" with any "Category:..." tail removed, or
        None if nothing is left. For example, "Roshar|nation=Alethkar" gives
        "Roshar", and "Category: Scholars" gives None.
    """
    if not is_valid(text):
        return None
    cleaned = str(text).split("|")[0]
    cleaned = re.sub(r"Category:.*$", "", cleaned)
    cleaned = cleaned.strip()
    return cleaned if cleaned else None

def is_former(text) -> bool:
    """Check whether a relation target is marked as a past relation.

    Parameters
    ----------
    text : object
        A relation target, e.g. "Ghostbloods (former)".

    Returns
    -------
    bool
        True if it is marked "(former)", "(formerly)" or "formerly)"
        (case-insensitive).

    Notes
    -----
    Decides memberOf vs formerMemberOf, and practicesInvestiture vs
    formerlyPracticedInvestiture.
    """
    return bool(re.search(r"\((former|formerly)\)|\bformerly\)", str(text), re.I))

def mint_uri(category: str, identifier: str) -> URIRef:
    """Make the URI of an entity from its type folder and name.

    Parameters
    ----------
    category : str
        The URI's type folder: "character", "planet", "book", ...
    identifier : str
        The entity's name.

    Returns
    -------
    rdflib.URIRef
        RES + "category/Name". Every character other than letters, digits,
        "_" and "-" becomes "_", runs of "_" are collapsed, and leading or
        trailing "_" are removed. For example, ("book", "The Way of Kings")
        gives res:book/The_Way_of_Kings.

    Notes
    -----
    This is the ONLY place URIs are made, so the same name always gives the
    same URI. That is what lets different CSV files link to one node.
    """
    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", str(identifier).strip())
    clean = re.sub(r"_+", "_", clean).strip("_")
    return RES[f"{category}/{clean}"]

def upper_first(text: str) -> str:
    """Capitalize only the first letter of a name.

    Parameters
    ----------
    text : str
        A name.

    Returns
    -------
    str
        The same name with its first letter in upper case: "roshar" gives
        "Roshar", and "First of the Sun" is unchanged.

    Notes
    -----
    ``str.title()`` is not used because it would change "of" and "the".
    """
    return text[:1].upper() + text[1:]

# ---------------------------------------------------------------------------
# Entity resolvers (one registry per entity type, keyed by a normalised form)
# ---------------------------------------------------------------------------
# The common pattern: a *key* function turns every spelling of a name into
# one matching key, and a *registry* dict maps key -> URI. The first time a
# key is seen, the node is created and typed; after that, the same URI is
# returned. So "The Way of Kings" in books.csv and "The Stormlight Archive:
# The Way of Kings" in quotes.csv end up as the same node.

# Homeworld values that are not planets (places, realms, placeholders); a
# character whose homeworld is one of these simply gets no homeworld link.
NON_PLANETS = {"unknown", "cosmere", "silverlight", "cube", "cognitive realm"}
# Different names for the same world, mapped to the one name the graph uses.
PLANET_ALIASES = {
    "Farkeeper the Bright": "Farkeeper",
    "Nightstar the Hidden": "Nightstar",
}

def normalize_planet(name):
    """Turn any spelling of a world into its canonical name.

    Parameters
    ----------
    name : object
        A raw world value from any CSV ("roshar", "Roshar (planet)",
        "Nightstar the Hidden").

    Returns
    -------
    str or None
        The canonical planet or star-system name ("Roshar", "Nightstar"), or
        None if the value is empty or not a planet (``NON_PLANETS``).

    Notes
    -----
    Wiki markup and qualifiers are removed and the first letter capitalized,
    then ``PLANET_ALIASES`` is applied, so every spelling maps to one node.
    """
    clean = strip_parentheses(strip_wiki_markup(name))
    if not clean or clean.lower() in NON_PLANETS:
        return None
    clean = upper_first(clean)
    return PLANET_ALIASES.get(clean, clean)

def planet_class(name: str):
    """Choose the class of a world from its name.

    Parameters
    ----------
    name : str
        A normalized planet name.

    Returns
    -------
    rdflib.URIRef
        COSMERE.StarSystem if the name ends with " system" (e.g. "Rosharan
        system"), otherwise COSMERE.Planet.
    """
    return COSMERE.StarSystem if name.lower().endswith(" system") else COSMERE.Planet

def planet_uri(name):
    """Return the URI a raw world value maps to, without adding anything.

    Parameters
    ----------
    name : object
        A raw world value.

    Returns
    -------
    rdflib.URIRef or None
        res:planet/<normalized name>, or None if the value is not a planet.

    Notes
    -----
    Only builds the URI; it does not add the planet to the graph (that is
    ``link_planet``'s job). Useful to ask "is this a planet?" without side
    effects.
    """
    norm = normalize_planet(name)
    return mint_uri("planet", norm) if norm else None

# --- Books -----------------------------------------------------------------

# Book titles that are written differently across the CSV files, mapped (as
# lowercase keys, see book_key) to the key of the title used in the bibliography.
BOOK_KEY_ALIASES = {
    "white sand": "white sand volume 1-3",
    "shadows for silence": "shadows for silence in the forests of hell",
    "stormlight stonewalkers": "stonewalkers",
}
book_registry = {}   # key -> URIRef

def book_key(title):
    """Turn any variant of a book title into one matching key.

    Parameters
    ----------
    title : object
        A raw book title in any of its variants.

    Returns
    -------
    str or None
        A lowercase matching key, or None for an empty title.

    Notes
    -----
    Removes qualifiers, a series prefix ("Mistborn: ", "The Stormlight
    Archive: ") and a leading "The"; writes "vol." as "volume"; collapses
    spaces; then applies ``BOOK_KEY_ALIASES``. So "The Way of Kings" and
    "The Stormlight Archive: The Way of Kings" both give "way of kings".
    The key is only for matching; the node keeps the readable title.
    """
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
    """Find or create the book node for a title.

    Parameters
    ----------
    title : object
        A raw book title in any variant.

    Returns
    -------
    rdflib.URIRef or None
        URI of the book, or None for an empty title.

    Notes
    -----
    Looks the title up by ``book_key`` in ``book_registry``. A title seen for
    the first time is created and typed schema:Book with its dcterms:title,
    so works that are not in the bibliography (novellas, comics, guides)
    still exist as nodes and no link to them dangles. The URI and the title
    come from the FIRST spelling seen.
    """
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

# Every character name in cosmere_characters.csv (exact, as written). Filled
# before books and relatives are lifted, so names can be checked against it.
known_characters = set()

# Kinship words used as placeholders in relative lists ("Parents: Father").
# Without this, 'Father' was extended to the only name starting with it,
# 'Father Bin' (a Survivorist priest), and became Gavilar Kholin's parent.
KINSHIP_WORDS = {"father", "mother", "parent", "sister", "brother", "sibling",
                 "son", "daughter", "child", "wife", "husband", "spouse",
                 "uncle", "aunt", "cousin", "nephew", "niece",
                 "grandfather", "grandmother", "grandparent", "grandson", "granddaughter"}

def resolve_character_uri(raw_name):
    """Match a character reference from any CSV to a known character.

    Parameters
    ----------
    raw_name : object
        A character reference: a POV list entry, a relative, a connection
        source or a quote speaker.

    Returns
    -------
    rdflib.URIRef or None
        URI of an existing character, or None if it cannot be resolved.

    Notes
    -----
    Tried in order; the first match wins:

    1. the exact name ("Red (Scadrial)" stays distinct from "Red");
    2. the name without parentheses;
    3. a kinship word ("Father") gives None (see ``KINSHIP_WORDS``);
    4. the longest known name that starts it ("Kaladin Stormblessed said"
       gives "Kaladin");
    5. a known name that extends it, only if exactly one does ("Dalinar"
       gives "Dalinar Kholin"; "Red" fits "Red (Roshar)", "Red (Scadrial)"
       and "Red Young", so it gives None).

    It never mints a URI for an unknown name, because that would create an
    untyped (dangling) node. Measured: 601/656 family links resolved
    (decisions.md, section 6).
    """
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
    """Split a comma-separated cell into clean items.

    Parameters
    ----------
    val : object
        A comma-separated cell, e.g. "a, b , c".

    Returns
    -------
    list of str
        The stripped items, e.g. ["a", "b", "c"]. Empty and placeholder
        items are dropped; a missing cell gives [].
    """
    if not is_valid(val):
        return []
    return [x.strip() for x in str(val).split(",") if is_valid(x.strip())]

# --- Organizations ---------------------------------------------------------

# Different names for the same organization, mapped to the name used in
# organizations.csv (applied everywhere an organization name is read).
ORG_ALIASES = {
    "Diagram": "Diagram (group)",
    "Sons of Honour": "Sons of Honor",
    "Veristitalians": "Veristitalian",
    "The Mason's Guild": "Mason's Guild",
    "The Helm": "Helm",
    "Knight Radiant": "Knights Radiant",
}
# Words that are not an organization on their own ("army" from "Kholin army").
GENERIC_ORG_TERMS = {"army"}
# Every organization node created so far: exact (alias-resolved) name -> URIRef.
org_registry = {}
# Names from organizations.csv only; the only names that may be searched for
# inside a longer, glued value (see resolve_orgs).
curated_orgs = set()

def register_org(name: str) -> URIRef:
    """Find or create the organization node for an exact name.

    Parameters
    ----------
    name : str
        An organization name.

    Returns
    -------
    rdflib.URIRef
        URI of the organization.

    Notes
    -----
    ``ORG_ALIASES`` is applied first. A new name is created and typed
    cosmere:Organization with its schema:name. Idempotent: calling it again
    with the same name only returns the URI.
    """
    name = ORG_ALIASES.get(name, name)
    if name not in org_registry:
        uri = mint_uri("organization", name)
        org_registry[name] = uri
        g.add((uri, RDF.type, COSMERE.Organization))
        g.add((uri, SCHEMA.name, Literal(name, datatype=XSD.string)))
    return org_registry[name]

def resolve_orgs(raw):
    """Turn the target of a MEMBER_OF connection into organization nodes.

    Parameters
    ----------
    raw : object
        One organization, one with a qualifier ("Ghostbloods (former)"), or
        several glued together by the scraper ("Ghostbloods Devotary of
        Insight").

    Returns
    -------
    list of rdflib.URIRef
        The organizations found; [] for empty, markup or generic values.

    Notes
    -----
    1. An exact (alias-resolved) known name is returned directly.
    2. Otherwise, curated names (from organizations.csv) are cut out of the
       string, longest first: "Ghostbloods Devotary of Insight" gives
       Ghostbloods + Devotary of Insight.
    3. Whatever is left (with repeated words collapsed) becomes a new
       organization, unless it is only generic terms ("army").

    Only curated names are searched inside a string, so "Kholin army" stays
    one organization instead of becoming "Kholin" + "army".
    """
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
    # The pattern requires a space or the string edge on both sides, so a
    # name is only matched as whole words.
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

# Every Investiture concept created so far: concept_key -> URIRef. Shared by
# magic systems, glossary terms and practitioner abilities, so the same name
# from different CSV files becomes one node.
concept_registry = {}

def concept_key(name: str) -> str:
    """Turn an Investiture concept name into its matching key.

    Parameters
    ----------
    name : str
        A magic system, glossary term or ability name.

    Returns
    -------
    str
        The lowercase name without a trailing " magic", so "Windrunner
        magic" and "Windrunner" both give "windrunner".
    """
    k = name.lower().strip()
    k = re.sub(r"\s+magic$", "", k)          # 'Windrunner magic' == 'Windrunner'
    return k

def register_concept(name: str, cls) -> URIRef:
    """Find or create an Investiture concept node and give it a class.

    Parameters
    ----------
    name : str
        The concept name.
    cls : rdflib.URIRef
        Its class: MagicSystem, InvestitureConcept or InvestitureAbility.

    Returns
    -------
    rdflib.URIRef
        URI of the concept.

    Notes
    -----
    Created with its schema:name the first time the key is seen. The class
    is added EVERY time, so a concept found in two files gets both types
    (e.g. a glossary term that is also a practitioner ability).
    """
    key = concept_key(name)
    if key not in concept_registry:
        uri = mint_uri("concept", name)
        concept_registry[key] = uri
        g.add((uri, SCHEMA.name, Literal(name, datatype=XSD.string)))
    uri = concept_registry[key]
    g.add((uri, RDF.type, cls))
    return uri

def resolve_ability(raw):
    """Turn the target of a PRACTICES_INVESTITURE connection into a concept node.

    Parameters
    ----------
    raw : object
        A connection target, e.g. "Windrunner" or "Allomancy (formerly)".

    Returns
    -------
    rdflib.URIRef or None
        URI of the concept (typed InvestitureAbility), or None for empty,
        markup or too-short (< 3 letters) values.

    Notes
    -----
    Qualifiers and a trailing " magic" are removed and the first letter is
    capitalized before registering. Whether it was "former" is decided by
    the caller with ``is_former``.
    """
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
    """Declare an OWL class in the graph.

    Parameters
    ----------
    cls : rdflib.URIRef
        The class URI.
    label : str
        Its English rdfs:label.
    parent : rdflib.URIRef, optional
        A superclass (e.g. FOAF.Person for Character), added as
        rdfs:subClassOf.

    Returns
    -------
    None
        Adds the owl:Class triple, the label and the subclass link to ``g``.
    """
    g.add((cls, RDF.type, OWL.Class))
    g.add((cls, RDFS.label, Literal(label, lang="en")))
    if parent is not None:
        g.add((cls, RDFS.subClassOf, parent))

def add_property(prop, kind, domain, rng, label):
    """Declare a property in the graph with its domain, range and label.

    Parameters
    ----------
    prop : rdflib.URIRef
        The property URI.
    kind : rdflib.URIRef
        OWL.ObjectProperty (links between entities) or OWL.DatatypeProperty
        (literal values).
    domain : rdflib.URIRef
        Its rdfs:domain: the class of the subject.
    rng : rdflib.URIRef
        Its rdfs:range: the class (or datatype) of the object.
    label : str
        Its English rdfs:label.

    Returns
    -------
    None
        Adds the declaration to ``g``.

    Notes
    -----
    The domain and range are what validate_kg.py checks every triple against.
    The labels are what S1 uses to write facts as text ("has parent").
    """
    g.add((prop, RDF.type, kind))
    g.add((prop, RDFS.domain, domain))
    g.add((prop, RDFS.range, rng))
    g.add((prop, RDFS.label, Literal(label, lang="en")))

# The 9 classes. Characters are foaf:Person; planets, star systems,
# organizations and quotes specialise schema.org classes; the two kinds of
# Investiture concept share a common superclass.
add_class(COSMERE.Character, "Cosmere Character", FOAF.Person)
add_class(COSMERE.Planet, "Cosmere Planet", SCHEMA.Place)
add_class(COSMERE.StarSystem, "Cosmere Star System", SCHEMA.Place)
add_class(SCHEMA.Book, "Book")
add_class(COSMERE.Organization, "Cosmere Organization", SCHEMA.Organization)
add_class(COSMERE.InvestitureConcept, "Investiture Concept")
add_class(COSMERE.MagicSystem, "Magic System or Investiture Topic", COSMERE.InvestitureConcept)
add_class(COSMERE.InvestitureAbility, "Investiture Ability or Practitioner Type", COSMERE.InvestitureConcept)
add_class(COSMERE.Quote, "Cosmere Quote", SCHEMA.Quotation)

# Classes above; properties below (OP = links between entities, DP = values).
# hasSibling and hasRelative are declared owl:SymmetricProperty: each is stored
# in the direction found in the data, and the inverse is implied, not added.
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
# --- Planets and star systems (cosmere_planets_systems.csv) -----------------
# One node per normalized world; the raw name kept as an alias if it differs;
# planets linked to their star system (inSystem).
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
        # values are scraped twice, e.g. "Drominad systemDrominad system";
        # the non-greedy match keeps the first "... system" only.
        system = re.match(r"(.+? system)", str(row["system"]))
        if system and planet_class(planet_name) == COSMERE.Planet:
            sys_name = normalize_planet(system.group(1))
            sys_uri = mint_uri("planet", sys_name)
            g.add((sys_uri, RDF.type, COSMERE.StarSystem))
            g.add((sys_uri, SCHEMA.name, Literal(sys_name, datatype=XSD.string)))
            g.add((p_uri, COSMERE.inSystem, sys_uri))

def link_planet(subject, prop, raw):
    """Link an entity to a world, creating the world node if needed.

    Parameters
    ----------
    subject : rdflib.URIRef
        The entity URI (a character, organization or magic system).
    prop : rdflib.URIRef
        The property: homeworld, inWorld or originWorld.
    raw : object
        The raw world value.

    Returns
    -------
    None
        Adds (subject, prop, planet) to ``g``, or nothing if ``raw`` is not
        a planet.

    Notes
    -----
    A world that the planets file does not list is created and typed on first
    use, so the link never dangles. Defined here, after the planets loop,
    because the planets file must be read first; from here on every world
    reference goes through this function.
    """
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

# --- Books (cosmere_books.csv) -----------------------------------------------
# Metadata as literals; setIn only to declared planets; POV characters
# resolved with resolve_character_uri.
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

# --- Characters (cosmere_characters.csv) -------------------------------------
# Type, name, homeworld, species, worldhopper flag, book of introduction, the
# textual attributes, and family links parsed from the "relatives" column.
# (See the worked example in the module docstring.)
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
    # Each "|" part is "label: values"; the label picks the property.
    # A character is never linked to itself (r_uri != c_uri).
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

# --- Organizations (cosmere_organizations.csv) -------------------------------
# Each one is curated (allowed for substring matching); "world" becomes
# inWorld if it is a planet, otherwise a cosmere:realm literal.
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

# --- Magic systems (cosmere_magic_systems.csv) -------------------------------
# Rows that are characters are skipped; world(s) of origin linked as planets.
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

# --- Investiture glossary (cosmere_investiture_glossary.csv) ----------------
# Each term is an InvestitureConcept (merged with a magic system of the same key).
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

# --- Connections (cosmere_connections_graph.csv) -----------------------------
# One row per (source character, relation, target). The source must resolve
# to a known character; the relation decides how the target is resolved.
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
        # A relation type this script does not know: report it instead of guessing.
        print(f"  ! unhandled relation {relation!r}")

# --- Quotes (cosmere_character_quotes_and_dialogues.csv) ---------------------
# One Quote node per quote_id: its text, moment and context, linked to the
# speaker (spokenBy) and the book (spokenInBook) when they resolve.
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

# --- Output ------------------------------------------------------------------
g.serialize(destination=str(output_path), format="turtle")
print(f"Knowledge graph serialized to {output_path} with {len(g)} triples.")
