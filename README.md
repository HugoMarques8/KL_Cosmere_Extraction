# Cosmere Semantic Knowledge Graph (RDF Lifting Pipeline)

A reproducible Python pipeline that lifts semi-structured tabular data from Brandon Sanderson's **Cosmere** universe into an **RDF/OWL Knowledge Graph** serialized in Turtle (`.ttl`). Built for semantic querying via **SPARQL** and designed as a structured foundation for future **GraphRAG** (Retrieval-Augmented Generation) integration.

---

## Project Overview

This project transforms raw CSV records into a connected, schema-governed semantic graph by separating **ontological rules (TBox)** from **instance facts (ABox)** and reusing established Semantic Web vocabularies alongside custom domain terms.

### Core Objectives
* **Semantic Lifting:** Convert flat tabular data (`planets`, `books`, `characters`, `connections`) into unambiguous RDF triples.
* **Ontology Modeling (TBox + ABox):** Define explicit `OWL`/`RDFS` class hierarchies, object properties, and datatype constraints alongside instance assertions.
* **Entity Resolution & Normalization:** Clean naming inconsistencies, bilingual titles, and non-entity placeholders prior to URI minting to prevent broken links and duplicate nodes.
* **GraphRAG Readiness:** Maintain clean multi-hop entity relationships and textual descriptions to support grounded retrieval in later stages.

---

## Ontology & Namespace Architecture

### Namespaces
| Prefix | URI | Purpose |
| :--- | :--- | :--- |
| `cosmere:` | `http://example.org/cosmere/ontology#` | Custom domain classes, properties, and relation predicates |
| `res:` | `http://example.org/cosmere/resource/` | Minted instance URIs (`character/`, `planet/`, `book/`, `organization/`, `concept/`, `quote/`) |
| `foaf:` | `http://xmlns.com/foaf/0.1/` | Person alignment (`foaf:Person`, `foaf:name`) |
| `schema:` | `http://schema.org/` | Place, Book, and metadata alignment (`schema:Place`, `schema:Book`, `schema:Organization`) |
| `dcterms:` | `http://purl.org/dc/terms/` | Titles and lore descriptions (`dcterms:title`, `dcterms:description`) |
| `owl:` / `rdfs:` | W3C OWL & RDFS | Class definitions, `rdfs:subClassOf`, `rdfs:domain`, `rdfs:range`, and labels |

### Core Classes & Properties
* **Classes:**
  * `cosmere:Character` (`rdfs:subClassOf foaf:Person`)
  * `cosmere:Planet`, `cosmere:StarSystem` (`rdfs:subClassOf schema:Place`)
  * `schema:Book` (bibliography entries plus novellas, comics and guides referenced by characters)
  * `cosmere:Organization` (`rdfs:subClassOf schema:Organization`)
  * `cosmere:InvestitureConcept`, with subclasses `cosmere:MagicSystem` and `cosmere:InvestitureAbility`
  * `cosmere:Quote` (`rdfs:subClassOf schema:Quotation`)
* **Object Properties** (all with explicit `rdfs:domain` / `rdfs:range`):
  * `cosmere:homeworld` (`Character` $\rightarrow$ `Planet`)
  * `cosmere:introducedIn` (`Character` $\rightarrow$ `Book`)
  * `cosmere:memberOf`, `cosmere:formerMemberOf` (`Character` $\rightarrow$ `Organization`)
  * `cosmere:practicesInvestiture`, `cosmere:formerlyPracticedInvestiture` (`Character` $\rightarrow$ `InvestitureConcept`)
  * `cosmere:inSystem` (`Planet` $\rightarrow$ `StarSystem`), `cosmere:inWorld` (`Organization` $\rightarrow$ `Planet`), `cosmere:originWorld` (`MagicSystem` $\rightarrow$ `Planet`)
  * `cosmere:spokenBy` (`Quote` $\rightarrow$ `Character`), `cosmere:spokenInBook` (`Quote` $\rightarrow$ `schema:Book`)
  * `cosmere:hasParent`, `cosmere:hasSibling`, `cosmere:hasRelative` (`Character` $\rightarrow$ `Character`; sibling/relative are `owl:SymmetricProperty`)
  * `cosmere:povCharacter` (`schema:Book` $\rightarrow$ `Character`), `cosmere:setIn` (`schema:Book` $\rightarrow$ `Planet`)
* **Datatype Properties:**
  * `cosmere:species` (`xsd:string`)
  * `cosmere:isWorldhopper` (`xsd:boolean`)
  * `cosmere:wordCount` (`xsd:integer`), `cosmere:isCosmere` (`xsd:boolean`)
  * `cosmere:characterTitle`, `cosmere:ethnicityNationality` (`xsd:string`)
* **Reused vocabulary for text and metadata:**
  * `dcterms:description`: character biographies, book summaries, planet/organization/magic descriptions (used as retrieval text)
  * `schema:alternateName`: character aliases (used for entity linking)
  * `schema:jobTitle`, `schema:genre`, `schema:datePublished`, `schema:numberOfPages`, `schema:url` (Coppermind pages)

---

## Data Normalization & Entity Linking

To ensure reliable cross-file linking, entities are resolved through one registry per type before deterministic URI generation (`res:{category}/{clean_identifier}`). Every resource that appears as an object is typed, and every object-property value satisfies its declared range.

* **Categorized URI Paths:** `res:character/`, `res:planet/`, `res:book/`, `res:organization/`, `res:concept/`, `res:quote/`.
* **Planet Normalization:** Fixes only the first letter's casing (`"roshar"` $\rightarrow$ `"Roshar"`, `"First of the Sun"` unchanged), removes infobox residue (`"Roshar|nation=Alethkar"` $\rightarrow$ `"Roshar"`), removes disambiguators (`"Elegy (planet)"`), merges aliases (`"Farkeeper the Bright"` $\rightarrow$ `"Farkeeper"`), separates `* system` rows as `cosmere:StarSystem`, and filters non-places (`"Unknown"`, `"Cosmere"`, `"Silverlight"`, `"Cube"`, `"Cognitive Realm"`).
* **Book Title Matching:** Titles are compared by a normalized key that strips Spanish translations in parentheses, series prefixes (`"Mistborn: "`), leading articles and `Vol.`/`Volume` variants, so `"The Well of Ascension"` links to `"Mistborn: The Well of Ascension"`. Referenced works missing from the bibliography (e.g. *Stonewalkers*, *Bridge Nine*) are created as `schema:Book` nodes instead of dangling.
* **Connections Graph:** `NATIVE_OF` maps onto `cosmere:homeworld`. `IS_WORLDHOPPER` repeats `cosmere:isWorldhopper` exactly and is dropped. `MEMBER_OF` and `PRACTICES_INVESTITURE` are resolved to existing organizations or concepts. `(former)`/`(formerly)` qualifiers become the `former*` properties, and values the scraper glued together (`"Ghostbloods Devotary of Insight"`) are split against the curated organization list.
* **Character Resolution:** Exact names come first (`"Red (Scadrial)"` stays distinct from `"Red"`), then the name with parentheses stripped, then the longest known name that prefixes it, then a *unique* extension (`"Dalinar"` $\rightarrow$ `"Dalinar Kholin"`). Names that are still unresolved or ambiguous are skipped rather than minted as untyped nodes (relatives: 601 of 656 mentions linked, the rest are descriptive like `"mother"` or unknown).
* **Book Settings & POV:** `setIn` links only worlds already declared as Cosmere planets, so non-Cosmere settings (`"Earth (Modern)"`) do not become fake planets; POV characters are linked only when they resolve to a known character.
* **Null & Placeholder Filtering:** Ignores empty strings, `NaN`, `"None"`, `"[]"`, and wiki markup such as `"|#profession=soldier"`.

---

## Repository Structure

```text
.
├── dataset/
│   └── csv/
│       ├── cosmere_planets_systems.csv
│       ├── cosmere_books.csv
│       ├── cosmere_characters.csv
│       └── cosmere_connections_graph.csv
│       └── cosmere_character_quotes_and_dialogues.csv
│       └── cosmere_investiture_glossary.csv
│       └── cosmere_organizations.csv
│       └── cosmere_magic_systems.csv
├── knowledge/
│   └── cosmere_knowledge_graph.ttl  # Generated Turtle knowledge graph (~22,600 triples)
├── src/
│   └── data_set.py                  # Download the dataset in case of it not being present
│   └── lift_to_rdf.py               # Main ETL/lifting script generating the RDF/OWL graph
│   └── query_kb.py                  # SPARQL verification & analytical queries
│   └── validate_kg.py               # Integrity checks: dangling links, domain/range violations, class counts
│   └── build_qa.py                  # Builds the QA evaluation set from SPARQL templates
│   └── llm.py                       # Ollama client shared by all QA systems (fixed decoding settings)
│   └── run_b0.py                    # Baseline B0: LLM answers without any retrieved context
│   └── retrieve_text.py             # B1 retriever: one document per entity description, BM25 ranking
│   └── run_b1.py                    # Baseline B1: LLM answers from the top-k BM25 passages
│   └── link_entities.py             # S1 entity linking: names/aliases/quotes in the question -> graph URIs
│   └── retrieve_kg.py               # S1 retrieval: SPARQL 2-hop links, ranking, facts written as sentences
│   └── run_s1.py                    # System S1 (KG-RAG), with a --gold-entities perfect-linking variant
│   └── evaluate.py                  # Scores any results file (exact match / set F1, by group; retrieval metrics)
│   └── compare.py                   # Side-by-side table of all systems
├── tests/
│   └── test_evaluate.py             # Checks the scoring and grounding metrics on hand-made cases
│   └── test_retrieve_text.py        # Checks the tokenizer and BM25 ranking
│   └── test_retrieve_kg.py          # Checks entity linking and graph retrieval on a tiny graph
├── results/                         # One folder per run: raw model answers + per-question scores
├── eval/                            # QA evaluation set (see eval/README.md)
├── reports/                         # One folder per run (QA summaries) + kg_validation/ (graph checks)
├── decisions.md                     # Design decisions, findings and limitations for the report
├── .gitignore
├── README.md             
└── requirements.txt
```

---

## Getting Started

### Prerequisites
* Python 3.10+
* `pandas` and `rdflib`

### Setup & Execution
1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # bash/zsh
   # source .venv/bin/activate.fish # fish shell
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run dataset downloader**
   ```bash
   python src/data_set.py
   ```
   This downloads the data_set into the dataset folder in case of it not being present

4. **Run the RDF lifting pipeline:**
   ```bash
   python src/lift_to_rdf.py
   ```
   This parses the core CSV files, constructs the TBox and ABox triples, and serializes the output to `cosmere_knowledge_graph.ttl`.

5. **Validate the graph:**
   ```bash
   python src/validate_kg.py            # optional: --json report.json
   ```
   Checks that every referenced resource is typed and every object property respects its declared domain and range; exits with code 1 on failure.

6. **Query the graph with SPARQL:**
   ```bash
   python src/query_kb.py
   ```

7. **Build the QA evaluation set:**
   ```bash
   python src/build_qa.py
   ```
   Writes `eval/qa.jsonl`: 100 questions generated from the graph (1-hop, 2-hop, list) with gold answers and evidence triples, plus 20 hand-written questions that only the text can answer (`eval/qa_text.jsonl`).

8. **Run the baseline B0 (requires [Ollama](https://ollama.com) with `llama3.1:8b`):**
   ```bash
   ollama pull llama3.1:8b
   python src/run_b0.py --split all          # resumable; writes results/b0-v2_llama3.1-8b/b0-v2_llama3.1-8b.jsonl
   ```

9. **Run the text-retrieval baseline B1 (BM25 over entity descriptions):**
   ```bash
   python src/retrieve_text.py "Who killed Dallet?" 5   # optional: inspect what BM25 retrieves
   python src/run_b1.py --k 10 --split all             # writes results/b1-v1-k10_llama3.1-8b/b1-v1-k10_llama3.1-8b.jsonl
   ```

10. **Run the KG system S1 (entity linking → SPARQL, 2 hops → facts as sentences → LLM):**
    ```bash
    python src/link_entities.py --eval                    # optional: linking accuracy on the QA set
    python src/retrieve_kg.py "Who are the grandparents of Gavinor Kholin?" 20   # optional: inspect retrieved facts
    python src/run_s1.py --n 60 --split all               # writes results/s1-v1-n60_llama3.1-8b/...
    python src/run_s1.py --n 60 --split all --gold-entities   # perfect-linking variant
    ```

11. **Score and compare systems:**
    ```bash
    python src/evaluate.py results/b0-v2_llama3.1-8b/b0-v2_llama3.1-8b.jsonl --split test --show-errors 10
    python src/evaluate.py results/b1-v1-k10_llama3.1-8b/b1-v1-k10_llama3.1-8b.jsonl --split test
    python src/evaluate.py results/s1-v1-n60_llama3.1-8b/s1-v1-n60_llama3.1-8b.jsonl --split test
    python src/compare.py --split test         # all systems side by side
    python tests/test_evaluate.py              # sanity checks of the scoring rules
    python tests/test_retrieve_text.py         # sanity checks of the BM25 retriever
    python tests/test_retrieve_kg.py           # sanity checks of entity linking and graph retrieval
    ```
    `evaluate.py` prints strict and lenient scores overall and by source, hops, answer type, popularity and template (plus retrieval/grounding columns for systems that retrieve) and writes `reports/<run>/eval_<run>_<split>.json` plus per-question scores in `results/<run>/`.

---

## Roadmap

- [x] **Phase 1 (Checkpoint 1):** Lift core entities (`Planets`, `Books`, `Characters`, `Connections`) into RDF Turtle and validate multi-hop SPARQL queries.
- [x] **Phase 2 (TBox & URI Refactoring):** Formalize explicit `OWL`/`RDFS` class and property axioms and separate URI namespaces (`character/`, `planet/`, `book/`).
- [X] **Phase 3 (Schema & Dataset Expansion):** Integrate additional tables (organizations, magic systems, investiture glossary, quotes) and textual attributes (biographies, summaries, aliases, family links) with entity linking validated by `validate_kg.py`. *Not yet lifted: shards, metals, Radiant orders, artifacts.*
- [ ] **Phase 4 (GraphRAG Integration):** Build a hybrid retrieval layer combining SPARQL subgraph extraction with semantic search over lore descriptions and quotes.
