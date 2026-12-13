# Cosmere Knowledge Graph and KG-Grounded Question Answering

Does grounding a language model in a **knowledge graph** help it answer questions better than relying on its own memory or on retrieved **text**?

This project studies that question on Brandon Sanderson's **Cosmere** universe. It:

1. lifts a Kaggle dataset of the Cosmere (CSV files) into an **RDF/OWL knowledge graph**, with entity linking and integrity validation;
2. builds a **120-question evaluation set** from the graph (SPARQL templates with gold answers and gold evidence), plus hand-written questions that only the text can answer;
3. compares three ways of answering with a local **Llama 3.1 8B**:

| System | What the model gets |
|---|---|
| **B0**: closed book | Only the question |
| **B1**: text-RAG | The question plus the top-10 entity descriptions found by **BM25** |
| **S1**: KG-RAG | The question plus facts from the graph: entity linking → **SPARQL**, 2 hops → facts written as sentences |

B1 and S1 share the same model, decoding settings and prompt. They differ **only** in what is retrieved, so any difference comes from text vs graph.

Solo project for the *Knowledge and Language* course (MEI, Universidade de Coimbra, 2026/27).

---

## Results at a glance

Test split, 95 questions, strict scoring. The 25 dev questions were used only for tuning. Generate the table with `python src/compare.py`.

| | B0 | B1 | **S1** | S1, gold linking |
|---|---|---|---|---|
| **Overall** | 0.070 | 0.330 | **0.718** | 0.732 |
| KG questions (79) | 0.072 | 0.245 | **0.851** | 0.855 |
| Text-only questions (16) | 0.062 | **0.750** | 0.062 | 0.125 |
| *KG questions only:* 1-hop / 2-hop | 0.026 / 0.117 | 0.214 / 0.275 | **0.949 / 0.756** | 0.949 / 0.764 |
| *KG questions only:* single / list answer | 0.114 / 0.038 | 0.343 / 0.166 | **0.943 / 0.778** | 0.943 / 0.786 |
| Answered "unknown" | 0.05 | 0.45 | 0.15 | 0.14 |
| **Wrong answers (hallucinated)** | 0.86 | 0.17 | **0.07** | 0.07 |

**Main findings:**
- **The graph is decisive for structured questions.** On KG questions, S1 scores 0.85 against 0.25 for text retrieval and 0.07 for the model alone. Hallucination falls from 86% (B0) to 7% (S1).
- **Text and graph complement each other.** Questions whose answer exists only in biographies are solved by B1 (0.75) and not by S1. This motivates a hybrid system.
- **S1's remaining errors come from the model, not from retrieval.** Evidence recall is 0.99. The failures are listing everyone in the context instead of an intersection, adding extra items, and not chaining two facts (e.g. grandparents).

**Caveats:**
- **Home advantage.** The KG questions were generated from the same graph S1 retrieves from.
- **Easy linking.** The questions use the graph's exact names, so entity linking is easy here.
- **Small sample.** With 95 test questions the 95% bootstrap intervals are wide (S1 overall 0.63–0.80), but every gap between systems claimed above holds (p < 0.001). Gold linking's +0.014 does not (p = 0.26). The popularity tail (6 questions) is too small to support claims. See `python src/bootstrap.py`.

All decisions, numbers, corrections and limitations are logged in [`decisions.md`](decisions.md).

---

## Pipeline

```text
Kaggle CSVs ──lift_to_rdf.py──▶ knowledge graph (.ttl) ──validate_kg.py──▶ integrity report
                                       │
                                       ├──build_qa.py──▶ eval/qa.jsonl (120 questions, dev/test)
                                       │
         question ─┬─▶ B0: Llama alone ────────────────────────────────────┐
                   ├─▶ B1: BM25 over descriptions (retrieve_text.py) ─▶ Llama ├─▶ results/ ──evaluate.py──▶ reports/ ──compare.py / bootstrap.py──▶ tables
                   └─▶ S1: link entities ─▶ SPARQL 2-hop ─▶ facts ─▶ Llama ─┘
                          (link_entities.py)  (retrieve_kg.py)
```

---

## 1. The knowledge graph

`src/lift_to_rdf.py` writes `knowledge/cosmere_knowledge_graph.ttl`.

**Size:** 22,579 triples and 2,652 typed resources.

| Class | Instances | With a description |
|---|---|---|
| `cosmere:Character` | 2,108 | 837 |
| `cosmere:MagicSystem` | 170 | 76 |
| `cosmere:Organization` | 142 | 42 |
| `cosmere:InvestitureAbility` | 101 | 8 |
| `schema:Book` | 68 | 52 |
| `cosmere:Planet` / `cosmere:StarSystem` | 51 / 8 | 6 / 1 |
| `cosmere:InvestitureConcept` | 30 | 30 |
| `cosmere:Quote` | 11 | 11 |

### Ontology (T-Box)
- **Reuse.** Standard vocabularies are reused where they fit:
  - `cosmere:Character ⊑ foaf:Person`;
  - `Planet` and `StarSystem ⊑ schema:Place`;
  - `schema:Book`;
  - `cosmere:Organization ⊑ schema:Organization`;
  - `cosmere:Quote ⊑ schema:Quotation`.

  `MagicSystem` and `InvestitureAbility` are both subclasses of `InvestitureConcept`.
- **Object properties.** Each has an `rdfs:domain`, an `rdfs:range` and an `rdfs:label`:
  - character facts: `homeworld`, `introducedIn`;
  - membership and Investiture: `memberOf` / `formerMemberOf`, `practicesInvestiture` / `formerlyPracticedInvestiture`;
  - family: `hasParent`, `hasSibling`, `hasRelative` (the last two are `owl:SymmetricProperty`);
  - places: `inSystem`, `inWorld`, `originWorld`;
  - quotes: `spokenBy`, `spokenInBook`;
  - books: `povCharacter`, `setIn`.
- **Datatype properties and text:**
  - datatype properties such as `species`, `isWorldhopper`, `wordCount` and `characterTitle`;
  - text in `dcterms:description` (biographies, summaries, definitions);
  - aliases in `schema:alternateName`.

| Prefix | Namespace |
|---|---|
| `cosmere:` | `http://example.org/cosmere/ontology#` (own terms) |
| `res:` | `http://example.org/cosmere/resource/` (instances: `res:character/Kaladin`, `res:planet/Roshar`, …) |
| `foaf:`, `schema:`, `dcterms:`, `owl:`, `rdfs:` | standard vocabularies |

### Normalization and entity linking
Each entity type has its own resolver and registry, so the same thing written differently in different CSV files becomes **one** node:
- **Planets:** markup, qualifiers and aliases are cleaned up, and non-places ("Unknown", "Cognitive Realm") are filtered out.
- **Books:** titles are matched by a normalized key that ignores series prefixes, articles and translations.
- **Organizations:** names the scraper glued together are split, but only against the curated list.
- **Characters:** resolved by exact name, then without parentheses, then the longest known prefix, then a *unique* extension. Kinship placeholders such as "Father" are never linked.

Unresolved values are skipped rather than minted, so **no link dangles**.

The lifting is hand-written Python rather than RML/morph-kgc, because the values need this cleaning and linking before they can be mapped (justified in `decisions.md` §5).

### Integrity validation
`src/validate_kg.py` checks for dangling references, domain/range violations and untyped subjects, and exits with code 1 on failure.

| Version | Dangling references | Domain/range violations |
|---|---|---|
| Original lifting | 1,969 | 329 |
| **Current** | **0** | **0** |

The reports are in `reports/kg_validation/`.

---

## 2. The evaluation set

`src/build_qa.py` writes `eval/qa.jsonl`. The format and templates are documented in [`eval/README.md`](eval/README.md).

- **100 KG questions** from 13 SPARQL templates:
  - 1-hop, e.g. homeworld, book introduced in, organizations, parents;
  - 2-hop, e.g. the world of a character's organization, siblings' Investiture, grandparents, the homeworld of a quote's speaker;
  - intersections, e.g. "Which members of X are from Y?".

  Each question stores gold answers with aliases, gold evidence triples, hop count, answer type (single or list) and a popularity tag (graph degree).
- **20 text-only questions**, written by hand from biographies, whose answers are not in the graph.
- **Splits:** 25 dev / 95 test, stratified by template, seed 42. The set is fully deterministic.
- **Quality check:** all 25 dev questions were reviewed by hand, and 0 errors were found.

---

## 3. The systems

All systems use `llama3.1:8b` through Ollama (`src/llm.py`): temperature 0, seed 42, 8,192-token context, at most 128 output tokens. All share one answer-format instruction: one answer, or a list separated by " ; " when several are asked, or "unknown".

| | Retrieval | Tuned on dev | Frozen setting |
|---|---|---|---|
| **B0** (`run_b0.py`) | none | prompt wording | prompt `b0-v2` |
| **B1** (`run_b1.py`) | BM25 (k1 = 1.5, b = 0.75, own implementation) over 1,036 documents, one per entity description, each prefixed "Name (Type):". Graph links are not included. | k ∈ {3, 5, 10, 20} | **k = 10** |
| **S1** (`run_s1.py`) | **Linking:** longest match against names, aliases and quote texts (120/120 correct). **SPARQL:** hop 1 takes links in and out of each entity; hop 2 takes the outgoing links of its neighbours. **Ranking:** facts on a path between linked entities first, then facts of the relation asked, then hop 1 before hop 2. **Writing:** "Subject — label — Object." Only graph **links** are used, no descriptions. | n ∈ {10, 30, 60, 100} facts | **n = 60** |
| S1, gold linking | S1 started from the gold topic entities (`--gold-entities`) | | n = 60 |

---

## 4. Metrics

`src/evaluate.py` scores any results file on a chosen split (`--split dev|test|all`). Its rules are tested in `tests/test_evaluate.py`.

- **Score:**
  - **single answers:** exact match, after normalization and alias matching;
  - **list answers:** set F1 with one-to-one matching.

  Reported as **strict**, and as **lenient**, which also accepts whole-word containment and a first name of 4 or more letters.
- **Behaviour:** the share of answers that are *abstained* ("unknown") and the share that are *wrong*. "Wrong" is the hallucination measure.
- **Grounding** (B1 and S1):
  - **retrieval hit:** a relevant entity was retrieved;
  - **answer in context:** a gold answer appears in the context;
  - **unsupported:** the answer is nothing from the context;
  - **reader vs retrieval errors:** wrong although the answer was in the context, vs wrong because it wasn't;
  - **evidence recall** (S1 only): the share of gold evidence triples in the context.
- **Groups:** source, hops, answer type, popularity and template. Hops, answer type and popularity are reported on **KG questions only**. All text-only questions are 1-hop with a single answer, so including them would make those groups reflect the answer's source rather than how hard the question is (`decisions.md` §7f).

---

## 5. Reproducing everything

### Requirements
- Python 3.10+ (developed on 3.13), with the packages in `requirements.txt` (`kagglehub`, `numpy`, `pandas`, `rdflib`).
- [Ollama](https://ollama.com) with `llama3.1:8b` for steps 5–8. Developed on an RTX 5060 with 8 GB; one system answers the 120 questions in about 1–2 minutes.

```bash
python -m venv .venv
source .venv/bin/activate              # fish: source .venv/bin/activate.fish
pip install -r requirements.txt
ollama pull llama3.1:8b
```

### Steps
Run these from the project root.

```bash
# 1. Download the dataset into dataset/ (skipped if already present)
python src/data_set.py

# 2. Build the knowledge graph, then check it (optional --json reports/kg_validation/validation_report.json)
python src/lift_to_rdf.py
python src/validate_kg.py
python src/query_kb.py                  # optional: two example SPARQL queries

# 3. Build the QA set (eval/qa.jsonl, eval/qa_kg.jsonl)
python src/build_qa.py

# 4. Optional: inspect the retrievers
python src/retrieve_text.py "Who killed Dallet?" 5
python src/link_entities.py --eval                                  # linking accuracy
python src/retrieve_kg.py "Who are the grandparents of Gavinor Kholin?" 20

# 5-7. Run the systems (resumable; --split dev|test|all; --limit N for a quick try)
python src/run_b0.py --split all
python src/run_b1.py --k 10 --split all
python src/run_s1.py --n 60 --split all
python src/run_s1.py --n 60 --split all --gold-entities

# 8. Score each run (on test, then dev) and compare
python src/evaluate.py results/s1-v1-n60_llama3.1-8b/s1-v1-n60_llama3.1-8b.jsonl --split test --show-errors 10
python src/compare.py --split test

# 9. Uncertainty: bootstrap CIs, paired system tests, group contrasts (no Ollama needed)
python src/bootstrap.py --split test

# Tests (no Ollama needed)
python tests/test_evaluate.py
python tests/test_retrieve_text.py
python tests/test_retrieve_kg.py
```

**Note on repeatability:** decoding is deterministic in principle, but GPU computation is not exactly so. Re-asking 6 questions gave 5 identical answers. The saved runs in `results/` are the official record.

---

## Repository structure

```text
.
├── dataset/                 # Kaggle CSVs (downloaded by data_set.py, not in git)
├── knowledge/
│   └── cosmere_knowledge_graph.ttl
├── src/
│   ├── data_set.py          # download the dataset
│   ├── lift_to_rdf.py       # CSV -> RDF/OWL (T-Box + A-Box), normalization and entity linking
│   ├── validate_kg.py       # integrity checks (dangling links, domain/range, untyped)
│   ├── query_kb.py          # example SPARQL queries
│   ├── build_qa.py          # QA set from SPARQL templates (+ text-only questions)
│   ├── llm.py               # Ollama client, shared decoding settings
│   ├── run_b0.py            # B0: closed book
│   ├── retrieve_text.py     # B1 retriever: BM25 over entity descriptions
│   ├── run_b1.py            # B1: text-RAG
│   ├── link_entities.py     # S1 entity linking
│   ├── retrieve_kg.py       # S1 retrieval: SPARQL 2 hops, ranking, facts as sentences
│   ├── run_s1.py            # S1: KG-RAG (+ --gold-entities variant)
│   ├── evaluate.py          # scoring, grounding metrics, group tables
│   ├── compare.py           # all systems side by side
│   └── bootstrap.py         # bootstrap CIs and paired significance tests
├── tests/                   # checks for scoring, BM25 and graph retrieval (hand-made data)
├── eval/                    # qa.jsonl (120), qa_kg.jsonl (100), qa_text.jsonl (20), README.md
├── results/<run>/           # raw answers <run>.jsonl + per-question scores <run>.<split>.scored.jsonl
├── reports/<run>/           # summary tables eval_<run>_<split>.json
├── reports/kg_validation/   # graph integrity reports
├── reports/bootstrap/       # uncertainty analysis bootstrap_<split>_<mode>.json
├── report/                  # final paper (IJCAI-27): paper.tex, references.bib, paper.pdf
├── decisions.md             # design decisions, numbers, corrections, limitations
└── requirements.txt
```

A **run** is named `<system>-<prompt version>[-<setting>]_<model>`, e.g. `b1-v1-k10_llama3.1-8b`. Runs from tuning (other k or n, older prompts) are kept next to the frozen ones as a record. Every function in `src/` and `tests/` has a comment block giving its input, output and notes.

---

## Status

- [x] Knowledge graph: lifting, entity linking, integrity validation (0 dangling, 0 violations)
- [x] Evaluation set: 120 questions, dev/test, manual review of dev
- [x] Scoring with grounding metrics; B0, B1 and S1 tuned on dev and run on test
- [x] Uncertainty: bootstrap confidence intervals and paired tests (`bootstrap.py`)
- [x] Error analysis: S1 error categories and qualitative examples (`decisions.md` §7e, §7h)
- [ ] Final report (IJCAI format, due 2026-12-12) and presentation
- [ ] Optional: **S2**, a hybrid of graph facts and text passages; dense retrieval
- [ ] Not lifted from the dataset: shards, metals, Radiant orders, artifacts
