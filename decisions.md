# Decisions & Findings Log

Running record of design decisions, data findings and numbers to cite in the final report.
All numbers were measured on the generated graph (`python src/validate_kg.py`) or directly on the CSVs.
Last updated: 2026-12-05.

---

## 1. Project scope decisions

| Date | Decision | Rationale | Paper section |
|---|---|---|---|
| 2026-12-05 | Project is done **individually** (no group partner). | — | Introduction / acknowledgements |
| 2026-12-05 | The NLP component is **KG-grounded question answering** (GraphRAG): entity linking → SPARQL subgraph retrieval → triples turned into sentences → LLM answer. | The brief requires a language component that interacts substantively with the knowledge component; the KG alone does not satisfy it. | Introduction, Approach |
| 2026-12-05 | LLM: **Llama**, run locally. | Free and reproducible; a smaller model relies more on the context it is given, so the effect of retrieval is easier to measure. | Implementation |
| 2026-12-05 | Planned systems: **B0** LLM without retrieval, **B1** text-RAG over descriptions/biographies, **S1** KG-RAG. **S2** (hybrid KG + text) only if time allows. | One baseline without retrieval, one text-only retrieval baseline, one graph system, so the effect of the graph structure itself is visible. | Approach, Experiments |
| 2026-12-05 | Scope is **reassessed day by day** instead of being fixed up front. | Time is limited (report due 2026-12-12). | — |
| 2026-12-05 | Lifting stays **hand-written Python (pandas + rdflib)** instead of RML / morph-kgc; `morph-kgc` removed from requirements. | See §5. | Approach, Discussion |

### Runtime environment (2026-12-06)
- Ollama 0.24.0 (already installed as a system service); model **`llama3.1:8b`** (Q4 quantized, 4.9 GB); `llama3:8b` also available.
- Hardware: NVIDIA RTX 5060 Laptop (8 GB VRAM), 31 GB RAM. Model runs 93% GPU / 7% CPU, ~36 tokens/s; first call ~70 s (model load).
- Default context window is 4,096 tokens; KG-RAG prompts may need `num_ctx` ≈ 8,192 (more CPU offload, slower).
- **Observation:** without any context, llama3.1:8b correctly described Kaladin (Windrunner, *The Way of Kings*). The model clearly knows popular Cosmere characters from training, so B0 will not be trivially weak. This motivates splitting questions by entity popularity and measuring hallucination, not only accuracy.

---

## 2. Dataset facts

- **Source:** Kaggle dataset `darkacesss/cosmere-brandon-sanderson` (scraped mainly from the Coppermind wiki). 19 CSV tables plus JSON/XLSX copies. The dataset README is in Spanish; book titles include Spanish translations in parentheses.
- **Tables lifted (8):** planets_systems, books, characters, connections_graph, organizations, magic_systems, investiture_glossary, character_quotes_and_dialogues.
- **Not lifted yet:** shards, metals_chart, radiant_orders_and_surges, artifacts_and_weapons, heralds_and_unmade, companions_and_bonds, character_magic_users, timeline_eras, worldhoppers (a subset of characters), qa_instruction_dataset (only 5 Q&A pairs, in Spanish, too few for evaluation).
- **Size:** 2,108 characters, 52 bibliography entries (25 Cosmere, 27 non-Cosmere), 61 planet/system rows, 105 organization rows, 178 magic-system rows, 30 glossary terms, 11 quotes, 3,745 connection rows.
- **Skew:** characters are concentrated on a few worlds: Roshar 1,126, Scadrial 505, Sel 127 (of 2,078 with a homeworld). Worth noting as a bias for any per-world evaluation.

### Text coverage (important for the retrieval comparison)

| Class | With `dcterms:description` | Share |
|---|---|---|
| Characters (biography) | 837 / 2,108 | **~40%** |
| Planets | **6 / 51** | ~12% |
| Star systems | 1 / 8 | — |
| Organizations | 42 / 142 | ~30% |
| Magic systems | 76 / 170 | ~45% |
| Investiture abilities (practitioner types) | 8 / 101 | ~8% |
| Books | 52 / 68 (all bibliography entries) | — |
| Glossary concepts, quotes | 30 / 30, 11 / 11 | 100% |

**Implication for the paper:** a text-only RAG baseline has far less material than the graph. For ~60% of characters and almost all planets, a text retriever has nothing to retrieve, while the graph still holds their structured facts. This must be stated explicitly. The evaluation set should also include questions that **only the text** can answer, so the comparison is not tilted toward the KG.

### Relational coverage (characters)
- With a homeworld: 2,078 / 2,108
- With ≥1 organization membership: 424
- With ≥1 investiture practice: 568
- With ≥1 family link: 228
- With ≥1 alias: 117
- Worldhoppers: 66

---

### Biography coverage vs popularity (2026-12-06)
- Share of characters with a biography, by graph degree: top 10%: 45%, 10–50%: 46%, bottom 50%: 34%. Coverage is fairly even, **but several central characters have no biography: Kaladin, Vin, Sazed, Kelsier, Shallan Davar.** A text-only retriever cannot answer anything about them, while the LLM probably knows them from training. Expect B1 to fail on exactly the characters where B0 does well.

## 3. Data-quality problems found in the source

Each is a concrete example of why tabular data needs cleaning before lifting (ties to Fiorelli & Stellato on preprocessing).

| Problem | Example | Handling |
|---|---|---|
| Spanish translations in titles | `The Way of Kings (El camino de los reyes)` | parentheses stripped |
| Inconsistent book titles across tables | `The Well of Ascension` vs `Mistborn: The Well of Ascension`; `White Sand` vs `White Sand Vol. 1-3`; `Chasmfiend Vol 1` vs `Chasmfiend Volume 1` | normalized title key + 3 manual aliases |
| Referenced works missing from the bibliography | Stonewalkers, Bridge Nine, Stormlight World Guide (16 works) | created as `schema:Book` |
| Infobox/wiki markup residue | `Roshar\|nation=Alethkar\|residence=Hearthstone`, `\|#profession=soldier`, `Five ScholarsCategory: Scholars` | stripped / dropped |
| Unbalanced parentheses from scraping | `Knights Radiant (Windrunner`, `Skybreaker)`, `Tineye (Savant` | stripped |
| Values doubled by the scraper | `Drominad systemDrominad system` | first `X system` kept |
| Several entities glued into one cell | `Ghostbloods Devotary of Insight`, `army Dalinar's elites` | split against the curated organization list |
| Case inconsistencies | `roshar` vs `Roshar`, `windrunner` vs `Windrunner magic` | case-insensitive keys |
| Duplicate entities in a single table | `Farkeeper` / `Farkeeper the Bright`, `Sons of Honor` / `Sons of Honour`, `Synod` / `User:Adamkarma/Synod` | aliases / skip wiki draft page |
| Non-places in place columns | `Unknown`, `Cosmere`, `Silverlight` (a city), `Cube`, `Cognitive Realm` | filtered |
| Planets and star systems mixed in one table | `Scadrian system`, `UTol system` | typed `cosmere:StarSystem` |
| Characters inside the magic-systems table | `Dalinar Kholin`, `Lift`, `Taravangian` | skipped there |
| Redundant relations | `NATIVE_OF` (2,108 rows) repeats `homeworld`; `IS_WORLDHOPPER` (66 rows) matches `is_worldhopper == Yes` exactly | mapped onto the existing property / dropped |
| Qualifiers carrying meaning | `Cobalt Guard (formerly)` | `formerMemberOf` / `formerlyPracticedInvestiture` |
| Descriptive words in relation lists | `Parents: Tevidian Tekiel, mother` | unresolved entries skipped |

---

## 4. Modelling decisions (T-Box)

- **Namespaces:** `cosmere:` for ontology terms (`http://example.org/cosmere/ontology#`), `res:` for instances, separated by type (`character/`, `planet/`, `book/`, `organization/`, `concept/`, `quote/`) to avoid URI collisions between types.
- **Vocabulary reuse:** FOAF (`foaf:Person`, `foaf:name`), schema.org (`Place`, `Book`, `Organization`, `Quotation`, `alternateName`, `url`, `genre`, `datePublished`, `numberOfPages`, `jobTitle`), Dublin Core (`dcterms:title`, `dcterms:description`). Custom classes are attached under reused ones (`cosmere:Character ⊑ foaf:Person`, `cosmere:Planet ⊑ schema:Place`, …).
- **Every object property has an explicit domain and range.** This replaced the earlier properties generated from raw relation strings (`cosmere:MEMBER_OF`, …), which had no domain or range.
- **Planet vs StarSystem** are separate classes; planets link to their system with `inSystem`.
- **Investiture hierarchy:** `MagicSystem ⊑ InvestitureConcept`, `InvestitureAbility ⊑ InvestitureConcept`. The range of `practicesInvestiture` is the parent class, so it accepts magic systems, glossary terms and practitioner types. Magic-system names, glossary terms and practitioner types share one node registry; 18 nodes are both a MagicSystem and an InvestitureAbility.
- **Time qualifiers** are kept as separate properties (`memberOf` / `formerMemberOf`, `practicesInvestiture` / `formerlyPracticedInvestiture`) instead of being discarded. Reifying relations with time spans was considered too heavy for the available data.
- **Family:** `hasParent`, `hasSibling`, `hasRelative`. Sibling and relative are declared `owl:SymmetricProperty`, but the inverse triples are **not** added to the graph (no reasoner is run). Retrieval must query both directions, or a reasoner must run first. Mention this in the paper.
- **One homeworld per character** is kept even for worldhoppers.

---

## 5. Implementation choice: hand-written Python vs RML / morph-kgc

The proposal and literature review planned declarative mapping (RML / morph-kgc). The implementation uses pandas + rdflib. **State this change openly in the paper.**

**Reasons:**
1. **Entity resolution across files needs state.** Matching "The Well of Ascension" to "Mistborn: The Well of Ascension" needs registries keyed on normalized values. RML joins only on exactly equal values (`rr:joinCondition`); anything else needs FnO functions, which in morph-kgc are themselves Python.
2. **One cell may hold several entities, and the output depends on the value:** cells are split into several entities, the property depends on qualifiers (`former`), the class depends on the value (`* system`), and some values are dropped (`army`). RML generates a fixed set of triples per row.
3. **The data is noisy scraped data:** wiki markup, unbalanced brackets and doubled values need code specific to this dataset.
4. **It matches the literature:** Scrocca et al. (2024) argue for intermediate data frames as a flexible and faster alternative to standard RML processors. The mapping knowledge is kept close to declarative, as explicit tables (`ORG_ALIASES`, `BOOK_KEY_ALIASES`, `PLANET_ALIASES`, `add_class` / `add_property` schema).
5. **Output quality is checked automatically** (`validate_kg.py`).

**Trade-offs to acknowledge:** less reusable for other datasets; not standards-based, so the mappings can't be read or edited without Python; **future work:** a hybrid, with Python for cleaning and resolution and RML for the final triple generation.

Draft sentence:
> *Although declarative mapping languages such as RML favour reuse, most of the effort in our pipeline is entity resolution across sources (normalized title keys, aliases, splitting cells that hold several entities, and choosing properties based on qualifiers like "formerly"), which RML can only express through external functions. Following the intermediate-dataframe approach of Scrocca et al. [2], we implement normalization and resolution in Python (pandas + rdflib), keep the mapping rules as explicit alias and schema tables, and verify the output with automatic integrity checks.*

---

## 6. Entity-linking strategy (one resolver and one registry per entity type)

| Entity | Strategy |
|---|---|
| Book | normalized key: strip parentheses, lowercase, drop `Mistborn:` / `The Stormlight Archive:` prefix, drop leading "The", `Vol`→`volume`; plus 3 manual aliases. The first title seen for a key decides the URI (the bibliography is lifted first). |
| Planet | strip wiki markup and parentheses; uppercase only the first letter (the original `.capitalize()` broke `First of the Sun` and `UTol`); alias table; filter non-places. |
| Character | exact name → parentheses stripped → longest known name that prefixes it → *unique* extension (`Dalinar` → `Dalinar Kholin`) → otherwise skipped (no node created without a type). The exact match comes first so disambiguated names (`Red` vs `Red (Scadrial)`) stay distinct. |
| Organization | junk/generic filter → strip qualifier → alias → exact match → split glued cells against organizations from the CSV only → whatever remains becomes a new organization. |
| Investiture concept | case-insensitive key with a trailing " magic" removed, one registry shared by magic systems, glossary terms and practitioner types. |

**Linking statistics:**
- Family mentions: 656 total, **601 linked (~92%)**, 53 skipped as unknown or descriptive ("mother"), 2 skipped as ambiguous.
- Organizations: 105 CSV rows → 142 organization nodes (103 from the CSV after merging duplicates and skipping a wiki draft page; 39 that appear only in the connections table). 43 connection targets matched a CSV organization exactly; in the original version these were stored separately from the CSV organization nodes.
- Books: 52 bibliography entries + 16 works referenced but missing from the bibliography = 68.

**Mistake found during development, worth mentioning in the paper:** an early version stripped parentheses before matching names, which merged distinct characters and gave 9 characters two homeworlds. Validation showed it, and the fix was to try the exact name first.

---

## 6b. Linking bug found while building the QA set (2026-12-06)

- When generating grandparent questions, "Who are the grandparents of Elhokar Kholin?" gave **Father Bin**, a Survivorist priest from Scadrial. Cause: Gavilar's relatives field says `Parents: Father`, and the unique-extension rule (`Dalinar` → `Dalinar Kholin`) extended `Father` to the only name starting with it.
- Audit of all 47 distinct unique-extension links: **46 correct, 1 wrong** (`Father` → `Father Bin`, affecting Gavilar Kholin and Tanalan).
- Fix: bare kinship words (father, mother, sister, …) never resolve to a character (`KINSHIP_WORDS` in `lift_to_rdf.py`). 7 wrong triples removed (22,586 → 22,579). Validation still clean.
- **For the paper:** structural validation (types, domains, ranges) **cannot** detect this kind of error, because Father Bin is a valid Character. It was only found by reading generated questions. This shows that the integrity checks are necessary but not sufficient, and that the QA set also works as a semantic check on the graph.

## 7. Integrity results (quantitative evaluation of the lifting step)

Measured with `src/validate_kg.py` on each version of the graph:

| Version | Commit | Triples | Typed resources | Dangling references | Domain/range violations |
|---|---|---|---|---|---|
| Original pipeline | `c006d4a` | 17,374 | 2,367 | **1,969** | **329** |
| Linking fixes | `127869b` | 16,143 | 2,652 | 0 | 0 |
| + text fields, family, book metadata | `f244acf` | 22,586 | 2,652 | 0 | 0 |
| + kinship-word fix (Father Bin) | `dd09462` | 22,579 | 2,652 | 0 | 0 |

- The original's 1,969 dangling references: 1,637 untyped `entity/` nodes (organizations and magic terms), 328 book links, 4 planet links.
- The triple count fell in the second version because `NATIVE_OF` and `IS_WORLDHOPPER` duplicates merged with existing facts, even though new data (magic systems) was added.
- **Planned ablation:** run the QA pipeline on the original graph vs the fixed graph to measure whether cleaning improves QA quality.

---

## 7b. Evaluation set design (Phase 1, 2026-12-06)

Built by `src/build_qa.py` (deterministic, seed 42) → `eval/qa.jsonl`, documented in `eval/README.md`.

**Composition:** 120 questions = 100 generated from the KG + 20 hand-written text-only. 70 one-hop, 50 two-hop; 63 single-answer, 57 set-answer. Split: 25 dev / 95 test (stratified by template). Popularity: 50 head, 36 torso, 13 tail, 21 n/a.

| Decision | Rationale |
|---|---|
| Questions instantiated from **SPARQL templates**, with gold answers computed from the graph | Gold answers are exact, reproducible and come with evidence. Manual annotation of 100 questions was not feasible in the time available. |
| **Gold evidence triples** stored per question (avg 2.4) | Lets us score retrieval separately from answering (retrieval recall) and check faithfulness. |
| **13 templates**: 6 one-hop, 7 two-hop (incl. 2 intersection/list types) | Tests whether graph structure helps more as reasoning needs more hops, which is the central claim of KG-RAG. |
| **Homeworld and org-world questions stratified by answer** (≤ 1–2 per world) | 54% of characters are from Roshar; without stratification "always answer Roshar" would score high. Majority-class baseline on homeworld questions is 1/10. |
| **Popularity tag** from graph degree; head/non-head balanced per template | Llama knows famous characters from training (see §2). Splitting results by popularity separates "answered from memory" from "answered thanks to retrieval". **Limitation:** graph degree is only a rough proxy for real-world fame (e.g. Kaladin is head, but so are minor family-tree characters). B0 accuracy per entity could later serve as an empirical familiarity measure. |
| **Names excluded from questions**: disambiguated (`Red (Scadrial)`), ambiguous prefixes (`Ati` / `Ati (seon)`), placeholders (`Vin's sister`, `Fourth Torish scholar`; 82 such "characters" exist) | A question must identify one entity; placeholders are not real names a model could produce. |
| **List answers capped at 5**; sibling questions read `hasSibling` in both directions | Keeps set-F1 meaningful. Sibling links are stored in one direction only (§4), so a one-way query would give incomplete gold answers. |
| Answer **aliases** accepted (KG aliases, series prefix removed, disambiguation stripped: `Trell (Taldain)` → `Trell`) | Avoid marking correct answers wrong because of surface form. |
| Questions whose answer string appears in the question are dropped | Prevents trivial answers. |
| **20 text-only questions** written by hand from biographies; facts absent from the KG (spouses, bonded spren, killers, occupations, places) | Counter the bias of KG-generated questions toward the KG system; gives B1 questions it is designed for. Each has the verbatim evidence sentence (checked automatically) and a `kg_leak` check (no direct KG edge between topic and answer: 0 leaks). |
| 20% **dev split** | Prompts and k (retrieval size) are tuned on dev only; results are reported on test, so there is no tuning on the test set. |
| Spanish `qa_instruction_dataset.csv` (5 items) not used | Too small, different language, and not aligned with the KG. |

**Known weaknesses of the set:**
- Gold answers inherit errors from the source data (e.g. data noise in investiture lists).
- Only 3 grandparent questions exist after the Father Bin fix.
- The quote questions (5) all involve famous characters.
- Text questions were written by one person without a second annotator.

**Manual review of gold answers (2026-12-06):** the author read all 25 dev questions (21 KG-generated + 4 text-only) and judged every question and gold answer correct: **0 / 25 errors found**.
- Report it as: *"A manual check of the 25 dev questions by the author found no incorrect gold answers."*
- Caveats to state:
  - single annotator (the author);
  - the check judged correctness against the author's knowledge of the books and the source data;
  - 25 questions is a small sample, so it bounds the error rate only loosely. With 0 errors in 25, the 95% upper bound on the true error rate is about 12% (rule of three: 3/25).
  - The test split was not reviewed.

## 7c. Phase 2: scoring and baseline B0 (2026-12-06)

### Scoring (`src/evaluate.py`, tested by `tests/test_evaluate.py`)

| Decision | Rationale |
|---|---|
| **One scorer for every system**, reading raw answers from a results file | Systems are compared under identical rules; changing the scorer never requires re-asking the model. |
| **Single-answer questions: only the first predicted item counts** (exact match 0/1) | Listing several guesses is not rewarded. |
| **Set questions: set F1** with one-to-one matching | Partial credit for partial lists; duplicates are not double-counted. |
| **Normalization** on both sides: lowercase, accents, brackets, series prefix, leading article, punctuation | Avoids marking correct answers wrong because of surface form. |
| **Strict and lenient** matching, always both reported. Lenient adds: answer containing the gold name as whole words; first name of a multi-word person name (≥ 4 letters). **Family names never accepted.** | Strict is the headline; lenient shows how much depends on answer formatting. "Kholin" would match half a family, so it is excluded. |
| **Abstention** ("unknown", "I'm not familiar with…") scores 0 but is reported separately from **wrong** answers | "Wrong" = answered with no correct item = the hallucination measure for B0. An abstention is not a hallucination. |
| Results broken down by **source, hops, answer type, popularity, template** | These are the dimensions the hypotheses are about. |
| Default reporting split = **test**; dev only for tuning | No tuning on reported data. |

### B0: LLM without retrieval (`src/run_b0.py`)
- Model `llama3.1:8b` via Ollama; temperature 0, seed 42, num_ctx 8192, num_predict 128, shared by all systems through `src/llm.py`.
- The answer-format instructions are shared by all systems; only the context differs between B0, B1 and S1.
- **Prompt tuning on dev only:**
  - `b0-v1` ("if there are several answers, separate them with ;"): the model listed 2+ guesses for almost everything; dev score 0.12.
  - `b0-v2` (one answer unless the question asks for several; never mix with "unknown"): dev score 0.16.
  - **Frozen at v2.** Further tuning to make the model abstain would be over-fitting the baseline to 25 questions.
- Raw outputs of both prompt versions are kept in `results/` (prompt-tuning record).

### B0 results, test split (95 questions)
| Group | n | Score (strict = lenient) | Abstain | Wrong |
|---|---|---|---|---|
| **Overall** | 95 | **0.070** | 0.05 | **0.86** |
| KG questions | 79 | 0.072 | 0.06 | 0.85 |
| Text-only questions | 16 | 0.062 | 0.00 | 0.94 |
| 1-hop / 2-hop | 55 / 40 | 0.036 / 0.117 | | |
| head / torso / tail popularity | 38 / 28 / 12 | **0.149 / 0.036 / 0.000** | | |

Dev split (25): 0.160. Summary JSONs: `reports/b0-v2_llama3.1-8b/eval_b0-v2_llama3.1-8b_{dev,test}.json`.

**Findings:**
1. **The model's own knowledge is very limited for this dataset (0.07).** It is correct on famous facts (Adolin married Shallan; Wax's quote is from Scadrial) and fails on everything else.
2. **It hallucinates instead of abstaining:** 86% of test answers are wrong, while it abstains only 5% of the time, even though the prompt explicitly allows "unknown". This is the strongest motivation for grounding.
3. **Popularity effect as predicted:** head 0.149 → tail 0.000, so B0's few correct answers come from memory of famous entities.
4. **Default guessing is visible:** "Nalthis" for 7 / 8 homeworld questions, "Surgebinding; Feruchemy" for 9 different characters. Answer stratification (§7b) is what makes this score ~0 instead of looking like knowledge.
5. 2-hop scores higher than 1-hop (0.117 vs 0.036): an artefact, not reasoning. `member_org_world` answers are mostly Roshar/Nalthis, which the model guesses by default, and some 1-hop types (homeworld, introduced_in) are pure long-tail lookups. Do not interpret it as "B0 reasons better over 2 hops".

**Caveats:**
- **Not fully deterministic:** re-asking 6 questions with identical settings gave 5 / 6 identical answers (GPU floating-point non-determinism in llama.cpp). The saved raw outputs are the authoritative record. **To do (uncertainty analysis):** run each system 3× and report mean ± spread.
- **Investiture granularity:** gold answers use the dataset's practitioner types ("Windrunner"); a magic-system answer ("Surgebinding") is related but scored as wrong. It made no difference for B0 (it answered "Surgebinding; Feruchemy" regardless), but mention it as a limitation of the gold answers.
- Abstention detection was broadened after inspecting outputs (`ABSTAIN_PATTERNS`, e.g. "I'm not familiar with…"). This changes only how answers are classified, never the answers themselves, and is applied identically to every system.

## 7d. Phase 2: baseline B1, text retrieval (2026-12-08)

### Design (`src/retrieve_text.py`, `src/run_b1.py`)
| Decision | Rationale |
|---|---|
| **Corpus = every `dcterms:description` in the KG, one document per entity** (1,036 docs: 837 biographies, 52 book summaries, 54 magic systems, 33 glossary, 42 organizations, 10 abilities, 7 planets/systems, 11 quotes with their text) | Texts are short (median 41 words), so splitting them would only break sentences. ~77k tokens in total, far more than the 8k window, so retrieval is needed. |
| Each document starts with **"Name (Type):"** | Many descriptions (magic systems, organizations) never repeat their own name; without it a question naming the entity could not find it. |
| **B1 sees only text, no KG links** (memberOf, homeworld, hasParent, spokenBy…) | That is what makes it the "text without structure" baseline S1 must beat. |
| **BM25** (k1 = 1.5, b = 0.75, standard defaults, not tuned), own ~40-line implementation, no new dependency | Questions hinge on rare proper names, where lexical BM25 is strong; it is the standard RAG baseline. Dense retrieval (embeddings) left as an optional extension. |
| Light tokenizer: lowercase, accents removed, split on non-alphanumerics, short stopword list (domain words kept) | Same function for documents and queries; hyphenated names split so "Szeth" finds "Szeth-son-Neturo". |
| **Query = the question text as-is** | Simple and repeatable; no LLM query rewriting. |
| **Same LLM, decoding and answer format as B0**, plus "use ONLY the context; otherwise answer unknown" | B0 already measures memory; B1 and S1 will use the identical grounding instruction, so they differ only in *what* is retrieved. |
| Saved per question: retrieved entity ids, BM25 scores, full context | Retrieval and grounding can be analysed afterwards without re-running. |

### Tuning k on dev (25 questions), then frozen at **k = 10**
| k | dev score (strict) | answer in context | reader errors | median prompt tokens |
|---|---|---|---|---|
| 3 | 0.240 | 0.28 | 0.04 | 396 |
| 5 | 0.267 | 0.34 | 0.08 | 530 |
| **10** | **0.360** | 0.39 | 0.08 | 840 |
| 20 | 0.240 | **0.43** | **0.16** | 1,394 |

**Finding:** at k = 20 the answer is in the context more often, but the score drops and reader errors double. Extra passages bury the answer in noise for an 8B model ("more context is not always better"). Good material for the discussion section.

### New metrics in `src/evaluate.py` (systems that retrieve)
- **retrieval hit:** a relevant entity was retrieved (topic, or a non-answer node on the gold evidence path);
- **answer in context:** fraction of gold answers present in the context;
- **unsupported:** the model answered with nothing from the context;
- **reader error:** wrong although the answer was in the context;
- **retrieval error:** wrong or abstained and the answer was not in the context.

All are checked by `tests/test_evaluate.py`.

**Caveats found by inspecting outputs:**
- *Answer in context is generous for common answers.* Worlds such as Roshar or Scadrial appear in many unrelated biographies, so for homeworld/world questions it overstates what was answerable, and with it the reader-error rate. It is reliable for rare answers (people, books, organizations).
- *Retrieval hit is strict.* Text can reach an answer through a different entity's document (Vey has no biography, but his secretary Grelin's says "Guild in Lossand on Taldain"), so correct answers can have retrieval hit = 0.

### B1 results vs B0, test split (95 questions, strict; `python src/compare.py`)
| Group | n | B0 | **B1** |
|---|---|---|---|
| **Overall** | 95 | 0.070 | **0.330** |
| KG questions | 79 | 0.072 | 0.245 |
| Text-only questions | 16 | 0.062 | **0.750** (lenient 0.875) |
| 1-hop / 2-hop | 55 / 40 | 0.036 / 0.117 | 0.370 / 0.275 |
| single / set answer | 51 / 44 | 0.098 / 0.038 | 0.471 / 0.166 |
| head / torso / tail | 38 / 28 / 12 | 0.149 / 0.036 / 0.000 | 0.351 / 0.345 / 0.333 |
| **Abstained** | | 0.05 | **0.45** |
| **Wrong (hallucinated)** | | **0.86** | 0.17 |
| Unsupported by context | | — | 0.01 |

Dev: B1 0.360 (B0 0.160).

**Findings:**
1. **Retrieval helps a lot:** 0.07 → 0.33 overall, and hallucination falls from 86% to 17%. With context, the model **abstains when the passages lack the answer (45%)** instead of guessing, and only 1% of its answers are unsupported by the context.
2. **Text-only questions are essentially solved (0.75–0.875),** as designed. They validate B1 and show the text half of the data is usable.
3. **KG questions stay low (0.245),** limited by coverage (only 31 / 79 test topics have any description) and by structure:
   - `introduced_in`: 0.00, 100% abstained (book of introduction is never in the text);
   - `sibling_practice`: 0.00; `practices`: 0.11; `parent_introduced_in`: 0.11;
   - set questions: 0.166;
   - `quote_speaker_homeworld`: 0.25. The quote is retrieved (retrieval hit 1.0), but its text does not say who spoke it, and the speaker is a graph link (spokenBy).

   These are where S1 should show its value.
4. **The popularity effect disappears:** head 0.351, tail 0.333. B1 depends on what is written, not on fame, unlike B0 (0.149 → 0.000).
5. **Where text does well on 2-hop:** `member_org_world` scores 0.70, because biographies often state the place directly ("a member of the Guild in Lossand on Taldain"). Text can short-circuit a 2-hop path; S1 will have to match this.
6. **A real reasoning failure:** "Who are the grandparents of Gavinor Kholin?" → "Elhokar; Aesudan" (his parents). The answer was in the context, but the 8B model did not chain the hops.

## 8. Known limitations (to report honestly)

- Some organizations may still be duplicates: `Skybreaker` vs `Order of Skybreakers`; Radiant orders folded into `Knights Radiant` without recording which order.
- `InvestitureAbility` mixes practitioner types (coinshot), states (Cognitive Shadow) and roles (Shardbearer), as they appear in the source.
- Data is a scrape of a fan wiki (Coppermind). There is no gold standard to check facts against, so errors in the source pass through.
- Symmetric family relations are declared but not materialized (§4).
- Biography coverage ~40%, planet descriptions 6 / 51 (§2).
- Single homeworld per character; time is modelled only as current/former.
- Bias in the evaluation design: questions generated from KG templates favour the KG system, so add questions only the text can answer and say so in the paper.
- **The LLM's own knowledge:** Cosmere is popular, so Llama may answer many questions without retrieval. Frame the comparison as the model's own memory vs retrieved context (link to the brief's "knowledge conflict" topic); hallucination/faithfulness metrics separate the systems even when accuracy is similar.

---

## 9. References to cite

- [1] Fiorelli & Stellato, *Lifting Tabular Data to RDF: A Survey*, MTSR 2021. (lifting, preprocessing)
- [2] Scrocca et al., *Not Everybody Speaks RDF*, KGCW @ ESWC 2024. (intermediate dataframes, flexibility vs RML)
- Agrawal et al., *Can Knowledge Graphs Reduce Hallucinations in LLMs?*, NAACL 2024. (motivation for KG grounding)
- He et al., *G-Retriever*, NeurIPS 2024. (subgraph retrieval for QA)
- Luo et al., *Graph-Constrained Reasoning*, ICML 2025. (faithful reasoning over the KG)
- Optional: Chen et al., *Plan-on-Graph*, NeurIPS 2024; Li et al., *Taming Knowledge Conflicts*, ICML 2025 (if the memory-vs-context framing is used).

---

## 10. Admin notes for the report

- The brief requires **disclosure of substantial generative-AI use** (Claude Code assisted with pipeline code, validation and analysis). Add a short statement.
- Format: IJCAI 2-column, ≤ 8 pages (7 content + 1 references). Due **2026-12-12**. Presentations on 14, 16 and 17 December.
