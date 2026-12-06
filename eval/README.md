# Evaluation set

| File | Content |
|---|---|
| `qa.jsonl` | **The full evaluation set** (120 questions): 100 KG-derived + 20 text-only. |
| `qa_kg.jsonl` | The 100 questions generated from the graph by `src/build_qa.py`. |
| `qa_text.jsonl` | 20 hand-written questions whose answer is only in a biography (`dcterms:description`), not in any KG triple. |

Regenerate with `python src/build_qa.py` (deterministic, seed 42; run `src/lift_to_rdf.py` first).

## Record format (one JSON object per line)

| Field | Meaning |
|---|---|
| `id` | `kg-001` … `kg-100`, `text-001` … `text-020` |
| `split` | `dev` (~20%, stratified by template; for prompt tuning) or `test` (report results on this) |
| `source` | `kg` (answer derivable from triples) or `text` (answer only in a biography) |
| `template` | question type, e.g. `homeworld`, `member_org_world`, `biography_fact` |
| `hops` | 1 or 2 graph hops from the question entity to the answer |
| `answer_type` | `single` (one correct answer) or `set` (all listed answers expected; scored with set F1) |
| `popularity` | `head` / `torso` / `tail` by the topic character's graph degree (head ≥ 5 links = top 10%, tail ≤ 2 links = bottom 50%); `n/a` for non-character topics |
| `question` | natural-language question |
| `answers` | gold answers: `uri` (null if not a KG entity), `label`, `aliases` (also accepted) |
| `topic`, `topic_labels` | entities mentioned in the question (gold for entity linking) |
| `evidence` | gold supporting triples `[s, p, o]` (KG questions), used for retrieval recall |
| `evidence_text` | gold supporting sentence (text questions) |
| `kg_leak` | text questions only: answers directly linked to the topic in the KG (empty = none) |

## Templates

| Template | Hops | Type | # | Example |
|---|---|---|---|---|
| `homeworld` | 1 | single | 10 | What is the homeworld of Praxton? |
| `introduced_in` | 1 | single | 10 | In which book is Allrianne Cett first introduced? |
| `member_of` | 1 | set | 8 | Which organizations is Lyn a member of? |
| `practices` | 1 | set | 8 | What forms of Investiture does Skar practice? |
| `parents` | 1 | set | 8 | Who are the parents of Eshonai? |
| `org_world` | 1 | single | 6 | On which world is the organization 'Diem' based? |
| `member_org_world` | 2 | single | 12 | On which world is the organization that Vey belongs to based? |
| `parent_introduced_in` | 2 | set | 8 | In which book(s) were the parents of Raoden first introduced? |
| `sibling_practice` | 2 | set | 7 | What forms of Investiture do the siblings of Vivenna practice? |
| `grandparent` | 2 | set | 3 | Who are the grandparents of Gavinor Kholin? |
| `quote_speaker_homeworld` | 2 | single | 5 | What is the homeworld of the character who said: "Life before death…"? |
| `org_members_from_world` | 2 | set | 8 | Which members of 'Ire' have Sel as their homeworld? |
| `org_members_practice` | 2 | set | 7 | Which members of 'Taishin' have the Investiture 'Sandmaster'? |
| `biography_fact` | 1 | single | 20 | Who killed Dallet? |
