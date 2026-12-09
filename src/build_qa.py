"""Build the QA evaluation set from the knowledge graph.

Usage:
    python src/build_qa.py

Input:  knowledge/cosmere_knowledge_graph.ttl and the 20 hand-written
        text-only questions in eval/qa_text.jsonl.
Output: eval/qa_kg.jsonl (100 questions generated from the graph with SPARQL
        templates: gold answers, gold evidence triples, popularity tag, hops,
        answer type) and eval/qa.jsonl (those plus the text-only questions,
        120 in total, each assigned to the dev or test split).
Notes:  deterministic: the same graph and SEED always give identical files.
        See eval/README.md for the record format and decisions.md (7b) for
        the design and the manual review.
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from rdflib import Graph, URIRef, RDF
from rdflib.namespace import FOAF, DCTERMS

# Random seed: the whole QA set is a deterministic function of the graph and
# this seed (re-running gives byte-identical files).
SEED = 42
# Project folders and files.
ROOT = Path(__file__).resolve().parent.parent
KG_PATH = ROOT / "knowledge" / "cosmere_knowledge_graph.ttl"
OUT_DIR = ROOT / "eval"
# Share of each template's questions put in the dev split (the rest is test).
DEV_FRACTION = 0.2
MAX_LIST = 5                     # list answers longer than this are not asked

# Namespaces and the SPARQL prefixes used by every template query; cp("x")
# gives the URI of the ontology property cosmere:x.
C = "http://example.org/cosmere/ontology#"
S = "http://schema.org/"
RES = "http://example.org/cosmere/resource/"
PREFIXES = f"""PREFIX c: <{C}>
PREFIX s: <{S}>
PREFIX dc: <http://purl.org/dc/terms/>
PREFIX foaf: <http://xmlns.com/foaf/0.1/>
"""
cp = lambda local: URIRef(C + local)

# The graph the questions are generated from, and the ONE random generator
# every sampling step draws from (so the order of the steps matters).
g = Graph()
g.parse(str(KG_PATH), format="turtle")
rng = random.Random(SEED)


# ---------------------------------------------------------------------------
# Entity helpers
# ---------------------------------------------------------------------------

# label(uri)
# Input:  uri - an rdflib URIRef of any resource in the graph.
# Output: str - its human-readable name.
# Notes:  tries foaf:name (characters), then schema:name (planets, organizations,
#         concepts), then dcterms:title (books). If none exists, it falls back to
#         the last part of the URI with "_" turned into spaces, so it never fails.
def label(uri) -> str:
    for p in (FOAF.name, URIRef(S + "name"), DCTERMS.title):
        v = g.value(uri, p)
        if v is not None:
            return str(v)
    return str(uri).rsplit("/", 1)[-1].replace("_", " ")


# aliases(uri)
# Input:  uri - URIRef of the entity that is a gold answer.
# Output: sorted list[str] of alternative names that also count as correct.
# Notes:  combines the KG aliases (schema:alternateName, minus junk values such
#         as "others") with a shortened form of the label: series prefix removed
#         ("Mistborn: The Well of Ascension" -> "The Well of Ascension"), volume
#         suffix removed, disambiguation removed ("Trell (Taldain)" -> "Trell").
#         The main label itself is never repeated in the list.
def aliases(uri) -> list:
    out = {str(a) for a in g.objects(uri, URIRef(S + "alternateName"))
           if str(a).lower() not in {"others", "etc", "unknown"}}
    name = label(uri)
    short = re.sub(r"^(Mistborn|The Stormlight Archive):\s*", "", name)   # book series prefix
    short = re.sub(r"\s+Vol\.?\s*[\d-]+$", "", short)
    short = re.sub(r"\s*\(.*?\)", "", short).strip()                     # 'Trell (Taldain)' -> 'Trell'
    if short and short != name:
        out.add(short)
    return sorted(out - {name})


# entity(uri)
# Input:  uri - URIRef of a gold answer.
# Output: dict {"uri", "label", "aliases"} - the answer format stored in the JSONL.
def entity(uri) -> dict:
    return {"uri": str(uri), "label": label(uri), "aliases": aliases(uri)}


# triple(s, p, o)
# Input:  subject, predicate and object (URIRefs).
# Output: [str, str, str] - the triple as plain strings, so it can be saved as JSON.
# Notes:  used for the "evidence" field (the gold triples that prove an answer).
def triple(s, p, o) -> list:
    return [str(s), str(p), str(o)]


# q(sparql)
# Input:  sparql - a SPARQL query body without PREFIX lines.
# Output: list of result rows (each row is a tuple of rdflib terms, in SELECT order).
# Notes:  adds the c:, s:, dc: and foaf: prefixes and runs the query on the
#         global graph `g` (loaded once when the module is imported).
def q(sparql: str):
    return list(g.query(PREFIXES + sparql))


# Global character tables, computed once:
#   all_chars - every cosmere:Character URI, sorted so runs are deterministic
#   names     - URI -> name
#   ambiguous - names unsafe to put in a question: disambiguated names
#               ("Red (Scadrial)") and names that are a prefix of another
#               name or start with one ("Ati" / "Ati (seon)").
all_chars = sorted(set(g.subjects(RDF.type, cp("Character"))), key=str)
names = {c: label(c) for c in all_chars}
name_set = set(names.values())
ambiguous = {n for n in name_set if "(" in n
             or any(o.startswith(n + " ") for o in name_set)
             or any(n.startswith(o + " ") for o in name_set)}


# is_placeholder(name)
# Input:  name - a character name.
# Output: bool - True if the "character" is really a description, not a name.
# Notes:  two rules: a possessive ("Vin's sister", "Dalinar's father"), or any
#         all-lowercase word other than of/the/and ("Fourth Torish scholar").
#         Patronymics such as "Szeth-son-Neturo" are one hyphenated word, so they
#         are NOT flagged. 82 characters in the dataset match these rules.
def is_placeholder(name: str) -> bool:
    if re.search(r"'s\b", name):
        return True
    return any(w.islower() and w not in {"of", "the", "and"} for w in re.split(r"[\s]+", name))


# placeholders  - characters whose name is a description (see is_placeholder)
# bare_prefixes - names that are the start of a longer name ("Admiral" / "Admiral Daal")
# safe_chars    - characters that may appear IN a question: not ambiguous, not a
#                 placeholder, and longer than 2 characters
placeholders = {c for c in all_chars if is_placeholder(names[c])}
bare_prefixes = {n for n in name_set if any(o.startswith(n + " ") for o in name_set)}
safe_chars = {c for c in all_chars
              if names[c] not in ambiguous and c not in placeholders and len(names[c]) > 2}


# answers_ok(answer_uris)
# Input:  answer_uris - list of URIRefs that would be the gold answers.
# Output: bool - False if any answer that is a character is a placeholder or a
#         bare prefix of another name; True otherwise.
# Notes:  non-character answers (planets, books, organizations) always pass.
#         The rule is that a model cannot be expected to answer "Vin's sister"
#         or tell "Admiral" from "Admiral Daal".
def answers_ok(answer_uris) -> bool:
    return all(a not in placeholders and names.get(a) not in bare_prefixes
               for a in answer_uris if a in names)


# degree(uri)
# Input:  uri - URIRef of an entity (used for characters).
# Output: int - outgoing links to other resources + all incoming links.
# Notes:  literals (names, descriptions, booleans) are not counted, only links
#         between entities. This is the popularity proxy; it is rough, because
#         characters in big family trees score high without being famous.
def degree(uri) -> int:
    out = sum(1 for _, _, o in g.triples((uri, None, None))
              if isinstance(o, URIRef) and str(o).startswith(RES))
    return out + sum(1 for _ in g.triples((None, None, uri)))


# Popularity thresholds, computed once from the degree ranking:
#   HEAD_MIN - degree at the top-10% cut (currently 5 links)
#   TAIL_MAX - degree at the median, so "tail" = bottom 50% (currently 2 links)
char_degree = {c: degree(c) for c in all_chars}
ranked = sorted(all_chars, key=lambda c: -char_degree[c])
HEAD_MIN = char_degree[ranked[len(ranked) // 10]]     # top 10% threshold
TAIL_MAX = char_degree[ranked[len(ranked) // 2]]      # bottom 50% threshold


# popularity(uri)
# Input:  uri - URIRef of the question's topic entity.
# Output: "head" (degree >= HEAD_MIN), "tail" (degree <= TAIL_MAX), "torso"
#         (in between), or "n/a" if the URI is not a character (e.g. an
#         organization, a planet or a quote).
def popularity(uri) -> str:
    d = char_degree.get(uri)
    if d is None:
        return "n/a"
    return "head" if d >= HEAD_MIN else "tail" if d <= TAIL_MAX else "torso"


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------

# balanced_sample(candidates, k, key)
# Input:  candidates - list of question dicts; k - how many to keep;
#         key - function giving the URI whose popularity is checked
#         (default: the first topic entity).
# Output: list of at most k questions: up to k//2 "head" questions, the rest
#         from torso/tail. If one group is too small, the gap is filled from
#         the remaining candidates.
# Notes:  SHUFFLES `candidates` IN PLACE with the global seeded rng. Balancing
#         keeps famous characters (which Llama may know from memory) from
#         dominating a template.
def balanced_sample(candidates, k, key=lambda c: c["topic"][0]):
    rng.shuffle(candidates)
    head = [x for x in candidates if popularity(URIRef(key(x))) == "head"]
    rest = [x for x in candidates if popularity(URIRef(key(x))) != "head"]
    take = head[: k // 2] + rest[: k - min(len(head), k // 2)]
    if len(take) < k:
        take += [x for x in candidates if x not in take][: k - len(take)]
    return take[:k]


# stratified_by_answer(candidates, k)
# Input:  candidates - list of question dicts; k - how many to keep.
# Output: list of at most k questions, taken round-robin across the different
#         gold answers (one per answer in turn), so each answer appears at most
#         about k / (number of different answers) times.
# Notes:  groups by the FIRST gold answer only, so it is meant for single-answer
#         templates. Without it, 54% of homeworld questions would be "Roshar" and
#         a model that always guesses Roshar would look good. Uses the global rng.
def stratified_by_answer(candidates, k):
    by_ans = defaultdict(list)
    for x in candidates:
        by_ans[x["answers"][0]["uri"]].append(x)
    for v in by_ans.values():
        rng.shuffle(v)
    out, keys = [], sorted(by_ans, key=str)
    rng.shuffle(keys)
    while len(out) < k and any(by_ans.values()):
        for a in keys:
            if by_ans[a] and len(out) < k:
                out.append(by_ans[a].pop())
    return out


# question_ok(item)
# Input:  item - a question dict, or None (make() returns None for rejected ones).
# Output: bool - False if item is None or if any gold answer label appears in
#         the question text (case-insensitive), True otherwise.
# Notes:  it is a simple substring test, so it is conservative: it may also drop
#         a valid question whose answer happens to be part of a longer word.
def question_ok(item) -> bool:
    if item is None:
        return False
    text = item["question"].lower()
    return not any(a["label"].lower() in text for a in item["answers"])


# make(template, hops, answer_type, question, answers, topic, evidence)
# Input:  template - template name ("homeworld", ...); hops - 1 or 2;
#         answer_type - "single" or "set"; question - the question text;
#         answers - list of gold answer URIRefs; topic - list of URIRefs mentioned
#         in the question (topic[0] decides popularity); evidence - list of
#         triple() lists that prove the answer.
# Output: the question dict (without "id" and "split", which main() adds later),
#         or None if answers_ok() rejects the answers.
# Notes:  duplicate evidence triples are removed while keeping their order.
#         "source" is always "kg" here; the text-only questions come from
#         eval/qa_text.jsonl instead.
def make(template, hops, answer_type, question, answers, topic, evidence):
    if not answers_ok(answers):
        return None
    return {
        "template": template,
        "hops": hops,
        "answer_type": answer_type,       # single | set
        "question": question,
        "answers": [entity(a) for a in answers],
        "topic": [str(t) for t in topic],
        "topic_labels": [label(t) for t in topic],
        "evidence": [list(t) for t in dict.fromkeys(tuple(e) for e in evidence)],
        "popularity": popularity(topic[0]),
        "source": "kg",
    }


# grouped(rows, key_idx)
# Input:  rows - SPARQL result rows; key_idx - which column to group by (default 0).
# Output: dict {value of that column -> list of rows with that value}.
# Notes:  used to collect all results of one character, e.g. all of its
#         organizations, before deciding whether to ask about it.
def grouped(rows, key_idx=0):
    out = defaultdict(list)
    for r in rows:
        out[r[key_idx]].append(r)
    return out


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------
items = []

# --- 1-hop -----------------------------------------------------------------

# Every t_* function below is one question template (its own block gives its
# input, output and rules). All of them use the global seeded rng, so their
# order in PLAN matters for the exact questions sampled.

# t_homeworld(k) - "What is the homeworld of X?"  (1 hop, single answer)
# Input:  k - how many questions to produce.
# Output: list of at most k question dicts (see make); fewer if the graph
#         has too few valid cases.
# Notes:  only safe characters with exactly one homeworld; stratified by answer
#         so the questions are spread across worlds.
def t_homeworld(k):
    rows = q("SELECT ?c ?p WHERE { ?c a c:Character ; c:homeworld ?p }")
    cands = []
    for c, rs in grouped(rows).items():
        if c in safe_chars and len(rs) == 1:
            p = rs[0][1]
            cands.append(make("homeworld", 1, "single",
                              f"What is the homeworld of {names[c]}?",
                              [p], [c], [triple(c, cp("homeworld"), p)]))
    return stratified_by_answer([x for x in cands if question_ok(x)], k)


# t_introduced(k) - "In which book is X first introduced?"  (1 hop, single)
# Input:  k - how many questions to produce.
# Output: list of at most k question dicts (see make); fewer if the graph
#         has too few valid cases.
# Notes:  first spreads 3k candidates across different books, then keeps k
#         balanced between head and non-head characters.
def t_introduced(k):
    rows = q("SELECT ?c ?b WHERE { ?c a c:Character ; c:introducedIn ?b }")
    cands = []
    for c, rs in grouped(rows).items():
        if c in safe_chars and len(rs) == 1:
            b = rs[0][1]
            cands.append(make("introduced_in", 1, "single",
                              f"In which book is {names[c]} first introduced?",
                              [b], [c], [triple(c, cp("introducedIn"), b)]))
    cands = [x for x in cands if question_ok(x)]
    return balanced_sample(stratified_by_answer(cands, k * 3), k)


# t_list_property(k, prop, template, text) - one generic list template, used for
#        member_of, practices and parents  (1 hop, set answer)
# Input:  k - how many questions to produce; prop - the cosmere: property
#         local name (e.g. "memberOf");
#         template - template name to record; text - question text with {name}.
# Output: list of at most k question dicts (see make); fewer if the graph
#         has too few valid cases.
# Notes:  asked only when the character has 1..MAX_LIST (5) values, so set-F1
#         stays meaningful. Balanced by popularity.
def t_list_property(k, prop, template, text):
    rows = q(f"SELECT ?c ?o WHERE {{ ?c a c:Character ; c:{prop} ?o }}")
    cands = []
    for c, rs in grouped(rows).items():
        objs = sorted({r[1] for r in rs}, key=str)
        if c in safe_chars and 1 <= len(objs) <= MAX_LIST:
            cands.append(make(template, 1, "set", text.format(name=names[c]),
                              objs, [c], [triple(c, cp(prop), o) for o in objs]))
    return balanced_sample([x for x in cands if question_ok(x)], k)


# t_org_world(k) - "On which world is the organization 'O' based?"  (1 hop, single)
# Input:  k - how many questions to produce.
# Output: list of at most k question dicts (see make); fewer if the graph
#         has too few valid cases.
# Notes:  only organizations with exactly one world; stratified by answer.
#         Popularity is "n/a" because the topic is not a character.
def t_org_world(k):
    rows = q("SELECT ?o ?w WHERE { ?o a c:Organization ; c:inWorld ?w }")
    cands = []
    for o, rs in grouped(rows).items():
        if len(rs) == 1:
            w = rs[0][1]
            cands.append(make("org_world", 1, "single",
                              f"On which world is the organization '{label(o)}' based?",
                              [w], [o], [triple(o, cp("inWorld"), w)]))
    return stratified_by_answer([x for x in cands if question_ok(x)], k)


# --- 2-hop -----------------------------------------------------------------

# t_member_org_world(k) - "On which world is the organization that X belongs to
#        based?"  (2 hops: character -> organization -> world, single answer)
# Input:  k - how many questions to produce.
# Output: list of at most k question dicts (see make); fewer if the graph
#         has too few valid cases.
# Notes:  asked only when ALL of the character's organizations are on the same
#         world, so there is exactly one correct answer. Evidence holds every
#         memberOf and inWorld triple on the path. Stratified by answer
#         (over 3k candidates), then balanced by popularity.
def t_member_org_world(k):
    rows = q("SELECT ?c ?o ?w WHERE { ?c a c:Character ; c:memberOf ?o . ?o c:inWorld ?w }")
    cands = []
    for c, rs in grouped(rows).items():
        worlds = {r[2] for r in rs}
        if c in safe_chars and len(worlds) == 1:
            w = next(iter(worlds))
            ev = [triple(c, cp("memberOf"), r[1]) for r in rs] + \
                 [triple(r[1], cp("inWorld"), w) for r in rs]
            cands.append(make("member_org_world", 2, "single",
                              f"On which world is the organization that {names[c]} belongs to based?",
                              [w], [c], ev))
    return balanced_sample(stratified_by_answer([x for x in cands if question_ok(x)], k * 3), k)


# t_parent_introduced(k) - "In which book(s) were the parents of X first
#        introduced?"  (2 hops: character -> parent -> book, set answer)
# Input:  k - how many questions to produce.
# Output: list of at most k question dicts (see make); fewer if the graph
#         has too few valid cases.
# Notes:  at most 2 different books; the answer is the set of all the parents'
#         books. Balanced by popularity.
def t_parent_introduced(k):
    rows = q("SELECT ?c ?p ?b WHERE { ?c a c:Character ; c:hasParent ?p . ?p c:introducedIn ?b }")
    cands = []
    for c, rs in grouped(rows).items():
        books = sorted({r[2] for r in rs}, key=str)
        if c in safe_chars and len(books) <= 2:
            ev = [triple(c, cp("hasParent"), r[1]) for r in rs] + \
                 [triple(r[1], cp("introducedIn"), r[2]) for r in rs]
            cands.append(make("parent_introduced_in", 2, "set",
                              f"In which book(s) were the parents of {names[c]} first introduced?",
                              books, [c], ev))
    return balanced_sample([x for x in cands if question_ok(x)], k)


# t_sibling_practice(k) - "What forms of Investiture do the siblings of X
#        practice?"  (2 hops: character -> sibling -> investiture, set answer)
# Input:  k - how many questions to produce.
# Output: list of at most k question dicts (see make); fewer if the graph
#         has too few valid cases.
# Notes:  hasSibling is declared symmetric but stored in ONE direction only, so
#         the query reads both directions (?fwd tells which), and the evidence
#         records the triple in the direction it really exists in the graph.
#         At most 4 answers. Balanced by popularity.
def t_sibling_practice(k):
    rows = q("""SELECT ?c ?s ?a ?fwd WHERE {
                  { ?c c:hasSibling ?s . BIND(true AS ?fwd) }
                  UNION { ?s c:hasSibling ?c . BIND(false AS ?fwd) }
                  ?c a c:Character . ?s c:practicesInvestiture ?a }""")
    cands = []
    for c, rs in grouped(rows).items():
        abil = sorted({r[2] for r in rs}, key=str)
        if c in safe_chars and len(abil) <= 4:
            ev = [triple(c, cp("hasSibling"), r[1]) if r[3].toPython() else
                  triple(r[1], cp("hasSibling"), c) for r in rs] + \
                 [triple(r[1], cp("practicesInvestiture"), r[2]) for r in rs]
            cands.append(make("sibling_practice", 2, "set",
                              f"What forms of Investiture do the siblings of {names[c]} practice?",
                              abil, [c], ev))
    return balanced_sample([x for x in cands if question_ok(x)], k)


# t_grandparent(k) - "Who are the grandparents of X?"  (2 hops via hasParent, set)
# Input:  k - how many questions to produce.
# Output: list of at most k question dicts (see make); fewer if the graph
#         has too few valid cases.
# Notes:  at most 4 grandparents. Only 3 valid cases exist after the
#         "Father" -> "Father Bin" linking fix (see decisions.md).
def t_grandparent(k):
    rows = q("SELECT ?c ?p ?gp WHERE { ?c a c:Character ; c:hasParent ?p . ?p c:hasParent ?gp }")
    cands = []
    for c, rs in grouped(rows).items():
        gps = sorted({r[2] for r in rs}, key=str)
        if c in safe_chars and len(gps) <= 4:
            ev = [triple(c, cp("hasParent"), r[1]) for r in rs] + \
                 [triple(r[1], cp("hasParent"), r[2]) for r in rs]
            cands.append(make("grandparent", 2, "set",
                              f"Who are the grandparents of {names[c]}?",
                              gps, [c], ev))
    return balanced_sample([x for x in cands if question_ok(x)], k)


# t_quote_speaker_homeworld(k) - "What is the homeworld of the character who
#        said: '...'?"  (2 hops: quote -> speaker -> homeworld, single answer)
# Input:  k - how many questions to produce.
# Output: list of at most k question dicts (see make); fewer if the graph
#         has too few valid cases.
# Notes:  the question shows the first 12 words of the quote, so a system must
#         find the quote BY ITS TEXT; there is no name to match. The topic is the
#         quote URI, and popularity is taken from the speaker. One quote per
#         speaker (Kaladin has 4 quotes).
def t_quote_speaker_homeworld(k):
    rows = q("SELECT ?q ?t ?c ?p WHERE { ?q a c:Quote ; s:text ?t ; c:spokenBy ?c . ?c c:homeworld ?p }")
    cands, seen = [], set()
    for qu, t, c, p in sorted(rows, key=lambda r: str(r[0])):
        if c in seen:                              # one quote per speaker
            continue
        seen.add(c)
        words = str(t).split()
        snippet = " ".join(words[:12]) + ("..." if len(words) > 12 else "")
        item = make("quote_speaker_homeworld", 2, "single",
                    f'What is the homeworld of the character who said: "{snippet}"?',
                    [p], [qu], [triple(qu, cp("spokenBy"), c), triple(c, cp("homeworld"), p)])
        if item is None:
            continue
        item["popularity"] = popularity(c)
        cands.append(item)
    rng.shuffle(cands)
    return [x for x in cands if question_ok(x)][:k]


# --- Constraint / list ---------------------------------------------------------

# t_org_members_from(k) - "Which members of 'O' have P as their homeworld?"
#        (intersection of two conditions, set answer)
# Input:  k - how many questions to produce.
# Output: list of at most k question dicts (see make); fewer if the graph
#         has too few valid cases.
# Notes:  only (organization, world) pairs with 2..MAX_LIST members, so the
#         answer is a short list that is not trivially "all members". The topic
#         has two entities [organization, world]; popularity is "n/a".
def t_org_members_from(k):
    rows = q("SELECT ?o ?p ?c WHERE { ?c a c:Character ; c:memberOf ?o ; c:homeworld ?p }")
    groups = defaultdict(set)
    for o, p, c in rows:
        groups[(o, p)].add(c)
    cands = []
    for (o, p), members in groups.items():
        if 2 <= len(members) <= MAX_LIST:
            ms = sorted(members, key=str)
            ev = [triple(m, cp("memberOf"), o) for m in ms] + [triple(m, cp("homeworld"), p) for m in ms]
            item = make("org_members_from_world", 2, "set",
                        f"Which members of '{label(o)}' have {label(p)} as their homeworld?",
                        ms, [o, p], ev)
            if item is None:
                continue
            item["popularity"] = "n/a"
            cands.append(item)
    rng.shuffle(cands)
    return [x for x in cands if question_ok(x)][:k]


# t_org_members_practice(k) - "Which members of 'O' have the Investiture 'A'?"
#        (intersection of two conditions, set answer)
# Input:  k - how many questions to produce.
# Output: list of at most k question dicts (see make); fewer if the graph
#         has too few valid cases.
# Notes:  same rules as t_org_members_from, with practicesInvestiture instead
#         of homeworld.
def t_org_members_practice(k):
    rows = q("SELECT ?o ?a ?c WHERE { ?c a c:Character ; c:memberOf ?o ; c:practicesInvestiture ?a }")
    groups = defaultdict(set)
    for o, a, c in rows:
        groups[(o, a)].add(c)
    cands = []
    for (o, a), members in groups.items():
        if 2 <= len(members) <= MAX_LIST:
            ms = sorted(members, key=str)
            ev = [triple(m, cp("memberOf"), o) for m in ms] + \
                 [triple(m, cp("practicesInvestiture"), a) for m in ms]
            item = make("org_members_practice", 2, "set",
                        f"Which members of '{label(o)}' have the Investiture '{label(a)}'?",
                        ms, [o, a], ev)
            if item is None:
                continue
            item["popularity"] = "n/a"
            cands.append(item)
    rng.shuffle(cands)
    return [x for x in cands if question_ok(x)][:k]


# PLAN - (template function, number of questions) in the order they are run.
# Changing the order or a count changes which questions are sampled, because
# every template draws from the same seeded rng. The counts add up to 100.
PLAN = [
    (t_homeworld, 10),
    (t_introduced, 10),
    (lambda k: t_list_property(k, "memberOf", "member_of",
                               "Which organizations is {name} a member of?"), 8),
    (lambda k: t_list_property(k, "practicesInvestiture", "practices",
                               "What forms of Investiture does {name} practice?"), 8),
    (lambda k: t_list_property(k, "hasParent", "parents",
                               "Who are the parents of {name}?"), 8),
    (t_org_world, 6),
    (t_member_org_world, 12),
    (t_parent_introduced, 8),
    (t_sibling_practice, 7),
    (t_grandparent, 3),
    (t_quote_speaker_homeworld, 5),
    (t_org_members_from, 8),
    (t_org_members_practice, 7),
]


# assign_splits(all_items)
# Input:  all_items - list of question dicts.
# Output: None. Adds "split": "dev" or "test" to each dict IN PLACE.
# Notes:  per template, DEV_FRACTION (20%) goes to dev, with at least 1 dev
#         question per template. Dev is for tuning prompts and settings;
#         results are reported on test only.
def assign_splits(all_items):
    by_t = defaultdict(list)
    for it in all_items:
        by_t[it["template"]].append(it)
    for its in by_t.values():
        rng.shuffle(its)
        n_dev = max(1, round(len(its) * DEV_FRACTION))
        for i, it in enumerate(its):
            it["split"] = "dev" if i < n_dev else "test"


# main()
# Input:  none (reads the graph loaded at import and eval/qa_text.jsonl if present).
# Output: none. Writes eval/qa_kg.jsonl (100 KG questions) and eval/qa.jsonl
#         (KG + text-only questions) and prints summary statistics.
# Steps:  1) run every template in PLAN and warn if one produced fewer than asked;
#         2) number KG questions kg-001...;
#         3) load the hand-written text questions and compute their popularity;
#         4) assign dev/test splits;
#         5) write both files with a fixed field order (id, split, source, ...)
#            so they are easy to read and diff;
#         6) print counts per template/hops/split/popularity and the
#            majority-class baseline of the homeworld questions.
# Notes:  deterministic: running it twice on the same graph gives identical files.
def main():
    for fn, k in PLAN:
        got = fn(k)
        if len(got) < k:
            print(f"  ! {got[0]['template'] if got else fn}: only {len(got)} of {k}")
        items.extend(got)

    for i, it in enumerate(items, 1):
        it["id"] = f"kg-{i:03d}"

    text_path = OUT_DIR / "qa_text.jsonl"
    text_items = []
    if text_path.exists():
        text_items = [json.loads(l) for l in text_path.read_text().splitlines() if l.strip()]

    for it in text_items:
        it["popularity"] = popularity(URIRef(it["topic"][0]))
    assign_splits(items)
    assign_splits(text_items)

    OUT_DIR.mkdir(exist_ok=True)
    order = ["id", "split", "source", "template", "hops", "answer_type", "popularity",
             "question", "answers", "topic", "topic_labels", "evidence"]
    dump = lambda its: "\n".join(json.dumps({k: it[k] for k in order if k in it} |
                                            {k: v for k, v in it.items() if k not in order},
                                            ensure_ascii=False) for it in its) + "\n"
    (OUT_DIR / "qa_kg.jsonl").write_text(dump(items))
    (OUT_DIR / "qa.jsonl").write_text(dump(items + text_items))

    allq = items + text_items
    print(f"KG questions: {len(items)}   text-only questions: {len(text_items)}   total: {len(allq)}")
    print("by template:", dict(Counter(i["template"] for i in allq)))
    print("by hops:", dict(Counter(i["hops"] for i in allq)))
    print("by split:", dict(Counter(i["split"] for i in allq)))
    print("by popularity:", dict(Counter(i["popularity"] for i in allq)))
    print(f"popularity thresholds: head >= {HEAD_MIN} links, tail <= {TAIL_MAX} links")
    hw = [i["answers"][0]["label"] for i in items if i["template"] == "homeworld"]
    maj = Counter(hw).most_common(1)[0]
    print(f"homeworld majority-class baseline: {maj[1]}/{len(hw)} ('{maj[0]}')")


if __name__ == "__main__":
    main()
