"""Entity linking for S1: find which graph entities a question mentions.

Usage
-----
From another script (retrieve_kg.py builds one inside KGRetriever)::

    from link_entities import load_linker
    g, linker = load_linker()
    linker.link("Who are the parents of Shallan Davar?")
    # -> ['http://example.org/cosmere/resource/character/Shallan_Davar']

Quick manual checks from the command line::

    python src/link_entities.py "Who are the parents of Shallan Davar?"
    python src/link_entities.py --eval      # linking accuracy on the QA set

How it works
------------
Linking is the first step of S1: before the graph can be searched, the
question's words have to be turned into graph URIs.

1. Build a name index (``Linker.__init__``): every name, title and alias in
   the graph is normalized (``norm``) and mapped to the URIs that carry it,
   e.g. ``"shallan davar" -> {res:character/Shallan_Davar}``.
2. Quotes first (``Linker.link_quotes``): a sentence in double quotes in the
   question is compared by similarity with every stored quote text.
3. Names (``Linker.link``): walk through the question's words left to right.
   At each capitalised word, try the longest span first (up to 8 words) and
   shrink it until a span is a known name. Take that name and jump past its
   words.

   For "Who are the parents of Shallan Davar?": "Who" starts no known name;
   "are", "the", "parents" and "of" are lowercase, so they are skipped; then
   "Shallan Davar" matches (it wins over "Shallan" alone because longer spans
   are tried first).

The linker only reads names, never descriptions, so it cannot "peek" at the
answer. On the 120 questions it finds every gold topic, with 0.04 extra
entities per question on average (``--eval``).
"""
import difflib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from rdflib import Graph, URIRef, OWL, RDF, RDFS
from rdflib.namespace import DCTERMS, FOAF

# Project folders and files (paths are built from this file's location, so
# the script works from any working directory).
ROOT = Path(__file__).resolve().parent.parent
KG_PATH = ROOT / "knowledge" / "cosmere_knowledge_graph.ttl"
QA_PATH = ROOT / "eval" / "qa.jsonl"
# schema.org namespace (schema:name, schema:text, schema:alternateName...).
S = "http://schema.org/"

# Predicates whose values are names of the subject. Biographies and other long
# text are NOT used: only names, so linking cannot peek at descriptions.
NAME_PREDICATES = [FOAF.name, URIRef(S + "name"), DCTERMS.title, URIRef(S + "alternateName")]

# Longest name (in words) the linker looks for. The longest names in the graph
# (book and organization titles) are shorter than this.
MAX_NAME_WORDS = 8

# A name shared by more entities than this is too generic to be useful (e.g. a
# title used by many characters); it is ignored rather than linking to all of them.
MAX_CANDIDATES = 3

# Minimum similarity (difflib ratio, 0..1) between a quoted sentence in the
# question and a stored quote text for the quote to be linked.
QUOTE_MIN_RATIO = 0.85


def norm(text: str) -> str:
    """Normalize a name or question so equal names compare equal.

    Parameters
    ----------
    text : str
        Any string.

    Returns
    -------
    str
        Lowercase, accents removed, every run of non-alphanumeric characters
        turned into one space, with no leading or trailing spaces.
        Example: ``"Szeth-son-Neturo"`` -> ``"szeth son neturo"``.

    Notes
    -----
    Used for both the indexed names and the question, so the two sides
    always match the same way. Also imported by retrieve_kg.py.
    """
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    return " ".join(re.split(r"[^a-z0-9]+", t)).strip()


class Linker:
    """Holds the name index of the graph and links questions to entity URIs.

    Attributes
    ----------
    names : dict of str -> set of str
        Normalized name -> the URIs of every entity with that name, title or
        alias. A set because a name can be shared ("Red" is several characters).
    quotes : list of (str, str)
        (normalized quote text, quote URI) for every quote in the graph.
    schema_words : set of str
        Words from the ontology's own vocabulary: property labels and class
        names, split into words (e.g. "parent", "investiture", "member").
    """

    def __init__(self, g: Graph):
        """Build the name index, the quote list and the schema vocabulary.

        Parameters
        ----------
        g : rdflib.Graph
            The knowledge graph (A-Box and ontology).

        Returns
        -------
        None

        Notes
        -----
        Every name, title and alias is indexed. Names with no letters at all
        (e.g. quote ids "1") are skipped, otherwise every number in a question
        would link to something.
        """
        # Name index: normalized name -> set of URIs.
        self.names = defaultdict(set)
        for p in NAME_PREDICATES:
            for s, o in g.subject_objects(p):
                key = norm(o)
                if re.search("[a-z]", key):
                    self.names[key].add(str(s))
        # Every quote's text, normalized, with its URI.
        self.quotes = [(norm(t), str(s)) for s, t in g.subject_objects(URIRef(S + "text"))]
        # Ontology vocabulary: the label of each property/class, or the end of
        # its URI if it has no label. camelCase is split first, so
        # "practicesInvestiture" gives the words "practices" and "investiture".
        self.schema_words = set()
        for kind in (OWL.ObjectProperty, OWL.DatatypeProperty, OWL.Class):
            for t in g.subjects(RDF.type, kind):
                label = g.value(t, RDFS.label) or str(t).split("#")[-1]
                camel = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(label))
                self.schema_words.update(norm(camel).split())

    def link_quotes(self, question: str) -> list:
        """Link the sentences written in double quotes in a question to quotes.

        Parameters
        ----------
        question : str
            The question text.

        Returns
        -------
        list of str
            The URI of the best-matching stored quote for every quoted
            sentence whose similarity reaches ``QUOTE_MIN_RATIO`` (0.85).

        Notes
        -----
        Similarity (difflib's ratio, 0..1) is used instead of exact equality,
        so small punctuation differences do not break the match. The quote
        questions show only the first 12 words followed by "...", so a quoted
        sentence ending in "..." is compared with the same-length beginning
        of each stored quote instead of the whole quote.
        """
        found = []
        for quoted in re.findall(r'"([^"]+)"', question):
            truncated = quoted.rstrip().endswith("...")
            q = norm(quoted)
            # ratio(x): similarity between the question's quote and stored
            # quote x = (text, uri), cut to the same length if truncated.
            ratio = lambda x: difflib.SequenceMatcher(
                None, q, x[0][: len(q)] if truncated else x[0]).ratio()
            best = max(self.quotes, key=ratio, default=None)
            if best and ratio(best) >= QUOTE_MIN_RATIO:
                found.append(best[1])
        return found

    def link(self, question: str) -> list:
        """Find the entities a question mentions.

        Parameters
        ----------
        question : str
            The question text.

        Returns
        -------
        list of str
            Entity URIs in order of appearance (quotes first), without
            duplicates.

        Notes
        -----
        Greedy longest match over word spans. At each position the longest
        indexed name wins ("Shallan Davar" beats "Shallan"), and its words are
        not reused. Rules:

        - A span must start with a capital letter or a digit in the original
          question, because entity names are proper nouns. This stops ordinary
          words ("world", "members") from matching entities that share them.
        - A single word from the ontology's vocabulary (``schema_words``, e.g.
          "Investiture" in "What forms of Investiture...") is not an entity
          mention: it names the relation being asked about.
        - Quoted sentences are linked to quotes and removed before name
          matching.
        - Names shared by more than ``MAX_CANDIDATES`` entities are skipped. An
          ambiguous name with up to ``MAX_CANDIDATES`` entities keeps them all,
          and the retriever deals with the extras.
        """
        # Quotes first, then blank them out so their words are not matched as names.
        found = self.link_quotes(question)
        text = re.sub(r'"[^"]+"', " ", question)
        words = [w for w in re.split(r"[^\w]+", text) if w]   # original form
        keys = [norm(w) for w in words]                       # normalized form
        i = 0
        while i < len(words):
            matched = 0
            # Only a capitalised word (or a number) can start a name.
            if words[i][0].isupper() or words[i][0].isdigit():
                # Try spans from the longest (up to 8 words, or to the end of
                # the question) down to 1 word; the first known name wins.
                for n in range(min(MAX_NAME_WORDS, len(words) - i), 0, -1):
                    key = " ".join(keys[i:i + n])
                    if n == 1 and key in self.schema_words:
                        continue
                    uris = self.names.get(key)
                    if uris and len(uris) <= MAX_CANDIDATES:
                        found.extend(sorted(uris))
                        matched = n
                        break
            # Jump past the matched name, or move one word on if nothing matched.
            i += matched or 1
        # dict.fromkeys removes duplicates while keeping the first-seen order.
        return list(dict.fromkeys(found))


def load_linker() -> tuple:
    """Load the knowledge graph and build a Linker on it.

    Returns
    -------
    tuple of (rdflib.Graph, Linker)
        The parsed graph and a linker built from it.
    """
    g = Graph()
    g.parse(str(KG_PATH), format="turtle")
    return g, Linker(g)


def evaluate_linking(linker) -> dict:
    """Measure how well the linker finds each question's gold topic entities.

    Parameters
    ----------
    linker : Linker
        The linker to evaluate.

    Returns
    -------
    dict
        Over all questions in eval/qa.jsonl: ``questions`` (how many),
        ``all_topics_found`` (share where every gold topic was linked),
        ``any_topic_found`` (share where at least one was), ``extra_per_question``
        (mean number of linked entities that are not gold topics), and
        ``failures``, a list of (id, question, gold labels, linked URIs)
        for inspection.

    Notes
    -----
    The gold topics come from the QA file and are used ONLY here, to measure
    the linker. S1 itself never sees them; only the oracle "gold-linked"
    variant does.
    """
    qs = [json.loads(l) for l in QA_PATH.read_text().splitlines() if l.strip()]
    all_ok = any_ok = extra = 0
    failures = []
    for q in qs:
        got = set(linker.link(q["question"]))
        gold = set(q["topic"])
        # Set operators: <= is "subset of", & is "intersection", - is "difference".
        # Adding a bool to an int adds 1 for True, 0 for False.
        all_ok += gold <= got
        any_ok += bool(gold & got)
        extra += len(got - gold)
        if not gold <= got:
            failures.append((q["id"], q["question"], q["topic_labels"], sorted(got)))
    n = len(qs)
    return {"questions": n, "all_topics_found": round(all_ok / n, 3),
            "any_topic_found": round(any_ok / n, 3), "extra_per_question": round(extra / n, 2),
            "failures": failures}


# Command line: "--eval" prints the linking accuracy and any misses;
# otherwise argv[1] is a question and its linked URIs are printed.
if __name__ == "__main__":
    _, linker = load_linker()
    if sys.argv[1:] == ["--eval"]:
        r = evaluate_linking(linker)
        print({k: v for k, v in r.items() if k != "failures"})
        for f in r["failures"]:
            print("  MISS", f)
    else:
        for u in linker.link(sys.argv[1]):
            print(u)
