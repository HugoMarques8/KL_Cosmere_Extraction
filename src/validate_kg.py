"""Integrity checks for the Cosmere knowledge graph.

Usage
-----
    python src/validate_kg.py                         # checks knowledge/cosmere_knowledge_graph.ttl
    python src/validate_kg.py path/to/graph.ttl       # checks another graph
    python src/validate_kg.py --json out.json         # also saves the report as JSON

Run it after every run of lift_to_rdf.py. Nothing downstream reads its output:
it is a quality gate that tells you whether the lifting produced a clean graph.
The exit code is 1 if the graph fails (any dangling reference or any
domain/range violation) and 0 if it passes, so it can be used in a script.

What is checked
---------------
Only the A-Box is checked: the instances under the res: namespace
(characters, planets, books, ...). The T-Box (the ontology: classes and
properties under cosmere:) is used as the *rules*, not checked itself.

1. Dangling references.
   A resource URI that appears as the OBJECT of a triple but is never given an
   rdf:type, so the link points at nothing. In the first version of the graph
   there were 1,969 of these. For example, ``res:entity/Shardbearer`` was used
   as a value but never declared as any entity. That happens when the lifting
   turns a text value into a URI without matching it to a real entity.

2. Domain / range violations.
   Every owl:ObjectProperty in the ontology declares rdfs:domain (the class its
   subject must have) and rdfs:range (the class its object must have). For
   example, ``cosmere:introducedIn`` has domain Character and range schema:Book.
   A triple whose subject or object does not have the right type is a
   violation. The first graph had 329. Most came from ``introducedIn``
   pointing at ``res:book/Chasmfiend_Volume_2``, a URI that was not typed as a
   Book. Subclasses count: an instance of MagicSystem is accepted where the
   range says InvestitureConcept, because MagicSystem is a subclass of it.

3. Untyped subjects.
   Resources that have triples about them (a name, a link) but no rdf:type.

4. Statistics (not pass/fail).
   Instances per class, triples per predicate, and how many instances of each
   class have a text description (dcterms:description).

How the script runs
-------------------
    parse the .ttl file into an rdflib Graph
      -> validate(graph)       computes all checks, returns one dict
      -> print_report(dict)    prints it with OK / FAIL marks
      -> optional JSON dump    (reports/kg_validation/validation_report.json)
      -> sys.exit(0 or 1)

Closed world vs open world
--------------------------
In OWL semantics a range does not cause an error: if ``X introducedIn Y`` and
the range is Book, a reasoner simply *infers* that Y is a Book. This script
deliberately does the opposite and treats a missing type as an error, because
here a missing type means the lifting failed to link a value to a real entity.
"""
import json
import sys
from collections import Counter
from pathlib import Path

from rdflib import Graph, RDF, RDFS, OWL, URIRef
from rdflib.namespace import DCTERMS

# Namespace of every instance (A-Box resource) minted by lift_to_rdf.py; only
# resources under it are checked, the ontology (T-Box) terms are not.
RES = "http://example.org/cosmere/resource/"
# The graph checked when no path is given on the command line.
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "cosmere_knowledge_graph.ttl"


def short(uri) -> str:
    """Shorten a URI with a known prefix, for readable output.

    Parameters
    ----------
    uri : rdflib.URIRef or str
        Any URI.

    Returns
    -------
    str
        The URI with a known namespace replaced by its prefix, for example
        ``http://example.org/cosmere/resource/planet/Roshar`` becomes
        ``res:planet/Roshar``. If no namespace matches, the full URI is
        returned unchanged.

    Notes
    -----
    Only used for printing and for the JSON report keys; URIs are never
    compared in their shortened form.
    """
    s = str(uri)
    for prefix, ns in (("res:", RES),
                       ("rdf:", "http://www.w3.org/1999/02/22-rdf-syntax-ns#"),
                       ("cosmere:", "http://example.org/cosmere/ontology#"),
                       ("schema:", "http://schema.org/"),
                       ("foaf:", "http://xmlns.com/foaf/0.1/"),
                       ("dcterms:", "http://purl.org/dc/terms/")):
        if s.startswith(ns):
            return prefix + s[len(ns):]
    return s


def subclasses_of(g: Graph, cls) -> set:
    """Return a class together with all of its subclasses, at any depth.

    Parameters
    ----------
    g : rdflib.Graph
        The graph that holds the ontology (rdfs:subClassOf triples).
    cls : rdflib.URIRef
        The class to start from.

    Returns
    -------
    set of rdflib.URIRef
        ``cls`` itself plus every class below it. For example,
        ``cosmere:InvestitureConcept`` gives {InvestitureConcept,
        MagicSystem, InvestitureAbility}.

    Notes
    -----
    This is a breadth-first walk *down* the class tree. ``frontier`` holds the
    classes whose children have not been looked up yet; each loop takes one,
    asks the graph "which classes say they are rdfs:subClassOf this one?",
    and adds any new ones to both ``result`` and ``frontier``. The ``if sub
    not in result`` test stops it from looping if the hierarchy has a cycle.

    It is needed because a domain or range names a class, and an instance of
    any of its subclasses must also be accepted.
    """
    result, frontier = {cls}, [cls]
    while frontier:
        for sub in g.subjects(RDFS.subClassOf, frontier.pop()):
            if sub not in result:
                result.add(sub)
                frontier.append(sub)
    return result


def has_type_in(g: Graph, node, classes: set) -> bool:
    """Check whether a resource has at least one rdf:type from a set of classes.

    Parameters
    ----------
    g : rdflib.Graph
        The knowledge graph.
    node : rdflib.term.Node
        The resource to check (the subject or object of a triple).
    classes : set of rdflib.URIRef
        The accepted classes, usually the output of ``subclasses_of``.

    Returns
    -------
    bool
        True if any of the node's rdf:type values is in ``classes``.

    Notes
    -----
    A resource may have several rdf:type values, so one match is enough. The
    check reads only the types stated in the graph; it does not run a
    reasoner, which is why ``subclasses_of`` is needed to widen ``classes``.
    """
    return any(t in classes for t in g.objects(node, RDF.type))


def validate(g: Graph) -> dict:
    """Run every integrity check on the graph and collect the results.

    Parameters
    ----------
    g : rdflib.Graph
        The knowledge graph to check (A-Box and T-Box in the same graph).

    Returns
    -------
    dict
        The report, with these keys:

        - ``triples``, ``resources``: graph size; resources are the typed
          A-Box subjects.
        - ``dangling_references``: how many times a resource URI is used as
          an object without ever being typed. ``dangling_examples`` lists the
          10 most used.
        - ``untyped_subjects``: resources that are described but never typed.
        - ``domain_range_violations``: total violations of the declared
          rdfs:domain / rdfs:range of every owl:ObjectProperty.
          ``violations_by_property`` gives per-property counts and up to 5
          examples each.
        - ``instances_per_class``, ``triples_per_predicate``: counts.
        - ``description_coverage``: per class, the string
          "with description / total".

    Notes
    -----
    This is a closed-world check: a missing type is an error, not something to
    infer (see the module docstring). Only resources under ``RES`` are
    checked, so literals (names, numbers) and ontology terms are ignored.
    """
    # is_res(n): True for URIs in the instance namespace (res:...), so
    # literals like "Kaladin" and ontology terms like cosmere:Character are skipped.
    is_res = lambda n: isinstance(n, URIRef) and str(n).startswith(RES)
    # Every instance that has at least one rdf:type triple. A resource that is
    # NOT in this set is an "unknown thing" as far as the graph is concerned.
    typed = {s for s in g.subjects(RDF.type, None) if is_res(s)}

    # Check 1, dangling references: walk every triple (s, p, o) and count each
    # object that is a res: URI but was never typed. Counter keeps how many
    # times each one is used, so the report can show the worst offenders first.
    dangling = Counter()
    for _, _, o in g:
        if is_res(o) and o not in typed:
            dangling[o] += 1

    # Check 3, untyped subjects: resources that have triples ABOUT them but no type.
    untyped_subjects = {s for s in g.subjects() if is_res(s) and s not in typed}

    # Check 2, domain / range: for each object property declared in the
    # ontology (memberOf, homeworld, hasParent, ...):
    violations = {}
    for prop in g.subjects(RDF.type, OWL.ObjectProperty):
        # Expand each declared domain and range into "that class or any
        # subclass". A property may declare several; each one must be met.
        domains = [subclasses_of(g, d) for d in g.objects(prop, RDFS.domain)]
        ranges = [subclasses_of(g, r) for r in g.objects(prop, RDFS.range)]
        bad_domain = bad_range = 0
        examples = []
        # Look at every use of the property: s prop o.
        for s, o in g.subject_objects(prop):
            # The subject must have a type allowed by every domain...
            if any(not has_type_in(g, s, d) for d in domains):
                bad_domain += 1
                examples.append(f"{short(s)} (domain)")
            # ...and the object a type allowed by every range.
            if any(not has_type_in(g, o, r) for r in ranges):
                bad_range += 1
                examples.append(f"{short(o)} (range)")
        # Only properties with at least one problem are listed in the report.
        if bad_domain or bad_range:
            violations[short(prop)] = {"domain": bad_domain, "range": bad_range,
                                       "examples": examples[:5]}

    # Statistics: instances per class, and triples per predicate (A-Box subjects only).
    classes = Counter(short(o) for s, o in g.subject_objects(RDF.type) if is_res(s))
    predicates = Counter(short(p) for s, p, _ in g if is_res(s))

    # Description coverage: for each class, how many of its instances have a
    # dcterms:description (the wiki text). A resource with two types is
    # counted under both classes.
    with_text = Counter()
    for s in typed:
        if (s, DCTERMS.description, None) in g:
            for t in g.objects(s, RDF.type):
                with_text[short(t)] += 1
    text_coverage = {c: f"{with_text[c]}/{n}" for c, n in classes.items()}

    return {
        "triples": len(g),
        "resources": len(typed),
        "dangling_references": sum(dangling.values()),
        "dangling_examples": [short(u) for u, _ in dangling.most_common(10)],
        "untyped_subjects": len(untyped_subjects),
        "domain_range_violations": sum(v["domain"] + v["range"] for v in violations.values()),
        "violations_by_property": violations,
        "instances_per_class": dict(classes.most_common()),
        "description_coverage": text_coverage,
        "triples_per_predicate": dict(predicates.most_common()),
    }


def print_report(r: dict) -> None:
    """Print the validation report in a human-readable form.

    Parameters
    ----------
    r : dict
        The dict returned by ``validate``.

    Returns
    -------
    None

    Notes
    -----
    Prints, in order: the graph size; the three checks with an OK or FAIL mark
    (up to 10 dangling examples and 2 examples per violating property); then
    the instances-per-class table with description coverage and the
    triples-per-predicate table. Output goes to stdout only.
    """
    # ok(n): the mark shown next to a check; any non-zero count is a failure.
    ok = lambda n: "OK " if n == 0 else "FAIL"
    print(f"Triples:   {r['triples']}")
    print(f"Resources: {r['resources']}\n")
    print(f"[{ok(r['dangling_references'])}] dangling references:     {r['dangling_references']}")
    for e in r["dangling_examples"]:
        print(f"         - {e}")
    print(f"[{ok(r['domain_range_violations'])}] domain/range violations: {r['domain_range_violations']}")
    for prop, v in r["violations_by_property"].items():
        print(f"         - {prop}: domain={v['domain']} range={v['range']} e.g. {v['examples'][:2]}")
    print(f"[{ok(r['untyped_subjects'])}] untyped subjects:        {r['untyped_subjects']}\n")
    print("Instances per class (with dcterms:description):")
    for cls, n in r["instances_per_class"].items():
        print(f"  {cls:32} {n:6}   text: {r['description_coverage'][cls]}")
    print("\nTriples per predicate (ABox):")
    for p, n in r["triples_per_predicate"].items():
        print(f"  {p:40} {n:6}")


# Command line: optional graph path (default DEFAULT_PATH) and optional
# --json <file> to also save the report (used for reports/kg_validation/).
# The exit code is 1 when the graph fails (dangling references or
# domain/range violations), 0 otherwise. Untyped subjects are reported but do
# not fail the run.
if __name__ == "__main__":
    # Pull "--json <file>" out of the arguments first; whatever is left, if
    # anything, is the path of the graph to check.
    args = sys.argv[1:]
    json_out = None
    if "--json" in args:
        i = args.index("--json")
        json_out = args[i + 1]
        del args[i:i + 2]
    path = Path(args[0]) if args else DEFAULT_PATH

    # Load the graph, run the checks, print them, optionally save them as JSON.
    graph = Graph()
    graph.parse(str(path), format="turtle")
    report = validate(graph)
    print(f"Validating {path}\n")
    print_report(report)
    if json_out:
        Path(json_out).write_text(json.dumps(report, indent=2))
        print(f"\nJSON report written to {json_out}")
    sys.exit(1 if report["dangling_references"] or report["domain_range_violations"] else 0)
