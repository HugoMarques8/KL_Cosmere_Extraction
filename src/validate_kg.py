"""Integrity checks for the Cosmere knowledge graph.

Usage:
    python src/validate_kg.py [path/to/graph.ttl] [--json out.json]

Reports, for the ABox (resources under res:):
  * dangling references - resource URIs used as objects but never typed
  * domain / range violations of every declared owl:ObjectProperty
  * untyped subjects
  * instances per class, triples per predicate, text coverage
Exit code is 1 if any dangling reference or domain/range violation is found,
so the script can be used as a check after every run of lift_to_rdf.py.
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


# short(uri)
# Input:  uri - any URI (URIRef or string).
# Output: str - the URI with a known namespace replaced by its prefix
#         ("res:", "cosmere:", "schema:", "foaf:", "dcterms:", "rdf:"), or the
#         full URI if no prefix matches.
# Notes:  only for readable reports; never used to compare URIs.
def short(uri) -> str:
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


# subclasses_of(g, cls)
# Input:  g - the graph; cls - a class URI.
# Output: set of URIs - cls itself plus every class below it, following
#         rdfs:subClassOf transitively (e.g. InvestitureConcept also gives
#         MagicSystem and InvestitureAbility).
# Notes:  needed so that an instance of a subclass is accepted where the
#         property's domain or range names the superclass.
def subclasses_of(g: Graph, cls) -> set:
    result, frontier = {cls}, [cls]
    while frontier:
        for sub in g.subjects(RDFS.subClassOf, frontier.pop()):
            if sub not in result:
                result.add(sub)
                frontier.append(sub)
    return result


# has_type_in(g, node, classes)
# Input:  g - the graph; node - a resource; classes - a set of class URIs.
# Output: bool - True if node has at least one rdf:type in classes.
def has_type_in(g: Graph, node, classes: set) -> bool:
    return any(t in classes for t in g.objects(node, RDF.type))


# validate(g)
# Input:  g - the knowledge graph to check.
# Output: dict with
#         "triples", "resources"     - graph size (resources = typed A-Box subjects);
#         "dangling_references"      - uses of resource URIs as objects that
#                                      are never typed (links to nothing), and
#                                      "dangling_examples", the 10 most used;
#         "untyped_subjects"         - resources described but never typed;
#         "domain_range_violations"  - total violations of the declared
#                                      rdfs:domain / rdfs:range of every
#                                      owl:ObjectProperty, with per-property
#                                      counts and examples in "violations_by_property";
#         "instances_per_class", "triples_per_predicate" - counts;
#         "description_coverage"     - per class, "with description / total".
# Notes:  a closed-world check (missing types are errors), unlike OWL's
#         open-world semantics, where a range would instead INFER the type.
#         That is intentional: here a missing type means the lifting failed
#         to link a value to a real entity. Only resources under RES are checked.
def validate(g: Graph) -> dict:
    is_res = lambda n: isinstance(n, URIRef) and str(n).startswith(RES)
    typed = {s for s in g.subjects(RDF.type, None) if is_res(s)}

    dangling = Counter()
    for _, _, o in g:
        if is_res(o) and o not in typed:
            dangling[o] += 1

    untyped_subjects = {s for s in g.subjects() if is_res(s) and s not in typed}

    violations = {}
    for prop in g.subjects(RDF.type, OWL.ObjectProperty):
        domains = [subclasses_of(g, d) for d in g.objects(prop, RDFS.domain)]
        ranges = [subclasses_of(g, r) for r in g.objects(prop, RDFS.range)]
        bad_domain = bad_range = 0
        examples = []
        for s, o in g.subject_objects(prop):
            if any(not has_type_in(g, s, d) for d in domains):
                bad_domain += 1
                examples.append(f"{short(s)} (domain)")
            if any(not has_type_in(g, o, r) for r in ranges):
                bad_range += 1
                examples.append(f"{short(o)} (range)")
        if bad_domain or bad_range:
            violations[short(prop)] = {"domain": bad_domain, "range": bad_range,
                                       "examples": examples[:5]}

    classes = Counter(short(o) for s, o in g.subject_objects(RDF.type) if is_res(s))
    predicates = Counter(short(p) for s, p, _ in g if is_res(s))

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


# print_report(r)
# Input:  r - the dict returned by validate().
# Output: none; prints the checks with OK/FAIL marks, up to 10 dangling
#         examples, the violations per property, then the class and
#         predicate tables with description coverage.
def print_report(r: dict) -> None:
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
# domain/range violations), 0 otherwise.
if __name__ == "__main__":
    args = sys.argv[1:]
    json_out = None
    if "--json" in args:
        i = args.index("--json")
        json_out = args[i + 1]
        del args[i:i + 2]
    path = Path(args[0]) if args else DEFAULT_PATH

    graph = Graph()
    graph.parse(str(path), format="turtle")
    report = validate(graph)
    print(f"Validating {path}\n")
    print_report(report)
    if json_out:
        Path(json_out).write_text(json.dumps(report, indent=2))
        print(f"\nJSON report written to {json_out}")
    sys.exit(1 if report["dangling_references"] or report["domain_range_violations"] else 0)
