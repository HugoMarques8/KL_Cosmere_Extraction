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

RES = "http://example.org/cosmere/resource/"
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "cosmere_knowledge_graph.ttl"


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


def subclasses_of(g: Graph, cls) -> set:
    """cls plus every class below it (transitive rdfs:subClassOf)."""
    result, frontier = {cls}, [cls]
    while frontier:
        for sub in g.subjects(RDFS.subClassOf, frontier.pop()):
            if sub not in result:
                result.add(sub)
                frontier.append(sub)
    return result


def has_type_in(g: Graph, node, classes: set) -> bool:
    return any(t in classes for t in g.objects(node, RDF.type))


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
