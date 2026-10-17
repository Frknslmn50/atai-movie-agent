"""Interactive helper for exploring the movie knowledge graph.

Usage (keeps the graph loaded in a REPL):

    python -i -m scripts.explore   (from the repo root)

First run parses graph.nt (~2 min) and caches it (see kg/graph.py);
later runs load the cache (~15 s). Then try:

    predicates()            # most common predicates, with labels
    find("atomic cafe")     # entities whose label contains the text
    describe("The Atomic Cafe")
    ask("SELECT ...")       # run raw SPARQL and print rows
    bot("SELECT ...")       # what the bot would reply
"""

import os

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS

from config.settings import Settings
from kg.graph import load_graph
from kg.sparql import answer, run_query
from main import default_data_dir

_PREFIXES = {
    "http://www.wikidata.org/entity/": "wd:",
    "http://www.wikidata.org/prop/direct/": "wdt:",
    "http://schema.org/": "schema:",
    "http://ddis.ch/atai/": "ddis:",
    "http://www.w3.org/2000/01/rdf-schema#": "rdfs:",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#": "rdf:",
}


def _load() -> Graph:
    """Load the graph through the shared cache (see `kg.graph.load_graph`)."""
    data_dir = os.getenv("DATA_DIR") or default_data_dir()
    return load_graph(Settings("", "", "", data_dir), background_cache_write=False)


def short(term) -> str:
    """Abbreviate a URI with a known prefix; leave literals as-is."""
    if isinstance(term, URIRef):
        for ns, pfx in _PREFIXES.items():
            if term.startswith(ns):
                return pfx + term[len(ns):]
    return str(term)


def label(term) -> str:
    """rdfs:label of `term` if it has one, else its short form."""
    lab = g.value(term, RDFS.label) if isinstance(term, URIRef) else None
    return f"{lab} ({short(term)})" if lab else short(term)


def ask(query: str, limit: int = 30):
    """Run SPARQL and print up to `limit` rows (shortened URIs)."""
    result = run_query(g, query)
    if result.query_type == "ASK":
        print(result.rows[0])
        return
    for i, row in enumerate(result):
        if i >= limit:
            print(f"... ({limit} shown)")
            break
        print(" | ".join(short(v) for v in row))


def bot(message: str) -> str:
    """Print and return the bot's natural-language reply to `message`."""
    reply = answer(g, message)
    print(reply)
    return reply


def predicates(n: int = 25):
    """Most frequent predicates with their labels (if the graph has them)."""
    counts: dict = {}
    for p in g.predicates():
        counts[p] = counts.get(p, 0) + 1
    for p, c in sorted(counts.items(), key=lambda kv: -kv[1])[:n]:
        print(f"{c:>9}  {label(p)}")


def find(text: str, limit: int = 20):
    """Entities whose rdfs:label contains `text` (case-insensitive)."""
    text = text.lower()
    shown = 0
    for s, o in g.subject_objects(RDFS.label):
        if text in str(o).lower():
            print(f"{short(s):<20} {o}")
            shown += 1
            if shown >= limit:
                break


def describe(name: str, limit: int = 60):
    """Outgoing triples of every entity labelled exactly `name`."""
    from rdflib import Literal

    subjects = list(g.subjects(RDFS.label, Literal(name)))
    if not subjects:
        print("No exact match; try find().")
    for s in subjects:
        print(f"== {short(s)}")
        for i, (p, o) in enumerate(g.predicate_objects(s)):
            if i >= limit:
                print("  ...")
                break
            print(f"  {label(p):<45} -> {label(o)}")


g = _load()
print(f"Loaded {len(g):,} triples. Helpers: predicates, find, describe, ask, bot")
