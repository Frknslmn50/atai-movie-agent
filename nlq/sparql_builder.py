"""Turn a structured `Intent` into a SPARQL query string."""

from rdflib import URIRef

from nlq.entities import FILM, INSTANCE_OF
from nlq.intents import Ask, Intent, Lookup, Search
from nlq.relations import P_DATE

_PREFIXES = (
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
    "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
)


def _u(uri: URIRef) -> str:
    return f"<{uri}>"


def build_query(intent: Intent) -> str:
    """SPARQL for any intent. Answers bind `?answer` (first column)."""
    if isinstance(intent, Lookup):
        return _lookup(intent)
    if isinstance(intent, Search):
        return _search(intent)
    if isinstance(intent, Ask):
        return f"ASK {{ {_u(intent.subject)} {_u(intent.prop)} {_u(intent.object)} }}"
    raise TypeError(f"Unknown intent: {intent!r}")


def _lookup(intent: Lookup) -> str:
    patterns = []
    node = _u(intent.entity)
    for i, hop in enumerate(intent.hops):
        nxt = "?raw" if i == len(intent.hops) - 1 else f"?n{i}"
        if hop.inverse:
            patterns.append(f"{nxt} {_u(hop.prop)} {node} .")
        else:
            patterns.append(f"{node} {_u(hop.prop)} {nxt} .")
        node = nxt
    body = "\n  ".join(patterns)
    return (
        f"{_PREFIXES}SELECT DISTINCT ?answer WHERE {{\n  {body}\n"
        "  OPTIONAL { ?raw rdfs:label ?label }\n"
        "  BIND(COALESCE(?label, ?raw) AS ?answer)\n}"
    )


def _search(intent: Search) -> str:
    lines = []
    if intent.film_only:
        lines.append(f"?s {_u(INSTANCE_OF)} {_u(FILM)} .")
    for c in intent.constraints:
        triple = f"?s {_u(c.prop)} {_u(c.entity)}"
        lines.append(f"FILTER NOT EXISTS {{ {triple} }}" if c.negated else f"{triple} .")
    lines += [f"FILTER(?s != {_u(entity)})" for entity in intent.exclude]
    if intent.years:
        lines.append(f"?s {_u(P_DATE)} ?year_date .")
        lines += [f"FILTER(YEAR(?year_date) {op} {year})" for op, year in intent.years]

    order = ""
    if intent.sort:
        prop, direction = intent.sort
        lines.append(f"?s {_u(prop)} ?sortval .")
        # ISO dates mix xsd:date/xsd:dateTime, so order those as strings.
        key = "STR(?sortval)" if prop == P_DATE else "?sortval"
        order = f"ORDER BY {direction}({key})"
    # Sorted results are cut off in the reply step instead (nlq.py), so that
    # rows tied with the last kept one are not silently dropped.
    limit = f"LIMIT {intent.limit}" if intent.limit and not intent.sort else ""
    body = "\n  ".join(lines)

    if intent.count:
        return f"{_PREFIXES}SELECT (COUNT(DISTINCT ?s) AS ?answer) WHERE {{\n  {body}\n}}"
    columns = "?answer ?sortval" if intent.sort else "?answer"
    return (
        f"{_PREFIXES}SELECT DISTINCT {columns} WHERE {{\n  {body}\n"
        "  ?s rdfs:label ?answer .\n"
        f"}} {order} {limit}"
    )
