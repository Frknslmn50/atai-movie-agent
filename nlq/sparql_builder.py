"""Turn a structured `Intent` into a SPARQL query string."""

import re

from rdflib import URIRef

from nlq.entities import FILM, INSTANCE_OF, SUBCLASS_OF
from nlq.genres import P_GENRE
from nlq.intents import Ask, Intent, Lookup, Search, ValueFilter
from nlq.relations import P_DATE

_PREFIXES = (
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
    "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
)


def _u(uri: URIRef) -> str:
    return f"<{uri}>"


def _relation(prop: URIRef) -> str:
    """A genre also matches its sub-genres: "comedy" includes "romantic comedy"."""
    if prop == P_GENRE:
        return f"{_u(P_GENRE)}/{_u(SUBCLASS_OF)}*"
    return _u(prop)


def build_query(intent: Intent, film_classes: frozenset[URIRef] = frozenset({FILM})) -> str:
    """SPARQL for any intent. Answers bind `?answer` (first column) and the
    answer node itself (last column), whose QID goes into the reply.

    `film_classes` are the classes that count as "a film" in searches (film
    and its subclasses: animated film, short film...; film series too, see
    `nlq.entities.build_movie_classes`).
    """
    if isinstance(intent, Lookup):
        return _lookup(intent)
    if isinstance(intent, Search):
        return _search(intent, film_classes)
    if isinstance(intent, Ask):
        return f"ASK {{ {_u(intent.subject)} {_relation(intent.prop)} {_u(intent.object)} }}"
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
        f"{_PREFIXES}SELECT DISTINCT ?answer ?raw WHERE {{\n  {body}\n"
        "  OPTIONAL { ?raw rdfs:label ?label }\n"
        "  BIND(COALESCE(?label, ?raw) AS ?answer)\n}"
    )


def _film_patterns(film_classes: frozenset[URIRef]) -> list[str]:
    """Restrict `?s` to films of the given classes."""
    if len(film_classes) == 1:
        return [f"?s {_u(INSTANCE_OF)} {_u(next(iter(film_classes)))} ."]
    members = ", ".join(_u(c) for c in sorted(film_classes))
    return [f"?s {_u(INSTANCE_OF)} ?filmClass .", f"FILTER(?filmClass IN ({members}))"]


_OPS = {"<", "<=", ">", ">=", "=", "!="}
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


def _value_filter(value_filter: ValueFilter, var: str) -> list[str]:
    """`?s <prop> var` plus its comparison. Stored dates mix xsd:date and
    xsd:dateTime, so a date compares by its first ten characters."""
    if value_filter.op not in _OPS:
        raise ValueError(f"unknown operator {value_filter.op!r}")
    lines = [f"?s {_u(value_filter.prop)} {var} ."]
    if value_filter.kind == "date":
        day = str(value_filter.value)
        if not _DAY.fullmatch(day):
            raise ValueError(f"not a date: {day!r}")
        lines.append(f'FILTER(SUBSTR(STR({var}), 1, 10) {value_filter.op} "{day}")')
    else:
        lines.append(f"FILTER({var} {value_filter.op} {float(value_filter.value)!r})")
    return lines


def _search(intent: Search, film_classes: frozenset[URIRef]) -> str:
    lines = []
    for c in intent.constraints:
        triple = f"?s {_relation(c.prop)} {_u(c.entity)}"
        lines.append(f"FILTER NOT EXISTS {{ {triple} }}" if c.negated else f"{triple} .")
    if intent.film_only:
        # With a relation ("directed by X", "genre comedy") the answer already
        # is a work of that kind, so every kind of film counts (animated,
        # short, TV...). Without one ("earliest film", "films released in
        # 1999") "film" is exactly `film`, as in the course's own queries.
        classes = film_classes if intent.constraints else frozenset({FILM})
        lines += _film_patterns(classes)
    lines += [f"FILTER(?s != {_u(entity)})" for entity in intent.exclude]
    if intent.years:
        lines.append(f"?s {_u(P_DATE)} ?year_date .")
        lines += [f"FILTER(YEAR(?year_date) {op} {year})" for op, year in intent.years]
    for k, group in enumerate(intent.not_years):
        cond = " && ".join(f"YEAR(?not_date{k}) {op} {year}" for op, year in group)
        lines.append(f"FILTER NOT EXISTS {{ ?s {_u(P_DATE)} ?not_date{k} . FILTER({cond}) }}")
    for k, value_filter in enumerate(intent.filters):
        lines += _value_filter(value_filter, f"?value{k}")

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
    columns = "?answer ?sortval ?s" if intent.sort else "?answer ?s"
    return (
        f"{_PREFIXES}SELECT DISTINCT {columns} WHERE {{\n  {body}\n"
        "  ?s rdfs:label ?answer .\n"
        f"}} {order} {limit}"
    )
