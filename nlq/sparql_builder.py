"""Turn a structured `Intent` into a SPARQL query string.

rdflib evaluates the textual order of a group's sub-patterns (and orders a
basic graph pattern by its number of unbound variables), so queries start
from the most selective pattern: same-label alternatives are UNIONs of
fully bound triples rather than VALUES joined with an unbound pattern.
Queries return entities, not labels: rdflib evaluates OPTIONAL/BIND row by
row, which made large searches many times slower; `nlq` looks up the labels
of the few rows it shows. All IRIs are written out in full.
"""

from rdflib import URIRef

from nlq.entities import FILM, INSTANCE_OF
from nlq.intents import Ask, Constraint, Hop, Intent, Lookup, Search
from nlq.relations import DDIS_RATING, P_DATE


def _u(uri: URIRef) -> str:
    return f"<{uri}>"


def _union(branches: list[str]) -> str:
    if len(branches) == 1:
        return branches[0]
    return " UNION ".join(f"{{ {b} }}" for b in branches)


def _year_filter(var: str, years: list[tuple[str, object]]) -> str:
    def one(op: str, year) -> str:
        if op == "in":  # "in 2010 or 2014"
            return f"YEAR({var}) IN ({', '.join(str(y) for y in year)})"
        return f"YEAR({var}) {op} {year}"

    return " && ".join(one(op, year) for op, year in years)


def build_query(intent: Intent) -> str:
    """SPARQL for any intent. The answer is the first column: the entity or
    value (`?raw` / `?s`), or the count; sorted searches add `?s ?sortval`;
    yes/no questions are ASK queries."""
    if isinstance(intent, Lookup):
        return _lookup(intent)
    if isinstance(intent, Search):
        return _search(intent)
    if isinstance(intent, Ask):
        return _ask(intent)
    raise TypeError(f"Unknown intent: {intent!r}")


def _ask(intent: Ask) -> str:
    parts = [_ask_pattern(a) for a in (intent, *intent.also)]
    if len(parts) == 1:
        return f"ASK {{ {parts[0]} }}"
    return "ASK { " + " ".join(f"{{ {p} }}" for p in parts) + " }"


# "the class itself or an instance of it" (zero or one P31 step): some
# people list "Golden Globe Awards" itself as an award received.
_INSTANCE_OR_SELF = f"{_u(INSTANCE_OF)}?"


def _ask_pattern(intent: Ask) -> str:
    if intent.typed:  # the value is the object class or an instance of it
        branches = [
            f"{_u(s)} {_u(intent.prop)} ?value . ?value {_INSTANCE_OR_SELF} {_u(o)} ."
            for s in (intent.subject, *intent.subject_peers)
            for o in (intent.object, *intent.object_peers)
        ]
    else:
        branches = [
            f"{_u(s)} {_u(intent.prop)} {_u(o)} ."
            for s in (intent.subject, *intent.subject_peers)
            for o in (intent.object, *intent.object_peers)
        ]
    return _union(branches)


def _path(hop: Hop) -> str:
    """The hop's property, or an alternative path for "father|mother"."""
    if not hop.also:
        return _u(hop.prop)
    return "(" + "|".join(_u(p) for p in (hop.prop, *hop.also)) + ")"


def _step(node: str, hop: Hop, nxt: str) -> str:
    if hop.inverse:
        return f"{nxt} {_path(hop)} {node} ."
    return f"{node} {_path(hop)} {nxt} ."


def _lookup(intent: Lookup) -> str:
    first, *rest = intent.hops
    node = "?raw" if not rest else "?n0"
    # The first step from the entity and each of its same-label peers.
    patterns = [_union([_step(_u(e), first, node) for e in (intent.entity, *intent.peers)])]
    for i, hop in enumerate(rest, start=1):
        nxt = "?raw" if i == len(intent.hops) - 1 else f"?n{i}"
        patterns.append(_step(node, hop, nxt))
        node = nxt
    if intent.value_type is not None:
        patterns.append(f"?raw {_INSTANCE_OR_SELF} {_u(intent.value_type)} .")
    if intent.value_years:
        patterns.append(f"FILTER({_year_filter('?raw', intent.value_years)})")
    body = "\n  ".join(patterns)
    if intent.exists:
        return f"ASK {{\n  {body}\n}}"
    if intent.count:
        return f"SELECT (COUNT(DISTINCT ?raw) AS ?answer) WHERE {{\n  {body}\n}}"
    return f"SELECT DISTINCT ?raw WHERE {{\n  {body}\n}}"


def _constraint(c: Constraint, k: int) -> str:
    """The k-th constraint; a typed one accepts the class or an instance of it
    (as a path: ~300x faster in rdflib than a UNION of the two cases)."""
    if c.typed:
        branches = [
            f"?s {_u(c.prop)} ?kind{k} . ?kind{k} {_INSTANCE_OR_SELF} {_u(e)} ."
            for e in (c.entity, *c.peers)
        ]
    else:
        branches = [f"?s {_u(c.prop)} {_u(e)} ." for e in (c.entity, *c.peers)]
    pattern = _union(branches)
    return f"FILTER NOT EXISTS {{ {pattern} }}" if c.negated else pattern


def _sorted_rows(limit: int | None) -> int:
    """Rows a sorted search fetches for `limit` answers: a film can come back
    once per release date, and ties at the cut-off are kept."""
    return (limit or 1) * 5 + 20


def _search(intent: Search) -> str:
    patterns, filters = [], []
    for k, c in enumerate(intent.constraints):
        (filters if c.negated else patterns).append(_constraint(c, k))
    anchored = bool(patterns)
    if intent.sort:
        patterns.append(f"?s {_u(intent.sort[0])} ?sortval .")
    if intent.years:
        patterns.append(f"?s {_u(P_DATE)} ?year_date .")
        filters.append(f"FILTER({_year_filter('?year_date', intent.years)})")
    for k, group in enumerate(intent.not_years):
        filters.append(
            f"FILTER NOT EXISTS {{ ?s {_u(P_DATE)} ?not_date{k} . "
            f"FILTER({_year_filter(f'?not_date{k}', group)}) }}"
        )
    if intent.exclude:
        filters.append(f"FILTER(?s NOT IN ({', '.join(_u(e) for e in intent.exclude)}))")
    if intent.film_only:
        if anchored or (intent.sort and intent.sort[0] == DDIS_RATING):
            # Checked per candidate, after the selective patterns bound ?s;
            # a bound type pattern would be evaluated first and scan every film.
            patterns.append(f"?s {_u(INSTANCE_OF)} ?film_type .")
            filters.append(f"FILTER(?film_type = {_u(FILM)})")
        else:
            patterns.insert(0, f"?s {_u(INSTANCE_OF)} {_u(FILM)} .")
    body = "\n  ".join(patterns + filters)

    if intent.exists:
        return f"ASK {{\n  {body}\n}}"
    if intent.count:
        return f"SELECT (COUNT(DISTINCT ?s) AS ?answer) WHERE {{\n  {body}\n}}"
    if intent.sort:
        prop, direction = intent.sort
        # ISO dates mix xsd:date/xsd:dateTime, so order those as strings.
        # nlq keeps each film once (its best value) and the ties.
        key = "STR(?sortval)" if prop == P_DATE else "?sortval"
        return (
            f"SELECT ?s ?sortval WHERE {{\n  {body}\n}} "
            f"ORDER BY {direction}({key}) LIMIT {_sorted_rows(intent.limit)}"
        )
    limit = f"LIMIT {intent.limit}" if intent.limit else ""
    return f"SELECT DISTINCT ?s WHERE {{\n  {body}\n}} {limit}"
