"""Structured representation of a parsed question (input to the SPARQL builder)."""

from dataclasses import dataclass, field

from rdflib import URIRef


@dataclass(frozen=True)
class Hop:
    """One relation step; `inverse` means the entity is the *object*."""

    prop: URIRef
    inverse: bool = False


@dataclass
class Lookup:
    """Follow `hops` from a known entity and return what's at the end.

    "Who directed Inception?" -> Lookup(Inception, [P57]).
    "Nationality of the writer of X" -> Lookup(X, [P58, P27]).
    """

    entity: URIRef
    hops: list[Hop]
    count: bool = False


@dataclass(frozen=True)
class Constraint:
    """`?s <prop> <entity>` (or its negation) on the searched subject `?s`."""

    prop: URIRef
    entity: URIRef
    negated: bool = False


@dataclass(frozen=True)
class ValueFilter:
    """`?s <prop> ?v` where `?v <op> value`.

    kind "date": `value` is "YYYY-MM-DD" and compared with the first ten
    characters of the stored date ("released after 2027-03-01"); kind
    "number": `value` is a number ("a rating of at least 9.9").
    """

    prop: URIRef
    op: str  # one of < <= > >= = !=
    value: str | float
    kind: str = "number"


@dataclass
class Search:
    """Find subjects (usually films) satisfying constraints.

    "Which movies did Greta Gerwig direct?" -> one constraint.
    "How many ..." -> `count`. "Earliest film ..." -> `sort`/`limit`.
    `years` holds (operator, year) filters on the release date; each group in
    `not_years` must not hold ("not released in the 2000s"). `filters` compare
    a value with an exact date or a number ("after 2027-03-01").
    """

    constraints: list[Constraint] = field(default_factory=list)
    film_only: bool = True
    count: bool = False
    sort: tuple[URIRef, str] | None = None
    limit: int | None = None
    years: list[tuple[str, int]] = field(default_factory=list)
    exclude: list[URIRef] = field(default_factory=list)  # "except Rushmore"
    not_years: list[list[tuple[str, int]]] = field(default_factory=list)
    filters: list[ValueFilter] = field(default_factory=list)


@dataclass
class Ask:
    """Yes/no question: does `<subject> <prop> <object>` hold?"""

    subject: URIRef
    prop: URIRef
    object: URIRef


Intent = Lookup | Search | Ask
