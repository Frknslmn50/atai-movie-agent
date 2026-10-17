"""Structured representation of a parsed question (input to the SPARQL builder)."""

from dataclasses import dataclass, field

from rdflib import URIRef

# A property no triple uses: the answer to a question the graph cannot answer
# by its type ("When was Jaws filmed?" -- there are filming places, no dates).
NO_SUCH_PROPERTY = URIRef("urn:atai:no-such-property")


@dataclass(frozen=True)
class Hop:
    """One relation step; `inverse` means the entity is the *object*.

    `also` holds further properties followed at the same time ("parents":
    father and mother).
    """

    prop: URIRef
    inverse: bool = False
    also: tuple[URIRef, ...] = ()


@dataclass
class Lookup:
    """Follow `hops` from a known entity and return what's at the end.

    "Who directed Inception?" -> Lookup(Inception, [P57]).
    "Nationality of the writer of X" -> Lookup(X, [P58, P27]).
    `peers` are other entities with the same label (remakes); the answer
    covers all of them, like a label-based SPARQL query. `value_years`
    filters a date answer by year, `value_type` keeps answers that are
    instances of a class ("Which Oscars did X win?"); `exists` turns the
    lookup into a yes/no question ("Was Inception released in 2010?").
    """

    entity: URIRef
    hops: list[Hop]
    count: bool = False
    peers: tuple[URIRef, ...] = ()
    value_years: list[tuple[str, object]] = field(default_factory=list)
    exists: bool = False
    value_type: URIRef | None = None


@dataclass(frozen=True)
class Constraint:
    """`?s <prop> <entity>` (or its negation) on the searched subject `?s`.

    With `peers`, any of `entity` and its same-label peers satisfies it.
    With `typed`, `entity` is a class and the value may also be an instance
    of it ("films that won an Oscar": an award of the class Academy Awards).
    """

    prop: URIRef
    entity: URIRef
    negated: bool = False
    peers: tuple[URIRef, ...] = ()
    typed: bool = False


@dataclass
class Search:
    """Find subjects (usually films) satisfying constraints.

    "Which movies did Greta Gerwig direct?" -> one constraint.
    "How many ..." -> `count`. "Earliest film ..." -> `sort`/`limit`.
    `years` holds (operator, year) filters on the release date that must
    hold; each group in `not_years` must not ("not released in the 2000s").
    The operator "in" takes a tuple of years ("in 2010 or 2014").
    `answer_key`: answer with the sort value (the date) instead of the film.
    `exclude`: films left out by name ("except Lost in Translation").
    `exists`: a yes/no question ("Did X direct any films before 2000?").
    """

    constraints: list[Constraint] = field(default_factory=list)
    film_only: bool = True
    count: bool = False
    sort: tuple[URIRef, str] | None = None
    limit: int | None = None
    years: list[tuple[str, object]] = field(default_factory=list)
    answer_key: bool = False
    not_years: list[list[tuple[str, object]]] = field(default_factory=list)
    exclude: tuple[URIRef, ...] = ()
    exists: bool = False


@dataclass
class Ask:
    """Yes/no question: does `<subject> <prop> <object>` hold?

    The peers are same-label entities (remakes): any of them counts. With
    `typed`, the object is a class and the value an instance of it ("Did
    Inception win an Oscar?"). `also` holds further triples that must hold
    too ("Did X write and direct Y?").
    """

    subject: URIRef
    prop: URIRef
    object: URIRef
    subject_peers: tuple[URIRef, ...] = ()
    object_peers: tuple[URIRef, ...] = ()
    typed: bool = False
    also: tuple["Ask", ...] = ()


Intent = Lookup | Search | Ask
