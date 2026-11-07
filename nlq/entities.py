"""Entity linking: map a mention in a question to a knowledge-graph entity.

The graph is self-describing: every entity carries an `rdfs:label`. We index
those labels once at startup and link mentions by exact match first, then
fuzzy match (rapidfuzz) so typos like "Insde Out" still resolve.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS
from rapidfuzz import fuzz, process
from rapidfuzz.distance import OSA

WD_NS = "http://www.wikidata.org/entity/"
FILM = URIRef(WD_NS + "Q11424")
FILM_SERIES = URIRef(WD_NS + "Q24856")
INSTANCE_OF = URIRef("http://www.wikidata.org/prop/direct/P31")
SUBCLASS_OF = URIRef("http://www.wikidata.org/prop/direct/P279")

# Subclasses of film in the graph that are not movies: a music "video album",
# a TV pilot, "live action", a director's "cut", a "double feature".
_NOT_MOVIE_CLASSES = frozenset(
    URIRef(WD_NS + qid)
    for qid in ("Q10590726", "Q653916", "Q517386", "Q26225677", "Q1251417")
)


def _used_subclasses(graph: Graph, root: URIRef) -> set[URIRef]:
    """`root` and every class below it ("subclass of" links) that has entities."""
    classes = {root}
    frontier = [root]
    while frontier:
        for sub in graph.subjects(SUBCLASS_OF, frontier.pop()):
            if sub not in classes:
                classes.add(sub)
                frontier.append(sub)
    return {c for c in classes if next(graph.subjects(INSTANCE_OF, c), None) is not None}


def build_film_classes(graph: Graph) -> frozenset[URIRef]:
    """`film` plus every subclass of it that has entities (animated film,
    short film, television film, silent film...), found by following
    "subclass of" links. Animated films are films, but the graph types them
    as "animated film", so `P31 = film` alone misses about 7% of all movies.
    """
    return frozenset((_used_subclasses(graph, FILM) - _NOT_MOVIE_CLASSES) | {FILM})


def build_movie_classes(graph: Graph, film_classes: frozenset[URIRef]) -> frozenset[URIRef]:
    """The classes whose entities are answers to "which movies...": films plus
    film series and trilogies, which the course counts as movies. Linking a
    title still uses `film_classes`, so a title means the film, not its series.
    """
    return film_classes | _used_subclasses(graph, FILM_SERIES)


def is_film(graph: Graph, entity: URIRef, film_classes: frozenset[URIRef]) -> bool:
    """True if `entity` is an instance of film or one of its subclasses."""
    return any(c in film_classes for c in graph.objects(entity, INSTANCE_OF))

FUZZY_CUTOFF = 86

_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = _NON_WORD.sub(" ", text.casefold())
    return _SPACES.sub(" ", text).strip()


@dataclass
class EntityIndex:
    """Normalized label -> entity URIs, built once from the graph."""

    by_key: dict[str, list[URIRef]] = field(default_factory=dict)
    film_classes: frozenset[URIRef] = frozenset({FILM})
    _keys: list[str] | None = None

    def add(self, label: str, entity: URIRef) -> None:
        key = normalize(label)
        if not key:
            return
        keys = [key]
        if key.startswith("the "):
            keys.append(key[4:])
        for k in keys:
            bucket = self.by_key.setdefault(k, [])
            if entity not in bucket:
                bucket.append(entity)

    def candidates(self, text: str) -> list[URIRef]:
        """Exact-match candidates for `text` (with/without a leading 'the')."""
        key = normalize(text)
        found = list(self.by_key.get(key, []))
        if not found and not key.startswith("the "):
            found = list(self.by_key.get("the " + key, []))
        return found

    def has_exact(self, text: str) -> bool:
        return bool(self.candidates(text))

    def fuzzy_candidates(self, text: str) -> list[URIRef]:
        """Best fuzzy-matching candidates for `text` (empty if none close).

        All labels tied with the best score are kept ("Christopher Nolen" is
        as close to "Christopher Nolan" as to "Christopher Olsen"); the caller
        ranks them by how well they fit the question.
        """
        key = normalize(text)
        if len(key) < 4:
            return []
        if self._keys is None:
            self._keys = list(self.by_key)
        hits = process.extract(
            key, self._keys, scorer=fuzz.ratio, score_cutoff=FUZZY_CUTOFF, limit=10
        )
        if not hits and len(key) <= 10:
            hits = process.extract(key, self._keys, scorer=OSA.distance, score_cutoff=1, limit=10)
        best = hits[0][1] if hits else None
        return [e for label, score, _ in hits if score == best for e in self.by_key[label]]


# Properties whose objects are people credited on a film: director,
# screenwriter, cast, producer, composer, director of photography, editor,
# voice actor.
_CREDIT_PROPERTIES = ("P57", "P58", "P161", "P162", "P86", "P344", "P1040", "P725")


def build_film_entities(graph: Graph, movie_classes: frozenset[URIRef]) -> frozenset[URIRef]:
    """Every film (any movie class) and every person credited on one.

    Used to tell "a movie question we can't parse" ("who made Spirited
    Away?") from "not about movies" ("how do I bake bread?").
    """
    found: set[URIRef] = set()
    for cls in movie_classes:
        found.update(s for s in graph.subjects(INSTANCE_OF, cls) if isinstance(s, URIRef))
    for pid in _CREDIT_PROPERTIES:
        prop = URIRef("http://www.wikidata.org/prop/direct/" + pid)
        found.update(o for o in graph.objects(None, prop) if isinstance(o, URIRef))
    return frozenset(found)


def build_entity_index(
    graph: Graph, film_classes: frozenset[URIRef] | None = None
) -> EntityIndex:
    """One pass over the graph's `rdfs:label` triples for wd: entities."""
    index = EntityIndex(
        film_classes=film_classes if film_classes is not None else build_film_classes(graph)
    )
    for subject, label in graph.subject_objects(RDFS.label):
        if isinstance(subject, URIRef) and subject.startswith(WD_NS):
            index.add(str(label), subject)
    return index


def _participation(graph: Graph, entity: URIRef, props: set[URIRef]) -> int:
    """How many of `props` the entity takes part in (as subject or object)."""
    score = 0
    for prop in props:
        if next(graph.objects(entity, prop), None) is not None:
            score += 1
        elif next(graph.subjects(prop, entity), None) is not None:
            score += 1
    return score


def rank_candidates(
    graph: Graph,
    candidates: list[URIRef],
    hints: set[URIRef],
    film_classes: frozenset[URIRef] = frozenset({FILM}),
) -> list[URIRef]:
    """Order candidates: those fitting the question's relation first, then
    films (any kind, so the animated "Up" ranks like the live-action "Up!"),
    then the best-connected entity."""

    def key(entity: URIRef):
        film = is_film(graph, entity, film_classes)
        degree = sum(1 for _ in graph.predicate_objects(entity))
        return (_participation(graph, entity, hints), film, degree)

    return sorted(candidates, key=key, reverse=True)


def link_entity(
    mention: str, index: EntityIndex, graph: Graph, hints: set[URIRef] | None = None
) -> URIRef | None:
    """Link `mention` to the best entity, or None if nothing is close."""
    found = index.candidates(mention) or index.fuzzy_candidates(mention)
    if not found:
        return None
    return rank_candidates(graph, found, hints or set(), index.film_classes)[0]
