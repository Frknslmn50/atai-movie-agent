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
INSTANCE_OF = URIRef("http://www.wikidata.org/prop/direct/P31")
DIRECTOR = URIRef("http://www.wikidata.org/prop/direct/P57")
# Many films are typed only as one of these instead of "film" (Q11424).
FILM_TYPES = {
    URIRef(WD_NS + q)
    for q in (
        "Q11424 Q202866 Q24862 Q506240 Q17517379 Q226730 Q20650540 Q61283808 "
        "Q1257444 Q31235 Q104840802 Q29168811 Q24869 Q93204"
    ).split()
}

FUZZY_CUTOFF = 86
# Fuzzy keys this close to the best score compete on the question's relation:
# "Christopher Nolen" is as close to "Christopher Olsen" as to "... Nolan".
FUZZY_MARGIN = 3.0
# Short titles fail FUZZY_CUTOFF with a single typo ("Pyscho" scores 83), so
# keys up to this length also accept one edit, a swap of two letters included.
SHORT_KEY = 10

_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, strip accents and punctuation ("&" reads "and"), collapse whitespace."""
    text = unicodedata.normalize("NFKD", str(text)).replace("&", " and ")
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = _NON_WORD.sub(" ", text.casefold())
    return _SPACES.sub(" ", text).strip()


@dataclass
class EntityIndex:
    """Normalized label -> entity URIs, built once from the graph."""

    by_key: dict[str, list[URIRef]] = field(default_factory=dict)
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

    def fuzzy_scored(self, text: str) -> list[tuple[URIRef, float]]:
        """(candidate, score) for every key within FUZZY_MARGIN of the best
        fuzzy match for `text`, best first (empty if none is close)."""
        key = normalize(text)
        if len(key) < 4:
            return []
        if self._keys is None:
            self._keys = list(self.by_key)
        hits = process.extract(
            key, self._keys, scorer=fuzz.ratio, score_cutoff=FUZZY_CUTOFF, limit=20
        )
        if hits:
            best = hits[0][1]
            return [
                (entity, score)
                for match, score, _ in hits
                if score >= best - FUZZY_MARGIN
                for entity in self.by_key[match]
            ]
        if len(key) > SHORT_KEY:
            return []
        one_edit = process.extract(key, self._keys, scorer=OSA.distance, score_cutoff=1, limit=20)
        return [
            (entity, FUZZY_CUTOFF - 1.0)
            for match, _, _ in one_edit
            for entity in self.by_key[match]
        ]

    def fuzzy_candidates(self, text: str) -> list[URIRef]:
        """Best fuzzy-matching candidates for `text` (empty if none close)."""
        return [entity for entity, _ in self.fuzzy_scored(text)]


def build_entity_index(graph: Graph) -> EntityIndex:
    """One pass over the graph's `rdfs:label` triples for wd: entities."""
    index = EntityIndex()
    for subject, label in graph.subject_objects(RDFS.label):
        if isinstance(subject, URIRef) and subject.startswith(WD_NS):
            index.add(str(label), subject)
    return index


def is_film(graph: Graph, entity: URIRef) -> bool:
    """A film of any kind (FILM_TYPES), or an untyped entity with a director.
    Not film series, TV series or albums."""
    kinds = set(graph.objects(entity, INSTANCE_OF))
    if kinds:
        return not FILM_TYPES.isdisjoint(kinds)
    return next(graph.objects(entity, DIRECTOR), None) is not None


# Relations read both ways ("the sequel to X" is X's follower): either
# direction fits equally.
_TWO_WAY = {
    URIRef("http://www.wikidata.org/prop/direct/P155"),
    URIRef("http://www.wikidata.org/prop/direct/P156"),
}


def _participation(graph: Graph, entity: URIRef, props: set[URIRef]) -> int:
    """How well the entity fits the question's relation: 2 per property it
    has itself (the film of "Which series is Toy Story part of?"), 1 per
    property pointing at it (the franchise "Toy Story"); 2 either way for
    sequels and prequels (the film "Toy Story", not its soundtrack album)."""
    score = 0
    for prop in props:
        if next(graph.objects(entity, prop), None) is not None:
            score += 2
        elif next(graph.subjects(prop, entity), None) is not None:
            score += 2 if prop in _TWO_WAY else 1
    return score


def _label_fit(graph: Graph, entity: URIRef, mention: str) -> int:
    """2: a label is exactly the mention ("Up", not "Up!"); 1: equal after
    normalizing; 0: matched only through a dropped leading "the"."""
    wanted, key = mention.strip().casefold(), normalize(mention)
    fit = 0
    for label in graph.objects(entity, RDFS.label):
        if str(label).strip().casefold() == wanted:
            return 2
        if normalize(label) == key:
            fit = 1
    return fit


def _degree(graph: Graph, entity: URIRef) -> int:
    return sum(1 for _ in graph.predicate_objects(entity))


def rank_candidates(
    graph: Graph, candidates: list[URIRef], hints: set[URIRef], mention: str | None = None
) -> list[URIRef]:
    """Order candidates: those fitting the question's relation first, then
    the closest label to `mention`, then films, then the best-connected."""

    def key(entity: URIRef):
        fit = _label_fit(graph, entity, mention) if mention else 0
        return (
            _participation(graph, entity, hints), fit, is_film(graph, entity), _degree(graph, entity)
        )

    return sorted(candidates, key=key, reverse=True)


def link_entity(
    mention: str, index: EntityIndex, graph: Graph, hints: set[URIRef] | None = None
) -> URIRef | None:
    """Link `mention` to the best entity, or None if nothing is close.

    Exact label matches win. Among near-equal fuzzy matches, the one that
    fits the question's relation wins, then the closer spelling.
    """
    hints = hints or set()
    exact = index.candidates(mention)
    if exact:
        return rank_candidates(graph, exact, hints, mention)[0]
    scored = index.fuzzy_scored(mention)
    if not scored:
        return None

    def key(item: tuple[URIRef, float]):
        entity, score = item
        return (
            _participation(graph, entity, hints), score, is_film(graph, entity), _degree(graph, entity)
        )

    return max(scored, key=key)[0]
