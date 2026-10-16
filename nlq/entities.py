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

WD_NS = "http://www.wikidata.org/entity/"
FILM = URIRef(WD_NS + "Q11424")
INSTANCE_OF = URIRef("http://www.wikidata.org/prop/direct/P31")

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
        """Best fuzzy-matching candidates for `text` (empty if none close)."""
        key = normalize(text)
        if len(key) < 4:
            return []
        if self._keys is None:
            self._keys = list(self.by_key)
        hit = process.extractOne(
            key, self._keys, scorer=fuzz.ratio, score_cutoff=FUZZY_CUTOFF
        )
        return list(self.by_key[hit[0]]) if hit else []


def build_entity_index(graph: Graph) -> EntityIndex:
    """One pass over the graph's `rdfs:label` triples for wd: entities."""
    index = EntityIndex()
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
    graph: Graph, candidates: list[URIRef], hints: set[URIRef]
) -> list[URIRef]:
    """Order candidates: those fitting the question's relation first, then
    films, then the best-connected entity."""

    def key(entity: URIRef):
        is_film = (entity, INSTANCE_OF, FILM) in graph
        degree = sum(1 for _ in graph.predicate_objects(entity))
        return (_participation(graph, entity, hints), is_film, degree)

    return sorted(candidates, key=key, reverse=True)


def link_entity(
    mention: str, index: EntityIndex, graph: Graph, hints: set[URIRef] | None = None
) -> URIRef | None:
    """Link `mention` to the best entity, or None if nothing is close."""
    found = index.candidates(mention) or index.fuzzy_candidates(mention)
    if not found:
        return None
    return rank_candidates(graph, found, hints or set())[0]
