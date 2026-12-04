"""Recommendation core: constraints over the catalogue, and what liked films share.

The course's gold answer sets are defined by knowledge-graph constraints
("any drama from the 90s", "any movie John Mollo worked on"), so a
recommendation is: find the constraints, take the films that meet all of
them, rank those by the user ratings. Nothing here generates text or titles.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from rdflib import URIRef

from recsys.catalog import Catalog, Feature

# How telling a shared feature of the liked films is, per kind. The same
# rarity counts more for a director than for an editor or a production
# company: "The Handmaiden" and "Decision to Leave" share an editor, a
# company and a director, and the director is the useful one.
KIND_WEIGHT = {
    "director": 1.0, "series": 0.9, "writer": 0.85, "cast": 0.8, "costume": 0.8, "voice": 0.6,
    "award": 0.7, "genre": 0.7, "composer": 0.6, "cinematographer": 0.6, "country": 0.6,
    "company": 0.5, "producer": 0.5, "decade": 0.5, "editor": 0.4, "language": 0.3, "tag": 0.3,
}
GENERIC_SHARE = 0.6  # a feature of more than 60% of all films never helps
PRIMARY_MAX_SHARE = 0.25  # the main feature must be fairly specific
MIN_CANDIDATES = 3  # a useful constraint leaves at least this many films
MAX_FEATURES = 2  # "2010s horror films", "dramas directed by Werner Herzog"
# A second feature narrows the main one down and must read naturally after
# it: "drama films directed by Werner Herzog", not "... with music by X".
SECONDARY_KINDS = {"genre", "decade", "award", "country", "series", "tag"}

Period = tuple[int, int]  # inclusive years


@dataclass(frozen=True)
class Constraint:
    """Films with any of `values` for `kind`; `label` is how to say it."""

    kind: str
    values: frozenset
    label: str

    @classmethod
    def of(cls, catalog: Catalog, feature: Feature) -> "Constraint":
        kind, value = feature
        return cls(kind, frozenset([value]), catalog.label(value))

    def films(self, catalog: Catalog) -> set[URIRef]:
        found: set[URIRef] = set()
        for value in self.values:
            found |= catalog.films_with((self.kind, value))
        return found


@dataclass
class Query:
    """What the user wants so far."""

    constraints: list[Constraint] = field(default_factory=list)
    negatives: list[Constraint] = field(default_factory=list)
    period: Period | None = None

    def is_empty(self) -> bool:
        return not (self.constraints or self.negatives or self.period)


def in_period(catalog: Catalog, film: URIRef, period: Period | None) -> bool:
    if period is None:
        return True
    year = catalog.films[film].year
    return year is not None and period[0] <= year <= period[1]


def matching(catalog: Catalog, query: Query, excluded: Iterable[URIRef] = ()) -> set[URIRef]:
    """Films meeting every constraint and the period, none of the negatives."""
    sets = sorted((c.films(catalog) for c in query.constraints), key=len)
    films = set(sets[0]) if sets else set(catalog.films)
    for other in sets[1:]:
        films &= other
    if query.period is not None:
        films = {f for f in films if in_period(catalog, f, query.period)}
    for negative in query.negatives:
        films -= negative.films(catalog)
    return films - set(excluded)


def rank_for(catalog: Catalog, query: Query, films: Iterable[URIRef]) -> list[URIRef]:
    """`films` best first, preferring films that are the asked genre themselves."""
    genres = [v for c in query.constraints if c.kind == "genre" for v in c.values]
    return catalog.rank(films, genres)


def recommend(catalog: Catalog, query: Query, excluded: Iterable[URIRef] = (), limit: int = 3) -> list[URIRef]:
    """The best `limit` films for `query` (ranked by the user ratings)."""
    return rank_for(catalog, query, matching(catalog, query, excluded))[:limit]


# ---- what liked films have in common ---------------------------------------------


def _weight(catalog: Catalog, feature: Feature) -> float:
    return KIND_WEIGHT.get(feature[0], 0.3) * catalog.idf(feature)


def common_features(catalog: Catalog, seeds: Sequence[URIRef], excluded: Iterable[URIRef] = ()) -> list[Feature]:
    """The 1-2 features that best describe what the liked films share.

    The main feature is the most telling one (rarity x kind weight), scaled
    down a little when it leaves fewer than MIN_CANDIDATES other films: Martin
    McDonagh, who directed only two films besides "In Bruges" and "Three
    Billboards", still beats an actor credited on 21 films. A second feature
    is added only if it narrows those films down and keeps enough of them
    ("Werner Herzog" + "drama", "horror" + "2010s"). At most one feature per
    kind, so "horror film" and its parent "horror fiction" never both appear.
    """
    seeds = [s for s in seeds if s in catalog]
    if not seeds:
        return []
    n_films = len(catalog)
    need = len(seeds) if len(seeds) <= 3 else math.ceil(len(seeds) * 2 / 3)
    counts = Counter(f for s in seeds for f in catalog.features[s])
    shared = [
        f for f, c in counts.items()
        if c >= need and catalog.df(f) <= GENERIC_SHARE * n_films and catalog.df(f) > len(seeds) - 1
    ]
    ranked = sorted(shared, key=lambda f: (-_weight(catalog, f), catalog.df(f), str(f[1])))
    pool = set(catalog.films) - set(seeds) - set(excluded)

    best: tuple[float, Feature, set[URIRef]] | None = None
    for feature in ranked:
        if catalog.df(feature) > PRIMARY_MAX_SHARE * n_films:
            continue
        hits = pool & catalog.films_with(feature)
        if not hits:
            continue
        value = _weight(catalog, feature) * min(1.0, (len(hits) + 1) / (MIN_CANDIDATES + 1))
        if best is None or value > best[0]:
            best = (value, feature, hits)
    if best is None:
        return []
    chosen: list[Feature] = [best[1]]
    candidates: set[URIRef] = best[2]
    # One liked film "shares" all of its own awards and tags with itself;
    # those only tell something when several films have them.
    secondary = SECONDARY_KINDS if len(seeds) > 1 else SECONDARY_KINDS - {"award", "tag"}
    for feature in ranked:
        if len(chosen) >= MAX_FEATURES:
            break
        if feature[0] not in secondary or feature in chosen or any(feature[0] == c[0] for c in chosen):
            continue
        hits = candidates & catalog.films_with(feature)
        if MIN_CANDIDATES <= len(hits) < len(candidates):
            chosen.append(feature)
            candidates = hits
    return chosen


def query_from_features(catalog: Catalog, features: Sequence[Feature]) -> Query:
    """Turn shared features into a query (a decade becomes a period)."""
    query = Query()
    for kind, value in features:
        if kind == "decade":
            query.period = (int(value), int(value) + 9)
        else:
            query.constraints.append(Constraint.of(catalog, (kind, value)))
    return query


# ---- choosing between films with the same title ------------------------------------


def disambiguate(catalog: Catalog, mentions: Sequence[Sequence[URIRef]]) -> list[URIRef]:
    """One film per mentioned title.

    Titles are often shared ("Marie Antoinette" 1938 and 2006). Among the
    candidates of a title, the film that shares the most telling features
    with the other titles' candidates wins: the 2006 film shares Milena
    Canonero's costumes with "Barry Lyndon"; "Star Wars" next to "Gandhi"
    means Episode IV (costumes by John Mollo). Without such evidence, the
    film the graph says most about wins ("Heat" alone is the 1995 film with
    its cast and crew, not the 1987 one with a third of the credits; the
    rating counts of the dataset, 28 against 31, don't tell them apart),
    then the film more people rated.
    """
    n_films = len(catalog)
    chosen: list[URIRef] = []
    for i, candidates in enumerate(mentions):
        candidates = [c for c in candidates if c in catalog]
        if not candidates:
            continue
        if len(candidates) == 1:
            chosen.append(candidates[0])
            continue
        others = Counter(
            f for j, other in enumerate(mentions) if j != i for film in set(other) if film in catalog
            for f in catalog.features[film]
        )

        def evidence(film: URIRef) -> float:
            return sum(
                _weight(catalog, f) for f in catalog.features[film]
                if f in others and catalog.df(f) <= PRIMARY_MAX_SHARE * n_films
            )

        chosen.append(max(
            candidates,
            key=lambda f: (evidence(f), len(catalog.features[f]), catalog.films[f].votes, -len(catalog.films[f].label)),
        ))
    return list(dict.fromkeys(chosen))


# ---- when the user has seen everything -----------------------------------------------


def frequent_collaborator(catalog: Catalog, films: Iterable[URIRef], kind: str, skip: Iterable[object] = ()) -> tuple[URIRef, int] | None:
    """The person of `kind` (e.g. cast) credited on most of `films`, if on at least two."""
    skip = set(skip)
    counts = Counter(
        value for film in films for k, value in catalog.features.get(film, ()) if k == kind and value not in skip
    )
    if not counts:
        return None
    value, count = max(counts.items(), key=lambda vc: (vc[1], catalog.df((kind, vc[0])), str(vc[0])))
    return (value, count) if count >= 2 else None


def most_common(catalog: Catalog, films: Sequence[URIRef], kinds: Sequence[str], skip: Iterable[Constraint] = ()) -> Constraint | None:
    """A value shared by many of `films` that would make a good suggestion
    ("How about something produced by Walt Disney Pictures?")."""
    used = {(c.kind, v) for c in skip for v in c.values}
    counts = Counter(
        f for film in films for f in catalog.features.get(film, ()) if f[0] in kinds and f not in used
    )
    if not counts:
        return None
    feature, count = max(counts.items(), key=lambda fc: (fc[1], str(fc[0][1])))
    if count < max(2, len(films) // 5):
        return None
    return Constraint.of(catalog, feature)
