"""The film catalogue the recommender works on (Stage 4).

Built once at startup from the knowledge graph and the rating files in the
dataset folder:

- every film (an instance of film or one of its subclasses) with a label;
- its *features*: ("director", Q...), ("genre", Q...), ("decade", 1990),
  ("award", Q...), ("tag", "atmospheric"), ... as an inverted index
  feature -> films, so a constraint is a set intersection (milliseconds,
  no SPARQL per turn);
- a ranking score from the user ratings ("many people rated it highly").

Genres include their super-genres (P279*), as in Stage 2 ("drama" covers
"crime drama"). An award feature means "won or was nominated for" it
(P166 or P1411): the course's example recommends films that "won or were
nominated for the Academy Award for Best Costume Design".
"""

from __future__ import annotations

import csv
import logging
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS

from nlq.entities import INSTANCE_OF, SUBCLASS_OF

logger = logging.getLogger(__name__)

WDT = "http://www.wikidata.org/prop/direct/"
WD = "http://www.wikidata.org/entity/"
DDIS_TAG = URIRef("http://ddis.ch/atai/tag")
DDIS_RATING = URIRef("http://ddis.ch/atai/rating")
P_DATE = URIRef(WDT + "P577")

# Relation -> feature kind. People first: they are the most telling features.
PROPERTY_KINDS: dict[URIRef, str] = {
    URIRef(WDT + pid): kind
    for pid, kind in (
        ("P57", "director"),
        ("P58", "writer"),
        ("P161", "cast"),
        ("P725", "voice"),  # a voice role is not "starring" (gold sets use cast members, P161)
        ("P162", "producer"),
        ("P86", "composer"),
        ("P344", "cinematographer"),
        ("P1040", "editor"),
        ("P2515", "costume"),
        ("P272", "company"),
        ("P495", "country"),
        ("P364", "language"),
        ("P179", "series"),
        ("P136", "genre"),
        ("P166", "award"),  # won ...
        ("P1411", "award"),  # ... or nominated for
    )
}
PERSON_KINDS = ("director", "writer", "cast", "voice", "producer", "composer", "cinematographer", "editor", "costume")

Feature = tuple[str, object]  # ("director", URIRef), ("decade", 1990), ("tag", "dark")

# Bayesian average for the ranking: a film rated 5.0 by two people should
# not beat one rated 4.6 by two hundred.
PRIOR_VOTES = 20
# Classes above every genre in the graph ("film" is a genre of almost every
# film there): never a genre a user means.
GENERIC_GENRES = frozenset({"film", "audiovisual work", "work of art", "narrative", "fiction", "creative work", "work"})


@dataclass
class Film:
    uri: URIRef
    label: str
    year: int | None = None
    rating: float | None = None  # mean user rating, 0-5 (item_ratings.csv)
    votes: int = 0  # how many user ratings (user_ratings.csv)
    score: float = 0.0  # ranking score (higher first)


class Catalog:
    """Films, their features and the inverted index feature -> films."""

    def __init__(self, graph: Graph | None = None) -> None:
        self.graph = graph
        self.films: dict[URIRef, Film] = {}
        self.features: dict[URIRef, frozenset[Feature]] = {}
        self.direct_genres: dict[URIRef, frozenset] = {}  # the film's own P136 values
        self.index: dict[Feature, set[URIRef]] = defaultdict(set)
        self._labels: dict[object, str] = {}

    # ---- building -------------------------------------------------------------

    def add_film(self, film: Film, features: Iterable[Feature], direct_genres: Iterable[object] = ()) -> None:
        feats = frozenset(features)
        self.films[film.uri] = film
        self.features[film.uri] = feats
        self.direct_genres[film.uri] = frozenset(direct_genres)
        for feature in feats:
            self.index[feature].add(film.uri)

    def set_label(self, value: object, label: str) -> None:
        self._labels[value] = label

    # ---- lookups --------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.films)

    def __contains__(self, uri: object) -> bool:
        return uri in self.films

    def df(self, feature: Feature) -> int:
        """How many films have `feature`."""
        return len(self.index.get(feature, ()))

    def idf(self, feature: Feature) -> float:
        """Rarer features say more: log(films / films with the feature)."""
        return math.log((len(self.films) + 1) / (self.df(feature) + 1))

    def films_with(self, feature: Feature) -> set[URIRef]:
        return self.index.get(feature, set())

    def label(self, value: object) -> str:
        """Readable name of a film, person, genre, country... or a decade."""
        if value in self.films:
            return self.films[value].label
        if value in self._labels:
            return self._labels[value]
        if isinstance(value, int):
            return f"{value}s"
        if isinstance(value, URIRef) and self.graph is not None:
            found = self.graph.value(value, RDFS.label)
            text = str(found) if found is not None else str(value).rsplit("/", 1)[-1]
            self._labels[value] = text
            return text
        return str(value)

    def roles(self, person: URIRef) -> Counter:
        """How many films a person is credited on, per role ("director": 20, "cast": 3)."""
        return Counter({kind: self.df((kind, person)) for kind in PERSON_KINDS if self.df((kind, person))})

    def rank(self, films: Iterable[URIRef], genres: Iterable[object] = ()) -> list[URIRef]:
        """Best first: ranking score, then more ratings, then the label (stable).

        With `genres` (asked for), films whose own genre is it ("comedy film"
        also for comedy) come first, then films whose own genre contains its
        name ("live-action/animated film" for animated, "comedy horror" for
        horror), then films that only reach it through a parent genre in the
        graph (a disaster film filed under horror).
        """
        genres = list(genres)
        words = [self.label(g).lower().removesuffix(" film").strip() for g in genres]

        def distance(film: URIRef) -> int:
            if not genres:
                return 0
            own = self.direct_genres.get(film, frozenset())
            if any(g in own for g in genres):
                return 0
            names = [self.label(d).lower().removesuffix(" film").strip() for d in own]
            if any(w and w == name for w in words for name in names):
                return 0
            return 1 if any(w and w in name for w in words for name in names) else 2

        return sorted(
            (f for f in films if f in self.films),
            key=lambda f: (distance(f), -self.films[f].score, -self.films[f].votes, self.films[f].label),
        )


# ---- building from the graph ---------------------------------------------------


def _year(value: object) -> int | None:
    match = re.match(r"^(\d{4})", str(value))
    return int(match.group(1)) if match else None


def _genre_closure(graph: Graph, genre: URIRef, cache: dict[URIRef, frozenset[URIRef]]) -> frozenset[URIRef]:
    """The genre and every genre above it ("crime drama" -> "drama", ...)."""
    if genre not in cache:
        cache[genre] = frozenset(
            g for g in graph.transitive_objects(genre, SUBCLASS_OF) if isinstance(g, URIRef)
        )
    return cache[genre]


def read_ratings(data_dir: str | None) -> tuple[dict[str, float], Counter]:
    """(mean rating per item, number of user ratings per item) from the CSVs; empty if missing."""
    means: dict[str, float] = {}
    votes: Counter = Counter()
    if not data_dir:
        return means, votes
    try:
        with open(os.path.join(data_dir, "item_ratings.csv"), encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    means[row["item_id"]] = float(row["rating"])
                except (KeyError, ValueError):
                    continue
    except OSError as error:
        logger.warning("No item ratings (%s); films are ranked without them.", error)
    try:
        with open(os.path.join(data_dir, "user_ratings.csv"), encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                item = row.get("item_id")
                if item:
                    votes[item] += 1
    except OSError as error:
        logger.warning("No user ratings (%s); films are ranked without vote counts.", error)
    return means, votes


def build_catalog(graph: Graph, film_classes: Iterable[URIRef], data_dir: str | None = None) -> Catalog:
    """Index every labelled film of `film_classes` (a few seconds on the full graph).

    Feature values without a label (unlabeled people, abstract genre
    classes) are left out: the bot could neither name them nor explain a
    recommendation with them.
    """
    catalog = Catalog(graph)
    films: set[URIRef] = set()
    for cls in film_classes:
        films.update(s for s in graph.subjects(INSTANCE_OF, cls) if isinstance(s, URIRef))

    means, votes = read_ratings(data_dir)
    known = [r for r in means.values()]
    prior = sum(known) / len(known) if known else 3.0
    genre_cache: dict[URIRef, frozenset[URIRef]] = {}
    labels: dict[URIRef, str | None] = {}

    def labelled(value: URIRef) -> bool:
        if value not in labels:
            found = graph.value(value, RDFS.label)
            labels[value] = str(found) if found is not None else None
            if found is not None:
                catalog.set_label(value, str(found))
        return labels[value] is not None

    for uri in films:
        label = graph.value(uri, RDFS.label)
        if label is None:
            continue  # unlabeled entities are never shown (forum, 19.10.)
        features: set[Feature] = set()
        direct: set[URIRef] = set()
        years: list[int] = []
        kg_rating = None
        for prop, value in graph.predicate_objects(uri):
            kind = PROPERTY_KINDS.get(prop)
            if kind is not None:
                if not isinstance(value, URIRef):
                    continue
                if kind == "genre":
                    if labelled(value):
                        direct.add(value)
                    features.update(
                        ("genre", g) for g in _genre_closure(graph, value, genre_cache)
                        if labelled(g) and labels[g].lower() not in GENERIC_GENRES
                    )
                elif labelled(value):
                    features.add((kind, value))
            elif prop == P_DATE:
                year = _year(value)
                if year:
                    years.append(year)
            elif prop == DDIS_TAG and isinstance(value, Literal):
                features.add(("tag", str(value).strip().lower().replace("_", " ")))
            elif prop == DDIS_RATING:
                try:
                    kg_rating = float(value)
                except (TypeError, ValueError):
                    pass
        year = min(years) if years else None
        if year is not None:
            features.add(("decade", year // 10 * 10))
        key = str(uri)
        rating = means.get(key)
        if rating is None and kg_rating is not None:
            rating = kg_rating / 2  # the graph's rating is out of 10, the CSV's out of 5
        n = votes.get(key, 0) if rating is not None else 0
        score = ((rating if rating is not None else prior - 1) * n + prior * PRIOR_VOTES) / (n + PRIOR_VOTES)
        if rating is None:
            score -= 1.0  # unrated films come after rated ones
        catalog.add_film(Film(uri, str(label), year, rating, n, score), features, direct)

    logger.info(
        "Recommender catalogue: %d films, %d features, %d with ratings.",
        len(catalog), len(catalog.index), sum(1 for f in catalog.films.values() if f.rating is not None),
    )
    return catalog
