"""Genre phrases: recognise "comedies", "war films", "the genre documentary"...

Generic genre nouns used to link to the wrong entity: "comedy" fuzzy-matched
the concept entity `comedy` that no film points at, and "documentary" became
"mockumentary". Genres are a closed set in the graph (objects of `wdt:P136`
on films), so they are matched exactly, as whole phrases, before any other
mention handling.

Which entity a phrase means is decided by priority:
1. the exact label of a genre ending in " film" ("comedy film"),
2. forms derived from it ("comedy", "comedies", "comedy movies"),
3. any other genre's exact label ("black comedy", "Western").
So the bare word "comedy" means `comedy film` (the film genre), not the
separate, much smaller `comedy` entity, while the exact label always wins
over a derived form of the *same text* from a lower priority.

Queries include sub-genres (`P136/P279*`), so a "<x> film" genre is then
replaced by the broader genre "<x>" when it is a subclass of it: `comedy film`
is a subclass of `comedy`, and only `comedy` also covers "romantic comedy".
"""

import re
from collections import Counter

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS

from nlq.entities import SUBCLASS_OF, build_film_classes, is_film

P_GENRE = URIRef("http://www.wikidata.org/prop/direct/P136")

# Single words that are also ordinary words: only match with an explicit
# film/movie/genre noun or as an exact label, never as a bare word.
_AMBIGUOUS_BARE = frozenset(
    "family short silent teen buddy children child television music fiction "
    "anime manga program series".split()
)
_MIN_BARE_LENGTH = 4  # "war" alone is too short; "war film(s)" still matches

_PRIORITY_FILM_LABEL = 4
_PRIORITY_DERIVED = 3
_PRIORITY_OTHER_LABEL = 2


def _rank(priority: int, uses: int) -> tuple[bool, int]:
    """Which entity wins when several genres share the same words.

    An exact "<x> film" label always wins ("comedy films"). Otherwise the
    genre used by the most films wins: "romantic comedy" (811 films) must
    beat a rarely used "romantic comedy film", while "comedy" still means
    `comedy film` (2423 films) over the small plain `comedy` entity (158).
    """
    return (priority == _PRIORITY_FILM_LABEL, uses)


def _plural(word: str) -> str:
    if word.endswith("y") and len(word) > 2 and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word + "s"


def _flex(text: str) -> str:
    """Regex for `text` tolerating hyphens/multiple spaces between words."""
    return r"[\s\-]+".join(re.escape(part) for part in text.split())


def _norm(text: str) -> str:
    return re.sub(r"[\s\-]+", " ", text.lower()).strip()


def _broader(graph: Graph, genre: URIRef, base: str) -> URIRef:
    """The genre labelled `base` ("comedy") that `genre` ("comedy film") is a
    subclass of, or `genre` itself if there is none."""
    ancestors = set(graph.transitive_objects(genre, SUBCLASS_OF))
    for candidate in graph.subjects(RDFS.label, Literal(base)):
        if candidate != genre and candidate in ancestors:
            return candidate
    return genre


class GenreIndex:
    """Genre phrases found in text, mapped to genre entities."""

    def __init__(self, graph: Graph, film_classes: frozenset[URIRef] | None = None) -> None:
        self._film_classes = film_classes if film_classes is not None else build_film_classes(graph)
        self._entities: dict[str, tuple[int, int, URIRef]] = {}
        self.bare_words: frozenset[str] = frozenset()
        self._pattern: re.Pattern | None = None
        self._build(graph)

    def _add(self, surface: str, priority: int, uses: int, entity: URIRef) -> None:
        surface = _norm(surface)
        if len(surface) < 3 or surface.isdigit():
            return
        current = self._entities.get(surface)
        if current is None or _rank(priority, uses) > _rank(*current[:2]):
            self._entities[surface] = (priority, uses, entity)

    def _build(self, graph: Graph) -> None:
        film_uses: Counter = Counter()
        for subject, genre in graph.subject_objects(P_GENRE):
            if is_film(graph, subject, self._film_classes):
                film_uses[genre] += 1

        bare: set[str] = set()
        for genre, uses in film_uses.items():
            label = graph.value(genre, RDFS.label)
            if label is None:
                continue
            text = _norm(str(label))
            if text.endswith(" film"):
                base = text[: -len(" film")].strip()
                genre = _broader(graph, genre, str(label)[: -len(" film")].strip())
                self._add(text, _PRIORITY_FILM_LABEL, uses, genre)
                self._add(text + "s", _PRIORITY_FILM_LABEL, uses, genre)
                for noun in ("movie", "movies"):
                    self._add(f"{base} {noun}", _PRIORITY_DERIVED, uses, genre)
                self._add(f"{base} genre", _PRIORITY_DERIVED, uses, genre)
                if len(base) >= _MIN_BARE_LENGTH and base not in _AMBIGUOUS_BARE:
                    for form in (base, _plural(base)):
                        self._add(form, _PRIORITY_DERIVED, uses, genre)
                        bare.add(_norm(form))
            else:
                self._add(text, _PRIORITY_OTHER_LABEL, uses, genre)
                self._add(_plural(text), _PRIORITY_OTHER_LABEL, uses, genre)
                bare.add(text)
        self.bare_words = frozenset(bare & set(self._entities))

        if self._entities:
            alternatives = "|".join(
                _flex(s) for s in sorted(self._entities, key=len, reverse=True)
            )
            self._pattern = re.compile(
                r"(?<!\w)(?:(?:the\s+)?genre\s+(?:of\s+)?)?"
                rf"(?P<genre>{alternatives})"
                r"(?:\s+(?:films?|movies?|genre))?(?!\w)"
            )

    def scan(self, text: str) -> list[tuple[int, int, URIRef]]:
        """(start, end, genre entity) for each genre phrase in lowercase `text`."""
        if self._pattern is None:
            return []
        found = []
        for match in self._pattern.finditer(text):
            entry = self._entities.get(_norm(match.group("genre")))
            if entry is not None:
                found.append((match.start(), match.end(), entry[2]))
        return found
