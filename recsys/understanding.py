"""Read a recommendation-dialogue message: what it names and what the user does.

Everything a message names is looked up in the catalogue, so only films,
people, genres... that exist in the knowledge graph can enter the dialogue
state (an LLM asked to extract them invented film titles in our tests).

    films      titles (exact, a title's start "Star Wars", or a typo "Ghandi")
    people     with a role from the wording ("directed by", "starring") or
               from the graph (Tim Burton mostly directs, Helena Bonham Carter acts)
    genres     "drama", "horror films", "cartoon" -> animated film
    period     "90s", "after 2000", "newer", "older"
    studios    "Disney" -> every production company called Disney ...
    countries  "Korean" -> South Korea
    moods      "dark", "atmospheric", "feel-good" -> the users' tags
    negatives  "no horror", "not with Tom Cruise"
    act        what the user does: yes / no / any / seen / dislike / drop / more
               (rules only; the dialogue asks the LLM when these say nothing)
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process
from rapidfuzz.distance import OSA
from rdflib import URIRef

import recsys
from nlq.entities import normalize
from nlq.genres import _AMBIGUOUS_BARE
from nlq.relations import Lexicon
from recsys.catalog import PERSON_KINDS, Catalog
from recsys.recommender import Constraint, Period, disambiguate

MAX_TITLE_WORDS = 12
FUZZY_CUTOFF = 88
_WORD = re.compile(r"[^\W_]+")

# Words that never make a one-word title or name on their own ("I", "Recommend", "Something").
COMMON_WORDS = frozenset(
    """
    i me my we you your he she him her it they them this that these those there here a an the and or but
    if so to of in on at by for with from about as is are was were be been am do does did have has had
    not no yes yeah ok okay sure please thanks thank hi hello hey can could would should will shall may
    might must what which who whom when where why how all any some more most other another else such
    only also very really just maybe actually recommend suggest suggestion movie movies film films watch
    watched seen like liked love loved enjoy enjoyed want something anything nothing one ones good great
    best new old older newer recent classic short long time night today tonight evening weekend s
    lately again still both either neither each every much many few lot lots then than too well
    give show tell find let help need looking look know think make get go see try mind prefer
    given since because considering knowing assuming although
    """.split()
)
# Dropped from the front of a capitalised run before looking it up ("Can", "Recommend", "I").
_LEAD_WORDS = COMMON_WORDS - {"the", "a", "an"}
# Common words that are also film titles; read as one only at the end of a list of films.
_SHORT_TITLE_WORDS = frozenset({"her", "it", "us", "she", "he"})

_LIKE = re.compile(r"\b(?:i\s+(?:really\s+|also\s+)?(?:like|liked|love|loved|enjoy|enjoyed|adore|adored)|fan\s+of|favou?rites?)\b")
_ASK = re.compile(
    r"\b(?:recommend\w*|suggest\w*|what\s+(?:else\s+)?(?:should|could|can|would)\s+i\s+watch|something\s+to\s+watch|"
    r"what\s+else|similar|anything\s+like|movies?\s+like|films?\s+like|what\s+other|"
    r"i\s+(?:want|would\s+like|'d\s+like|wanna)\s+to\s+(?:watch|see)|in\s+the\s+mood\s+for|"
    r"looking\s+for\s+(?:a\s+|some\s+)?(?:good\s+)?(?:movies?|films?)|"
    r"(?:give|show|find|tell)\s+me\s+(?:some|a\s+few|a|an)?\s*(?:\w+\s+){0,4}(?:movies?|films?)|"
    r"^\s*any\s+good\s+(?:\w+\s+){0,4}(?:movies?|films?|thrillers?|comedies|dramas?|westerns?|documentaries))\b"
)
_WATCHED_OR_LIKED = re.compile(r"\b(?:watched|saw|seen|liked|loved|enjoyed|like|love|enjoy)\b")
_ACTS = [  # first match wins
    ("more", re.compile(
        r"(?:\b(?:any|some)?\s*(?:other|more|another|else|different)\s+(?:suggestions?|recommendations?|options?|ones?|"
        r"movies?|films?|ideas?|titles?)\b|^\s*(?:anything|something|what)\s+else\b|^\s*more\b|\bmore\s+please\b|"
        r"\bshow\s+me\s+more\b)")),
    ("seen", re.compile(
        r"\b(?:already\s+(?:watched|seen|saw)|i'?ve\s+(?:already\s+)?(?:seen|watched)|i\s+have\s+(?:already\s+)?(?:seen|watched)|"
        r"(?:seen|watched)\s+(?:it|them|all|those|that|both|these)\b)")),
    ("dislike", re.compile(
        r"\b(?:didn'?t\s+(?:like|enjoy)|did\s+not\s+(?:like|enjoy)|hated|disliked|not\s+a\s+fan\s+of\s+(?:it|that|them)|"
        r"(?:it|that|they)\s+(?:was|were)\s+(?:boring|bad|terrible|awful))\b")),
    ("drop", re.compile(
        r"\b(?:even\s+if|even\s+though|doesn'?t\s+(?:have|need)\s+to|does\s+not\s+(?:have|need)\s+to|not\s+necessarily|"
        r"no\s+need\s+(?:for|to)|regardless\s+of|don'?t\s+care\s+(?:about|if)|do\s+not\s+care\s+(?:about|if)|forget\s+(?:about\s+)?the)\b")),
    ("any", re.compile(
        r"\b(?:i\s+(?:do\s+not|don'?t)\s+mind|doesn'?t\s+matter|does\s+not\s+matter|no\s+preference|whatever|"
        r"anything\s+(?:is\s+fine|works|goes)|either\s+(?:one|is\s+fine|works|way)|both\s+(?:are\s+fine|work)|"
        r"i\s+don'?t\s+care|surprise\s+me|not\s+important)\b")),
    ("no", re.compile(
        r"^\s*(?:no|nope|nah|not\s+really|not\s+at\s+all|not\s+so\s+much|i\s+don'?t\s+think\s+so|no\s+thanks|not\s+a\s+fan|"
        r"i\s+(?:do\s+not|don'?t)(?:\s+(?:like|love)\s+(?:her|him|them|it|that))?)\b")),
    # Gratitude is not an answer: "thanks!" after a factual answer must not
    # say yes to a question the bot asked before it.
    ("thanks", re.compile(r"^\s*(?:thanks?|thank\s+you|thx|ty|cheers|many\s+thanks)\b")),
    ("yes", re.compile(
        r"^\s*(?:yes|yeah|yep|yup|sure|ok(?:ay)?|sounds\s+(?:good|great)|great|perfect|absolutely|definitely|of\s+course|"
        r"why\s+not|i\s+do|i\s+love\s+(?:her|him|them|it)|love\s+(?:her|him)|nice|cool|awesome|"
        r"(?:she|he)'?s\s+(?:good|great|amazing|fine)|(?:she|he)\s+is\s+(?:good|great|amazing|fine)|that\s+works)\b")),
]

_NEGATION = re.compile(
    r"\b(?:not|no|without|except|nothing|never|don'?t\s+(?:like|want|love)|do\s+not\s+(?:like|want|love)|"
    r"didn'?t\s+like|hate|dislike|avoid|anything\s+but)\b(?:\W+\w+){0,2}\W*$"
)
_LENGTH = re.compile(
    r"\b(?:\d+\s*(?:min(?:ute)?s?|hours?|h)\b|length|runtime|running\s+time|duration|long\s+movies?|"
    r"short(?!\s+(?:films?|movies?|stor(?:y|ies)))\b)"
)
_PERIOD_WORDS: list[tuple[re.Pattern, Period]] = [
    (re.compile(r"\b(?:newer|more\s+recent|recent|modern|new\s+(?:ones|movies|films))\b"), (2000, 2100)),
    (re.compile(r"\b(?:older|old\s+(?:ones|movies|films)|classics?|vintage)\b"), (1800, 1999)),
]
_DECADE_WORDS = {
    "twenties": 1920, "thirties": 1930, "forties": 1940, "fifties": 1950, "sixties": 1960,
    "seventies": 1970, "eighties": 1980, "nineties": 1990,
}
GENRE_SYNONYMS = {
    "cartoon": "animated film", "cartoons": "animated film", "animation": "animated film",
    "animated": "animated film", "animated movie": "animated film", "animated movies": "animated film",
    "scary": "horror film", "scary movies": "horror film", "sci-fi": "science fiction film",
    "sci fi": "science fiction film", "scifi": "science fiction film", "romcom": "romantic comedy",
    "rom-com": "romantic comedy", "rom com": "romantic comedy", "romcoms": "romantic comedy",
    "superhero": "superhero film", "superhero movies": "superhero film", "funny": "comedy",
}
MOOD_TAGS = {
    "dark": "dark", "atmospheric": "atmospheric", "suspenseful": "suspenseful", "tense": "suspenseful",
    "romantic": "romantic", "feel good": "feel-good", "feel-good": "feel-good", "uplifting": "inspiring",
    "inspiring": "inspiring", "inspirational": "inspiring", "thought provoking": "thought-provoking",
    "thought-provoking": "thought-provoking", "clever": "clever", "smart": "clever", "whimsical": "whimsical",
    "cute": "cute", "sad": "depressing", "depressing": "depressing", "bleak": "bleak", "haunting": "haunting",
    "creepy": "haunting", "violent": "violence", "absurd": "absurd", "philosophical": "philosophical",
    "psychological": "psychological", "plot twist": "plot twist", "twist": "plot twist", "twists": "plot twist",
    "sentimental": "sentimental", "satirical": "satire", "cult": "cult", "trippy": "psychedelic",
    "gothic": "gothic",
}
STUDIOS = (
    "disney", "pixar", "dreamworks", "ghibli", "marvel", "lucasfilm", "warner", "paramount", "universal",
    "miramax", "a24", "amblin", "aardman", "illumination", "blumhouse", "lionsgate", "columbia", "netflix",
)
DEMONYMS = {
    "korean": "South Korea", "south korean": "South Korea", "japanese": "Japan", "french": "France",
    "italian": "Italy", "german": "Germany", "spanish": "Spain", "indian": "India", "british": "United Kingdom",
    "american": "United States", "mexican": "Mexico", "swedish": "Sweden", "danish": "Denmark",
    "russian": "Russia", "soviet": "Soviet Union", "iranian": "Iran", "turkish": "Turkey",
    "brazilian": "Brazil", "canadian": "Canada", "australian": "Australia", "taiwanese": "Taiwan",
    "polish": "Poland", "irish": "Ireland", "norwegian": "Norway", "finnish": "Finland", "dutch": "Netherlands",
    "belgian": "Belgium", "argentinian": "Argentina", "greek": "Greece", "hungarian": "Hungary",
    "czech": "Czech Republic", "thai": "Thailand", "hong kong": "Hong Kong", "chinese": "People's Republic of China",
    "new zealand": "New Zealand", "israeli": "Israel", "egyptian": "Egypt", "nigerian": "Nigeria",
}
_ROLE_CUES = [
    (re.compile(r"\b(?:directed\s+by|director|directors)\s*$"), "director"),
    (re.compile(r"\b(?:written\s+by|writer|screenwriter)\s*$"), "writer"),
    (re.compile(r"\b(?:starring|stars|actor|actress|featuring|with)\s*$"), "cast"),
    (re.compile(r"\b(?:music\s+by|composed\s+by|composer|score\s+by)\s*$"), "composer"),
    (re.compile(r"\b(?:costumes?\s+(?:designed\s+)?by|costume\s+designer)\s*$"), "costume"),
    (re.compile(r"\b(?:produced\s+by|producer)\s*$"), "producer"),
    (re.compile(r"\bby\s*$"), "director"),
]
NAME_KINDS = PERSON_KINDS + ("company", "country", "series")
GENRE_MIN_FILMS = 3  # rarer "genres" are mostly odd labels that clash with everyday words


@dataclass
class Understood:
    """What one message says, already linked to the catalogue."""

    films: list[URIRef] = field(default_factory=list)
    negative_films: list[URIRef] = field(default_factory=list)
    constraints: list[Constraint] = field(default_factory=list)
    negatives: list[Constraint] = field(default_factory=list)
    period: Period | None = None
    unsupported: list[str] = field(default_factory=list)  # "length": the graph has no running times
    unknown: list[str] = field(default_factory=list)  # names after "directed by"/"with" not in the graph
    act: str | None = None
    asks: bool = False  # asks for recommendations
    likes: bool = False  # "I like / enjoyed ..."
    pronoun: bool = False  # "she", "him", "them": refers to what the bot just said

    def has_preferences(self) -> bool:
        return bool(self.constraints or self.negatives or self.period)


def _plural(word: str) -> str:
    if word.endswith("y") and len(word) > 2 and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word if word.endswith("s") else word + "s"


class Reader:
    """Links the words of a message to the catalogue (indexes built once)."""

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        self._years = Lexicon()  # year and decade phrases only (no graph needed)
        self.titles: dict[str, list[URIRef]] = {}
        for uri, film in catalog.films.items():
            key = normalize(film.label)
            if not key:
                continue
            for k in {key, key[4:] if key.startswith("the ") else key}:
                self.titles.setdefault(k, []).append(uri)
        self._title_keys = sorted(self.titles)
        self.names: dict[str, list[tuple[str, object]]] = {}
        self.genres: dict[str, tuple[int, object]] = {}
        self.tags: set[str] = set()
        self.studios: dict[str, set[object]] = {s: set() for s in STUDIOS}
        for kind, value in catalog.index:
            if kind in NAME_KINDS:
                key = normalize(catalog.label(value))
                if not key:
                    continue
                self.names.setdefault(key, []).append((kind, value))
                if kind == "company":
                    words = set(key.split())
                    for studio in STUDIOS:
                        if studio in words:
                            self.studios[studio].add(value)
            elif kind == "genre":
                self._add_genre(value)
            elif kind == "tag":
                self.tags.add(value)
        self._name_keys = [k for k in self.names if len(k.split()) >= 2]
        for form, label in GENRE_SYNONYMS.items():
            entry = self.genres.get(label)
            if entry is not None:
                self.genres[form] = (10**9, entry[1])
        forms = sorted(self.genres, key=len, reverse=True)
        self._genre_pattern = (
            re.compile(r"(?<![\w-])(" + "|".join(re.escape(f).replace(r"\ ", r"[\s-]+") for f in forms) + r")(?![\w-])")
            if forms else None
        )
        moods = sorted((m for m, tag in MOOD_TAGS.items() if tag in self.tags), key=len, reverse=True)
        self._mood_pattern = re.compile(r"\b(" + "|".join(re.escape(m) for m in moods) + r")\b") if moods else None
        demonyms = sorted(DEMONYMS, key=len, reverse=True)
        self._demonym_pattern = re.compile(r"\b(" + "|".join(re.escape(d) for d in demonyms) + r")\b")
        studios = [s for s, values in self.studios.items() if values]
        self._studio_pattern = re.compile(r"\b(" + "|".join(studios) + r")\b") if studios else None

    # ---- index helpers ------------------------------------------------------------

    def _add_genre(self, value: object) -> None:
        df = self.catalog.df(("genre", value))
        if df < GENRE_MIN_FILMS:
            return
        label = self.catalog.label(value).lower()
        forms = {label, label + "s"}
        if label.endswith(" film"):
            base = label[: -len(" film")].strip()
            forms |= {base + " films", base + " movies", base + " movie", base + " genre"}
            if len(base) >= 4 and base not in _AMBIGUOUS_BARE:
                forms |= {base, _plural(base)}
        else:
            forms |= {label + " films", label + " movies", _plural(label)}
        for form in forms:
            current = self.genres.get(form)
            if current is None or df > current[0]:
                self.genres[form] = (df, value)

    def titles_starting(self, key: str) -> list[URIRef]:
        """Films whose title starts with `key` + a word break ("star wars" -> "Star Wars: Episode IV...")."""
        found: list[URIRef] = []
        start = bisect.bisect_left(self._title_keys, key + " ")
        for title in self._title_keys[start:]:
            if not title.startswith(key + " "):
                break
            found.extend(self.titles[title])
        return found

    def _fuzzy(self, key: str, keys: list[str]) -> str | None:
        """The closest key: a high similarity, or 1-2 edits for short ones ("ghandi" -> "gandhi").

        Ties go to the more similar spelling, then to the better-known film:
        "ghandi" is two edits from both "gandhi" and "chandni".
        """
        if len(key) < 5:
            return None

        def known(candidate: str) -> int:
            return max((self.catalog.films[f].votes for f in self.titles.get(candidate, [])), default=0)

        hits = process.extract(key, keys, scorer=fuzz.ratio, score_cutoff=FUZZY_CUTOFF, limit=5)
        if hits:
            return max(hits, key=lambda h: (h[1], known(h[0])))[0]
        if len(key) > 12:
            return None
        edits = 1 if len(key) < 6 else 2
        hits = [
            h for h in process.extract(key, keys, scorer=OSA.distance, score_cutoff=edits, limit=10)
            if len(h[0].split()) == len(key.split())  # a typo changes letters, not the number of words
        ]
        if not hits:
            return None
        return min(hits, key=lambda h: (h[1], -fuzz.ratio(key, h[0]), -known(h[0])))[0]

    def main_role(self, person: object) -> str:
        """What a person is known for: directing if they direct a fair share, else their most frequent role."""
        roles = self.catalog.roles(person)
        if not roles:
            return "cast"
        if roles.get("director", 0) >= max(2, roles.get("cast", 0) / 2):
            return "director"
        return roles.most_common(1)[0][0]

    # ---- reading ------------------------------------------------------------------

    def read(self, text: str) -> Understood:
        return _Reading(self, text).run()


class _Reading:
    """One pass over one message (keeps the spans already used)."""

    def __init__(self, reader: Reader, text: str) -> None:
        self.r = reader
        self.catalog = reader.catalog
        self.text = text
        self.low = text.lower()
        self.words = list(_WORD.finditer(text))
        self.taken: list[tuple[int, int]] = []
        self.mentions: list[tuple[int, list[URIRef]]] = []
        self.u = Understood()

    def free(self, start: int, end: int) -> bool:
        return all(end <= s or start >= e for s, e in self.taken)

    def negated(self, start: int) -> bool:
        return bool(_NEGATION.search(self.low[:start]))

    def add(self, constraint: Constraint, start: int, end: int) -> None:
        target = self.u.negatives if self.negated(start) else self.u.constraints
        if all((c.kind, c.values) != (constraint.kind, constraint.values) for c in target):
            target.append(constraint)
        self.taken.append((start, end))

    def run(self) -> Understood:
        u, low = self.u, self.low
        u.asks = recsys.is_recommendation_request(self.text) or bool(_ASK.search(low))
        u.likes = bool(_LIKE.search(low))
        u.pronoun = bool(re.search(r"\b(?:she|he|her|him|them|they|those|these|it)\b", low))
        if _LENGTH.search(low):
            u.unsupported.append("length")

        self._quoted_titles()
        self._names(min_words=2, capitalised_only=True)  # "The Witch", "Tim Burton" before genre words
        self._period()
        self._genres()
        self._studios_countries_moods()
        self._names(min_words=1, capitalised_only=False)
        self._title_starts_and_typos()
        self._short_titles()

        self.mentions.sort(key=lambda m: m[0])
        positive = [films for start, films in self.mentions if not self.negated(start)]
        negative = [films for start, films in self.mentions if self.negated(start)]
        u.films = disambiguate(self.catalog, positive)
        u.negative_films = disambiguate(self.catalog, negative)
        for name, pattern in _ACTS:
            if pattern.search(low):
                u.act = name
                break
        return u

    # ---- the steps ------------------------------------------------------------------

    def _quoted_titles(self) -> None:
        for m in re.finditer(r"[\"“”]([^\"“”]{2,80})[\"“”]|(?<!\w)'([^']{2,80})'(?!\w)", self.text):
            key = normalize(m.group(1) or m.group(2))
            films = self.r.titles.get(key) or self.r.titles_starting(key)
            if not films:
                fuzzy = self.r._fuzzy(key, self.r._title_keys)
                films = self.r.titles.get(fuzzy, []) if fuzzy else []
            if films and self.free(*m.span()):
                self.mentions.append((m.start(), films))
                self.taken.append(m.span())

    def _period(self) -> None:
        periods: list[Period] = []
        for span in self.r._years.scan(self.low):
            if span.kind != "year" or not self.free(span.start, span.end):
                continue
            lo, hi = 1800, 2100
            for op, year in span.payload:
                if op == ">=":
                    lo = max(lo, year)
                elif op == ">":
                    lo = max(lo, year + 1)
                elif op == "<":
                    hi = min(hi, year - 1)
                elif op == "<=":
                    hi = min(hi, year)
                else:
                    lo, hi = max(lo, year), min(hi, year)
            periods.append((lo, hi))
            self.taken.append((span.start, span.end))
        for word, decade in _DECADE_WORDS.items():
            for m in re.finditer(rf"\b{word}\b", self.low):
                periods.append((decade, decade + 9))
                self.taken.append(m.span())
        if not periods:
            for pattern, period in _PERIOD_WORDS:
                m = pattern.search(self.low)
                if m and self.free(*m.span()):
                    periods.append(period)
                    self.taken.append(m.span())
        if periods:
            lo, hi = max(p[0] for p in periods), min(p[1] for p in periods)
            self.u.period = (lo, hi) if lo <= hi else periods[-1]

    def _genres(self) -> None:
        if self.r._genre_pattern is None:
            return
        for m in self.r._genre_pattern.finditer(self.low):
            if not self.free(*m.span()):
                continue
            form = m.group(1)
            entry = self.r.genres.get(re.sub(r"[\s-]+", " ", form)) or self.r.genres.get(form)
            if entry is not None:
                value = entry[1]
                self.add(Constraint("genre", frozenset([value]), self.catalog.label(value)), *m.span())

    def _studios_countries_moods(self) -> None:
        r = self.r
        if r._studio_pattern is not None:
            for m in r._studio_pattern.finditer(self.low):
                if self.free(*m.span()):
                    name = "A24" if m.group(1) == "a24" else m.group(1).title()
                    self.add(Constraint("company", frozenset(r.studios[m.group(1)]), name), *m.span())
        for m in r._demonym_pattern.finditer(self.low):
            if not self.free(*m.span()):
                continue
            countries = [v for k, v in r.names.get(normalize(DEMONYMS[m.group(1)]), []) if k == "country"]
            if countries:
                self.add(Constraint("country", frozenset(countries[:1]), self.catalog.label(countries[0])), *m.span())
        if r._mood_pattern is not None:
            for m in r._mood_pattern.finditer(self.low):
                if self.free(*m.span()):
                    tag = MOOD_TAGS[m.group(1)]
                    self.add(Constraint("tag", frozenset([tag]), tag), *m.span())

    def _names(self, min_words: int, capitalised_only: bool) -> None:
        """Exact titles and names, longest word runs first."""
        words = self.words
        for size in range(min(MAX_TITLE_WORDS, len(words)), min_words - 1, -1):
            for i in range(len(words) - size + 1):
                run = words[i : i + size]
                start, end = run[0].start(), run[-1].end()
                if not self.free(start, end):
                    continue
                lowered = [w.group().lower() for w in run]
                if all(w in COMMON_WORDS for w in lowered):
                    continue
                capital = any(w.group()[0].isupper() for w in run if w.group().lower() not in COMMON_WORDS)
                if capitalised_only and not capital:
                    continue
                if size == 1 and (not capital or len(lowered[0]) < 3 or lowered[0] in COMMON_WORDS):
                    continue
                key = normalize(" ".join(w.group() for w in run))
                films = self.r.titles.get(key, [])
                names = self.r.names.get(key, [])
                after = self.low[end:]
                person_cue = self.r_role_before(start) is not None or bool(re.match(r"\s*(?:'s\b|movies|films)", after))
                if names and (person_cue or not films):
                    if not self._series_as_films(names, key, start, end):
                        self._add_name(names, start, end)
                elif films:
                    self.mentions.append((start, films))
                    self.taken.append((start, end))

    def _series_as_films(self, names: list[tuple[str, object]], key: str, start: int, end: int) -> bool:
        """"I watched Star Wars": a series name the user watched or liked means its films."""
        series = [v for k, v in names if k == "series"]
        if not series or any(k in PERSON_KINDS for k, _ in names) or not _WATCHED_OR_LIKED.search(self.low):
            return False
        films = self.r.titles_starting(key) or sorted(
            {f for v in series for f in self.catalog.films_with(("series", v))}, key=str
        )
        if not films:
            return False
        self.mentions.append((start, films))
        self.taken.append((start, end))
        return True

    def r_role_before(self, start: int) -> str | None:
        before = self.low[:start]
        for pattern, role in _ROLE_CUES:
            if pattern.search(before):
                return role
        return None

    def _add_name(self, names: list[tuple[str, object]], start: int, end: int) -> None:
        """A studio, a country, a film series or a person (with a role)."""
        companies = [v for k, v in names if k == "company"]
        if companies:  # "Studio Ghibli" is also credited as a producer: it is a studio
            self.add(Constraint("company", frozenset(companies), self.catalog.label(companies[0])), start, end)
            return
        people = [v for k, v in names if k in PERSON_KINDS]
        if people:
            person = max(set(people), key=lambda v: (sum(self.catalog.roles(v).values()), str(v)))
            role = self.r_role_before(start)
            if role is None or self.catalog.df((role, person)) == 0:
                role = self.r.main_role(person)
            self.add(Constraint(role, frozenset([person]), self.catalog.label(person)), start, end)
            return
        kind, value = names[0]
        self.add(Constraint(kind, frozenset([value]), self.catalog.label(value)), start, end)

    def _title_starts_and_typos(self) -> None:
        """Capitalised runs nothing matched: a title's start or a typo ("Star Wars", "Ghandi").

        A run joined by "and" ("Star Wars and Ghandi") is tried whole first,
        then part by part.
        """
        for run in _capitalised_runs(self.words):
            if not self._lookup_run(run):
                for part in _split_run(run):
                    self._lookup_run(part)

    def _short_titles(self) -> None:
        """Very short titles as items of a list of films: "The Fountain, The Wrestler, and Pi".

        A two- or three-letter word is too often just a word ("Pi", "Up",
        "Her"), so it counts as a title only when it is capitalised, stands
        after a comma or "and" and other films were already found (two of
        them for a word like "Her").
        """
        if not self.mentions:
            return
        for word in self.words:
            token = word.group()
            lowered = token.lower()
            if not 2 <= len(token) <= 3 or not token[0].isupper() or not self.free(*word.span()):
                continue
            if lowered in COMMON_WORDS and (lowered not in _SHORT_TITLE_WORDS or len(self.mentions) < 2):
                continue
            if not re.search(r"(?:,|\band|\bor)\s*$", self.text[: word.start()], flags=re.IGNORECASE):
                continue
            films = self.r.titles.get(normalize(token), [])
            if films:
                self.mentions.append((word.start(), films))
                self.taken.append(word.span())

    def _lookup_run(self, run: list[re.Match]) -> bool:
        start, end = run[0].start(), run[-1].end()
        if not self.free(start, end):
            return False
        key = normalize(" ".join(w.group() for w in run))
        if len(key) < 4 or key in COMMON_WORDS:
            return False
        names = self.r.names.get(key, [])
        if names and self._series_as_films(names, key, start, end):
            return True
        # A title's start needs two words ("Star Wars"): one word ("Give") starts too many titles.
        films = self.r.titles_starting(key) if len(run) >= 2 else []
        if not films:
            fuzzy = self.r._fuzzy(key, self.r._title_keys)
            films = self.r.titles.get(fuzzy, []) if fuzzy else []
        if not films and len(run) >= 2:
            fuzzy = self.r._fuzzy(key, self.r._name_keys)
            if fuzzy:
                self._add_name(self.r.names[fuzzy], start, end)
                return True
        if films:
            self.mentions.append((start, films))
            self.taken.append((start, end))
            return True
        if len(run) >= 2 and self.r_role_before(start) is not None:
            self.u.unknown.append(" ".join(w.group() for w in run))  # "directed by Quentin Tarantino"
        return False


def _split_run(run: list[re.Match]) -> list[list[re.Match]]:
    """"Star Wars and Ghandi" -> ["Star Wars", "Ghandi"]."""
    parts: list[list[re.Match]] = [[]]
    for word in run:
        if word.group().lower() in ("and", "or"):
            parts.append([])
        else:
            parts[-1].append(word)
    if len(parts) < 2:
        return []
    small = {"of", "the", "a", "an", "in", "on", "with", "to", "for", "at", "from"}
    cleaned = []
    for part in parts:
        while part and part[-1].group().lower() in small:
            part = part[:-1]
        while part and part[0].group().lower() in _LEAD_WORDS:
            part = part[1:]
        if part:
            cleaned.append(part)
    return cleaned


def _capitalised_runs(words: list[re.Match]) -> list[list[re.Match]]:
    """Runs of capitalised words, allowing small words inside ("Gone with the Wind")."""
    small = {"of", "the", "a", "an", "and", "in", "on", "with", "to", "for", "at", "from"}
    runs: list[list[re.Match]] = []
    current: list[re.Match] = []
    for word in words:
        token = word.group()
        if token[0].isupper() and token != "I":
            current.append(word)
        elif current and token.lower() in small:
            current.append(word)
        else:
            if current:
                runs.append(current)
            current = []
    if current:
        runs.append(current)
    cleaned = []
    for run in runs:
        while run and run[-1].group().lower() in small:
            run = run[:-1]
        while run and run[0].group().lower() in _LEAD_WORDS:
            run = run[1:]
        if run:
            cleaned.append(run)
    return cleaned
