"""Relation lexicon: phrases in a question -> knowledge-graph properties.

Besides relation cues ("directed by", "release date") this also recognises
the other question modifiers the course announcement lists: superlatives /
sorting, counting, negation and year filters. `Lexicon.scan` finds all of
them in a question as non-overlapping spans.

Relation cues map to a tuple of *alternative* properties (e.g. "country"
means country of origin for a film but citizenship for a person); the
parser picks whichever alternative the graph actually has for the entity.
"""

import re
from dataclasses import dataclass

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS

from nlq.entities import normalize

WDT = "http://www.wikidata.org/prop/direct/"
DDIS_RATING = URIRef("http://ddis.ch/atai/rating")


def wdt(pid: str) -> URIRef:
    return URIRef(WDT + pid)


P_DIRECTOR = wdt("P57")
P_SCREENWRITER = wdt("P58")
P_PRODUCER = wdt("P162")
P_CAST = wdt("P161")
P_GENRE = wdt("P136")
P_DATE = wdt("P577")
P_ORIGIN = wdt("P495")
P_CITIZEN = wdt("P27")
P_LANGUAGE = wdt("P364")
P_BOX_OFFICE = wdt("P2142")
P_BIRTH_PLACE = wdt("P19")
P_BIRTH_DATE = wdt("P569")
P_DEATH_PLACE = wdt("P20")
P_DEATH_DATE = wdt("P570")

# Properties whose subject is a film: searches over them are limited to films.
FILM_PROPS = {
    wdt(n)
    for n in (
        "P57 P58 P162 P161 P136 P495 P364 P86 P344 P1040 P272 P750 "
        "P840 P915 P577 P2142 P921 P1657 P144 P1431 P155 P156 P179 P8345 "
        "P674 P725 P2554 P2515"
    ).split()
} | {DDIS_RATING}

# "Parents" means father AND mother; such cues are answered with all their
# properties at once instead of the first one that has data.
PARENTS = (wdt("P22"), wdt("P25"))
UNION_CUES = {PARENTS}

# Properties whose values are dates / places. "When ..." questions only
# consider the date alternatives of a cue ("born" -> date of birth, never
# the birthplace); "Where ..." questions prefer the place alternatives.
DATE_PROPS = {P_DATE, P_BIRTH_DATE, P_DEATH_DATE}
PLACE_PROPS = {
    P_BIRTH_PLACE, P_DEATH_PLACE, P_ORIGIN, P_CITIZEN, wdt("P17"), wdt("P119"),
    wdt("P551"), wdt("P840"), wdt("P915"),
}

# (alternative properties, phrases/regexes). Longest phrase wins on overlap.
_RELATION_CUES: list[tuple[tuple[URIRef, ...], list[str]]] = [
    (
        (P_DIRECTOR,),
        ["directed by", "directors?", "directed", "directing", "directs?", "filmmakers?"],
    ),
    (
        (P_SCREENWRITER,),
        [
            "written by", "screenplays?", "screenwriters?", "screen writers?",
            "scriptwriters?", "script writers?", "scripts?", "writers?", "wrote",
            "written", "writes?", "writing",
        ],
    ),
    # People produce films (P162), companies too (P272): the graph decides.
    ((P_PRODUCER, wdt("P272")), ["produced by", "producers?", "produced", "produces?"]),
    ((wdt("P1431"),), ["executive producers?", "executive produced(?: by)?"]),
    ((P_DIRECTOR, wdt("P272"), P_PRODUCER), ["made by", "made", "makes?"]),
    (
        (P_CAST,),
        [
            "starring", "starred in", "stars in", "star in", "starred", "stars?",
            "acted in", "acts in", "act in", "actors?", "actresses", "actress",
            "cast members?", "cast", "appear(?:ed|s)? in", "featuring", "featured(?: in)?",
            "features?", "played in", "plays? in",
            # "In which films did X act / appear / play (after 2010)?": the "in"
            # came first.
            r"(?:act(?:ed)?|appear(?:ed|s)?|play(?:ed|s)?)"
            r"(?=\W*$|\s+(?:after|before|since|until|between|during|prior to)\b)",
        ],
    ),
    ((P_GENRE,), ["genres?", "kinds? of (?:movie|film)s?", "types? of (?:movie|film)s?"]),
    (
        (P_DATE,),
        [
            "release dates?", "release years?", "years? of release", "released",
            "first released", "release", "come out", "came out", "comes out",
            "premiered?", "premiere dates?", "publication dates?", "published", "debuted?",
        ],
    ),
    # "Where is Parasite from?" / "What year is The Matrix from?": the
    # question word decides between the place and the date.
    ((P_ORIGIN, P_CITIZEN, P_BIRTH_PLACE, P_DATE), [r"from(?=\W*$)"]),
    ((P_ORIGIN, P_CITIZEN, wdt("P17")), ["countries", "country"]),
    ((P_ORIGIN,), ["countries of origin", "country of origin", "origin countries"]),
    (
        (P_CITIZEN,),
        [
            "countr(?:y|ies) of citizenship", "nationality", "nationalities",
            "citizenship", "citizens? of",
        ],
    ),
    ((P_LANGUAGE, wdt("P1412")), ["original languages?", "languages?"]),
    ((wdt("P345"),), ["imdb (?:ids?|identifiers?|numbers?|codes?)", "imdb"]),
    (
        (wdt("P86"),),
        [
            "composed by", "composers?", "composed", "music by", "music", "score",
            "scored(?: by)?", "film scores?", "soundtracks?",
            # "wrote the music for" is one relation, not screenwriter + music.
            "(?:wr(?:ote|ites?|itten|iting)|made|makes?|did|does|created?|compos(?:e|ed|es|ing))"
            " the (?:music|score|soundtracks?)",
            "compose",
        ],
    ),
    ((wdt("P344"),), ["directors? of photography", "cinematograph(?:er|ers|y)"]),
    ((wdt("P1040"),), ["film editors?", "edited by", "editors?", "edited"]),
    (
        (wdt("P272"),),
        [
            "production compan(?:y|ies)", "production studios?", "studios?",
            "compan(?:y|ies) (?:that )?(?:produced|made)",
        ],
    ),
    ((wdt("P750"),), ["distributed by", "distributors?", "distributed"]),
    (
        (wdt("P840"),),
        ["narrative locations?", "set in", "takes? place(?: in)?", "set", "setting"],
    ),
    ((wdt("P915"),), ["filming locations?", "filmed in", "shot in", "filmed", "shot"]),
    (
        (wdt("P166"),),
        [
            "awards? (?:received|won)", "awards?", "awarded(?: with)?", "won", "wins?",
            "prizes?", "received", "receives?", "receiving",
        ],
    ),
    ((wdt("P1411"),), ["nominated for", "nominations?", "nominated"]),
    ((P_BOX_OFFICE,), ["box office", "grossed", "gross", "revenue", "earn(?:ed|ings)?"]),
    (
        (wdt("P1657"),),
        ["mpaa (?:film )?ratings?", "mpa (?:film )?ratings?", "age ratings?", "content ratings?"],
    ),
    ((wdt("P144"),), ["based on", "adapted from", "adaptation of", "source material"]),
    # "X follows Y" / "Y is followed by X"; the graph decides the direction.
    (
        (wdt("P156"),),
        [
            "sequels?", "follow-?ups?", "followed by", "followed", "came after", "comes after",
            "next (?:film|movie)", "(?:a )?prequel to",
        ],
    ),
    (
        (wdt("P155"),),
        [
            "prequels?", "preceded by", "preceded", "follows?", "came before", "comes before",
            "previous (?:film|movie)", "(?:a )?sequel to",
        ],
    ),
    ((wdt("P8345"), wdt("P179")), ["franchises?"]),
    ((wdt("P179"), wdt("P8345")), ["film series", "series"]),
    ((wdt("P674"),), ["characters?"]),
    ((wdt("P725"),), ["voice actors?", "voice actresses", "voiced(?: by)?", "voices?"]),
    # "born" is a place for "where" questions and a date for "when" questions;
    # the parser keeps only the alternatives that fit the question word.
    ((P_BIRTH_PLACE, P_BIRTH_DATE), ["born"]),
    # "born in 1970" is "born" + a year, not a birthplace.
    ((P_BIRTH_PLACE,), ["place of birth", r"born in(?!\s+(?:the\s+)?\d{4}\b)", "birthplace", "birth place"]),
    (
        (P_BIRTH_DATE,),
        ["dates? of birth", "birth ?dates?", "birthdays?", "born on", "years? of birth", "birth ?years?"],
    ),
    # "die" only as the question's last word ("Where did X die?"), never
    # inside a title ("die hard").
    ((P_DEATH_PLACE, P_DEATH_DATE), ["died", r"die(?=\W*$)", "pass(?:ed)? away", "passed"]),
    ((P_DEATH_PLACE,), ["place of death", r"died in(?!\s+(?:the\s+)?\d{4}\b)", "death place"]),
    ((P_DEATH_DATE,), ["dates? of death", "death ?dates?", "died on"]),
    ((wdt("P119"),), ["buried(?: in| at)?", "burial place", "place of burial"]),
    ((wdt("P26"),), ["spouses?", "married to", "married", "marry", "wife", "wives", "husbands?"]),
    ((wdt("P451"),), ["partners?", "girlfriends?", "boyfriends?", "dating", "dated"]),
    # Bare "kids", "brothers", ... would split titles and names ("Kids",
    # "the Coen brothers"), so those need an "of".
    ((wdt("P40"),), ["children", "child of", "(?:kids|sons?|daughters?) of"]),
    ((wdt("P3373"),), ["siblings?", "(?:brothers?|sisters?) of", "brothers and sisters"]),
    (PARENTS, ["parents?"]),
    ((wdt("P22"),), ["fathers?", "dad"]),
    ((wdt("P25"),), ["mothers?", "mom", "mum"]),
    ((wdt("P103"),), ["mother tongue", "native languages?", "first language"]),
    ((wdt("P735"),), ["first names?", "forenames?", "given names?"]),
    ((wdt("P734"),), ["last names?", "surnames?", "family names?"]),
    ((wdt("P800"),), ["notable works?", "(?:best )?known for", "famous for"]),
    ((wdt("P106"),), ["occupations?", "professions?", "(?:do )?for a living"]),
    ((wdt("P21"),), ["gender", "sex"]),
    (
        (wdt("P69"),),
        [
            "educated(?: at)?", "stud(?:y|ied|ies)(?: at)?", "alma mater", "universit(?:y|ies)",
            "attend(?:ed|s)?", "schools?", "colleges?",
        ],
    ),
    ((wdt("P551"),), ["live[sd]? in", r"lives?(?=\W*$)", "residences?"]),
    ((wdt("P140"),), ["religions?", "religious"]),
    # "IMDb rating" is the rating, not the IMDb ID: the longer phrase wins.
    (
        (DDIS_RATING,),
        [
            "ratings?", "rated",
            r"(?:(?:user|users'?|audience|average|imdb|viewer|critic)s?\s+)+(?:ratings?|scores?)",
        ],
    ),
]

_NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_NUM = r"\d{1,2}|" + "|".join(_NUMBER_WORDS)
_FILMS = r"(?:film|movie)s?"
_DATE_VERB = r"(?:came out|come out|comes out|released|premiered|made)"

# (regex, property, direction). A number inside the match ("first three
# films", "top 5 rated") also sets the limit.
_RATER = r"(?:(?:user|users'?|audience|average|imdb|viewer|critic)s?\s+)?"
_SORT_CUES: list[tuple[str, URIRef, str]] = [
    (rf"(?:highest|best|top)[ -]?(?:(?:{_NUM}) )?rated|(?:highest|top|best) {_RATER}ratings?"
     rf"|top[ -]ranked",
     DDIS_RATING, "DESC"),
    (rf"(?:lowest|worst)[ -]?(?:(?:{_NUM}) )?rated|(?:lowest|worst) {_RATER}ratings?",
     DDIS_RATING, "ASC"),
    (rf"best {_FILMS}", DDIS_RATING, "DESC"),
    (rf"worst {_FILMS}", DDIS_RATING, "ASC"),
    (r"highest[ -]grossing|most successful|biggest box office|highest box office"
     r"|grossed the most|(?:made|earned) the most(?: money)?",
     P_BOX_OFFICE, "DESC"),
    (r"lowest[ -]grossing|lowest box office|grossed the least|(?:made|earned) the least(?: money)?",
     P_BOX_OFFICE, "ASC"),
    (r"rated (?:the )?(?:highest|best)", DDIS_RATING, "DESC"),
    (r"rated (?:the )?(?:lowest|worst)", DDIS_RATING, "ASC"),
    # "first"/"last" also as the question's last word ("... direct first?").
    (rf"earliest|oldest|first (?:(?:{_NUM}) )?(?:released )?{_FILMS}"
     rf"|{_DATE_VERB} (?:the )?first|first(?=\W*$)",
     P_DATE, "ASC"),
    (rf"latest|newest|most recent(?:ly)?|last released|last (?:(?:{_NUM}) )?{_FILMS}"
     rf"|{_DATE_VERB} (?:the )?last|{_DATE_VERB} most recently|last(?=\W*$)",
     P_DATE, "DESC"),
]
_SUPERLATIVE = (
    r"highest|best|top|lowest|worst|earliest|oldest|latest|newest|most recent"
)
_LIMIT_RE = re.compile(
    rf"top\s+(?:{_NUM})\b|\b(?:{_NUM})\b(?=\s+(?:{_SUPERLATIVE}))"
)
_NEG_RE = re.compile(
    r"(?<=\w)n['’]t\b|\bnot\b|\bwithout\b|\bexcept\b|\bexcluding\b"
    r"|\bother than\b|\bapart from\b|\baside from\b|\bbesides\b|\bnever\b"
    # Contractions typed without the apostrophe ("didnt", "isnt").
    r"|\b(?:did|do|does|is|are|was|were|has|have|had|could|would|should|ca|wo)nt\b"
)
_COUNT_RE = re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b")
_YEAR_RE = re.compile(
    r"\b(after|since|before|prior to|until|in|from|during)\s+(?:the year\s+)?(\d{4})\b"
)
_YEAR_OPS = {
    "after": ">", "since": ">=", "before": "<", "prior to": "<",
    "until": "<", "in": "=", "from": "=", "during": "=",
}
_Y = r"(?:the year\s+)?(\d{4})"
# "in 2010 or 2014", "in 2010, 2012 and 2014": any of the years.
_YEAR_LIST_RE = re.compile(
    r"\b(?:in|from|during)\s+(?:the years?\s+)?\d{4}"
    r"(?:\s*(?:,|\bor\b|\band\b)\s*(?:in\s+)?\d{4}\b)+"
)
# Other ways of filtering by year; each match yields (operator, year) pairs.
_YEAR_PATTERNS: list[tuple[re.Pattern, object]] = [
    (re.compile(rf"\bbetween\s+(?:the years\s+)?(\d{{4}})\s+and\s+(\d{{4}})\b"),
     lambda m: [(">=", int(m.group(1))), ("<=", int(m.group(2)))]),
    (re.compile(rf"\bfrom\s+{_Y}\s+(?:to|until|till|through)\s+(\d{{4}})\b"),
     lambda m: [(">=", int(m.group(1))), ("<=", int(m.group(2)))]),
    (re.compile(rf"\b(?:in\s+)?{_Y}\s+or\s+(later|after|newer|earlier|before|older)\b"),
     lambda m: [(">=" if m.group(2) in ("later", "after", "newer") else "<=", int(m.group(1)))]),
    (re.compile(rf"\b(later|newer|earlier|older)\s+than\s+{_Y}"),
     lambda m: [(">" if m.group(1) in ("later", "newer") else "<", int(m.group(2)))]),
    (re.compile(rf"\b(?:(?:since|from)\s+)?{_Y}\s+onwards?\b"),
     lambda m: [(">=", int(m.group(1)))]),
    (re.compile(rf"\b{_FILMS}\s+(?:of|from)\s+{_Y}"),
     lambda m: [("=", int(m.group(1)))]),
    # "the 2021 film Dune", "Dune (2021)": in a lookup this picks one version
    # of a remade title.
    (re.compile(rf"\b(\d{{4}})\s+{_FILMS}\b"),
     lambda m: [("=", int(m.group(1)))]),
    (re.compile(r"\((\d{4})\)"),
     lambda m: [("=", int(m.group(1)))]),
]
# "in the 1990s", "from the 1980's"; "the '90s" / "the 90's" / "the nineties" mean the 1900s.
_DECADE_RE = re.compile(r"\b(?:(?:in|from|during) )?(?:the )?(\d{3})0['’]?s\b")
_SHORT_DECADE_RE = re.compile(
    r"(?<![\w'’])(?:(?:in|from|during) )?(?:the )?['’]?([2-9])0['’]?s\b"
)
_DECADE_WORDS = {
    "twenties": 2, "thirties": 3, "forties": 4, "fifties": 5, "sixties": 6,
    "seventies": 7, "eighties": 8, "nineties": 9,
}
_DECADE_WORD_RE = re.compile(
    r"\b(?:(?:in|from|during) )?the (" + "|".join(_DECADE_WORDS) + r")\b"
)

# Property labels too generic to be useful as free-standing cues.
_LABEL_CUE_BLOCKLIST = {
    "label", "country", "part of", "instance of", "image", "name", "title",
    "series", "form of", "start time", "end time", "point in time", "location",
    "participant", "follows", "followed by", "winner", "performer", "member of",
    "subclass of", "described by source", "position held", "employer", "owned by",
    "sibling", "child", "religion", "notable work", "present in work",
    # Single words that also occur in genre names ("family film", "sports
    # film", "color film", "student film") or everyday phrasing.
    "family", "sport", "color", "season", "model", "student", "brand", "shape",
    "mount", "target", "wears", "carries", "crosses", "replaces", "fandom",
}


@dataclass(frozen=True)
class Span:
    """A recognised modifier or relation cue covering text[start:end]."""

    start: int
    end: int
    kind: str  # "cue" | "sort" | "limit" | "neg" | "count" | "year"
    payload: object = None
    priority: int = 0


def _compile(phrases: list[str]) -> re.Pattern:
    ordered = sorted(phrases, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(ordered) + r")(?!\w)")


class Lexicon:
    """Compiled cue patterns, built once at startup."""

    def __init__(self, graph: Graph | None = None) -> None:
        self._cue_patterns = [
            (props, _compile(phrases)) for props, phrases in _RELATION_CUES
        ]
        self._sort_patterns = [
            (re.compile(r"(?<!\w)(?:" + rx + r")(?!\w)"), prop, direction)
            for rx, prop, direction in _SORT_CUES
        ]
        self._label_cues = self._build_label_cues(graph) if graph is not None else None

    @staticmethod
    def _build_label_cues(graph: Graph) -> tuple[re.Pattern, dict[str, URIRef]]:
        """Property labels from the graph as extra, lower-priority cues.

        A plural "s"/"es" may follow the label ("costume designers").
        """
        labels: dict[str, URIRef] = {}
        for prop, label in graph.subject_objects(RDFS.label):
            if isinstance(prop, URIRef) and prop.startswith(WDT):
                key = normalize(label)
                if len(key) >= 5 and key not in _LABEL_CUE_BLOCKLIST:
                    labels.setdefault(key, prop)
        pattern = _compile([re.escape(k) + "(?:e?s)?" for k in labels])
        return pattern, labels

    def scan(self, text: str) -> list[Span]:
        """All non-overlapping cue/modifier spans in lowercase `text`."""
        found: list[Span] = []
        for rx, prop, direction in self._sort_patterns:
            for m in rx.finditer(text):
                found.append(Span(m.start(), m.end(), "sort", (prop, direction), 0))
        for m in _LIMIT_RE.finditer(text):
            found.append(Span(m.start(), m.end(), "limit", _parse_limit(m.group()), 0))
        for m in _COUNT_RE.finditer(text):
            found.append(Span(m.start(), m.end(), "count", None, 0))
        for m in _NEG_RE.finditer(text):
            found.append(Span(m.start(), m.end(), "neg", None, 0))
        for m in _YEAR_RE.finditer(text):
            payload = [(_YEAR_OPS[m.group(1)], int(m.group(2)))]
            found.append(Span(m.start(), m.end(), "year", payload, 0))
        for rx, to_payload in _YEAR_PATTERNS:
            for m in rx.finditer(text):
                found.append(Span(m.start(), m.end(), "year", to_payload(m), 0))
        for m in _YEAR_LIST_RE.finditer(text):
            listed = tuple(int(y) for y in re.findall(r"\d{4}", m.group()))
            found.append(Span(m.start(), m.end(), "year", [("in", listed)], 0))
        for m in _DECADE_RE.finditer(text):
            start = int(m.group(1)) * 10
            found.append(Span(m.start(), m.end(), "year", [(">=", start), ("<", start + 10)], 0))
        for m in _SHORT_DECADE_RE.finditer(text):
            start = 1900 + int(m.group(1)) * 10
            found.append(Span(m.start(), m.end(), "year", [(">=", start), ("<", start + 10)], 0))
        for m in _DECADE_WORD_RE.finditer(text):
            start = 1900 + _DECADE_WORDS[m.group(1)] * 10
            found.append(Span(m.start(), m.end(), "year", [(">=", start), ("<", start + 10)], 0))
        for props, rx in self._cue_patterns:
            for m in rx.finditer(text):
                found.append(Span(m.start(), m.end(), "cue", props, 1))
        if self._label_cues is not None:
            pattern, labels = self._label_cues
            for m in pattern.finditer(text):
                prop = _label_prop(labels, m.group())
                if prop is not None:
                    found.append(Span(m.start(), m.end(), "cue", (prop,), 2))
        return _resolve_overlaps(found)

    def is_cue(self, text: str) -> bool:
        """True if lowercase `text` is, as a whole, one relation cue ("star")."""
        spans = self.scan(text)
        return len(spans) == 1 and spans[0].kind == "cue" and (
            spans[0].start == 0 and spans[0].end == len(text)
        )


def _label_prop(labels: dict[str, URIRef], text: str) -> URIRef | None:
    """Property for a matched label cue, allowing a plural ending."""
    for key in (text, text[:-1], text[:-2]):
        if key in labels:
            return labels[key]
    return None


def number_in(text: str) -> int | None:
    """The first number ("3" or "three") in `text`, if any."""
    for token in re.findall(r"\d+|[a-z]+", text):
        if token.isdigit():
            return int(token)
        if token in _NUMBER_WORDS:
            return _NUMBER_WORDS[token]
    return None


def _parse_limit(text: str) -> int:
    return number_in(text) or 1


def _resolve_overlaps(spans: list[Span]) -> list[Span]:
    """Keep the leftmost, then longest, then highest-priority span at each point."""
    spans = sorted(spans, key=lambda s: (s.start, -(s.end - s.start), s.priority))
    kept: list[Span] = []
    for span in spans:
        if kept and span.start < kept[-1].end:
            continue
        kept.append(span)
    return kept
