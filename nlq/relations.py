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
from nlq.genres import GenreIndex

WDT = "http://www.wikidata.org/prop/direct/"
DDIS_RATING = URIRef("http://ddis.ch/atai/rating")
# User tags from the course dataset ("neo_noir", "satire"): plain strings.
DDIS_TAG = URIRef("http://ddis.ch/atai/tag")


def _p(pid: str) -> URIRef:
    return URIRef(WDT + pid)


class ObjectCue(tuple):
    """A relation cue whose direction follows the word order.

    The graph can't decide "based on" alone: Yojimbo is based on a novel
    *and* films are based on Yojimbo. A mention after the cue is the source
    ("films based on Yojimbo": the answer is the subject); a mention before
    it is the film ("what is Yojimbo based on": the answer is the object).
    """


class InverseCue(tuple):
    """A relation cue whose mention is always the object: "remakes of Yojimbo"
    are the films based on Yojimbo, never what Yojimbo is based on."""


P_DIRECTOR = _p("P57")
P_SCREENWRITER = _p("P58")
P_PRODUCER = _p("P162")
P_CAST = _p("P161")
P_GENRE = _p("P136")
P_DATE = _p("P577")
P_ORIGIN = _p("P495")
P_CITIZEN = _p("P27")
P_LANGUAGE = _p("P364")
P_BOX_OFFICE = _p("P2142")
P_BASED_ON = _p("P144")

# Properties whose subject is a film: searches over them are limited to films.
FILM_PROPS = {
    _p(n)
    for n in (
        "P57 P58 P162 P161 P136 P495 P364 P86 P344 P1040 P272 P750 "
        "P840 P915 P577 P2142 P921 P144"
    ).split()
} | {DDIS_RATING, DDIS_TAG}

# (alternative properties, phrases/regexes). Longest phrase wins on overlap.
_RELATION_CUES: list[tuple[tuple[URIRef, ...], list[str]]] = [
    ((P_DIRECTOR,), [
        "directed by", "directors?", "directed", "directing", "directs?",
        "directors? behind", "filmmakers?", "helmed by", "helmed",
    ]),
    (
        (P_SCREENWRITER,),
        [
            "written by", "screenplays?", "screenwriters?", "screen writers?",
            "scriptwriters?", "writers?", "wrote", "written", "writes?",
            "scripts?", "scripted by", "credited with writing", "credited as (?:a )?writer", "penned",
        ],
    ),
    ((P_PRODUCER,), ["produced by", "producers?", "produced", "produces?"]),
    (
        (P_CAST,),
        [
            "starring", "starred in", "stars in", "star in", "starred", "stars?",
            "acted in", "acts in", "act in", "actors?", "actresses", "actress",
            "cast members?", "cast", "appear(?:ed|s|ing)?(?: in)?", "featuring",
            "(?:is |are |was |were )?featured(?: in)?", "features?(?! films?)",
            "act(?:ed|s|ing)?(?: in)?", "played in", "plays? in",
            "who(?:'s|’s| is| are| was| were) in",
        ],
    ),
    ((P_GENRE,), [
        "genres?", "kinds? of (?:movie|film)s?", "types? of (?:movie|film)s?",
        "classified as", "categori[sz]ed as",
    ]),
    (
        (P_DATE,),
        [
            "release dates?", "released", "come out", "came out", "comes out",
            "premiered?", "publication dates?", "published",
            "hit (?:the )?(?:theat(?:er|re)s?|cinemas?)",
            "(?:on )?(?:what|which) (?:date|day)", "(?:in )?(?:what|which) year",
        ],
    ),
    ((P_ORIGIN, P_CITIZEN, _p("P17")), ["countries", "country"]),
    # Same alternatives as "country", so "originates from which country" merges
    # into one relation instead of a two-step chain.
    (
        (P_ORIGIN, P_CITIZEN, _p("P17")),
        [
            "(?:comes?|came|originat(?:es?|ed|ing))(?: from)?",
            # "where is Parasite from": "where" only counts as a country question
            # when "from" follows, so "where was X born" is not affected.
            r"where(?:'s|’s| is| are| was)(?=[^?]*\bfrom\b)",
        ],
    ),
    ((P_ORIGIN,), ["countries of origin", "country of origin", "origin countries"]),
    (
        (P_CITIZEN,),
        [
            "countr(?:y|ies) of citizenship", "nationality", "nationalities",
            "citizenship", "citizens? of",
        ],
    ),
    ((P_LANGUAGE, _p("P1412")), ["original languages?", "languages?", "speaks?", "spoken", "spoke"]),
    ((_p("P345"),), ["imdb (?:ids?|identifiers?|numbers?|codes?)", "imdb"]),
    ((_p("P86"),), [
        "composed by", "composers?", "composed", "music by", "music", "score",
        "soundtracks?", "(?:wrote|write|writes|written) (?:the )?(?:music|score|soundtrack)",
    ]),
    ((_p("P344"),), ["directors? of photography", "cinematograph(?:er|ers|y)"]),
    ((_p("P1040"),), ["film editors?", "edited by", "editors?", "edited"]),
    ((_p("P272"),), [
        "production compan(?:y|ies)", "studios?", "compan(?:y|ies)(?: that)? (?:produced|made)",
    ]),
    ((_p("P1657"),), ["mpaa (?:film )?ratings?", "mpa (?:film )?ratings?"]),
    ((_p("P750"),), [
        "distributed by", "distributors?", "distributed",
        "distribution (?:platforms?|compan(?:y|ies)|partners?)", "distribut(?:es|ing)",
    ]),
    (
        (_p("P840"),),
        [
            "narrative locations?", "set in", "takes? place in",
            # "Where is Little Men set?": where + a trailing "set".
            r"where(?:'s|’s| is| was)(?=[^?]*\bset\b)", r"set(?=\s*\??\s*$)",
        ],
    ),
    ((_p("P915"),), ["filming locations?", "filmed in", "shot in", "filmed", "shot"]),
    ((_p("P166"),), ["awards? (?:received|won)", "awards?", "won", "wins?", "winning"]),
    ((_p("P1411"),), ["nominated for", "nominations?"]),
    ((P_BOX_OFFICE,), ["box office", "gross(?:ed|es)?", "earn(?:ed|s)?"]),
    ((_p("P19"),), ["place of birth", "born in", "birthplace"]),
    ((_p("P19"), _p("P569")), ["born"]),
    ((_p("P569"),), ["date of birth", "birthday"]),
    ((_p("P20"),), ["place of death", "died in"]),
    ((_p("P20"), _p("P570")), ["died", r"die(?=\W*$)", "passed away"]),
    ((_p("P570"),), ["date of death", "death date"]),
    ((_p("P22"),), ["father"]),
    ((_p("P25"),), ["mother"]),
    ((_p("P40"),), ["children"]),
    ((_p("P26"),), ["spouses?", "married to", "wife", "husband"]),
    ((_p("P106"),), ["occupations?", "professions?", "for a (?:living|job)"]),
    ((_p("P21"),), ["gender", "sex"]),
    ((_p("P69"),), ["educated at", "studied at", "alma mater", "universit(?:y|ies)"]),
    ((DDIS_RATING,), ["ratings?", "rated", "(?:user|average|imdb|audience) (?:ratings?|scores?)"]),
    ((DDIS_TAG,), ["(?:user )?tags?", "tagged(?: as| with)?"]),
    # "What is Yojimbo based on?" asks for the source; "Which films are based
    # on Yojimbo?" for the films made from it (see ObjectCue).
    (ObjectCue((P_BASED_ON,)), ["based on", "adapted from", "adaptations? of"]),
    # A remake is always a film based on the named one: "the remakes of Yojimbo".
    (InverseCue((P_BASED_ON,)), ["remakes?(?: of)?", "remade(?: as)?"]),
]

# (regex, property, direction)
_SORT_CUES: list[tuple[str, URIRef, str]] = [
    (r"(?:highest|best|top)[ -]?rated|(?:highest|top|best) (?:user |average )?rating"
     r"|rated (?:the )?(?:highest|best)",
     DDIS_RATING, "DESC"),
    (r"(?:lowest|worst)[ -]?rated|(?:lowest|worst) (?:user |average )?rating"
     r"|rated (?:the )?(?:lowest|worst)",
     DDIS_RATING, "ASC"),
    (r"best (?:film|movie)s?", DDIS_RATING, "DESC"),
    (r"worst (?:film|movie)s?", DDIS_RATING, "ASC"),
    (r"highest[ -]grossing|most successful|biggest box office", P_BOX_OFFICE, "DESC"),
    (r"lowest[ -]grossing", P_BOX_OFFICE, "ASC"),
    (r"earliest|oldest|first (?:released )?(?:film|movie)s?|first released",
     P_DATE, "ASC"),
    (r"latest|newest|most recent|last released|last (?:film|movie)s?",
     P_DATE, "DESC"),
]

_NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_NUM = r"\d{1,2}|" + "|".join(_NUMBER_WORDS)
_SUPERLATIVE = (
    r"highest|best|top|lowest|worst|earliest|oldest|latest|newest|most recent"
)
# More ways to ask for a sort. "top N rated" carries its own N (group "n"),
# otherwise the "top N" would be read as a limit with nothing to sort by.
_SORT_CUES += [
    (r"(?:released|came out|premiered) (?:first|earliest)", P_DATE, "ASC"),
    (r"(?:released|came out|premiered) (?:last|latest)", P_DATE, "DESC"),
    (r"first(?=\W*$)", P_DATE, "ASC"),
    (r"last(?=\W*$)", P_DATE, "DESC"),
    (rf"top\s+(?P<n>{_NUM})\s+rated", DDIS_RATING, "DESC"),
]
_LIMIT_RE = re.compile(
    rf"top\s+(?:{_NUM})\b|\b(?:{_NUM})\b(?=\s+(?:{_SUPERLATIVE}))"
)
_NEG_RE = re.compile(
    r"(?<=\w)n['’]t\b|\bnot\b|\bwithout\b|\bexcept\b|\bexcluding\b"
    r"|\bother than\b|\bnever\b|\bapart from\b|\bbesides\b|\bbut not\b"
    r"|\b(?:did|do|does|is|are|was|were|has|have|had|could|would|ca|wo)nt\b"
    r"|\bnon[\s-]+(?=\w)"
    # "no war films": only when films/movies follow, so a lowercase title like
    # "no country for old men" is not read as a negation.
    r"|\bno\b(?=\s+\w[\w\s-]*?\s+(?:films?|movies?)\b)"
)
_COUNT_RE = re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b")
_YEAR_RANGE_RE = re.compile(
    r"\b(?:between|from)\s+(?:the\s+year\s+)?(\d{4})\s+(?:and|to|until|through|-)\s+(\d{4})\b"
)
_YEAR_ONWARD_RE = re.compile(r"\b(?:from|since|after)\s+(\d{4})\s+on(?:wards?)?\b")
_YEAR_RE = re.compile(
    r"\b(after|since|before|prior to|until|through|up to|by|in|from|during|of)"
    r"\s+(?:the\s+year\s+)?(\d{4})\b"
)
# "the 1950s", "in 1950's", "the 90s": two-digit decades only for 30s-90s.
_DECADE_RE = re.compile(
    r"\b(?:(?:in|from|of|during)\s+)?(?:the\s+)?(?:(\d{3})0|(?<!\d)'?([3-9])0)'?s\b"
)
# Exact dates and months: "after 2027-03-01", "on March 5, 2016", "in March
# 2027", "between 2020-01-01 and 2020-03-01". The year patterns above also
# match the year inside them ("after 2027"); the longer date span wins.
_MONTHS = {
    name: number
    for number, name in enumerate(
        "january february march april may june july august september october november december".split(), 1
    )
}
_MONTH = "|".join(sorted(set(_MONTHS) | {m[:3] for m in _MONTHS} | {"sept"}, key=len, reverse=True))
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_DATE = (
    rf"\d{{4}}-\d{{1,2}}-\d{{1,2}}"
    rf"|(?:{_MONTH})\.?\s+{_DAY},?\s+\d{{4}}"
    rf"|{_DAY}\s+(?:of\s+)?(?:{_MONTH})\.?,?\s+\d{{4}}"
    rf"|(?:{_MONTH})\.?,?\s+(?:of\s+)?\d{{4}}"
)
_DATE_RANGE_RE = re.compile(
    rf"\b(?:between|from)\s+(?:the\s+)?({_DATE})\s+(?:and|to|until|till|through|-)\s+(?:the\s+)?({_DATE})(?!\d)"
)
_DATE_RE = re.compile(
    rf"\b(after|since|before|prior to|until|till|through|up to|by|on|in|from|during|of)\s+(?:the\s+)?({_DATE})(?!\d)"
)
# (operator for the first day, operator for the last day) of the date named.
_DATE_OPS = {
    "after": [(">", "end")], "since": [(">=", "start")], "from": [(">=", "start")],
    "before": [("<", "start")], "prior to": [("<", "start")],
    "until": [("<=", "end")], "till": [("<=", "end")], "through": [("<=", "end")],
    "up to": [("<=", "end")], "by": [("<=", "end")],
    "on": [(">=", "start"), ("<=", "end")], "in": [(">=", "start"), ("<=", "end")],
    "during": [(">=", "start"), ("<=", "end")], "of": [(">=", "start"), ("<=", "end")],
}


def date_bounds(text: str) -> tuple[str, str]:
    """First and last day ("YYYY-MM-DD") of a date or month named in `text`.

    A month's last day is written as day 31: dates are compared as strings,
    so "2027-02-31" still sorts after every real day of February.
    """
    text = text.lower()
    iso = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if iso:
        day = f"{int(iso[1]):04d}-{int(iso[2]):02d}-{int(iso[3]):02d}"
        return day, day
    year = int(re.search(r"\d{4}", text).group())
    month_word = re.search(rf"\b({_MONTH})\b", text).group(1)
    month = _MONTHS.get(month_word) or next(n for name, n in _MONTHS.items() if name.startswith(month_word[:3]))
    day_match = re.search(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?(?!\d)", re.sub(r"\d{4}", "", text))
    if day_match:
        day = f"{year:04d}-{month:02d}-{int(day_match[1]):02d}"
        return day, day
    return f"{year:04d}-{month:02d}-01", f"{year:04d}-{month:02d}-31"


def _date_payload(op_word: str, date_text: str) -> list[tuple[str, str]]:
    start, end = date_bounds(date_text)
    bounds = {"start": start, "end": end}
    return [(op, bounds[which]) for op, which in _DATE_OPS[op_word]]


# Number comparisons on ratings and box office: "a user rating of at least
# 9.9", "did not have a user rating below 9.9", "rated above 8", "a box
# office above 2 billion", "grossed more than $500 million". A negation in
# front flips the comparison ("not below 9.9" is "at least 9.9").
_COMPARE_OPS = {
    "above": ">", "over": ">", "higher than": ">", "more than": ">", "greater than": ">",
    "better than": ">", "at least": ">=", "no less than": ">=",
    "below": "<", "under": "<", "lower than": "<", "less than": "<", "worse than": "<",
    "at most": "<=", "no more than": "<=",
    "exactly": "=", "equal to": "=", "of": "=",
}
FLIPPED_OP = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "=": "!=", "!=": "="}
_SCALES = {"billion": 1e9, "bn": 1e9, "million": 1e6, "mil": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3}
_COMPARE = "|".join(sorted((re.escape(op) for op in _COMPARE_OPS), key=len, reverse=True))
_THRESHOLD_RE = re.compile(
    r"(?P<neg>\b(?:(?:did|does|do|has|have|had|is|are|was|were)\s*n[o']?t|not|never)\s+"
    r"(?:have\s+|get\s+|receive\s+|earn\s+|been\s+)?)?"
    r"\b(?:(?:a|an|the)\s+)?(?:(?:user|average|imdb|audience)\s+)?"
    r"(?P<what>ratings?|rated|scores?|scored|box\s+office(?:\s+(?:revenue|earnings|gross|takings))?"
    r"|gross(?:ed|es)?|earn(?:ed|s)?)"
    # "of"/"is" before another comparison ("of at least 9.9") is filler;
    # alone ("a box office of 2,797,501,328") it is the comparison.
    rf"\s+(?:(?:of|is|was|that\s+is|which\s+is)\s+(?=(?:{_COMPARE})\s))?"
    rf"(?:(?P<op>{_COMPARE})\s+)?"
    r"(?P<money>\$\s*|usd\s*)?(?P<num>\d+(?:[.,]\d+)*)"
    r"(?:\s*(?P<scale>billion|bn|million|mil|m|thousand|k)\b)?"
    r"(?:\s+(?:dollars|usd))?"
    # "9.5 or more", "8 and above", "2 or less", "9+"
    r"(?P<tail>\s+(?:or|and)\s+(?:more|higher|above|over|up|better|less|lower|below|under|worse)|\+)?(?![\w+])"
)
_UPWARD_TAIL = re.compile(r"more|higher|above|over|up|better|\+")


def _number(text: str) -> float:
    """"2,797,501,328" -> 2797501328; "9,9" (decimal comma) -> 9.9."""
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        return float(text.replace(",", ""))
    return float(text.replace(",", "."))


def _threshold(m: re.Match) -> tuple[URIRef, str, float] | None:
    """(property, operator, value) for a threshold phrase, or None when it
    doesn't look like one ("earned 5 Oscars": money words need an amount)."""
    rating = m.group("what").startswith(("rat", "scor"))
    value = _number(m.group("num")) * _SCALES.get(m.group("scale") or "", 1.0)
    if not rating and not (m.group("money") or m.group("scale") or value >= 1000):
        return None
    word, tail = m.group("op"), m.group("tail")
    if tail and word in (None, "of"):
        op = ">=" if _UPWARD_TAIL.search(tail) else "<="
    elif word:
        op = _COMPARE_OPS[word]
    else:
        return None  # "rated 9": no comparison asked
    if m.group("neg"):
        op = FLIPPED_OP[op]
    return (DDIS_RATING if rating else P_BOX_OFFICE), op, value


_YEAR_OPS = {
    "after": ">", "since": ">=", "before": "<", "prior to": "<",
    "until": "<=", "through": "<=", "up to": "<=", "by": "<=",
    "in": "=", "from": "=", "during": "=", "of": "=",
}

# Property labels too generic to be useful as free-standing cues.
_LABEL_CUE_BLOCKLIST = {
    "label", "country", "part of", "instance of", "image", "name", "title",
    "series", "form of", "start time", "end time", "point in time", "location",
    "participant", "follows", "followed by", "winner", "performer", "member of",
    "subclass of", "described by source", "position held", "employer", "owned by",
    "sibling", "child", "religion", "notable work", "present in work",
}


class WeakCue(tuple):
    """A relation cue that only counts when no stronger relation word is present.

    "Who made Parasite?" means its director, but in "In which country was
    Parasite made?" the word "made" is just filler: the country word carries
    the relation. The parser drops weak cues whenever a strong cue exists.
    """


_WEAK_CUES: list[tuple[WeakCue, list[str]]] = [
    (WeakCue((P_DIRECTOR,)), ["made by", "made", "makes?", "making"]),
]


@dataclass(frozen=True)
class Span:
    """A recognised modifier or relation cue covering text[start:end]."""

    start: int
    end: int
    kind: str  # "cue" | "sort" | "limit" | "neg" | "count" | "year" | "date" | "threshold" | "genre"
    payload: object = None
    priority: int = 0


def _compile(phrases: list[str]) -> re.Pattern:
    ordered = sorted(phrases, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(ordered) + r")(?!\w)")


class Lexicon:
    """Compiled cue patterns, built once at startup."""

    def __init__(
        self, graph: Graph | None = None, film_classes: frozenset[URIRef] | None = None
    ) -> None:
        self._cue_patterns = [
            (props, _compile(phrases)) for props, phrases in _RELATION_CUES + _WEAK_CUES
        ]
        self._sort_patterns = [
            (re.compile(r"(?<!\w)(?:" + rx + r")(?!\w)"), prop, direction)
            for rx, prop, direction in _SORT_CUES
        ]
        label_cues = self._build_label_cues(graph) if graph is not None else None
        # No property labels at all (e.g. a tiny graph): an empty pattern would
        # match empty text everywhere, so there are no label cues then.
        self._label_cues = label_cues if label_cues and label_cues[1] else None
        self._genres = GenreIndex(graph, film_classes) if graph is not None else None

    @property
    def genre_words(self) -> frozenset[str]:
        """Bare genre words ("drama", "comedies"); single-word titles equal to
        one of these must stay titles ("Who directed Drama?")."""
        return self._genres.bare_words if self._genres is not None else frozenset()

    @staticmethod
    def _build_label_cues(graph: Graph) -> tuple[re.Pattern, dict[str, URIRef]]:
        """Property labels from the graph as extra, lower-priority cues."""
        labels: dict[str, URIRef] = {}
        for prop, label in graph.subject_objects(RDFS.label):
            if isinstance(prop, URIRef) and prop.startswith(WDT):
                key = normalize(label)
                if len(key) >= 5 and key not in _LABEL_CUE_BLOCKLIST:
                    labels.setdefault(key, prop)
        pattern = _compile([re.escape(k) for k in labels])
        return pattern, labels

    def scan(self, text: str) -> list[Span]:
        """All non-overlapping cue/modifier spans in lowercase `text`."""
        found: list[Span] = []
        for rx, prop, direction in self._sort_patterns:
            for m in rx.finditer(text):
                top_n = m.groupdict().get("n")
                limit = _parse_limit(top_n) if top_n else None
                found.append(Span(m.start(), m.end(), "sort", (prop, direction, limit), 0))
        for m in _LIMIT_RE.finditer(text):
            found.append(Span(m.start(), m.end(), "limit", _parse_limit(m.group()), 0))
        for m in _COUNT_RE.finditer(text):
            found.append(Span(m.start(), m.end(), "count", None, 0))
        for m in _NEG_RE.finditer(text):
            found.append(Span(m.start(), m.end(), "neg", None, 0))
        for m in _YEAR_RANGE_RE.finditer(text):
            payload = [(">=", int(m.group(1))), ("<=", int(m.group(2)))]
            found.append(Span(m.start(), m.end(), "year", payload, 0))
        for m in _YEAR_ONWARD_RE.finditer(text):
            found.append(Span(m.start(), m.end(), "year", [(">=", int(m.group(1)))], 0))
        for m in _YEAR_RE.finditer(text):
            payload = [(_YEAR_OPS[m.group(1)], int(m.group(2)))]
            found.append(Span(m.start(), m.end(), "year", payload, 0))
        for m in _THRESHOLD_RE.finditer(text):
            threshold = _threshold(m)
            if threshold is not None:
                found.append(Span(m.start(), m.end(), "threshold", threshold, 0))
        for m in _DATE_RANGE_RE.finditer(text):
            payload = [(">=", date_bounds(m.group(1))[0]), ("<=", date_bounds(m.group(2))[1])]
            found.append(Span(m.start(), m.end(), "date", payload, 0))
        for m in _DATE_RE.finditer(text):
            found.append(Span(m.start(), m.end(), "date", _date_payload(m.group(1), m.group(2)), 0))
        for m in _DECADE_RE.finditer(text):
            start = int(m.group(1)) * 10 if m.group(1) else 1900 + int(m.group(2)) * 10
            found.append(Span(m.start(), m.end(), "year", [(">=", start), ("<", start + 10)], 0))
        if self._genres is not None:
            for start, end, genre in self._genres.scan(text):
                # Lower priority than relation cues: on the very same words
                # ("soundtrack" is also a genre) the relation reading wins;
                # a longer genre phrase still beats a shorter cue.
                found.append(Span(start, end, "genre", genre, 2))
        for props, rx in self._cue_patterns:
            for m in rx.finditer(text):
                found.append(Span(m.start(), m.end(), "cue", props, 1))
        if self._label_cues is not None:
            pattern, labels = self._label_cues
            for m in pattern.finditer(text):
                found.append(Span(m.start(), m.end(), "cue", (labels[m.group()],), 2))
        return _resolve_overlaps(found)


def _parse_limit(text: str) -> int:
    for token in re.findall(r"\d+|[a-z]+", text):
        if token.isdigit():
            return int(token)
        if token in _NUMBER_WORDS:
            return _NUMBER_WORDS[token]
    return 1


def _resolve_overlaps(spans: list[Span]) -> list[Span]:
    """Keep the leftmost, then longest, then highest-priority span at each point."""
    spans = sorted(spans, key=lambda s: (s.start, -(s.end - s.start), s.priority))
    kept: list[Span] = []
    for span in spans:
        if kept and span.start < kept[-1].end:
            continue
        kept.append(span)
    return kept
