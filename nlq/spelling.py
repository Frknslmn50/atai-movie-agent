"""Clean up how a question is typed before it is parsed.

Fixes found in the Stage 2 evaluation log and in live tests, each limited
to text that can't be meant literally:

- garbled accents ("AlmodÃ³var" -> "Almodóvar"): UTF-8 text that was decoded
  as Latin-1/Windows-1252 somewhere on its way;
- a typo in the question word ("W4hich", "Whcih" -> "Which");
- a typo in a relation or genre word ("dirceted" -> "directed", "horor" ->
  "horror");
- chat around the question ("hey,", "quick question:", "pls", "thanks").

Typos in titles and names are left alone here: entity linking already
matches those fuzzily (`nlq.entities`).
"""

import re

from rapidfuzz.distance import OSA

# A lead byte of a 2-4 byte UTF-8 sequence read as Latin-1/cp1252, followed
# by its continuation bytes read the same way.
_CP1252_EXTRAS = "ŒœŠšŸŽžƒˆ˜–—‘’‚“”„†‡•…‰‹›€™"
_MOJIBAKE = re.compile("[Â-ô][\u0080-¿" + _CP1252_EXTRAS + "]{1,3}")

_QUESTION_WORDS = ("who", "what", "which", "when", "where", "how", "whose", "whom")
# Real words one letter away from a question word.
_NOT_QUESTION_TYPOS = frozenset("that than then this thus with whip whit whiz wham hows".split())

# Relation words worth correcting. Only words of 6+ letters, one edit away
# from exactly one of these, are changed: shorter words have too many real
# neighbours ("dated" is one letter from "rated").
_CUE_WORDS = frozenset(
    """
    directed director directors directing starred starring actors actress
    composed composer composers released release screenplay screenwriter
    written writer writers produced producer producers distributed distributor
    cinematographer language languages country countries nominated awards
    rating ratings movies remake remakes
    """.split()
)
# Genre words ("Which horor films did John Carpenter direct?"). These may be
# corrected from 5 letters on ("horor"). Left out on purpose: genre words one
# letter from everyday words (western/eastern, action/auction,
# mystery/mastery, fiction/friction, sports/spots, crime/prime).
_GENRE_WORDS = frozenset(
    """
    horror horrors comedy comedies documentary documentaries musical musicals thriller
    thrillers romance romantic animated animation fantasy adventure biographical
    biography superhero satire parody parodies slasher zombie mockumentary science
    """.split()
)
_KNOWN = _CUE_WORDS | _GENRE_WORDS

_LEADING_CHAT = re.compile(
    r"^\s*(?:(?:(?:hey|hi|hello)(?: there)?|yo|ok(?:ay)?|so|um+|uh+|quick question)\b[\s,!.:;-]*)+",
    re.IGNORECASE,
)
_TRAILING_CHAT = re.compile(
    r"[\s,;-]*\b(?:pl(?:s|z|ease)|thanks?(?: you)?|thx|ty|anyone know)\b[\s!.]*(?=[?]?\s*$)",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z0-9]+")


def repair_mojibake(text: str) -> str:
    """"AlmodÃ³var" -> "Almodóvar"; text without such sequences is unchanged."""

    def fix(m: re.Match) -> str:
        for encoding in ("cp1252", "latin-1"):
            try:
                return m.group().encode(encoding).decode("utf-8")
            except UnicodeError:
                continue
        return m.group()

    return _MOJIBAKE.sub(fix, text)


def strip_chat(text: str) -> str:
    """Drop greetings before the question and "pls"/"thanks" after it."""
    stripped = _TRAILING_CHAT.sub("", _LEADING_CHAT.sub("", text, count=1), count=1).strip()
    return stripped or text


def _same_case(word: str, like: str) -> str:
    if like.isupper() and len(like) > 1:
        return word.upper()
    return word.capitalize() if like[:1].isupper() else word


def _closest(word: str, vocabulary) -> str | None:
    """The vocabulary word one edit (OSA) away from `word`, else None.

    A tie is broken by the last letter ("directer" is closer in kind to
    "director" than to "directed"); a tie that stays is no correction.
    """
    near = [v for v in vocabulary if OSA.distance(word, v) <= 1]
    if len(near) > 1:
        near = [v for v in near if v[-1] == word[-1]]
    return near[0] if len(near) == 1 else None


def fix_question_word(text: str) -> str:
    """"W4hich movie ..." / "Whcih movie ..." -> "Which movie ..."."""
    m = _WORD.search(text)
    if m is None or m.start() != len(text) - len(text.lstrip()):
        return text
    token = m.group()
    low = token.lower()
    if low in _QUESTION_WORDS:
        return text
    letters = re.sub(r"\d", "", low)
    if letters != low and letters in _QUESTION_WORDS:
        fixed = letters
    elif token.isalpha() and len(low) >= 4 and low not in _NOT_QUESTION_TYPOS:
        fixed = _closest(low, _QUESTION_WORDS)
    else:
        fixed = None
    if fixed is None:
        return text
    return text[: m.start()] + _same_case(fixed, token) + text[m.end() :]


def fix_cue_typos(text: str) -> str:
    """"who dirceted X" -> "who directed X", "horor films" -> "horror films".
    Capitalised words after the first are left alone: they are likely part
    of a title."""

    def fix(m: re.Match) -> str:
        token = m.group()
        low = token.lower()
        if len(low) < 5 or not low.isalpha() or low in _KNOWN:
            return token
        if m.start() > 0 and token[:1].isupper() and not token.isupper():
            return token
        fixed = _closest(low, _KNOWN if len(low) >= 6 else _GENRE_WORDS)
        return _same_case(fixed, token) if fixed else token

    return _WORD.sub(fix, text)


def tidy_question(text: str) -> str:
    """All of the above, in the order they depend on each other."""
    return fix_cue_typos(fix_question_word(strip_chat(repair_mojibake(text))))
