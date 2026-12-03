"""The recommender's sentences, built from the query (no LLM involved).

`describe` turns constraints into a short noun phrase that only says what the
graph says: "drama films directed by Werner Herzog", "2010s horror films",
"films with costumes by Milena Canonero that won or were nominated for the
Academy Award for Best Costume Design". It doubles as the explanation of a
recommendation, which the course rewards when it is short and correct.
"""

from __future__ import annotations

from typing import Sequence

from recsys.recommender import Constraint, Period, Query

_PERSON_PHRASES = {
    "director": "directed by {}",
    "writer": "written by {}",
    "cast": "starring {}",
    "voice": "with the voice of {}",
    "composer": "with music by {}",
    "costume": "with costumes by {}",
    "cinematographer": "shot by {}",
    "editor": "edited by {}",
    "producer": "produced by {}",
    "company": "produced by {}",
}


def join(items: Sequence[str], word: str = "and") -> str:
    """"A, B and C"; with semicolons when a title has a comma of its own."""
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    if any("," in item for item in items):
        return "; ".join(items[:-1]) + f"; {word} " + items[-1]
    return ", ".join(items[:-1]) + f" {word} " + items[-1]


def genre_noun(label: str) -> str:
    """"drama film" -> "drama films", "comedy" -> "comedy films"."""
    label = label.strip()
    if label.lower().endswith(" film"):
        return label + "s"
    if label.lower().endswith(" films"):
        return label
    return label + " films"


def period_words(period: Period | None) -> tuple[str, str]:
    """(prefix, suffix) for a period: ("1990s ", "") or ("", " from after 2000")."""
    if period is None:
        return "", ""
    lo, hi = period
    if lo % 10 == 0 and hi == lo + 9:
        return f"{lo}s ", ""
    if hi >= 2100:
        return "", f" from {lo} on" if lo != 2000 else " from after 2000"
    if lo <= 1800:
        return "", f" from before {hi + 1}"
    if lo == hi:
        return "", f" from {lo}"
    return "", f" from {lo} to {hi}"


def describe(query: Query) -> str:
    """A plural noun phrase for what the query asks for."""
    genres = [c for c in query.constraints if c.kind == "genre"]
    noun = genre_noun(" and ".join(c.label for c in genres)) if genres else "films"
    prefix, suffix = period_words(query.period)
    parts: list[str] = []
    people: dict[str, list[str]] = {}
    for c in query.constraints:
        if c.kind in _PERSON_PHRASES:
            people.setdefault(c.label, []).append(c.kind)
    for name, kinds in people.items():
        if set(kinds) == {"director", "writer"}:
            parts.append(f"directed and written by {name}")
        else:
            parts.extend(_PERSON_PHRASES[k].format(name) for k in kinds)
    for c in query.constraints:
        if c.kind == "country":
            parts.append(f"from {c.label}")
        elif c.kind == "language":
            parts.append(f"in {c.label}")
        elif c.kind == "series":
            parts.append(f"from the {c.label} series")
    phrase = f"{prefix}{noun}"
    if parts:
        phrase += " " + join(parts)
    for c in query.constraints:
        if c.kind == "award":
            phrase += f" that won or were nominated for the {c.label}"
    tags = [c.label for c in query.constraints if c.kind == "tag"]
    if tags:
        phrase += f" that users describe as {join(tags)}"
    phrase += suffix
    if query.negatives:
        phrase += " (no " + join([_negative(c) for c in query.negatives], "or") + ")"
    return phrase


def _negative(c: Constraint) -> str:
    if c.kind == "genre":
        return genre_noun(c.label)
    if c.kind in _PERSON_PHRASES:
        return "films " + _PERSON_PHRASES[c.kind].format(c.label)
    return c.label


def suggestion_phrase(c: Constraint) -> str:
    """"something produced by Walt Disney Pictures", "something starring X"."""
    if c.kind in _PERSON_PHRASES:
        return "something " + _PERSON_PHRASES[c.kind].format(c.label)
    if c.kind == "genre":
        return "a " + genre_noun(c.label)[:-1]
    if c.kind == "country":
        return f"something from {c.label}"
    return f"something {c.label}"


# ---- whole replies ------------------------------------------------------------------

LENGTH_NOTE = "I don't have running times in my movie database, so I can't filter by length."
OPEN_QUESTION = (
    "Sure! What are you in the mood for? Tell me a genre, an actor or a director you like, "
    "or a few movies you enjoyed."
)
PERIOD_QUESTION = "Sure! Do you prefer newer movies (after 2000) or older ones?"
CLOSING = "Great, enjoy the movie! Let me know if you'd like more suggestions."
NOTHING_MORE = "I don't have any more {} in my movie database. Want to try something else?"
UNSURE = (
    "Would you like more suggestions? You can also tell me a genre, a period, an actor or a director, "
    "or a few movies you enjoyed."
)


def recommendation(titles: Sequence[str], query: Query, from_seeds: bool, turn: str) -> str:
    """The template reply for a list of recommended titles."""
    films = join(titles)
    what = describe(query)
    if turn == "more":
        return f"Here are a few more {what}: {films}."
    if turn == "after_feedback":
        return f"Then you might like {films}." if len(titles) > 1 else f"Then how about {films}?"
    if from_seeds:
        return f"Those are all {what}, so you might like {films}."
    if len(titles) == 1:
        return f"How about {films}? It's one of the {what} people rated highest in my database."
    return f"Here are some {what} you might like: {films}."


def unknown_names(names: Sequence[str]) -> str:
    """"I couldn't find Quentin Tarantino in my movie database." (said before the rest of the reply)"""
    return f"I couldn't find {join(names)} in my movie database."


def suggestion_question(c: Constraint) -> str:
    return f"Sure! How about {suggestion_phrase(c)}?"


def pivot_question(person: str | None, other: str, count: int) -> str:
    """Another way in after "I've seen all of them": an actor of `person`'s films, or of the films shown."""
    where = f"{count} films by {person}" if person else f"{count} of the films I suggested"
    return f"You've seen those already. {other} starred in {where}. Do you like {other}?"


def no_match(query: Query, relaxed: Query | None, titles: Sequence[str]) -> str:
    """Nothing meets every wish: say so, then offer what meets fewer of them."""
    text = f"I couldn't find any {describe(query)} in my movie database."
    if relaxed is not None and titles:
        text += f" Here are some {describe(relaxed)} instead: {join(titles)}."
    else:
        text += " Could you tell me something else you'd like?"
    return text
