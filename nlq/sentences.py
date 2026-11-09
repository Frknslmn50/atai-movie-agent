"""Natural answer sentences from the parsed question (Stage 3).

The course asks for answers that are "natural, concise and relevant", e.g.
"Christopher Nolan directed Inception." (OLAT forum). The facts are the same
values the Stage 2 template showed ("The factual answer is: Christopher
Nolan"); only the wording around them changes, built from the intent the
parser already produced. No language model is involved, so nothing can be
added that the graph didn't return.

Shapes (see `to_sentence`):
- Lookup, one relation from a film: "Christopher Nolan directed Inception."
  Other relations use the graph's name for the relation: "The director of
  photography of Roma is Alfonso Cuarón."
- Search with one relation to a person: "Greta Gerwig directed A, B and C.";
  counts "Steven Spielberg directed 34 films."
- Sorted searches: "The highest rated film is X."
- Yes/no: "Yes, Christopher Nolan directed Inception." (a "No" is phrased
  only where the direction of the relation is certain).
- Anything else: "These films match: ..." or "The answer is ...".

Dates are shown as stored ("2016-01-23"); the graph stores year-only dates
as 1 January, so rewriting them would invent a day (user decision).
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS

from nlq.intents import Ask, Intent, Lookup, Search
from nlq.relations import DDIS_RATING, DDIS_TAG, P_BOX_OFFICE, P_DATE, P_GENRE, WDT

WD = "http://www.wikidata.org/entity/"

# Lookup "X <prop> ?": the entity is the film, the answers the values.
_FORWARD = {
    "P57": "{answers} directed {entity}.",
    "P58": "{entity} was written by {answers}.",
    "P161": "{entity} stars {answers}.",
    "P162": "{entity} was produced by {answers}.",
    "P86": "The music for {entity} was composed by {answers}.",
    "P577": "{entity} was released on {answers}.",
    "P495": "{entity} comes from {answers}.",
    "P364": "{entity} is in {answers}.",
    "P345": "The IMDb ID of {entity} is {answers}.",
    "P166": "{entity} received {answers}.",
    "P1411": "{entity} was nominated for {answers}.",
    "P144": "{entity} is based on {answers}.",
}
# Search "?film <prop> X": the entity is the person, the answers are films.
_INVERSE = {
    "P57": ("{entity} directed {answers}.", "{entity} directed {count}."),
    "P58": ("{entity} wrote {answers}.", "{entity} wrote {count}."),
    "P161": ("{entity} starred in {answers}.", "{entity} starred in {count}."),
    "P162": ("{entity} produced {answers}.", "{entity} produced {count}."),
    "P86": ("{entity} composed the music for {answers}.", "{entity} composed the music for {count}."),
    # The films are the subject here: "A Fistful of Dollars is based on Yojimbo."
    "P144": ("{answers} {be} based on {entity}.", "{count} {be} based on {entity}."),
}
# Ask "film <prop> X" that holds: "Yes, X directed Inception."
_YES = {
    "P57": "Yes, {object} directed {subject}.",
    "P58": "Yes, {object} wrote {subject}.",
    "P161": "Yes, {object} starred in {subject}.",
    "P162": "Yes, {object} produced {subject}.",
    "P86": "Yes, {object} composed the music for {subject}.",
    "P144": "Yes, {subject} is based on {object}.",
}
# The graph's own relation names, where they read badly in a sentence.
_NAMES = {
    "P136": "genre",
    "P577": "release date",
    "P364": "original language",
    "P750": "distributor",
    "P166": "award",
    "P161": "cast member",
    "P1657": "MPAA rating",
    str(P_BOX_OFFICE): "box office",
    str(DDIS_RATING): "rating",
    str(DDIS_TAG): "user tag",
}
_SORT_WORDS = {
    (str(DDIS_RATING), "DESC"): "highest rated",
    (str(DDIS_RATING), "ASC"): "lowest rated",
    (str(P_DATE), "ASC"): "earliest",
    (str(P_DATE), "DESC"): "most recent",
    (str(P_BOX_OFFICE), "DESC"): "highest-grossing",
    (str(P_BOX_OFFICE), "ASC"): "lowest-grossing",
}

Labeler = Callable[[URIRef], str]


def graph_labeler(graph: Graph) -> Labeler:
    """Entity or property -> its rdfs:label (or its ID when it has none)."""

    def label(uri: URIRef) -> str:
        value = graph.value(uri, RDFS.label)
        if value is None and str(uri).startswith(WDT):
            value = graph.value(URIRef(WD + str(uri)[len(WDT):]), RDFS.label)
        return str(value) if value is not None else str(uri).rsplit("/", 1)[-1]

    return label


def join(values: Sequence[str]) -> str:
    """"A", "A and B", "A, B and C"."""
    values = list(values)
    if len(values) <= 1:
        return "".join(values)
    return ", ".join(values[:-1]) + " and " + values[-1]


def _pid(prop: URIRef) -> str:
    text = str(prop)
    return text[len(WDT):] if text.startswith(WDT) else text


def _name(prop: URIRef, label: Labeler) -> str:
    return _NAMES.get(_pid(prop)) or _NAMES.get(str(prop)) or label(prop)


_IRREGULAR_PLURALS = {"child": "children", "person": "people", "country": "countries", "company": "companies"}


def _plural(word: str, n: int) -> str:
    if n == 1 or word.endswith("s"):
        return word
    head, _, last = word.rpartition(" ")
    plural = _IRREGULAR_PLURALS.get(last, last + "s")
    return f"{head} {plural}" if head else plural


def _films(n: int) -> str:
    return f"{n} film" if n == 1 else f"{n} films"


def _be(n: int) -> str:
    return "is" if n == 1 else "are"


def _article(phrase: str) -> str:
    return ("an " if phrase[:1].lower() in "aeiou" else "a ") + phrase


def to_sentence(intent: Intent, values: Sequence, total: int, label: Labeler) -> str:
    """The answer as a sentence.

    `values` are the rendered answers shown (for yes/no questions one bool;
    for counts the number); `total` is how many answers there were before the
    reply's cut-off, so a long list can say "34 films, including ...".
    """
    if isinstance(intent, Ask):
        sentence = _ask(intent, bool(values[0]), label)
    elif isinstance(intent, Lookup):
        sentence = _lookup(intent, list(values), total, label)
    elif isinstance(intent, Search):
        sentence = _search(intent, list(values), total, label)
    else:
        sentence = "The answer is " + join(values) + "."
    return _finish(sentence)


# Relation names that read better in "I don't have the ... of X".
_MISSING_NAMES = {
    "P57": "director", "P58": "screenwriter", "P162": "producer", "P86": "composer",
    "P161": "cast", "P166": "awards", "P1411": "nominations", "P136": "genres",
    "P569": "date of birth", "P570": "date of death", "P19": "place of birth", "P20": "place of death",
    "P26": "spouse", "P577": "release date", "P2142": "box office",
}


def no_answer_sentence(intent: Intent, label: Labeler) -> str:
    """What to say when the question was understood but the graph has no
    answer: "I don't have a rating for The Godfather in my movie database."
    (only ~2,200 films have a rating), instead of a bare "couldn't find"."""
    if isinstance(intent, Lookup) and len(intent.hops) == 1 and not intent.hops[0].inverse:
        prop, entity = intent.hops[0].prop, label(intent.entity)
        if str(prop) == str(DDIS_RATING):
            return f"I don't have a rating for {entity} in my movie database."
        name = _MISSING_NAMES.get(_pid(prop)) or _name(prop, label)
        if not re.fullmatch(r"P\d+", name):  # a relation without a readable name
            return f"I don't have the {name} of {entity} in my movie database."
        return f"I couldn't find that for {entity} in my movie database."
    if isinstance(intent, Search) and intent.film_only:
        return "I couldn't find any films matching that in my movie database."
    return "I couldn't find that in my movie database."


def _finish(sentence: str) -> str:
    """No double stop after a title that ends in one: "... starred in Mamma Mia!." -> "...Mia!"."""
    if len(sentence) > 1 and sentence.endswith(".") and sentence[-2] in ".!?":
        return sentence[:-1]
    return sentence


def _readable(prop: URIRef, values: list[str]) -> list[str]:
    """Genre labels without the repeated " film" ("horror film" -> "horror");
    large amounts with thousands separators ("2797501328" -> "2,797,501,328")."""
    if prop == P_GENRE:
        return [v[: -len(" film")] if v.endswith(" film") else v for v in values]
    if prop == P_BOX_OFFICE:
        return [f"{int(v):,}" if v.isdigit() else v for v in values]
    return values


def _shown(values: list[str], total: int) -> str:
    """The list, saying how many there are when not all are shown."""
    text = join(values)
    return text if total <= len(values) else f"{text} ({len(values)} of {total} shown)"


def _lookup(intent: Lookup, values: list[str], total: int, label: Labeler) -> str:
    if len(intent.hops) != 1 or intent.hops[0].inverse:
        return "The answer is " + _shown(values, total) + "."
    prop, entity = intent.hops[0].prop, label(intent.entity)
    name = _name(prop, label)
    if intent.count:
        n = int(values[0])
        if n == 0:
            return f"I don't have any {_plural(name, 2)} for {entity} in my movie database."
        return f"{entity} has {n} {_plural(name, n)}."
    values = _readable(prop, values)
    template = _FORWARD.get(_pid(prop))
    if template:
        return template.format(entity=entity, answers=_shown(values, total))
    many = len(values) > 1
    verb = "are" if many else "is"
    return f"The {_plural(name, 2 if many else 1)} of {entity} {verb} {_shown(values, total)}."


def _not_films(intent: Search, values: list[str], total: int, label: Labeler) -> str:
    """A search whose answers aren't films ("What is the capital of Italy?"
    asks for the city that is "capital of" Italy)."""
    if (
        len(intent.constraints) == 1
        and not intent.constraints[0].negated
        and _pid(intent.constraints[0].prop) == "P1376"  # capital of
    ):
        entity = label(intent.constraints[0].entity)
        return f"{_shown(values, total)} {_be(len(values))} the capital of {entity}."
    return "The answer is " + _shown(values, total) + "."


def _search(intent: Search, values: list[str], total: int, label: Labeler) -> str:
    if not intent.film_only and not intent.count:
        return _not_films(intent, values, total, label)
    plain = (
        len(intent.constraints) == 1
        and not intent.constraints[0].negated
        and not (intent.sort or intent.years or intent.not_years or intent.exclude or intent.filters)
    )
    templates = _INVERSE.get(_pid(intent.constraints[0].prop)) if plain else None

    if intent.count:
        n = int(values[0])
        if n == 0:
            return "I couldn't find any films matching your question in my movie database."
        if templates:
            return templates[1].format(
                entity=label(intent.constraints[0].entity), count=_films(n), be=_be(n)
            )
        return f"I found {_films(n)} matching your question."

    if intent.sort:
        words = _SORT_WORDS.get((str(intent.sort[0]), intent.sort[1]), "top")
        if intent.constraints:
            return f"The {words} match is {join(values)}." if len(values) == 1 else (
                f"The {words} matches are {join(values)}."
            )
        if len(values) == 1:
            return f"The {words} film is {values[0]}."
        return f"The {len(values)} {words} films are {join(values)}."

    if templates:
        entity = label(intent.constraints[0].entity)
        if total > len(values):
            sentence = templates[1].format(entity=entity, count=_films(total), be=_be(total))
            return sentence[:-1] + f", including {join(values)} ({len(values)} shown)."
        return templates[0].format(entity=entity, answers=join(values), be=_be(len(values)))
    if total > len(values):
        return f"There are {_films(total)} matching your question, including {join(values)} ({len(values)} shown)."
    if len(values) == 1:
        return f"The matching film is {values[0]}."
    return f"These films match: {join(values)}."


def _ask(intent: Ask, holds: bool, label: Labeler) -> str:
    subject, obj = label(intent.subject), label(intent.object)
    if intent.prop == P_GENRE:  # Ask(film, genre, genre class): direction is certain
        kind = _article(obj)
        return f"Yes, {subject} is {kind}." if holds else f"No, {subject} isn't {kind}."
    template = _YES.get(_pid(intent.prop))
    if holds and template:
        return template.format(subject=subject, object=obj)
    return "Yes." if holds else "No."
