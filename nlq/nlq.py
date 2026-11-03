"""Stage 2 handler: answer a natural-language question from the knowledge graph."""

import logging
import re
from dataclasses import dataclass

from rdflib import Graph, URIRef

from kg.sparql import (
    QueryResult,
    SparqlTimeoutError,
    TIMEOUT_REPLY,
    format_answer,
    run_query,
)
from nlq.entities import (
    EntityIndex,
    build_entity_index,
    build_film_classes,
    build_film_entities,
    build_movie_classes,
)
from nlq.intents import Lookup, Search
from nlq.parser import parse_question
from nlq.relations import Lexicon
from nlq.sparql_builder import build_query

logger = logging.getLogger(__name__)

NOT_UNDERSTOOD_REPLY = (
    "Sorry, I couldn't work out what you're asking. Could you rephrase the "
    "question, e.g. \"Who directed Inception?\""
)
NO_ANSWER_REPLY = "I couldn't find an answer to that."
FACTUAL_ANSWER_PREFIX = "The factual answer is: "

# The official evaluation sends every question as e.g. "Please answer this
# question with a factual approach: Who directed X?". Only that instruction
# (up to its colon) is removed, so titles that contain colons are untouched.
_INSTRUCTION_PREFIX = re.compile(
    r"^\s*(?:please\s+|kindly\s+)?(?:answer|respond|reply)\b[^:?]{0,100}:\s*",
    re.IGNORECASE,
)

_TIME_SUFFIX = re.compile(r"^(\d{4}-\d{2}-\d{2})T00:00:00(?:Z|[+-]00:00)?$")
QUERY_TIMEOUT_SECONDS = 20.0
WD_ENTITY_PREFIX = "http://www.wikidata.org/entity/"
# Values that come back as a URL have no label: an entity without one, or an
# "unknown value" placeholder. The course's answers only list labelled entities.
_UNLABELED = (WD_ENTITY_PREFIX, "http://www.wikidata.org/.well-known/genid/")
# Stage 2 was graded automatically and added each entity's QID to be safe
# ("Christopher Nolan (Q25191)"). Stage 3 is rated by people in person, so
# answers show labels only; set True again for an automatic grader.
SHOW_QIDS = False
# The task says no graded question needs more than 10 answers. Replies are
# cut at 15 (a margin of 5) so that "Which films are comedies?" doesn't send
# thousands of names in one chat message.
MAX_ANSWERS = 15


@dataclass
class NlqEngine:
    """Everything `answer` needs; build once at startup with `build_engine`."""

    graph: Graph
    index: EntityIndex
    lexicon: Lexicon
    movie_classes: frozenset[URIRef]
    film_entities: frozenset[URIRef] = frozenset()


def build_engine(graph: Graph) -> NlqEngine:
    """Index the graph's labels and relations (a few seconds, once)."""
    film_classes = build_film_classes(graph)
    movie_classes = build_movie_classes(graph, film_classes)
    return NlqEngine(
        graph,
        build_entity_index(graph, film_classes),
        Lexicon(graph, film_classes),
        movie_classes,
        build_film_entities(graph, movie_classes),
    )


_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_MAX_TITLE_WORDS = 8


def mentions_film_entity(engine: NlqEngine, text: str) -> bool:
    """True if `text` names a film or a person credited on one (exact label).

    Looks at every run of up to 8 words. A single word only counts when it
    is capitalised and not the first word ("Who played the killer in
    Psycho?"), so everyday words that happen to be titles ("bread", "23")
    don't make a question about movies.
    """
    words = _WORD.findall(text)
    for size in range(min(_MAX_TITLE_WORDS, len(words)), 0, -1):
        for start in range(len(words) - size + 1):
            if size == 1:
                word = words[start]
                if start == 0 or not word[0].isupper() or len(word) < 4:
                    continue
            phrase = " ".join(words[start : start + size])
            if any(e in engine.film_entities for e in engine.index.candidates(phrase)):
                return True
    return False


def strip_instruction_prefix(question: str) -> str:
    """Drop a leading "Please answer this question ...:" instruction, if any."""
    stripped = _INSTRUCTION_PREFIX.sub("", question, count=1).strip()
    return stripped or question


def _clean(value: object) -> str:
    """Render a result value for the reply: dates lose their meaningless
    midnight time, whole numbers their ".0"."""
    text = str(value)
    match = _TIME_SUFFIX.match(text)
    if match:
        return match.group(1)
    if re.fullmatch(r"-?\d+\.0", text):
        return text[:-2]
    return text


def _render(row) -> str | None:
    """One answer of a result row (answer, ..., answer node).

    An entity is its label, plus " (Q25191)" when SHOW_QIDS is on (the
    Stage 2 grader matched the label or the QID). A date or number is shown
    as is. An entity without a label gives None, since the course's answers
    leave those out.
    """
    text = str(row[0])
    if text.startswith(_UNLABELED):
        return None
    node = str(row[-1]) if len(row) > 1 else ""
    if SHOW_QIDS and node.startswith(WD_ENTITY_PREFIX):
        return f"{text} ({node[len(WD_ENTITY_PREFIX):]})"
    return _clean(text)


def _limit_with_ties(rows: list, limit: int) -> list[str]:
    """First `limit` distinct answers of a sorted result, plus any tied with the last.

    `rows` are (answer, sort value, film) in sorted order. "Earliest film after
    1990" has dozens of films sharing the year-only date 1991-01-01; all of
    them are correct answers, so none is dropped (up to MAX_ANSWERS).
    """
    kept: list[str] = []
    boundary = None
    for row in rows:
        if row[0] is None:
            continue
        text, sort_value = _render(row), _clean(row[1])
        if text is None or text in kept:
            continue
        if len(kept) >= limit and sort_value != boundary:
            break
        kept.append(text)
        if len(kept) == limit:
            boundary = sort_value
        if len(kept) >= MAX_ANSWERS:
            break
    return kept


def _to_reply(intent, result: QueryResult) -> str:
    """"Yes."/"No." for yes/no questions, else the answers in the course's
    template (or NO_ANSWER_REPLY when there are none)."""
    if result.query_type == "ASK":
        return format_answer(result)
    if isinstance(intent, Search) and intent.sort and intent.limit:
        rows = [(text,) for text in _limit_with_ties(result.rows, intent.limit)]
        if not rows:
            return NO_ANSWER_REPLY
        return FACTUAL_ANSWER_PREFIX + format_answer(QueryResult("SELECT", rows))
    rendered = (_render(r) for r in result if r[0] is not None)
    rows = [(text,) for text in rendered if text is not None]
    if isinstance(intent, Lookup) and intent.count:
        return FACTUAL_ANSWER_PREFIX + str(len(rows))
    if not rows:
        return NO_ANSWER_REPLY
    return FACTUAL_ANSWER_PREFIX + format_answer(QueryResult("SELECT", rows[:MAX_ANSWERS]))


def _answer_once(engine: NlqEngine, question: str, any_case: bool = False) -> str:
    intent = parse_question(question, engine.graph, engine.index, engine.lexicon, any_case)
    if intent is None:
        return NOT_UNDERSTOOD_REPLY
    classes = engine.movie_classes
    if isinstance(intent, Search) and (intent.sort or intent.years or intent.not_years):
        # A film series has the date of its first film and no rating of its
        # own, so date and rating questions only consider single films.
        classes = engine.index.film_classes
    query = build_query(intent, classes)
    logger.info("NLQ %r -> %s", question, query.replace("\n", " "))
    result = run_query(engine.graph, query, timeout=QUERY_TIMEOUT_SECONDS)
    return _to_reply(intent, result)


def answer(engine: NlqEngine, question: str) -> str:
    """Answer `question` in natural language; never raises.

    A question typed in lowercase (or all caps) is first tried with lowercase
    titles protected ("who directed the producers?"), then as usual.
    """
    try:
        question = strip_instruction_prefix(question)
        if question[1:].islower() or question.isupper():
            reply = _answer_once(engine, question, any_case=True)
            if reply not in (NOT_UNDERSTOOD_REPLY, NO_ANSWER_REPLY):
                return reply
        return _answer_once(engine, question)
    except SparqlTimeoutError:
        return TIMEOUT_REPLY
    except Exception:
        logger.exception("NLQ failed for %r", question)
        return NOT_UNDERSTOOD_REPLY
