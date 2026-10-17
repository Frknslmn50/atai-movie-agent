"""Stage 2 handler: answer a natural-language question from the knowledge graph."""

import logging
import re
from dataclasses import dataclass

from rdflib import Graph

from kg.sparql import (
    QueryResult,
    SparqlTimeoutError,
    TIMEOUT_REPLY,
    format_answer,
    run_query,
)
from nlq.entities import EntityIndex, build_entity_index, build_film_classes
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


def build_engine(graph: Graph) -> NlqEngine:
    """Index the graph's labels and relations (a few seconds, once)."""
    film_classes = build_film_classes(graph)
    return NlqEngine(
        graph, build_entity_index(graph, film_classes), Lexicon(graph, film_classes)
    )


def strip_instruction_prefix(question: str) -> str:
    """Drop a leading "Please answer this question ...:" instruction, if any."""
    stripped = _INSTRUCTION_PREFIX.sub("", question, count=1).strip()
    return stripped or question


def _clean(value: object) -> str:
    """Render a result value for the reply.

    Dates lose their meaningless midnight time, and an entity without a
    label (it comes back as its URL) is shown as its bare ID, e.g. `Q110929386`.
    """
    text = str(value)
    if text.startswith(WD_ENTITY_PREFIX):
        return text[len(WD_ENTITY_PREFIX) :]
    match = _TIME_SUFFIX.match(text)
    if match:
        return match.group(1)
    if re.fullmatch(r"-?\d+\.0", text):
        return text[:-2]
    return text


def _limit_with_ties(rows: list, limit: int) -> list[str]:
    """First `limit` distinct answers of a sorted result, plus any tied with the last.

    `rows` are (answer, sort value) in sorted order. "Earliest film after
    1990" has dozens of films sharing the year-only date 1991-01-01; all of
    them are correct answers, so none is dropped (up to MAX_ANSWERS).
    """
    kept: list[str] = []
    boundary = None
    for row in rows:
        if row[0] is None:
            continue
        text, sort_value = _clean(row[0]), _clean(row[1])
        if text in kept:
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
    rows = [(_clean(r[0]),) for r in result if r[0] is not None and "/.well-known/genid/" not in r[0]]
    if isinstance(intent, Lookup) and intent.count:
        return FACTUAL_ANSWER_PREFIX + str(len(rows))
    if not rows:
        return NO_ANSWER_REPLY
    return FACTUAL_ANSWER_PREFIX + format_answer(QueryResult("SELECT", rows[:MAX_ANSWERS]))


def _answer_once(engine: NlqEngine, question: str, any_case: bool = False) -> str:
    intent = parse_question(question, engine.graph, engine.index, engine.lexicon, any_case)
    if intent is None:
        return NOT_UNDERSTOOD_REPLY
    query = build_query(intent, engine.index.film_classes)
    logger.info("NLQ %r -> %s", question, query.replace("\n", " "))
    result = run_query(engine.graph, query, timeout=QUERY_TIMEOUT_SECONDS)
    return _to_reply(intent, result)


def answer(engine: NlqEngine, question: str) -> str:
    """Answer `question` in natural language; never raises.

    A question typed in lowercase (or all caps) that gets no answer is tried
    once more with lowercase titles protected ("who directed the producers?").
    """
    try:
        question = strip_instruction_prefix(question)
        reply = _answer_once(engine, question)
        failed = (NOT_UNDERSTOOD_REPLY, NO_ANSWER_REPLY)
        if reply in failed and (question[1:].islower() or question.isupper()):
            retry = _answer_once(engine, question, any_case=True)
            if retry not in failed:
                reply = retry
        return reply
    except SparqlTimeoutError:
        return TIMEOUT_REPLY
    except Exception:
        logger.exception("NLQ failed for %r", question)
        return NOT_UNDERSTOOD_REPLY
