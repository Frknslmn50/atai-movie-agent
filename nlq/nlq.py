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
from nlq.entities import EntityIndex, build_entity_index
from nlq.intents import Lookup
from nlq.parser import parse_question
from nlq.relations import Lexicon
from nlq.sparql_builder import build_query

logger = logging.getLogger(__name__)

NOT_UNDERSTOOD_REPLY = (
    "Sorry, I couldn't work out what you're asking. Could you rephrase the "
    "question, e.g. \"Who directed Inception?\""
)
NO_ANSWER_REPLY = "I couldn't find an answer to that."

_TIME_SUFFIX = re.compile(r"^(\d{4}-\d{2}-\d{2})T00:00:00(?:Z|[+-]00:00)?$")
QUERY_TIMEOUT_SECONDS = 20.0


@dataclass
class NlqEngine:
    """Everything `answer` needs; build once at startup with `build_engine`."""

    graph: Graph
    index: EntityIndex
    lexicon: Lexicon


def build_engine(graph: Graph) -> NlqEngine:
    """Index the graph's labels and relations (a few seconds, once)."""
    return NlqEngine(graph, build_entity_index(graph), Lexicon(graph))


def _clean(value: object) -> str:
    """Render a result value; dates lose their meaningless midnight time."""
    text = str(value)
    match = _TIME_SUFFIX.match(text)
    if match:
        return match.group(1)
    if re.fullmatch(r"-?\d+\.0", text):
        return text[:-2]
    return text


def _to_reply(intent, result: QueryResult) -> str:
    if result.query_type == "ASK":
        return format_answer(result)
    rows = [(_clean(r[0]),) for r in result if r[0] is not None]
    if isinstance(intent, Lookup) and intent.count:
        return str(len(rows))
    if not rows:
        return NO_ANSWER_REPLY
    return format_answer(QueryResult("SELECT", rows))


def answer(engine: NlqEngine, question: str) -> str:
    """Answer `question` in natural language; never raises."""
    try:
        intent = parse_question(question, engine.graph, engine.index, engine.lexicon)
        if intent is None:
            return NOT_UNDERSTOOD_REPLY
        query = build_query(intent)
        logger.info("NLQ %r -> %s", question, query.replace("\n", " "))
        result = run_query(engine.graph, query, timeout=QUERY_TIMEOUT_SECONDS)
        return _to_reply(intent, result)
    except SparqlTimeoutError:
        return TIMEOUT_REPLY
    except Exception:
        logger.exception("NLQ failed for %r", question)
        return NOT_UNDERSTOOD_REPLY
