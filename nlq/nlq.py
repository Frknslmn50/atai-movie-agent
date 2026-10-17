"""Stage 2 handler: answer a natural-language question from the knowledge graph."""

import logging
import re
import time
from dataclasses import dataclass

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS, XSD

from kg.sparql import (
    QueryResult,
    SparqlTimeoutError,
    TIMEOUT_REPLY,
    format_answer,
    run_query,
)
from nlq.entities import WD_NS, EntityIndex, build_entity_index
from nlq.intents import Search
from nlq.parser import parse_question, prefers_lowercase_titles
from nlq.relations import Lexicon
from nlq.sparql_builder import build_query

logger = logging.getLogger(__name__)

NOT_UNDERSTOOD_REPLY = (
    "Sorry, I couldn't work out what you're asking. Could you rephrase the "
    "question, e.g. \"Who directed Inception?\""
)
NO_ANSWER_REPLY = "I couldn't find an answer to that."
# Verbalisation template from the course's examples.
FACTUAL_ANSWER_PREFIX = "The factual answer is: "

_TIME_SUFFIX = re.compile(r"^(\d{4}-\d{2}-\d{2})T00:00:00(?:Z|[+-]00:00)?$")
# One query may take this long; a question (both parses) at most the budget.
QUERY_TIMEOUT_SECONDS = 40.0
ANSWER_BUDGET_SECONDS = 50.0
# A superlative lists the requested number of films plus ties, up to this many.
MAX_LISTED = 10

_QUESTION_START = r"(?=(?:who|whom|whose|what|which|when|where|how|why)\b)"
# Polite preambles carry no task content (course script, NLU section), and the
# graders prefix every question with "Please answer this question ...:".
_PREAMBLES = [
    re.compile(
        r"^please\s+answer\s+(?:this|the\s+following)\s+questions?\b"
        r"(?:\s+(?:with|using|via|by)\s+(?:an?\s+)?[\w-]+\s+approach)?\s*[:.,;!-]*\s*",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:hi|hello|hey)(?:\s*[,!.:-]+\s*|\s+" + _QUESTION_START + ")", re.IGNORECASE),
    re.compile(
        r"^(?:please|pls|plz)\b[\s,:-]*(?=(?:who|whom|whose|what|which|when|where|how"
        r"|why|can|could|is|are|was|were|did|does|do)\b"
        r"|(?:tell|give|list|name|show)\s+(?:me|us|the|a|an|all)\b)",  # not "Please Give"
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?(?:tell|show|give)\s+me"
        r"|(?:do|does)\s+(?:you|anyone)\s+know"
        r"|i(?:\s+would|['’]d)\s+like\s+to\s+know"
        r"|i\s+(?:want|wanna|need)\s+to\s+know"
        r"|i(?:\s+am|['’]m)\s+(?:wondering|curious)"
        r"|tell\s+me)\s*[:,-]?\s*" + _QUESTION_START,
        re.IGNORECASE,
    ),
]
# A whole question wrapped in quotes would otherwise be masked as a title.
_WRAPPED_QUESTION = re.compile(
    r"[\"“'‘]\s*((?=(?:who|whom|whose|what|which|when|where|how|why|did|does|do|is|are"
    r"|was|were|has|have|had|can|could|in|name|list|tell|give|show)\b).+?)\s*[\"”'’]\W*",
    re.IGNORECASE,
)
# Skolemised "unknown value" nodes: no label and no meaning for the user.
_UNKNOWN_VALUE = "http://www.wikidata.org/.well-known/genid/"


@dataclass
class NlqEngine:
    """Everything `answer` needs; build once at startup with `build_engine`."""

    graph: Graph
    index: EntityIndex
    lexicon: Lexicon


def build_engine(graph: Graph) -> NlqEngine:
    """Index the graph's labels and relations (a few seconds, once)."""
    return NlqEngine(graph, build_entity_index(graph), Lexicon(graph))


def strip_preamble(question: str) -> str:
    """Drop the graders' prefix and polite preambles ("Can you tell me ...")."""
    text = question.strip()
    for _ in range(4):
        stripped = text
        for preamble in _PREAMBLES:
            stripped = preamble.sub("", stripped, count=1).strip()
        if stripped == text:
            break
        text = stripped
    wrapped = _WRAPPED_QUESTION.fullmatch(text)
    if wrapped:
        text = wrapped.group(1)
    return text or question.strip()


def _clean(value: object) -> str | None:
    """Render a result value (None for an "unknown value" node).

    Dates lose their meaningless midnight time, whole floats (box office
    "836848102.0") their ".0", and an entity without a label is shown by its
    Wikidata ID ("Q3772"). Decimals such as the rating "7.0" stay as stored.
    """
    text = str(value)
    if isinstance(value, URIRef) and text.startswith(WD_NS):
        return text[len(WD_NS) :]
    if text.startswith(_UNKNOWN_VALUE):
        return None
    match = _TIME_SUFFIX.match(text)
    if match:
        return match.group(1)
    is_float = isinstance(value, Literal) and value.datatype in (XSD.float, XSD.double)
    if is_float and re.fullmatch(r"-?\d+\.0", text):
        return text[:-2]
    return text


def _shown(graph: Graph, value):
    """What to show for a result value: an entity's label (the entity itself
    if it has none), a literal as it is."""
    if isinstance(value, URIRef):
        label = graph.value(value, RDFS.label)
        return value if label is None else label
    return value


def _labelled_first(values: list) -> list:
    """Drop unlabeled entities, unless nothing else is left: a label-based
    SPARQL query (the graders') never lists those."""
    labelled = [v for v in values if not isinstance(v, URIRef)]
    return labelled or values


def _top(graph: Graph, intent: Search, result: QueryResult) -> list:
    """Answers of a sorted search (rows: film, value), best first: each film
    once (at its best value), labelled films first, `intent.limit` of them
    plus any ties with the last one; ties stop at MAX_LISTED answers (or at
    the limit, if more were asked for). With `answer_key` the values
    themselves (dates) instead of the films."""
    best: dict = {}
    for film, key in result:
        best.setdefault(film, key)
    ranked = [(_shown(graph, film), key) for film, key in best.items()]
    labelled = [item for item in ranked if not isinstance(item[0], URIRef)]
    ranked = labelled or ranked
    limit = intent.limit or 1
    top = ranked[:limit]
    if top:
        top += [item for item in ranked[limit:] if item[1] == top[-1][1]]
    top = top[: max(limit, MAX_LISTED)]
    return [key if intent.answer_key else answer for answer, key in top]


def _to_reply(graph: Graph, intent, result: QueryResult) -> tuple[str, bool]:
    """(reply, whether an answer was found). "No." is an answer too."""
    if result.query_type == "ASK":
        return format_answer(result), bool(result.rows)
    if getattr(intent, "count", False):
        values = [_clean(row[0]) for row in result if row[0] is not None]
        total = values[0] if values else "0"
        return FACTUAL_ANSWER_PREFIX + total, total != "0"
    if isinstance(intent, Search) and intent.sort:
        shown = _top(graph, intent, result)
    else:
        shown = _labelled_first([_shown(graph, row[0]) for row in result if row[0] is not None])
    values = [v for v in (_clean(v) for v in shown) if v is not None]
    if not values:
        return NO_ANSWER_REPLY, False
    rows = [(v,) for v in dict.fromkeys(values)]
    return FACTUAL_ANSWER_PREFIX + format_answer(QueryResult("SELECT", rows)), True


def _answer_once(
    engine: NlqEngine, question: str, lowercase_titles: bool, timeout: float
) -> tuple[str, bool]:
    """(reply, whether an answer was found); NOT_UNDERSTOOD_REPLY if unparsed."""
    intent = parse_question(
        question, engine.graph, engine.index, engine.lexicon, lowercase_titles=lowercase_titles
    )
    if intent is None:
        return NOT_UNDERSTOOD_REPLY, False
    query = build_query(intent)
    logger.info("NLQ %r -> %s", question, query.replace("\n", " "))
    result = run_query(engine.graph, query, timeout=timeout)
    return _to_reply(engine.graph, intent, result)


def answer(engine: NlqEngine, question: str) -> str:
    """Answer `question` in natural language; never raises.

    There are two parses: the normal one, and a lenient one that keeps
    lowercase film titles whole ("who directed the music man"). The lenient
    one goes first when such a title contains a relation cue; the other one
    is the retry when the first can't be parsed or finds nothing. If neither
    finds anything, a parse that was understood wins over "not understood".
    Both share ANSWER_BUDGET_SECONDS, which keeps answers within the
    graders' one-minute limit.
    """
    deadline = time.monotonic() + ANSWER_BUDGET_SECONDS
    try:
        question = strip_preamble(question)
        lenient_first = prefers_lowercase_titles(
            question, engine.index, engine.graph, engine.lexicon
        )
        reply, found = _answer_once(
            engine, question, lenient_first, min(QUERY_TIMEOUT_SECONDS, ANSWER_BUDGET_SECONDS)
        )
    except SparqlTimeoutError:
        return TIMEOUT_REPLY
    except Exception:
        logger.exception("NLQ failed for %r", question)
        return NOT_UNDERSTOOD_REPLY
    remaining = deadline - time.monotonic()
    if found or remaining < 1.0:
        return reply
    try:
        retry, retry_found = _answer_once(
            engine, question, not lenient_first, min(QUERY_TIMEOUT_SECONDS, remaining)
        )
    except Exception:
        logger.exception("NLQ retry failed for %r", question)
        return reply
    if retry_found or reply == NOT_UNDERSTOOD_REPLY:
        return retry
    return reply
