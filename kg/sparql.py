"""SPARQL query execution over the loaded knowledge graph.

Turns query results into the natural-language sentences the bot sends back
(per CLAUDE.md: factual answers list all results joined with "and").
"""

import concurrent.futures
import re
from dataclasses import dataclass

from pyparsing.exceptions import ParseException
from rdflib import Graph

# Matches the earliest point in a message that looks like the *start* of
# real SPARQL syntax: a PREFIX/BASE declaration, or a query-form keyword
# followed by SPARQL-shaped syntax (not just the bare English word --
# "can you select a movie" must not match "SELECT"). Used to find a query
# a user embedded in conversational text, e.g. "Hey, can you run this:
# SELECT ...".
_QUERY_START_PATTERN = re.compile(
    r"""
    \bPREFIX\b \s+ \w* : \s* <
    | \bBASE\b \s* <
    | \bSELECT\b \s* (?:\*|\?)
    | \bASK\b \s* \{
    | \bCONSTRUCT\b \s* \{
    | \bDESCRIBE\b \s* (?:\?|<)
    """,
    re.IGNORECASE | re.VERBOSE,
)

# `bot.message_loop` runs on a single thread shared by every chatroom, so
# one slow/pathological query would otherwise block replies to *every*
# room until it finishes. This bounds how long we wait.
DEFAULT_QUERY_TIMEOUT_SECONDS = 15.0

NOT_SPARQL_REPLY = (
    "I'd be glad to help with SPARQL queries over the movie knowledge "
    "graph -- that doesn't look like a valid SPARQL query, though. "
    "Please try again."
)

TIMEOUT_REPLY = (
    "That query is taking too long to run, so I've given up waiting. "
    "Please try a simpler or more targeted query."
)


class InvalidSparqlQueryError(ValueError):
    """Raised by `run_query` when given text that isn't valid SPARQL."""


class SparqlTimeoutError(TimeoutError):
    """Raised by `run_query` when execution exceeds its time budget."""


@dataclass
class QueryResult:
    """A SPARQL result together with its query form (SELECT/ASK/...).

    `ASK` queries answer True/False rather than binding variables, so
    `format_answer` needs to know which kind of result this is to format
    it correctly -- treating an ASK result as if it were a list of
    SELECT-style rows crashes (a bool isn't subscriptable).

    Iterating a QueryResult iterates its rows directly, so existing code
    written against a plain `list[ResultRow]` keeps working unchanged.
    """

    query_type: str  # "SELECT", "ASK", "CONSTRUCT", or "DESCRIBE"
    rows: list

    def __iter__(self):
        return iter(self.rows)


def run_query(
    graph: Graph, query: str, timeout: float = DEFAULT_QUERY_TIMEOUT_SECONDS
) -> QueryResult:
    """Execute a SPARQL `query` against `graph` and return its result.

    Runs on a worker thread so a hung query can't block the caller forever;
    once `timeout` elapses we give up and raise, rather than waiting. Note
    this is a *soft* timeout: CPython can't forcibly kill a running thread,
    so a truly pathological query keeps consuming CPU in the background
    after we've stopped waiting on it. That's an acceptable trade-off
    against non-malicious erroneous input (the case CLAUDE.md asks us to
    harden against) -- it just isn't a hard resource cap.

    Raises:
        InvalidSparqlQueryError: if `query` is not syntactically valid SPARQL.
        SparqlTimeoutError: if execution doesn't finish within `timeout`.
    """

    def _execute() -> QueryResult:
        result = graph.query(query)
        # Materialize inside the worker thread (not lazily on the caller's
        # side) so `timeout` actually bounds the real evaluation work.
        rows = list(result)
        return QueryResult(query_type=result.type, rows=rows)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        future = executor.submit(_execute)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as e:
            raise SparqlTimeoutError(
                f"Query did not complete within {timeout}s"
            ) from e
        except ParseException as e:
            raise InvalidSparqlQueryError(str(e)) from e
    finally:
        executor.shutdown(wait=False)


def format_answer(results: QueryResult) -> str:
    """Turn a query result into a natural-language sentence.

    `ASK` queries get a "Yes."/"No." reply. Otherwise (`SELECT`, and as a
    reasonable fallback for `CONSTRUCT`/`DESCRIBE`), each row's first bound
    value is taken and multiple results are joined with "and" per
    CLAUDE.md's answer conventions for factual questions. Stage 1 queries
    are user-supplied SPARQL, so we can't assume a fixed SELECT variable
    name (e.g. "answerLabel") -- that previously crashed with a KeyError on
    any query naming its variables differently. Taking the first column
    positionally works regardless of naming, and matches the convention
    the course's own example query uses (the human-readable label listed
    first, e.g. `SELECT ?answerLabel ?answerItem`).
    """
    if results.query_type == "ASK":
        if not results.rows:
            return "I couldn't find an answer to that."
        return "Yes." if results.rows[0] else "No."

    values = [str(row[0]) for row in results if row[0] is not None]

    if not values:
        return "I couldn't find an answer to that."
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return f"{values[0]} and {values[1]}"
    return ", ".join(values[:-1]) + f", and {values[-1]}"


def looks_like_sparql(message: str) -> bool:
    """True if `message` contains something shaped like a SPARQL query."""
    return _QUERY_START_PATTERN.search(message) is not None


def _extract_query(message: str) -> str | None:
    """Find where an embedded SPARQL query starts inside `message`, if any.

    Returns the substring from the earliest SPARQL-shaped starting point
    onward (dropping any conversational text before it), or None if
    nothing in `message` looks like the start of a real query.
    """
    match = _QUERY_START_PATTERN.search(message)
    if match is None:
        return None
    return message[match.start() :]


def answer(
    graph: Graph, message: str, timeout: float = DEFAULT_QUERY_TIMEOUT_SECONDS
) -> str:
    """Run `message` as a SPARQL query and return a natural-language reply.

    This is the Stage 1 message handler's core logic (see main.py). Tries
    `message` as-is first; if that's not valid SPARQL, tries a query
    extracted from within it (for messages like "Hey, can you run this:
    SELECT ..."). If nothing works, or it takes too long, returns a
    friendly message instead of raising. Any other failure (e.g. a
    graph/store problem) still propagates -- `bot.message_loop` already
    catches that and falls back to its own generic reply.
    """
    candidates = [message]
    extracted = _extract_query(message)
    if extracted is not None and extracted != message:
        candidates.append(extracted)

    for candidate in candidates:
        try:
            results = run_query(graph, candidate, timeout=timeout)
        except InvalidSparqlQueryError:
            continue
        except SparqlTimeoutError:
            return TIMEOUT_REPLY
        return format_answer(results)

    return NOT_SPARQL_REPLY
