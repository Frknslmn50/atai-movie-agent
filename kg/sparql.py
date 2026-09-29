"""SPARQL query execution over the loaded knowledge graph.

Turns query results into the natural-language sentences the bot sends back
(per CLAUDE.md: factual answers list all results joined with "and").
"""

from pyparsing.exceptions import ParseException
from rdflib import Graph
from rdflib.query import ResultRow

NOT_SPARQL_REPLY = (
    "I'd be glad to help with SPARQL queries over the movie knowledge "
    "graph -- that doesn't look like a valid SPARQL query, though. "
    "Please try again."
)


class InvalidSparqlQueryError(ValueError):
    """Raised by `run_query` when given text that isn't valid SPARQL."""


def run_query(graph: Graph, query: str) -> list[ResultRow]:
    """Execute a SPARQL `query` against `graph` and return the raw result rows.

    Raises:
        InvalidSparqlQueryError: if `query` is not syntactically valid SPARQL.
    """
    try:
        return list(graph.query(query))
    except ParseException as e:
        raise InvalidSparqlQueryError(str(e)) from e


def format_answer(results: list[ResultRow]) -> str:
    """Turn each result row's first bound value into a natural-language sentence.

    Multiple results are joined with "and" per CLAUDE.md's answer
    conventions for factual questions. Stage 1 queries are user-supplied
    SPARQL, so we can't assume a fixed SELECT variable name (e.g.
    "answerLabel") -- that previously crashed with a KeyError on any query
    naming its variables differently. Taking the first column positionally
    works regardless of naming, and matches the convention the course's
    own example query uses (the human-readable label listed first, e.g.
    `SELECT ?answerLabel ?answerItem`).
    """
    values = [str(row[0]) for row in results if row[0] is not None]

    if not values:
        return "I couldn't find an answer to that."
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return f"{values[0]} and {values[1]}"
    return ", ".join(values[:-1]) + f", and {values[-1]}"


def answer(graph: Graph, message: str) -> str:
    """Run `message` as a SPARQL query and return a natural-language reply.

    This is the Stage 1 message handler's core logic (see main.py): if
    `message` isn't valid SPARQL, returns a friendly message asking for a
    SPARQL query instead of raising. Any other failure (e.g. a graph/store
    problem) still propagates -- `bot.message_loop` already catches that
    and falls back to its own generic reply.
    """
    try:
        results = run_query(graph, message)
    except InvalidSparqlQueryError:
        return NOT_SPARQL_REPLY
    return format_answer(results)
