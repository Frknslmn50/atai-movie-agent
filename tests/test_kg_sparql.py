"""Tests for kg.sparql.

- Fast unit tests (no dataset needed) covering the "is this even SPARQL?"
  behavior via an empty graph.
- One slow integration test: the course's own example SPARQL query
  (Project-Intro slides, Stage 1: "Who are the cast members of the movie
  'The Atomic Cafe'?") against the real knowledge graph (dataset/graph.nt).
  Loads the full ~2.4M-triple graph (~2 minutes) via a module-scoped
  fixture, shared across the tests in this file rather than reloaded per
  test.
"""

import time

import pytest
from rdflib import Graph

from config.settings import load_settings
from kg.graph import load_graph
from kg.sparql import (
    NOT_SPARQL_REPLY,
    TIMEOUT_REPLY,
    InvalidSparqlQueryError,
    QueryResult,
    SparqlTimeoutError,
    _extract_query,
    answer,
    format_answer,
    run_query,
)


class _SlowGraph:
    """Duck-typed stand-in for rdflib.Graph whose query() never returns in time."""

    def query(self, query):
        time.sleep(0.5)
        return []


ATOMIC_CAFE_QUERY = """
PREFIX ddis: <http://ddis.ch/atai/>
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX schema: <http://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?answerLabel ?answerItem WHERE {
  ?movieItem rdfs:label "The Atomic Cafe" .
  ?movieItem wdt:P161 ?answerItem .
  ?answerItem rdfs:label ?answerLabel .
}
"""

EXPECTED_CAST = {"Lloyd Bentsen", "Harry S. Truman", "Paul Tibbets"}


def test_run_query_raises_for_non_sparql_input():
    """Garbage input should be recognized as "not SPARQL", not just fail oddly."""
    with pytest.raises(InvalidSparqlQueryError):
        run_query(Graph(), "this is not a sparql query at all")


def test_answer_returns_friendly_message_for_non_sparql_input():
    """`answer()` -- what main.py's handler actually calls -- should turn
    non-SPARQL input into the friendly NOT_SPARQL_REPLY, not raise."""
    reply = answer(Graph(), "this is not a sparql query at all")
    assert reply == NOT_SPARQL_REPLY


def test_format_answer_does_not_assume_a_fixed_variable_name():
    """Regression test for a live bug: format_answer used to hard-code a
    lookup for a variable named "answerLabel", so any valid SPARQL query
    naming its SELECT variable something else crashed with a KeyError
    instead of answering. Variable names are entirely up to whoever wrote
    the query -- format_answer must work regardless."""
    graph = Graph()
    graph.parse(
        data='<http://example.org/x> <http://example.org/label> "Hello" .',
        format="nt",
    )
    results = run_query(
        graph,
        "SELECT ?somethingElse WHERE "
        '{ ?s <http://example.org/label> ?somethingElse }',
    )
    assert format_answer(results) == "Hello"


def test_format_answer_handles_ask_queries():
    """Regression test for a live bug: an ASK query's result iterates as a
    raw list of bools ([True]/[False]), so treating it like a SELECT
    result crashed with "'bool' object is not subscriptable". ASK needs
    its own Yes./No. formatting."""
    graph = Graph()
    graph.parse(
        data='<http://example.org/x> <http://www.w3.org/2000/01/rdf-schema#label> "Arrival" .',
        format="nt",
    )
    rdfs_label = "<http://www.w3.org/2000/01/rdf-schema#label>"

    true_result = run_query(graph, f'ASK {{ <http://example.org/x> {rdfs_label} "Arrival" }}')
    assert format_answer(true_result) == "Yes."

    false_result = run_query(graph, f'ASK {{ <http://example.org/x> {rdfs_label} "Nope" }}')
    assert format_answer(false_result) == "No."


def test_format_answer_handles_ask_with_no_rows_defensively():
    """rdflib always returns exactly one bool for a real ASK query, but
    format_answer should degrade gracefully rather than crash if that
    ever isn't the case."""
    empty_ask_result = QueryResult(query_type="ASK", rows=[])
    assert format_answer(empty_ask_result) == "I couldn't find an answer to that."


def test_answer_handles_ask_query_end_to_end():
    graph = Graph()
    graph.parse(
        data='<http://example.org/x> <http://www.w3.org/2000/01/rdf-schema#label> "Arrival" .',
        format="nt",
    )
    reply = answer(
        graph,
        'PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> ASK { ?x rdfs:label "Arrival" }',
    )
    assert reply == "Yes."


def test_extract_query_finds_query_after_greeting():
    message = 'Hi\nSELECT ?x WHERE { ?x <http://example.org/label> "Hello" }'
    extracted = _extract_query(message)
    assert extracted == 'SELECT ?x WHERE { ?x <http://example.org/label> "Hello" }'


def test_extract_query_finds_query_with_leading_prefix_after_chatter():
    message = (
        "Hey, can you give me the result of this query "
        "PREFIX ex: <http://example.org/> "
        "SELECT ?x WHERE { ?x ex:label ?y }"
    )
    extracted = _extract_query(message)
    assert extracted.startswith("PREFIX ex:")


def test_extract_query_ignores_conversational_use_of_query_keywords():
    """"select"/"ask"/etc. used as ordinary English words must not trigger
    a (bogus) extraction -- they're not followed by SPARQL-shaped syntax."""
    assert _extract_query("Can you select a good movie for me?") is None
    assert _extract_query("Can I ask you something?") is None
    assert _extract_query("Hello") is None


def test_answer_handles_a_query_wrapped_in_conversational_text():
    """A message like 'Hey, can you give me the result of this query
    [QUERY]' should still be answered, not rejected as non-SPARQL."""
    graph = Graph()
    graph.parse(
        data='<http://example.org/x> <http://example.org/label> "Hello" .',
        format="nt",
    )
    message = (
        "Hey, can you give me the result of this query "
        "SELECT ?y WHERE { ?x <http://example.org/label> ?y }"
    )
    assert answer(graph, message) == "Hello"


def test_run_query_raises_on_timeout():
    """A query that doesn't finish within `timeout` should raise, not hang
    the caller -- one slow query must not block replies to every room."""
    with pytest.raises(SparqlTimeoutError):
        run_query(_SlowGraph(), "irrelevant -- _SlowGraph.query() ignores it", timeout=0.05)


def test_answer_returns_friendly_message_on_timeout():
    """Uses a short explicit timeout rather than the real ~15s default, so
    this test stays fast."""
    reply = answer(_SlowGraph(), "irrelevant -- _SlowGraph.query() ignores it", timeout=0.05)
    assert reply == TIMEOUT_REPLY


@pytest.fixture(scope="module")
def graph():
    """Load the real knowledge graph once for every test in this module."""
    settings = load_settings()
    return load_graph(settings)


@pytest.mark.slow
def test_atomic_cafe_cast_members(graph):
    """Matches the course's own Stage 1 example question/query exactly."""
    results = run_query(graph, ATOMIC_CAFE_QUERY)

    answer_labels = {str(row["answerLabel"]) for row in results}
    assert answer_labels == EXPECTED_CAST

    sentence = format_answer(results)
    for name in EXPECTED_CAST:
        assert name in sentence


@pytest.mark.slow
def test_answer_end_to_end_with_real_query(graph):
    """Exercises the exact function main.py's handler calls."""
    reply = answer(graph, ATOMIC_CAFE_QUERY)
    for name in EXPECTED_CAST:
        assert name in reply
