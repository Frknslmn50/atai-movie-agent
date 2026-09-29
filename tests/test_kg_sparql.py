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

import pytest
from rdflib import Graph

from config.settings import load_settings
from kg.graph import load_graph
from kg.sparql import NOT_SPARQL_REPLY, InvalidSparqlQueryError, answer, format_answer, run_query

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
