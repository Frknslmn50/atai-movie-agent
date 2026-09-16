"""SPARQL query execution over the loaded knowledge graph.

Turns query results into the natural-language sentences the bot sends back
(per CLAUDE.md: factual answers list all results joined with "and").
"""


def run_query(graph, query: str) -> list:
    """Execute a SPARQL `query` against `graph` and return the raw results.

    TODO: implement once `kg.graph.load_graph` returns a real graph object.
    """
    raise NotImplementedError


def format_answer(results: list) -> str:
    """Turn raw SPARQL results into a natural-language sentence.

    TODO: implement per CLAUDE.md's answer conventions (join multiple
    results with "and").
    """
    raise NotImplementedError
