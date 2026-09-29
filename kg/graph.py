"""Knowledge graph loading.

Loads the movie knowledge graph (`dataset/graph.nt`, RDF N-Triples) from
`DATA_DIR` (see `config.settings`) into an rdflib `Graph` that `kg.sparql`
can query.

Loading the full graph (~2.4M triples) takes roughly two minutes -- this
is a one-time cost meant to happen once at bot startup, not per query.
"""

import os

from rdflib import Graph

from config.settings import Settings

GRAPH_FILENAME = "graph.nt"


def load_graph(settings: Settings) -> Graph:
    """Parse `<settings.data_dir>/graph.nt` into an in-memory rdflib Graph."""
    graph_path = os.path.join(settings.data_dir, GRAPH_FILENAME)
    graph = Graph()
    graph.parse(graph_path, format="nt")
    return graph
