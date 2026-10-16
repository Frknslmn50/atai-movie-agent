"""Knowledge graph loading.

Loads the movie knowledge graph (`dataset/graph.nt`, RDF N-Triples) from
`DATA_DIR` (see `config.settings`) into an rdflib `Graph` that `kg.sparql`
can query.

Loading the full graph (~2.4M triples) takes roughly two minutes -- this
is a one-time cost meant to happen once at bot startup, not per query.
"""

import logging
import os
import pickle
import tempfile

from rdflib import Graph

from config.settings import Settings

logger = logging.getLogger(__name__)

GRAPH_FILENAME = "graph.nt"
CACHE_FILENAME = "graph.pkl"


def _cache_paths(settings: Settings) -> list[str]:
    """Where the pickled graph may live: next to the data, else the temp dir."""
    return [
        os.path.join(settings.data_dir, CACHE_FILENAME),
        os.path.join(tempfile.gettempdir(), "atai_" + CACHE_FILENAME),
    ]


def _read_cache(path: str, graph_path: str) -> Graph | None:
    """Load a pickled graph if it exists and is newer than `graph.nt`."""
    try:
        if not os.path.exists(path) or os.path.getmtime(path) < os.path.getmtime(
            graph_path
        ):
            return None
        with open(path, "rb") as f:
            graph = pickle.load(f)
        return graph if isinstance(graph, Graph) else None
    except Exception:
        logger.warning("Ignoring unreadable graph cache %s", path, exc_info=True)
        return None


def _write_cache(graph: Graph, settings: Settings) -> None:
    """Best-effort cache write (the data dir may be read-only on Nuvolos)."""
    for path in _cache_paths(settings):
        tmp = path + ".tmp"
        try:
            with open(tmp, "wb") as f:
                pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
            return
        except Exception:
            logger.info("Could not write graph cache to %s", path)
            if os.path.exists(tmp):
                os.remove(tmp)


def load_graph(settings: Settings) -> Graph:
    """Load `<settings.data_dir>/graph.nt` into an in-memory rdflib Graph.

    Parsing takes ~2 minutes, which eats most of the grader's 3-minute
    setup window, so a pickled copy (~15 s to load) is used when a fresh
    one exists, and written after the first parse.
    """
    graph_path = os.path.join(settings.data_dir, GRAPH_FILENAME)
    for path in _cache_paths(settings):
        cached = _read_cache(path, graph_path)
        if cached is not None:
            return cached
    graph = Graph()
    graph.parse(graph_path, format="nt")
    _write_cache(graph, settings)
    return graph
