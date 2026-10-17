"""Knowledge graph loading.

Loads the movie knowledge graph (`dataset/graph.nt`, RDF N-Triples) from
`DATA_DIR` (see `config.settings`) into an rdflib `Graph` that `kg.sparql`
can query.

Parsing the full graph (~2.4M triples) takes 1.5-4 minutes depending on the
machine, so a pickled copy is cached after the first parse and loaded
instead (~15-30 s). This is a one-time cost at bot startup, not per query.
"""

import gc
import hashlib
import json
import logging
import os
import pickle
import tempfile
import threading

from rdflib import Graph

from config.settings import Settings

logger = logging.getLogger(__name__)

GRAPH_FILENAME = "graph.nt"
CACHE_FILENAME = "graph.pkl"
REPO_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache")


def _cache_paths(settings: Settings) -> list[str]:
    """Where the pickled graph may live: next to the data (often read-only on
    Nuvolos), in the repository's `.cache/`, else the system temp dir."""
    return [
        os.path.join(settings.data_dir, CACHE_FILENAME),
        os.path.join(REPO_CACHE_DIR, CACHE_FILENAME),
        os.path.join(tempfile.gettempdir(), "atai_" + CACHE_FILENAME),
    ]


def _sha1(path: str) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_stamp(graph_path: str) -> dict:
    """What identifies the graph.nt a cache was made from (~1 s to hash)."""
    stat = os.stat(graph_path)
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha1": _sha1(graph_path)}


def _matches_source(meta: dict, graph_path: str) -> bool:
    """Same size, and the same mtime or (copied/remounted file) the same content."""
    stat = os.stat(graph_path)
    if meta.get("size") != stat.st_size:
        return False
    return meta.get("mtime_ns") == stat.st_mtime_ns or meta.get("sha1") == _sha1(graph_path)


def _read_cache(path: str, graph_path: str) -> Graph | None:
    """Load a pickled graph made from the current `graph.nt`.

    The cache's `.meta.json` records which graph.nt it was made from (see
    `_matches_source`); an older cache without one is accepted only if it is
    newer than graph.nt.
    """
    try:
        if not os.path.exists(path):
            return None
        meta_path = path + ".meta.json"
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                if not _matches_source(json.load(f), graph_path):
                    return None
        elif os.path.getmtime(path) < os.path.getmtime(graph_path):
            return None
        # Unpickling creates millions of objects and no garbage; the cyclic
        # GC would only rescan them over and over (measured ~2x slower).
        gc.disable()
        try:
            with open(path, "rb") as f:
                graph = pickle.load(f)
        finally:
            gc.enable()
        return graph if isinstance(graph, Graph) else None
    except Exception:
        logger.warning("Ignoring unreadable graph cache %s", path, exc_info=True)
        return None


def _write_cache(graph: Graph, settings: Settings) -> None:
    """Best-effort cache write (the data dir may be read-only on Nuvolos)."""
    graph_path = os.path.join(settings.data_dir, GRAPH_FILENAME)
    try:
        stamp = _source_stamp(graph_path)
    except OSError:
        logger.info("Not caching the graph: cannot read %s", graph_path)
        return
    for path in _cache_paths(settings):
        tmp = path + ".tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(tmp, "wb") as f:
                pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
            with open(path + ".meta.json", "w", encoding="utf-8") as f:
                json.dump(stamp, f)
            logger.info("Wrote graph cache %s", path)
            return
        except Exception:
            logger.info("Could not write graph cache to %s", path)
            if os.path.exists(tmp):
                os.remove(tmp)


def load_graph(settings: Settings, background_cache_write: bool = False) -> Graph:
    """Load `<settings.data_dir>/graph.nt` into an in-memory rdflib Graph.

    A pickled copy made from the current graph.nt is used when one exists.
    Otherwise the N-Triples file is parsed and the cache written. With
    `background_cache_write` (the bot) the ~0.5 GB write happens on a thread
    so answering can start; the process still waits for it before exiting.
    """
    graph_path = os.path.join(settings.data_dir, GRAPH_FILENAME)
    for path in _cache_paths(settings):
        graph = _read_cache(path, graph_path)
        if graph is not None:
            logger.info("Loaded graph cache %s", path)
            return graph
    graph = Graph()
    graph.parse(graph_path, format="nt")
    if background_cache_write:
        logger.info("Writing the graph cache in the background (about a minute)...")
        # Not a daemon (which it would inherit from a daemon caller): exiting
        # mid-write would leave no cache for the next start.
        threading.Thread(
            target=_write_cache, args=(graph, settings), name="kg-cache", daemon=False
        ).start()
    else:
        _write_cache(graph, settings)
    return graph
