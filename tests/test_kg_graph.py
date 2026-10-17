"""Tests for kg.graph: parsing graph.nt and the pickled graph cache."""

import gc
import os
import threading

import pytest
from rdflib import Graph

from config.settings import Settings
from kg import graph as kg_graph

NT = (
    '<http://www.wikidata.org/entity/Q1> <http://www.w3.org/2000/01/rdf-schema#label> "Inception" .\n'
    "<http://www.wikidata.org/entity/Q1> <http://www.wikidata.org/prop/direct/P57> "
    "<http://www.wikidata.org/entity/Q2> .\n"
)
EXTRA = '<http://www.wikidata.org/entity/Q3> <http://www.w3.org/2000/01/rdf-schema#label> "Dunkirk" .\n'


def _settings(data_dir) -> Settings:
    return Settings("", "", "", str(data_dir))


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A dataset folder with a tiny graph.nt; shared caches go to tmp_path."""
    monkeypatch.setattr(kg_graph, "REPO_CACHE_DIR", str(tmp_path / "repo-cache"))
    monkeypatch.setattr(kg_graph.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "graph.nt").write_text(NT, encoding="utf-8")
    return folder


def _no_parsing(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("graph.nt was parsed although a valid cache exists")

    monkeypatch.setattr(Graph, "parse", fail)


def test_load_graph_parses_then_reuses_the_cache(data_dir, monkeypatch):
    first = kg_graph.load_graph(_settings(data_dir))
    assert len(first) == 2
    assert (data_dir / "graph.pkl").exists()
    assert (data_dir / "graph.pkl.meta.json").exists()

    _no_parsing(monkeypatch)
    second = kg_graph.load_graph(_settings(data_dir))
    assert set(second) == set(first)
    assert gc.isenabled()


def test_cache_of_a_changed_graph_is_not_used(data_dir):
    kg_graph.load_graph(_settings(data_dir))
    stat = os.stat(data_dir / "graph.nt")
    # Same mtime as before (e.g. copied with `cp -p`), different content.
    (data_dir / "graph.nt").write_text(NT + EXTRA, encoding="utf-8")
    os.utime(data_dir / "graph.nt", ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert len(kg_graph.load_graph(_settings(data_dir))) == 3


def test_cache_survives_a_copy_with_a_new_timestamp(data_dir, monkeypatch):
    kg_graph.load_graph(_settings(data_dir))
    stat = os.stat(data_dir / "graph.nt")
    os.utime(data_dir / "graph.nt", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))

    _no_parsing(monkeypatch)  # same content: the cache is still valid
    assert len(kg_graph.load_graph(_settings(data_dir))) == 2


def test_broken_cache_is_ignored_and_gc_stays_enabled(data_dir):
    kg_graph.load_graph(_settings(data_dir))
    (data_dir / "graph.pkl").write_bytes(b"not a pickle")

    graph = kg_graph.load_graph(_settings(data_dir))
    assert isinstance(graph, Graph) and len(graph) == 2
    assert gc.isenabled()


def test_cache_falls_back_to_the_repository_folder(data_dir, tmp_path, monkeypatch):
    real_open = open

    def read_only_data_dir(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if str(path).startswith(str(data_dir) + os.sep + "graph.pkl") and "w" in mode:
            raise PermissionError(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", read_only_data_dir)
    kg_graph.load_graph(_settings(data_dir))

    assert not (data_dir / "graph.pkl").exists()
    assert (tmp_path / "repo-cache" / "graph.pkl").exists()

    other = tmp_path / "other"
    other.mkdir()
    (other / "graph.nt").write_text(NT + EXTRA, encoding="utf-8")
    assert len(kg_graph.load_graph(_settings(other))) == 3  # never the first dataset's cache


def test_background_cache_writer_is_not_a_daemon(data_dir, monkeypatch):
    started = []
    real_start = threading.Thread.start

    def record(thread):
        started.append(thread)
        real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", record)
    kg_graph.load_graph(_settings(data_dir), background_cache_write=True)

    writers = [t for t in started if t.name == "kg-cache"]
    assert len(writers) == 1 and not writers[0].daemon
    writers[0].join(timeout=30)
    assert (data_dir / "graph.pkl").exists()
