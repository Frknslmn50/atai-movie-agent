"""Shared fixtures."""

import os

import pytest

from config.settings import Settings
from kg.graph import GRAPH_FILENAME, load_graph
from main import default_data_dir


@pytest.fixture(scope="session")
def real_graph():
    """The real knowledge graph, loaded once for all slow tests (~5 GB of
    memory, so never twice). Needs graph.nt via DATA_DIR or main's
    DATA_DIR_CANDIDATES; skipped otherwise."""
    data_dir = os.getenv("DATA_DIR") or default_data_dir()
    if not os.path.isfile(os.path.join(data_dir, GRAPH_FILENAME)):
        pytest.skip(f"no {GRAPH_FILENAME} in {data_dir} (set DATA_DIR)")
    return load_graph(Settings("", "", "", data_dir))
