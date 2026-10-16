"""Shared fixtures."""

import pytest

from config.settings import load_settings
from kg.graph import load_graph
from nlq.nlq import NlqEngine, build_engine


@pytest.fixture(scope="session")
def real_engine() -> NlqEngine:
    """The real knowledge graph + NLQ engine, loaded once per test session."""
    return build_engine(load_graph(load_settings()))
