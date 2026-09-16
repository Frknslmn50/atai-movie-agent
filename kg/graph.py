"""Knowledge graph loading.

Loads the movie knowledge graph from `DATA_DIR` (see `config.settings`)
into an in-memory graph object that `kg.sparql` can query.
"""

from config.settings import Settings


def load_graph(settings: Settings):
    """Load the knowledge graph from `settings.DATA_DIR`.

    TODO: pick a graph library (e.g. rdflib) and dataset file format once
    the Nuvolos-provided dataset is available, then implement loading.
    """
    raise NotImplementedError
