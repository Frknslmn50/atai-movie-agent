"""The dense index: one unit vector per chunk, ranked by cosine similarity.

This is the "vector database" of the course script's RAG definition
(Definition 8.9), small enough to be a matrix in memory: a question is one
matrix-vector product. Embedding the corpus takes a few minutes on a CPU,
so the matrix is cached next to the documents (or in `.cache/`, or the temp
folder), keyed by the embedding model and the exact chunk texts.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import time
from typing import Sequence

from rag.chunks import Chunk
from rag.corpus import REPO_CACHE_DIR

logger = logging.getLogger(__name__)


def corpus_key(chunks: Sequence[Chunk], model_name: str) -> str:
    """Identifies an embedding matrix: the model and every indexed text, in order."""
    digest = hashlib.sha1(model_name.encode("utf-8"))
    for chunk in chunks:
        digest.update(b"\x00" + chunk.indexed_text.encode("utf-8"))
    return digest.hexdigest()


def _cache_paths(rag_dir: str, model_name: str) -> list[str]:
    name = f"rag_embeddings.{os.path.splitext(model_name)[0]}.npz"
    return [
        os.path.join(rag_dir, name),
        os.path.join(REPO_CACHE_DIR, name),
        os.path.join(tempfile.gettempdir(), "atai_" + name),
    ]


class DenseIndex:
    """Unit vectors of the chunks, in chunk order."""

    def __init__(self, matrix) -> None:
        self.matrix = matrix

    def scores(self, query_vector):
        """Cosine similarity of every chunk to the query (a numpy array)."""
        return self.matrix @ query_vector


def load_or_build(chunks: Sequence[Chunk], embedder, rag_dir: str, use_cache: bool = True) -> DenseIndex | None:
    """The dense index of `chunks` for `embedder`, from the cache when it matches.

    Returns None (logged) if embedding fails; the retriever then uses BM25 only.
    """
    import numpy

    key = corpus_key(chunks, embedder.name)
    paths = _cache_paths(rag_dir, embedder.name)
    if use_cache:
        for path in paths:
            try:
                with numpy.load(path, allow_pickle=False) as data:
                    if str(data["key"]) == key and data["matrix"].shape[0] == len(chunks):
                        logger.info("Loaded embedding cache %s", path)
                        return DenseIndex(data["matrix"].astype(numpy.float32))
            except FileNotFoundError:
                continue
            except Exception:
                logger.warning("Ignoring unreadable embedding cache %s", path, exc_info=True)
    started = time.perf_counter()
    try:
        matrix = embedder.embed_passages([chunk.indexed_text for chunk in chunks])
    except Exception:
        logger.exception("Could not embed the RAG corpus; retrieval will use BM25 only.")
        return None
    logger.info("Embedded %d chunks with %s in %.0fs", len(chunks), embedder.name, time.perf_counter() - started)
    if use_cache:
        for path in paths:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = path + ".tmp.npz"
                numpy.savez(tmp, key=numpy.array(key), matrix=matrix)
                os.replace(tmp, path)
                logger.info("Wrote embedding cache %s", path)
                break
            except OSError:
                continue
    return DenseIndex(matrix)
