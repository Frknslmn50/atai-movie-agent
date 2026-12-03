"""Sentence embeddings from a local GGUF model (llama.cpp), for retrieval (Stage 5).

A small BERT-style encoder (bge-small-en-v1.5, 33M parameters, 384
dimensions, MIT licence) runs next to the chat model: it turns a passage or
a question into a unit vector, and their dot product is the cosine
similarity the retriever ranks by (the course script's Definition 8.9).

It runs on the CPU by default (`EMBED_GPU_LAYERS`, default 0): a question
takes 20-100 ms there, and the chat model keeps the GPU's memory, which
matters on the 6 GB laptop card. The corpus is embedded once and cached by
`rag.dense`.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Sequence

logger = logging.getLogger(__name__)

EMBED_CONTEXT_TOKENS = 512  # the encoder's window; longer texts are cut by llama.cpp
BATCH_TEXTS = 32

# What the model's authors prepend for retrieval (matched by file name).
QUERY_PREFIXES = {
    "bge": "Represent this sentence for searching relevant passages: ",
    "nomic": "search_query: ",
    "e5": "query: ",
}
PASSAGE_PREFIXES = {"nomic": "search_document: ", "e5": "passage: "}


def _prefix(table: dict[str, str], model_name: str) -> str:
    return next((prefix for key, prefix in table.items() if key in model_name.lower()), "")


def embed_gpu_layers() -> int:
    """How many encoder layers go to the GPU: EMBED_GPU_LAYERS, default 0 (CPU)."""
    try:
        return int(os.getenv("EMBED_GPU_LAYERS", "0"))
    except ValueError:
        return 0


class LlamaCppEmbedder:
    """A GGUF embedding model. `embed_*` return unit vectors (numpy float32)."""

    def __init__(self, model_path: str, n_threads: int | None = None, n_gpu_layers: int | None = None) -> None:
        import llama_cpp
        import numpy

        from llm.model import usable_cpus

        self._numpy = numpy
        self.model_path = model_path
        self.name = os.path.basename(model_path)
        threads = n_threads or usable_cpus()
        self._llm = llama_cpp.Llama(
            model_path=model_path,
            embedding=True,
            n_ctx=EMBED_CONTEXT_TOKENS,
            n_batch=EMBED_CONTEXT_TOKENS,
            n_threads=threads,
            n_threads_batch=threads,
            n_gpu_layers=embed_gpu_layers() if n_gpu_layers is None else n_gpu_layers,
            verbose=False,
        )
        self.dimensions = int(self._llm.n_embd())
        self._query_prefix = _prefix(QUERY_PREFIXES, self.name)
        self._passage_prefix = _prefix(PASSAGE_PREFIXES, self.name)
        self._lock = threading.Lock()

    def _embed(self, texts: list[str]):
        with self._lock:
            vectors = self._llm.embed(texts, normalize=True, truncate=True)
        return self._numpy.asarray(vectors, dtype=self._numpy.float32)

    def embed_query(self, text: str):
        """The unit vector of a question, shape (dimensions,)."""
        return self._embed([self._query_prefix + text])[0]

    def embed_passages(self, texts: Sequence[str]):
        """Unit vectors of passages, shape (len(texts), dimensions)."""
        rows = []
        started = time.perf_counter()
        for start in range(0, len(texts), BATCH_TEXTS):
            rows.append(self._embed([self._passage_prefix + text for text in texts[start : start + BATCH_TEXTS]]))
            done = start + BATCH_TEXTS
            if done % (BATCH_TEXTS * 10) == 0 and done < len(texts):
                logger.info("Embedded %d of %d passages (%.0fs)", done, len(texts), time.perf_counter() - started)
        if not rows:
            return self._numpy.zeros((0, self.dimensions), dtype=self._numpy.float32)
        return self._numpy.vstack(rows)


def load_embedder(model_path: str | None) -> LlamaCppEmbedder | None:
    """Load the embedding model; None (logged) if there is none or it fails.

    Never raises: without embeddings the retriever uses BM25 only.
    """
    if not model_path:
        logger.warning("No embedding model file found; retrieval will use BM25 only.")
        return None
    started = time.perf_counter()
    try:
        embedder = LlamaCppEmbedder(model_path)
        embedder.embed_query("warm-up")
        logger.info(
            "Loaded embedding model %s (%d dimensions) in %.1fs",
            embedder.name, embedder.dimensions, time.perf_counter() - started,
        )
        return embedder
    except Exception:
        logger.exception("Could not load the embedding model from %s; retrieval will use BM25 only.", model_path)
        return None
