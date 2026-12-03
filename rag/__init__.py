"""Retrieval-augmented generation on AI ethics and regulation (Stage 5).

Answers questions from three documents kept outside the repository: the EU
AI Act (the primary source), the encyclical Magnifica Humanitas (the
fallback) and the course script (complementary material).

    rag.chunks      the passages and how long units are cut
    rag.act         the AI Act's XHTML -> articles, definitions, recitals, annexes
    rag.encyclical  the encyclical's HTML -> numbered paragraphs
    rag.script      the course script's PDF -> its ethics and regulation sections
    rag.corpus      finding the documents, parsing them once, the cache
    rag.text        index terms: stop words, Porter stemmer
    rag.sparse      BM25 (and the tf-idf vector space model, for comparison)
    rag.dense       one embedding per chunk, cosine similarity, the cache
    rag.retriever   hybrid ranking of the two, references between passages
    rag.answerer    the source cascade, the LLM's choice and answer, the checks

`load_rag` builds all of it; `RagAnswerer.answer(question)` is the handler
the router calls.
"""

from __future__ import annotations

import logging
import time

from rag.answerer import RagAnswer, RagAnswerer, named_sources, not_found_reply
from rag.chunks import Chunk

logger = logging.getLogger(__name__)

__all__ = ["Chunk", "RagAnswer", "RagAnswerer", "load_rag", "named_sources", "not_found_reply"]


def load_rag(rag_dir: str, embedding_model_path: str | None = None, llm=None) -> RagAnswerer | None:
    """The RAG pipeline over the documents in `rag_dir`; None (logged) without documents.

    Never raises: without documents the bot runs without RAG, without an
    embedding model retrieval is BM25 only, without an LLM answers are the
    passages' own sentences.
    """
    from llm.embedder import load_embedder
    from rag.corpus import load_corpus
    from rag.dense import load_or_build
    from rag.retriever import Retriever

    started = time.perf_counter()
    try:
        chunks = load_corpus(rag_dir)
        if not chunks:
            logger.warning("No RAG documents in %s; questions on AI regulation will not be answered.", rag_dir)
            return None
        embedder = load_embedder(embedding_model_path)
        dense = load_or_build(chunks, embedder, rag_dir) if embedder is not None else None
        retriever = Retriever(chunks, embedder if dense is not None else None, dense)
        answerer = RagAnswerer(retriever, llm)
        if answerer.use_llm:
            logger.info("RAG warm-up took %.1fs.", answerer.warm_up())
    except Exception:
        logger.exception("Could not set up RAG from %s", rag_dir)
        return None
    sources = ", ".join(f"{source} {len(retriever.indices([source]))}" for source in retriever.sources)
    logger.info(
        "RAG ready after %.1fs: %d chunks (%s); retrieval %s; answers %s",
        time.perf_counter() - started, len(chunks), sources,
        "hybrid (BM25 + embeddings)" if dense is not None else "BM25 only",
        "written by the LLM" if answerer.use_llm else "extracted from the passage",
    )
    return answerer
