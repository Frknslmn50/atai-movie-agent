"""Sparse retrieval over index terms: BM25 and the tf-idf vector space model.

`TfIdfIndex` is the vector space model of the course script (Section 5.2.3):
tf-idf weights (Definition 5.4), ranked by cosine similarity (Definition
5.5). `BM25Index` is its probabilistic successor (Robertson & Zaragoza,
2009): term frequency saturates (k1) and long passages are normalised (b),
which suits passages of very different lengths (a ten-word definition, a
200-word recital). `scripts/eval_rag.py` compares the two; the bot uses BM25.

Both are plain Python over an inverted index: the corpus has under 2,000
chunks, so a query takes about a millisecond.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


class BM25Index:
    """Okapi BM25 over tokenised documents."""

    def __init__(self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.size = len(documents)
        self.lengths = [len(document) for document in documents]
        self.average_length = (sum(self.lengths) / self.size) if self.size else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.term_sets = [frozenset(document) for document in documents]
        for index, document in enumerate(documents):
            for term, count in Counter(document).items():
                self.postings.setdefault(term, []).append((index, count))

    def idf(self, term: str) -> float:
        """Inverse document frequency, never negative (0 for an unknown term)."""
        frequency = len(self.postings.get(term, ()))
        if not frequency:
            return 0.0
        return math.log(1.0 + (self.size - frequency + 0.5) / (frequency + 0.5))

    def scores(self, query: Sequence[str]) -> dict[int, float]:
        """{document index: score} for every document that shares a term with the query."""
        scores: dict[int, float] = {}
        for term in set(query):
            idf = self.idf(term)
            if not idf:
                continue
            for index, count in self.postings[term]:
                norm = self.k1 * (1.0 - self.b + self.b * self.lengths[index] / self.average_length)
                scores[index] = scores.get(index, 0.0) + idf * count * (self.k1 + 1.0) / (count + norm)
        return scores

    def coverage(self, query: Sequence[str], index: int) -> float:
        """How much of the query the document covers: the idf mass of the
        query terms it contains over the idf mass of all query terms (0..1).

        A term the corpus doesn't know weighs as much as its rarest terms,
        so "Who directed Inception?" is poorly covered by any passage that
        merely contains "directed".
        """
        unique = set(query)
        if not unique:
            return 0.0
        rare = math.log(1.0 + (self.size - 0.5) / 1.5)  # the idf of a term found in one document
        total = sum(self.idf(term) or rare for term in unique)
        found = sum(self.idf(term) for term in unique if term in self.term_sets[index])
        return found / total if total else 0.0


class TfIdfIndex:
    """The vector space model: tf-idf weights, cosine similarity."""

    def __init__(self, documents: Sequence[Sequence[str]]) -> None:
        self.size = len(documents)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for index, document in enumerate(documents):
            for term, count in Counter(document).items():
                self.postings.setdefault(term, []).append((index, count))
        squares = [0.0] * self.size
        for term, entries in self.postings.items():
            idf = self.idf(term)
            for index, count in entries:
                squares[index] += (count * idf) ** 2
        self.norms = [math.sqrt(value) for value in squares]

    def idf(self, term: str) -> float:
        frequency = len(self.postings.get(term, ()))
        return math.log(self.size / frequency) if frequency else 0.0

    def scores(self, query: Sequence[str]) -> dict[int, float]:
        """{document index: cosine similarity} for documents sharing a term with the query."""
        weights = {term: count * self.idf(term) for term, count in Counter(query).items()}
        query_norm = math.sqrt(sum(weight**2 for weight in weights.values()))
        if not query_norm:
            return {}
        dots: dict[int, float] = {}
        for term, weight in weights.items():
            idf = self.idf(term)
            for index, count in self.postings.get(term, ()):
                dots[index] = dots.get(index, 0.0) + weight * count * idf
        return {index: dot / (query_norm * self.norms[index]) for index, dot in dots.items() if self.norms[index]}
