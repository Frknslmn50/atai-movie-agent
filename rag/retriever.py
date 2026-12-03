"""Hybrid retrieval: a sparse and a dense ranking, fused.

Two views of the same question:

- sparse (BM25 over stemmed terms, `rag.sparse`): exact words count, which
  suits legal text ("administrative fines", "Annex III", "10^25");
- dense (cosine similarity of sentence embeddings, `rag.dense`): meaning
  counts, which finds a passage that uses other words than the question
  (the vocabulary mismatch of the course script's Section 5.2.3).

They are fused as a convex combination of their normalised scores (Bruch et
al., 2023): score = ALPHA * dense + (1 - ALPHA) * sparse. Unlike rank fusion
this keeps the size of the scores: when BM25 finds nothing distinctive (all
its scores are close), it doesn't push good dense matches down. Reciprocal
rank fusion (Cormack et al., 2009) is kept for comparison
(`scripts/eval_rag.py`).

Three more things, all from the structure of the documents:

- several chunks of one citable unit count once (the best one);
- a small query expansion adds the documents' own word for a few everyday
  ones ("AI Act" -> "Regulation", "banned" -> "prohibited"): the script's
  Section 5.4.2, kept short because of query drift;
- a top passage that points to another one of its article ("the objectives
  referred to in paragraph 1, first subparagraph, point (h)") brings that
  passage along, because the answer is often there.

Without an embedding model the sparse ranking is used alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from rag.chunks import Chunk
from rag.sparse import BM25Index, TfIdfIndex
from rag.text import terms

HYBRID, SPARSE, DENSE, TFIDF = "hybrid", "bm25", "dense", "tfidf"
CONVEX, RRF = "convex", "rrf"

ALPHA = 0.5  # the dense share of the fused score (0.3-0.6 are equally good on the dev questions)
RRF_K = 60
DEPTH = 50  # how far down each ranking the fusion looks
FOLLOW_FROM = 3  # the top hits whose references are followed
FOLLOW_LIMIT = 2  # how many referenced passages may join the result

# Words people use -> the documents' words, added to the sparse query only.
EXPANSIONS: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), extra)
    for pattern, extra in (
        (r"\b(?:eu\s+)?ai\s+act\b|\bthe\s+act\b|\blaw\b", "regulation"),
        (r"\bbann?(?:ed|s)?\b|\bforbid(?:den|s)?\b|\billegal\b|\boutlaw(?:ed)?\b|\bnot\s+allowed\b", "prohibited"),
        (r"\ballowed\b|\bpermitted\b|\blegal\b", "prohibited"),
        (r"\bcomplain\b", "complaint"),
        (r"\bfine[sd]?\b|\bpenalt(?:y|ies)\b", "administrative fines penalties"),
        (r"\bpolice\b", "law enforcement"),
        (r"\bfac(?:e|ial)\s+recognition\b", "biometric identification"),
        (r"\bdeepfakes?\b", "deep fake"),
        (r"\bchatbots?\b", "interact directly natural persons"),
        (r"\bwatermark\w*\b|\blabel(?:led|ed|ling|ing)?\b", "marked machine-readable"),
        (r"\bllms?\b|\blarge\s+language\s+models?\b|\bfoundation\s+models?\b|\bgpai\b", "general-purpose AI model"),
        (r"\bstart-?ups?\b|\bsmall\s+(?:compan|business)\w*\b", "SMEs start-ups"),
        (r"\bcompan(?:y|ies)\b|\bfirms?\b|\bbusiness(?:es)?\b", "undertaking provider"),
        (r"\bdefin(?:e[sd]?|ition)\b|\bmeans?\b|\bmeaning\b|\bcounts?\s+as\b|\bwhat\s+(?:is|are)\s+an?\b", "definition means"),
    )
)
# Words that name a document rather than its content: no use in the sparse query.
_SOURCE_WORDS = re.compile(
    r"\b(?:according\s+to\s+)?(?:the\s+)?(?:pope|holy\s+father|encyclical|magnifica\s+humanitas|(?:eu\s+)?ai\s+act|regulation)\b"
    r"(?:\s+(?:says?|states?|warns?))?",
    re.IGNORECASE,
)
# "paragraph 1, first subparagraph, point (h)", "paragraph 1, points (a) and (b)":
# another passage of the same article (not "paragraph 1 of Article 6").
_SAME_ARTICLE = re.compile(
    r"\bparagraphs?\s+(\d+)(?:,\s*(?:first|second|third|fourth)\s+subparagraph)?"
    r"(?:,\s*points?\s+((?:\([a-z]\)(?:,\s*|\s+and\s+|\s+or\s+|\s+to\s+)?)+))?"
    r"(?!\s*,?\s+of\s+Article\b)"
)

# Recitals explain the articles and repeat their wording; an answer should
# cite the article ("Regulation, Article 6(3)"), so recitals rank a little lower.
KIND_WEIGHT = {"recital": 0.9}


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk with the evidence for it."""

    chunk: Chunk
    score: float  # fused score (or the single ranking's score)
    sparse: float  # BM25 score, 0 without a shared term
    dense: float  # cosine similarity, 0 without embeddings
    coverage: float  # share of the question's idf mass found in the chunk (0..1)
    followed: bool = False  # brought along by a reference in a better hit


def sparse_terms(query: str) -> list[str]:
    """The query's index terms plus the expansions it triggers."""
    extra = " ".join(words for pattern, words in EXPANSIONS if words and pattern.search(query))
    return terms(f"{query} {extra}")


class Ranking:
    """One question scored against every chunk; `top` picks the best units of some sources."""

    def __init__(self, retriever: "Retriever", query: str) -> None:
        self._retriever = retriever
        self.query = query
        self.terms = terms(_SOURCE_WORDS.sub(" ", query)) or terms(query)  # for coverage: the question's own words
        self.sparse = retriever.bm25.scores(sparse_terms(query))
        self.dense = None
        if retriever.embedder is not None and retriever.dense is not None:
            self.dense = retriever.dense.scores(retriever.embedder.embed_query(query))

    def _hit(self, index: int, score: float, followed: bool = False) -> Hit:
        retriever = self._retriever
        return Hit(
            retriever.chunks[index],
            score,
            self.sparse.get(index, 0.0),
            float(self.dense[index]) if self.dense is not None else 0.0,
            retriever.bm25.coverage(self.terms, index),
            followed,
        )

    def _fused(self, indices: list[int], mode: str) -> dict[int, float]:
        """{chunk index: score} for the candidates of `mode` among `indices`."""
        retriever = self._retriever
        if mode == TFIDF:
            scores = retriever.tfidf.scores(sparse_terms(self.query))
            return {i: scores[i] for i in indices if i in scores}
        by_sparse = sorted((i for i in indices if i in self.sparse), key=lambda i: -self.sparse[i])[:DEPTH]
        if mode == SPARSE or self.dense is None:
            return {i: self.sparse[i] for i in by_sparse}
        by_dense = sorted(indices, key=lambda i: -float(self.dense[i]))[:DEPTH]
        if mode == DENSE:
            return {i: float(self.dense[i]) for i in by_dense}
        if retriever.fusion == RRF:
            fused: dict[int, float] = {}
            for ranking in (by_sparse, by_dense):
                for rank, index in enumerate(ranking, start=1):
                    fused[index] = fused.get(index, 0.0) + 1.0 / (RRF_K + rank)
            return fused
        top_sparse = self.sparse[by_sparse[0]] if by_sparse else 1.0
        high, low = float(self.dense[by_dense[0]]), float(self.dense[by_dense[-1]])
        spread = (high - low) or 1.0
        alpha = retriever.alpha
        return {
            i: alpha * max(0.0, (float(self.dense[i]) - low) / spread) + (1 - alpha) * self.sparse.get(i, 0.0) / top_sparse
            for i in set(by_sparse) | set(by_dense)
        }

    def top(
        self,
        sources: Iterable[str] | None = None,
        k: int = 5,
        mode: str = HYBRID,
        exclude_kinds: Iterable[str] = (),
        only_kinds: Iterable[str] | None = None,
        follow: bool = True,
    ) -> list[Hit]:
        """The `k` best citable units among `sources` (None: all), best first."""
        retriever = self._retriever
        excluded, only = set(exclude_kinds), (set(only_kinds) if only_kinds is not None else None)
        indices = [
            i
            for i in retriever.indices(sources)
            if retriever.chunks[i].kind not in excluded and (only is None or retriever.chunks[i].kind in only)
        ]
        if not indices:
            return []
        fused = self._fused(indices, mode)
        for index in fused:
            fused[index] *= KIND_WEIGHT.get(retriever.chunks[index].kind, 1.0)
        hits: list[Hit] = []
        seen: set[tuple[str, str]] = set()
        for index in sorted(fused, key=lambda i: (-fused[i], i)):
            chunk = retriever.chunks[index]
            unit = (chunk.source, chunk.cite)
            if unit in seen:
                continue
            seen.add(unit)
            hits.append(self._hit(index, fused[index]))
            if len(hits) == k:
                break
        return self._with_references(hits, k, set(indices)) if follow else hits

    def _with_references(self, hits: list[Hit], k: int, allowed: set[int]) -> list[Hit]:
        """Insert passages that the top hits point to, right after the hit that points."""
        retriever = self._retriever
        present = {(hit.chunk.source, hit.chunk.cite) for hit in hits}
        result: list[Hit] = []
        added = 0
        for position, hit in enumerate(hits):
            result.append(hit)
            if position >= FOLLOW_FROM or added >= FOLLOW_LIMIT:
                continue
            for target in retriever.referenced(hit.chunk):
                unit = (hit.chunk.source, retriever.chunks[target].cite)
                if unit in present or target not in allowed or added >= FOLLOW_LIMIT:
                    continue
                present.add(unit)
                result.append(self._hit(target, hit.score, followed=True))
                added += 1
        return result[:k]


class Retriever:
    """The indexes over a fixed list of chunks."""

    def __init__(self, chunks: Sequence[Chunk], embedder=None, dense=None, fusion: str = CONVEX, alpha: float = ALPHA) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder
        self.dense = dense
        self.fusion = fusion
        self.alpha = alpha
        documents = [terms(chunk.indexed_text) for chunk in self.chunks]
        self.bm25 = BM25Index(documents)
        self._documents = documents
        self._tfidf: TfIdfIndex | None = None
        self._by_source: dict[str, list[int]] = {}
        self._by_cite: dict[tuple[str, str], int] = {}
        for index, chunk in enumerate(self.chunks):
            self._by_source.setdefault(chunk.source, []).append(index)
            self._by_cite.setdefault((chunk.source, chunk.cite), index)

    @property
    def tfidf(self) -> TfIdfIndex:
        """The vector space model, built on first use (only the evaluation compares it)."""
        if self._tfidf is None:
            self._tfidf = TfIdfIndex(self._documents)
        return self._tfidf

    @property
    def sources(self) -> list[str]:
        return list(self._by_source)

    def indices(self, sources: Iterable[str] | None) -> list[int]:
        if sources is None:
            return list(range(len(self.chunks)))
        return [index for source in sources for index in self._by_source.get(source, [])]

    def referenced(self, chunk: Chunk) -> list[int]:
        """Chunks of the same article that `chunk` points to ("paragraph 1, point (h)")."""
        article = re.match(r"Article \d+", chunk.cite)
        if not article:
            return []
        targets: list[int] = []
        for match in _SAME_ARTICLE.finditer(chunk.text):
            paragraph = f"{article.group()}({match.group(1)})"
            points = [f"{paragraph}({letter})" for letter in re.findall(r"\(([a-z])\)", match.group(2) or "")]
            found = [self._by_cite[(chunk.source, cite)] for cite in points if (chunk.source, cite) in self._by_cite]
            if not found and (chunk.source, paragraph) in self._by_cite:
                found = [self._by_cite[(chunk.source, paragraph)]]  # the paragraph is one chunk
            for index in found:
                if index not in targets and self.chunks[index].cite != chunk.cite:
                    targets.append(index)
        return targets

    def rank(self, query: str) -> Ranking:
        """Score `query` against the corpus (one embedding call, one BM25 pass)."""
        return Ranking(self, query)

    def search(self, query: str, sources: Iterable[str] | None = None, k: int = 5, mode: str = HYBRID) -> list[Hit]:
        """Shorthand for `rank(query).top(...)`."""
        return self.rank(query).top(sources, k, mode)
