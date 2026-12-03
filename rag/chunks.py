"""The passages the retriever works on, and how long units are cut.

A chunk follows the document's own structure instead of a fixed window: a
paragraph of an article, a recital, a point of an annex, a numbered
paragraph of the encyclical, a section of the course script. That unit is
also what a reply cites ("Article 6(3)", "paragraph 178"), so the citation
comes from the chunk and is never written by the LLM. A unit longer than
MAX_WORDS is cut at its points or sentences; the pieces keep its citation.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

ACT = "act"
ENCYCLICAL = "encyclical"
SCRIPT = "script"

# How a reply names each source (the course's examples: "(Regulation, Article
# 6(3))", "(Magnifica Humanitas, paragraph 178)").
SOURCE_NAMES = {ACT: "Regulation", ENCYCLICAL: "Magnifica Humanitas", SCRIPT: "Course script"}

MAX_WORDS = 200  # ~270 tokens: fits the embedding model's 512 and keeps the LLM prompt short


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage.

    `cite` is the citable unit; several chunks share it when a long unit was
    cut. `kind` is "article", "definition", "recital", "annex", "paragraph"
    or "section". `title` is the heading right above the passage (the
    article's title, a section heading) and `context` the one above that
    (the chapter). `notes` name what the passage refers to ("Article 16:
    Obligations of providers of high-risk AI systems"). All of them are
    indexed together with `text`.
    """

    source: str
    kind: str
    cite: str
    title: str
    text: str
    context: str = ""
    order: int = 0
    notes: str = ""

    @property
    def reference(self) -> str:
        """"Regulation, Article 6(3)"."""
        return f"{SOURCE_NAMES[self.source]}, {self.cite}"

    @property
    def indexed_text(self) -> str:
        """What the retriever indexes: the headings, the passage, what it refers to."""
        return ". ".join(part for part in (self.context, self.title, self.text, self.notes) if part)

    def to_json(self) -> dict:
        return asdict(self)


def word_count(text: str) -> int:
    return len(text.split())


# After ".", ";", "?" or "!", before a capital, a digit or a list label "(ii)".
_SENTENCE_END = re.compile(r"(?<=[.;?!])[\"”’)]*\s+(?=[\"“‘(]?[A-Z0-9]|\([a-z]{1,4}\)\s)")
# "Art. 5", "e.g. Xyz", "No. 3", or a bare list label like "1." are not sentence ends.
_NOT_A_SENTENCE_END = re.compile(r"(?:\b(?:Art|No|Nos|cf|Cf|e\.g|i\.e|etc|vs|pp?|par|St|Mr|Dr)\.|^\(?\w{1,3}[.)])$")


def sentences(text: str) -> list[str]:
    """`text` cut after ".", ";", "?" or "!" (not after "Art.", "e.g." or a list label)."""
    pieces: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        candidate = text[start : match.start()].strip()
        if not candidate or _NOT_A_SENTENCE_END.search(candidate):
            continue
        pieces.append(candidate)
        start = match.end()
    rest = text[start:].strip()
    if rest:
        pieces.append(rest)
    return pieces


def windows(text: str, max_words: int = MAX_WORDS, overlap: int = 1) -> list[str]:
    """`text` as pieces of at most `max_words` words, cut between sentences.

    Consecutive pieces share `overlap` sentences, so a statement cut off
    from its context still has the sentence before it. A single sentence
    longer than `max_words` is cut between words.
    """
    if word_count(text) <= max_words:
        return [text] if text.strip() else []
    parts: list[str] = []
    for sentence in sentences(text):
        words = sentence.split()
        if len(words) <= max_words:
            parts.append(sentence)
        else:
            parts += [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]

    pieces: list[str] = []
    current: list[str] = []
    for part in parts:
        if current and word_count(" ".join(current + [part])) > max_words:
            pieces.append(" ".join(current))
            kept = current[-overlap:] if overlap else []
            # The overlap must leave room for the next sentence.
            current = kept if word_count(" ".join(kept + [part])) <= max_words else []
        current.append(part)
    if current:
        pieces.append(" ".join(current))
    return pieces
