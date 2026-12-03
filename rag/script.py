"""The course script (PDF) as chunks: only its parts on AI ethics and regulation.

The script covers the whole course; the RAG task is about AI ethics and
regulation, and the script is its "complementary material". So only the
parts listed in SCRIPT_PARTS are read (found through the PDF's outline):
Part IV "AI and Society" (ethics and law, fairness and transparency, AGI and
AI safety) and the introduction's sections on privacy and on ethics and
legal guidelines. Indexing everything would also let questions about films
or dialogue systems match the script's own examples.

A chunk is a window of a numbered section, cited as "Section 12.2.2".
Needs pypdf; without it (or without an outline) the script is skipped.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from rag.chunks import SCRIPT, Chunk, windows

logger = logging.getLogger(__name__)

SCRIPT_PARTS = ("AI and Society", "Ethics and Legal Guidelines", "A Brief Detour into Privacy Preservation")

_RUNNING_HEADER = re.compile(r"^CHAPTER \d+\. .{3,80} \d{1,3}$")
_PAGE_NUMBER = re.compile(r"^\d{1,3}$")
_SECTION = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,2})\s+([A-Z][^.]{2,80})$")
_FOOTNOTE = re.compile(r"^\d{1,2}[A-Za-z].*(?:https?://|www\.)")
_URL_FRAGMENT = re.compile(r"^\S*(?:/|\.html?|\.pdf|\.org|\.com|\.ch)\S*$")
_HYPHEN_BREAK = re.compile(r"(?<=[a-z])-\n(?=[a-z])")
_OPEN_ENDED = re.compile(r"\b(?:to|of|and|for|the|in|on|a|an|with)$")


@dataclass(frozen=True)
class PageRun:
    """Consecutive pages under one chapter title.

    `mid_page_start`: the run begins at a section heading in the middle of
    a page, so the lines above that heading belong to another section.
    """

    chapter: str
    pages: tuple[int, ...]
    mid_page_start: bool = False


def outline_entries(reader) -> list[tuple[int, str, int]]:
    """The PDF's outline as (depth, title, first page index), in order."""
    entries: list[tuple[int, str, int]] = []

    def walk(items, depth: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, depth + 1)
                continue
            try:
                entries.append((depth, str(item.title).strip(), reader.get_destination_page_number(item)))
            except Exception:  # a broken destination: skip the entry
                continue

    walk(reader.outline, 0)
    return entries


def page_runs(entries: list[tuple[int, str, int]], page_count: int, parts=SCRIPT_PARTS) -> list[PageRun]:
    """The pages of the selected parts, grouped by chapter.

    A part runs from its outline entry to the next entry of the same or a
    higher level. A top-level part ("IV AI and Society") is split into its
    chapters; a selected section keeps its own title.
    """
    runs: list[PageRun] = []
    for position, (depth, title, start) in enumerate(entries):
        if not any(title.endswith(part) for part in parts):
            continue
        end = next((p for d, _, p in entries[position + 1 :] if d <= depth), page_count)
        chapters = [(p, t) for d, t, p in entries[position + 1 :] if d == depth + 1 and start <= p < end]
        if depth > 0 or not chapters:
            runs.append(PageRun(title, tuple(range(start, end)), mid_page_start=depth > 0))
            continue
        bounds = [p for p, _ in chapters] + [end]
        runs += [PageRun(t, tuple(range(p, bounds[i + 1]))) for i, (p, t) in enumerate(chapters)]
    return sorted(runs, key=lambda run: run.pages[:1])


def clean_page(text: str) -> list[str]:
    """The page's lines without the running header, page number and footnote URLs."""
    lines = [line.strip() for line in _HYPHEN_BREAK.sub("", text).split("\n")]
    return [
        line
        for line in lines
        if line
        and not _RUNNING_HEADER.match(line)
        and not _PAGE_NUMBER.match(line)
        and not _FOOTNOTE.match(line)
        and not _URL_FRAGMENT.match(line)
    ]


def sections(chapter: str, lines: list[str], mid_page_start: bool = False) -> list[tuple[str, str, str]]:
    """(cite, section title, text) for each numbered section of one chapter.

    Text before the chapter's first numbered heading is cited by the
    chapter's name, or dropped when the run starts in the middle of a page.
    """
    rows: list[list] = [] if mid_page_start else [[chapter, "", []]]
    for line in lines:
        match = _SECTION.match(line)
        if match:
            rows.append([f"Section {match.group(1)}", match.group(2).strip(), []])
        elif rows and not rows[-1][2] and _OPEN_ENDED.search(rows[-1][1]) and len(line.split()) <= 4:
            rows[-1][1] += " " + line  # a heading that wraps: "... European approach to" / "AI"
        elif rows:
            rows[-1][2].append(line)
    return [(cite, title, " ".join(text)) for cite, title, text in rows if text]


def parse_script(path: str) -> list[Chunk]:
    """The script's ethics and regulation parts as chunks ([] if it can't be read)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        logger.warning("pypdf is not installed; the course script is left out of the RAG corpus.")
        return []
    logging.getLogger("pypdf").setLevel(logging.ERROR)  # the script's PDF has many harmless warnings
    reader = PdfReader(path)
    runs = page_runs(outline_entries(reader), len(reader.pages))
    if not runs:
        logger.warning("No outline entry of %s matches %s; the course script is left out.", path, SCRIPT_PARTS)
        return []
    chunks: list[Chunk] = []
    for run in runs:
        lines = [line for page in run.pages for line in clean_page(reader.pages[page].extract_text() or "")]
        for cite, title, text in sections(run.chapter, lines, run.mid_page_start):
            for piece in windows(text):
                chunks.append(Chunk(SCRIPT, "section", cite, title, piece, run.chapter, len(chunks)))
    return chunks
