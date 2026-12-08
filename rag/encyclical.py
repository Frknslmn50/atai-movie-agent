"""The encyclical Magnifica Humanitas (vatican.va HTML) as chunks.

The text is a sequence of `<p>` elements: numbered paragraphs ("178. Even
today, colonialism ..."), headings (bold), unnumbered continuations of a
paragraph (quotations), a table of contents before paragraph 1 and footnotes
after the last one. A chunk is one numbered paragraph, cited as "paragraph
178" like the course's example; a paragraph longer than MAX_WORDS is cut
into windows that keep that citation.
"""

from __future__ import annotations

import re

from rag.chunks import ENCYCLICAL, Chunk, windows
from rag.html import Node, parse_html

_NUMBERED = re.compile(r"^(\d{1,3})\.\s+(?=\S)")
_FOOTNOTE_MARK = re.compile(r"\s*\[\d+\]")
_CHAPTER = re.compile(r"^(?:INTRODUCTION|CONCLUSION|CHAPTER\s+\w+)\b")
_CLOSING = re.compile(r"^Given in Rome\b")


def _render(node: Node) -> str | None:
    """Footnote references ("[126]") are dropped."""
    if node.tag == "a" and "_ftn" in (node.get("href") + node.get("name")):
        return ""
    return None


def _is_heading(paragraph: Node, text: str) -> bool:
    """All of the paragraph's text is bold: a chapter or section heading."""
    bold = " ".join(b.text(_render) for b in paragraph.find_all("b"))
    return bool(text) and len(text) <= 150 and len(bold.replace(" ", "")) >= len(text.replace(" ", ""))


def parse_encyclical(html: str) -> list[Chunk]:
    """The numbered paragraphs as chunks, with their chapter and section headings."""
    root = parse_html(html)
    rows: list[tuple[int, str, str, list[str]]] = []  # (number, section, chapter, texts)
    chapter = section = ""
    for paragraph in root.find_all("p"):
        if "MsoFootnoteText" in paragraph.classes:
            break
        text = _FOOTNOTE_MARK.sub("", paragraph.text(_render)).strip()
        if not text:
            continue
        match = _NUMBERED.match(text)
        expected = rows[-1][0] + 1 if rows else 1
        if match and int(match.group(1)) == expected:
            rows.append((expected, section, chapter, [text[match.end() :]]))
        elif _is_heading(paragraph, text):
            if _CHAPTER.match(text) or (chapter and text.isupper() and not section):
                # "CHAPTER ONE" and its title come as one or two bold lines.
                chapter = text if _CHAPTER.match(text) else f"{chapter}: {text}"
                section = ""
            else:
                section = text
        elif rows and not _CLOSING.match(text) and rows[-1][1] == section:
            rows[-1][3].append(text)  # a quotation or a second block of the same paragraph
        elif rows and _CLOSING.match(text):
            break
    chunks: list[Chunk] = []
    for number, section_title, chapter_title, texts in rows:
        for piece in windows(" ".join(texts)):
            chunks.append(
                Chunk(ENCYCLICAL, "paragraph", f"paragraph {number}", section_title, piece,
                      _tidy(chapter_title), len(chunks))
            )
    return chunks


def _tidy(chapter: str) -> str:
    """"CHAPTER THREE: TECHNOLOGY AND DOMINANCE." -> "Chapter three: Technology and dominance"."""
    parts = [part.strip(" .").capitalize() for part in chapter.split(": ") if part.strip(" .")]
    return re.sub(r"\bai\b", "AI", ": ".join(parts))
