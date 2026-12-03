"""The EU AI Act (Regulation (EU) 2024/1689) as chunks.

Reads the Official Journal's XHTML (EUR-Lex / Publications Office), whose
markup names every unit: `rct_12` is recital 12, `art_6` is Article 6 and
`006.003` its paragraph 3, `anx_III` is Annex III; points "(a)", "(b)" are
table rows with the label in one cell. Chunks follow that structure:

    Article 6(3)          one paragraph of an article (the usual case)
    Article 5(1)(a)       one point, when the paragraph is longer than MAX_WORDS
    Article 3(1)          one definition
    Recital 12            a recital (cut into windows when long)
    Annex III, point 1    one point of an annex
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rag.chunks import ACT, MAX_WORDS, Chunk, windows, word_count
from rag.html import Node, parse_html

Row = tuple[str, str, str, str, str]  # (kind, cite, title, context, text)

_LABEL = re.compile(r"\(?\d{1,3}(?:\.\d{1,2})*[.)]?|\([a-z]{1,2}\)|\([ivxlc]+\)|[—–-]")
_PARAGRAPH_ID = re.compile(r"\d{3}\.(\d{3})")
_LEADING_NUMBER = re.compile(r"^\d+\.\s+")
_ROMAN = re.compile(r"[IVXL]+")
_INLINE_TAGS = frozenset({"span", "a", "i", "b", "em", "strong", "sup", "sub", "u", "br"})
_ACRONYMS = re.compile(r"\b(?:ai|eu)\b", re.IGNORECASE)
MANY_POINTS = 10  # a list this long (definitions, tasks) is always one chunk per point
LEAD_WORDS = 25  # an opening this long before the points is indexed on its own as well


@dataclass
class Point:
    """A labelled list item: "(a) ...", with whatever it contains."""

    label: str
    blocks: list = field(default_factory=list)

    @property
    def name(self) -> str:
        """"a" for "(a)", "3.1" for "3.1.", "" for a dash."""
        name = self.label.strip("().")
        return name if name.replace(".", "").isalnum() else ""


class Heading(str):
    """A heading inside an annex ("Section A ...", "3. Quality management system")."""


def _render(node: Node) -> str | None:
    """Footnote markers are dropped; a superscript after a number is an exponent (10^25)."""
    if node.tag == "a" and (node.get("id").startswith("ntc") or node.get("href").startswith("#ntr")):
        return ""
    if node.tag == "span" and "oj-super" in node.classes:
        inner = node.text()
        return f"^{inner}" if inner.isdigit() else ""
    return None


def _blocks(element: Node) -> list:
    """The element's content as text strings, headings and points, in order."""
    blocks: list = []
    inline: list[str] = []  # text and inline elements between two block elements

    def flush() -> None:
        text = " ".join("".join(inline).split())
        if text:
            blocks.append(text)
        inline.clear()

    for child in element.children:
        if isinstance(child, str):
            inline.append(child)
        elif child.tag in _INLINE_TAGS:
            rendered = _render(child)
            inline.append(rendered if rendered is not None else child.raw_text(_render) or " ")
        elif child.tag == "p":
            flush()
            text = child.text(_render)
            if text and "oj-note" not in child.classes:  # oj-note: a footnote
                blocks.append(Heading(text) if "oj-ti-grseq-1" in child.classes else text)
        elif child.tag == "table":
            flush()
            blocks.extend(_table_blocks(child))
        elif child.tag in ("div", "tbody"):
            flush()
            blocks.extend(_blocks(child))
    flush()
    return blocks


def _table_blocks(table: Node) -> list:
    blocks: list = []
    for row in _rows(table):
        cells = [cell for cell in row.elements() if cell.tag in ("td", "th")]
        while len(cells) > 2 and not cells[0].text():
            cells = cells[1:]  # an empty cell that only indents the row
        if len(cells) == 2 and _LABEL.fullmatch(cells[0].text(_render)):
            blocks.append(Point(cells[0].text(_render), _blocks(cells[1])))
        else:
            text = " ".join(filter(None, (cell.text(_render) for cell in cells)))
            if text:
                blocks.append(text)
    return blocks


def _rows(table: Node) -> list[Node]:
    rows: list[Node] = []
    for child in table.elements():
        if child.tag == "tr":
            rows.append(child)
        elif child.tag in ("tbody", "thead"):
            rows.extend(grandchild for grandchild in child.elements() if grandchild.tag == "tr")
    return rows


def _flat(blocks: list) -> str:
    """Blocks as one line of text: "intro (a) first; (b) second"."""
    parts = [f"{b.label} {_flat(b.blocks)}" if isinstance(b, Point) else str(b) for b in blocks]
    return " ".join(part for part in parts if part)


def _sub(cite: str, point: Point) -> str:
    """The citation of a point inside a unit: "Article 5(1)" + "(a)"."""
    return f"{cite}({point.name})" if point.name else cite


def _unit_rows(
    kind: str, cite: str, title: str, context: str, blocks: list, intro: str = "", split: bool = False
) -> list[Row]:
    """One citable unit as rows.

    Short units stay whole. A unit that is long (or `split`) and has points
    becomes one chunk per point, each starting with the unit's opening words
    ("The following AI practices shall be prohibited:"), so that the point
    can be read on its own; definitions need no opening.
    """
    full = " ".join(part for part in (intro, _flat(blocks)) if part)
    has_points = any(isinstance(b, Point) for b in blocks)
    if not has_points or (word_count(full) <= MAX_WORDS and not split):
        return [(kind, cite, title, context, piece) for piece in windows(full)]

    first_point = next(i for i, b in enumerate(blocks) if isinstance(b, Point))
    opening = " ".join(part for part in (intro, _flat(blocks[:first_point])) if part)
    if "definitions apply" in opening:
        opening = ""
    rows: list[Row] = []
    if word_count(opening) >= LEAD_WORDS:
        # A long opening is the unit's main statement ("Deployers that are
        # bodies governed by public law ... shall perform an assessment ...
        # consisting of:"), so it is also a chunk of its own.
        rows.append((kind, cite, title, context, opening))
    trailing: list[str] = []
    for block in blocks[first_point:]:
        if isinstance(block, Point):
            text = " ".join(part for part in (opening, block.label, _flat(block.blocks)) if part)
            rows += [(kind, _sub(cite, block), title, context, piece) for piece in windows(text)]
        else:
            trailing.append(str(block))
    # Subparagraphs after the points ("Notwithstanding the first subparagraph, ...").
    rows += [(kind, cite, title, context, piece) for piece in windows(" ".join(trailing))]
    return rows


def _heading(container: Node) -> str:
    """"CHAPTER III: HIGH-RISK AI SYSTEMS" from a chapter or section element."""
    number = next((c for c in container.elements() if c.tag == "p" and "oj-ti-section-1" in c.classes), None)
    title = next((c for c in container.elements() if c.tag == "div" and "eli-title" in c.classes), None)
    parts = [node.text(_render) for node in (number, title) if node is not None]
    return ": ".join(part for part in parts if part)


def _article_rows(article: Node, context: str) -> list[Row]:
    number = article.get("id").split("_")[1]
    title_node = article.find("p", "oj-sti-art")
    title = title_node.text(_render) if title_node is not None else ""
    rows: list[Row] = []
    loose = Node("div")  # content outside numbered paragraphs (Article 3's definitions, Article 4)
    for child in article.elements():
        if child.tag == "p" and ("oj-ti-art" in child.classes or "oj-note" in child.classes):
            continue
        if child.tag == "div" and "eli-title" in child.classes:
            continue
        match = _PARAGRAPH_ID.fullmatch(child.get("id")) if child.tag == "div" else None
        if not match:
            loose.children.append(child)
            continue
        blocks = _blocks(child)
        if blocks and isinstance(blocks[0], str):
            blocks[0] = _LEADING_NUMBER.sub("", blocks[0])
        rows += _unit_rows("article", f"Article {number}({int(match.group(1))})", title, context, blocks)
    blocks = _blocks(loose)
    if blocks:
        many = sum(isinstance(b, Point) for b in blocks) >= MANY_POINTS
        rows += _unit_rows("article", f"Article {number}", title, context, blocks, split=many)
    return rows


def _annex_rows(annex: Node, names: dict[str, str]) -> list[Row]:
    """An annex as rows: one unit per top-level point, or per heading without points.

    Also records in `names` what the annex and its points are called
    ("Annex III, point 1(a)": "remote biometric identification systems").
    """
    name = "Annex " + annex.get("id").split("_")[1]
    titles = [p.text(_render) for p in annex.elements() if p.tag == "p" and "oj-doc-ti" in p.classes]
    title = " ".join(titles[1:])  # titles[0] is "ANNEX III"
    names[name] = _short(title)
    body = Node("div")
    body.children = [c for c in annex.children if not (isinstance(c, Node) and "oj-doc-ti" in c.classes)]

    rows: list[Row] = []
    section, cite = "", name  # the heading the following blocks stand under, and its citation
    plain: list[str] = []  # text under the heading that no point has used yet
    had_points = False

    def flush() -> None:
        """Text under a heading without points becomes that heading's own unit."""
        nonlocal plain
        if plain and not had_points:
            text = " ".join(filter(None, [section] + plain))
            rows.extend(("annex", cite, title, name, piece) for piece in windows(text))
        plain = []

    for block in _blocks(body):
        if isinstance(block, Heading):
            new_cite = _heading_cite(name, str(block))
            if new_cite is None and section and not plain and not had_points:
                section = f"{section}: {block}"  # "Section 1" and its title come as two headings
                continue
            flush()
            section, cite, had_points = str(block), new_cite or name, False
        elif isinstance(block, Point) and block.name:
            opening = " ".join(filter(None, [section] + plain))
            point_cite = _annex_point_cite(cite, block)
            rows += _unit_rows("annex", point_cite, title, name, [block.label] + block.blocks, intro=opening)
            had_points = True
            if cite == name:  # "point 1(a) of Annex III" can only mean a point directly under the annex
                names[point_cite] = _short(_flat(block.blocks[:1]))
                for sub in block.blocks:
                    if isinstance(sub, Point) and sub.name:
                        names[f"{point_cite}({sub.name})"] = _short(_flat(sub.blocks[:1]))
        elif had_points:
            rows += [("annex", cite, title, name, piece) for piece in windows(_flat([block]))]
        else:
            plain.append(_flat([block]))  # a paragraph, or a dash item of a plain list
    flush()
    return rows


def _heading_cite(annex: str, heading: str) -> str | None:
    """"Annex VIII, Section A" or "Annex VII, point 3" from a heading; None for a bare title."""
    section = re.match(r"Section\s+(\w+)", heading)
    if section:
        return f"{annex}, Section {section.group(1)}"
    numbered = re.match(r"(\d+)\.", heading)
    return f"{annex}, point {numbered.group(1)}" if numbered else None


def _annex_point_cite(cite: str, point: Point) -> str:
    """"Annex III" + "1." -> "Annex III, point 1"; under "point 3", "3.1." -> "point 3.1" and "(a)" -> "point 3(a)"."""
    under_point = re.search(r", point ([\d.]+)$", cite)
    if under_point:
        if point.name.startswith(under_point.group(1) + "."):
            return cite[: under_point.start()] + f", point {point.name}"
        return f"{cite}({point.name})"
    return f"{cite}, point {point.name}" if point.name[0].isdigit() else f"{cite}, point ({point.name})"


def parse_act(html: str) -> list[Chunk]:
    """The Regulation's recitals, articles and annexes as chunks, in document order."""
    root = parse_html(html)
    rows: list[Row] = []
    names: dict[str, str] = {}  # what a reference stands for: "Article 16" -> its title
    chapter = section = ""
    for node in root.walk():
        node_id = node.get("id")
        if not node_id or node.tag != "div":
            continue
        if node_id.startswith("rct_") and node_id[4:].isdigit():
            blocks = _blocks(node)  # one table row: the "(12)" label and the text
            if blocks and isinstance(blocks[0], Point):
                blocks = blocks[0].blocks + blocks[1:]
            rows += [("recital", f"Recital {node_id[4:]}", "", "Recitals", piece) for piece in windows(_flat(blocks))]
        elif node_id.startswith("cpt_") and _ROMAN.fullmatch(node_id[4:]):
            chapter, section = _tidy_heading(_heading(node)), ""
            names[f"Chapter {node_id[4:]}"] = chapter.partition(": ")[2]
        elif re.fullmatch(r"cpt_[IVXL]+\.sct_\d+", node_id):
            section = _tidy_heading(_heading(node))
            roman, number = re.fullmatch(r"cpt_([IVXL]+)\.sct_(\d+)", node_id).groups()
            names[f"Chapter {roman}, Section {number}"] = section.partition(": ")[2]
        elif node_id.startswith("art_") and node_id[4:].isdigit():
            article = _article_rows(node, " - ".join(part for part in (chapter, section) if part))
            if article:
                names[f"Article {node_id[4:]}"] = article[0][2]
            rows += article
        elif node_id.startswith("anx_") and _ROMAN.fullmatch(node_id[4:]):
            rows += _annex_rows(node, names)
    chunks: list[Chunk] = []
    for kind, cite, title, context, text in rows:
        definition = _DEFINITION.match(text) if kind == "article" else None
        if definition:
            kind, title = "definition", f"Definition of ‘{definition.group(1)}’"
            context = f"{context}. Definitions: what a term means and how the Regulation defines it"
        chunks.append(Chunk(ACT, kind, cite, title, text, context, len(chunks), _notes(text, cite, context, names)))
    return chunks


# ---- what a passage refers to ---------------------------------------------------

_DEFINITION = re.compile(r"^\(\d+\)\s*[‘'“\"]([^’'”\"]{2,80})[’'”\"]\s+means\b")
_LIST = r"(?:,\s*|\s+and\s+|\s+or\s+|\s+to\s+)"
_REF_ARTICLE = re.compile(rf"\bArticles?\s+(\d+(?:\(\d+\))*(?:{_LIST}\d+(?:\(\d+\))*)*)")
_REF_CHAPTER = re.compile(rf"\bChapters?\s+([IVXL]+(?:{_LIST}[IVXL]+)*)(?:,?\s+Section\s+(\d+))?")
_REF_ANNEX_POINTS = re.compile(rf"\bpoints?\s+(\d+(?:\([a-z]\))?(?:{_LIST}\d+(?:\([a-z]\))?)*)\s*,?\s+of\s+Annex\s+([IVXL]+)")
_REF_ANNEX = re.compile(r"\bAnnex(?:es)?\s+([IVXL]+)(?:,\s+points?\s+(\d+(?:\([a-z]\))?))?")
# "Article 9 of Regulation (EU) 2016/679", "Article 3, point (4) of Directive ...", "Article 16 TFEU":
# another act's article. Only what may stand between the number and "of Regulation" is allowed, so
# "Article 99 and Article 9 of Regulation (EU) 2016/679" still names this act's Article 99.
_OTHER_ACT = re.compile(
    r"(?:,?\s+(?:first|second|third|fourth|fifth)\s+subparagraph)?"
    r"(?:,?\s+points?\s+\(?\w+\)?(?:\s+(?:and|or|to)\s+\(?\w+\)?)*)?"
    r",?\s+of\s+(?:Regulation|Directive|Decision|the\s+Charter|that\s+(?:Regulation|Directive))"
    r"|\s*(?:TFEU|TEU)\b"
)
MAX_NOTES = 8
NAME_WORDS = 16


def _short(text: str) -> str:
    """The first words of a title or point, without the closing punctuation."""
    words = text.split()
    cut = " ".join(words[:NAME_WORDS]).rstrip(" ,;:.")
    return cut + ("..." if len(words) > NAME_WORDS else "")


def _references(text: str) -> list[str]:
    """What `text` refers to ("Article 16", "Chapter III, Section 2", "Annex III, point 1(a)"), in order."""
    found: list[tuple[int, str]] = []
    for match in _REF_ARTICLE.finditer(text):
        if not _OTHER_ACT.match(text, match.end()):
            found += [(match.start(), f"Article {number}") for number in re.findall(r"(?<![(\d])\d+", match.group(1))]
    for match in _REF_CHAPTER.finditer(text):
        romans = _ROMAN.findall(match.group(1))
        for roman in romans:
            with_section = match.group(2) and roman == romans[-1]
            found.append((match.start(), f"Chapter {roman}, Section {match.group(2)}" if with_section else f"Chapter {roman}"))
    for match in _REF_ANNEX_POINTS.finditer(text):
        found += [
            (match.start(), f"Annex {match.group(2)}, point {point}")
            for point in re.findall(r"\d+(?:\([a-z]\))?", match.group(1))
        ]
    for match in _REF_ANNEX.finditer(text):
        key = f"Annex {match.group(1)}"
        found.append((match.start(), f"{key}, point {match.group(2)}" if match.group(2) else key))
    keys: list[str] = []
    for _, key in sorted(found):
        if key not in keys:
            keys.append(key)
    return keys


def _notes(text: str, cite: str, context: str, names: dict[str, str]) -> str:
    """The names of what a passage refers to, e.g. for Article 14(5):
    "Annex III, point 1(a): remote biometric identification systems".

    Legal text points instead of naming: Article 99(4) fines the breach of
    "obligations of providers pursuant to Article 16", Article 113 lets
    "Chapters I and II" apply early. A question uses the names, so they are
    indexed with the passage and shown to the LLM. The passage's own
    article, chapter and annex are left out.
    """
    notes: list[str] = []
    own = re.match(r"(Article \d+|Annex [IVXL]+)", cite)
    for key in _references(text):
        if key not in names or (own and key == own.group(1)) or context.startswith(key + ":"):
            continue
        section = re.fullmatch(r"(Chapter [IVXL]+), Section (\d+)", key)
        if section and context.startswith(section.group(1) + ":") and f"Section {section.group(2)}:" in context:
            continue
        notes.append(f"{key}: {names[key]}")
        if len(notes) == MAX_NOTES:
            break
    return "; ".join(notes)


def _tidy_heading(text: str) -> str:
    """"CHAPTER III: HIGH-RISK AI SYSTEMS" -> "Chapter III: High-risk AI systems"."""

    def fix(part: str) -> str:
        label, _, name = part.partition(": ")
        word, _, number = label.partition(" ")
        label = f"{word.capitalize()} {number}".strip()
        if name.isupper():
            name = _ACRONYMS.sub(lambda m: m.group().upper(), name.capitalize())
        return f"{label}: {name}" if name else label

    return " - ".join(fix(part) for part in text.split(" - "))
