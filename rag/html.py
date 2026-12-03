"""A tiny HTML tree built with the standard library's html.parser.

Enough to walk the two HTML source documents (the AI Act from EUR-Lex and
the encyclical from vatican.va) without another dependency: elements with
their attributes and children, in document order.
"""

from __future__ import annotations

from html.parser import HTMLParser
from typing import Callable, Iterator

VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
)
SKIPPED_TAGS = frozenset({"script", "style"})


class Node:
    """One element: `children` holds child elements and text strings, in order."""

    __slots__ = ("tag", "attrs", "children", "parent")

    def __init__(self, tag: str, attrs: dict[str, str] | None = None, parent: "Node | None" = None) -> None:
        self.tag = tag
        self.attrs = attrs or {}
        self.children: list[Node | str] = []
        self.parent = parent

    def get(self, name: str, default: str = "") -> str:
        return self.attrs.get(name, default)

    @property
    def classes(self) -> list[str]:
        return self.attrs.get("class", "").split()

    def elements(self) -> list["Node"]:
        """The child elements (no text)."""
        return [child for child in self.children if isinstance(child, Node)]

    def walk(self) -> Iterator["Node"]:
        """This element and every element below it, in document order."""
        yield self
        for child in self.children:
            if isinstance(child, Node):
                yield from child.walk()

    def find_all(self, tag: str | None = None, cls: str | None = None) -> list["Node"]:
        """Elements below this one with the given tag and/or class."""
        return [
            node
            for node in self.walk()
            if node is not self and (tag is None or node.tag == tag) and (cls is None or cls in node.classes)
        ]

    def find(self, tag: str | None = None, cls: str | None = None) -> "Node | None":
        return next(iter(self.find_all(tag, cls)), None)

    def text(self, render: Callable[["Node"], str | None] | None = None) -> str:
        """The text below this element, whitespace collapsed.

        `render` may return replacement text for an element (e.g. "" to drop
        a footnote marker, "^25" for a superscript); None keeps the default.
        """
        return " ".join(_text(self, render).split())

    def raw_text(self, render: Callable[["Node"], str | None] | None = None) -> str:
        """Like `text`, with the whitespace as it is (to join inline pieces)."""
        return _text(self, render)


def _text(node: Node, render: Callable[[Node], str | None] | None) -> str:
    pieces: list[str] = []
    for child in node.children:
        if isinstance(child, str):
            pieces.append(child)
            continue
        replacement = render(child) if render else None
        if replacement is not None:
            pieces.append(replacement)
        elif child.tag == "br":
            pieces.append(" ")
        else:
            pieces.append(_text(child, render))
    return "".join(pieces)


class _TreeBuilder(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#root")
        self._current = self.root
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SKIPPED_TAGS:
            self._skipping += 1
            return
        node = Node(tag, {name: value or "" for name, value in attrs}, self._current)
        self._current.children.append(node)
        if tag not in VOID_TAGS:
            self._current = node

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in SKIPPED_TAGS:
            self._current.children.append(Node(tag, {name: value or "" for name, value in attrs}, self._current))

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIPPED_TAGS:
            self._skipping = max(0, self._skipping - 1)
            return
        node = self._current
        while node is not self.root and node.tag != tag:
            node = node.parent
        if node is not self.root:  # an end tag without a start tag is ignored
            self._current = node.parent

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self._current.children.append(data)


def parse_html(text: str) -> Node:
    """The document as a tree; never raises on sloppy markup."""
    builder = _TreeBuilder()
    builder.feed(text)
    builder.close()
    return builder.root
