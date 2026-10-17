"""Helpers for comparing bot replies in the regression set.

Replies list several answers joined with commas and "and"; the order of
answers does not matter, so replies are compared as sorted fragments. The
"The factual answer is: " template prefix is ignored.
"""

import json
import os
import re

CASES_PATH = os.path.join(os.path.dirname(__file__), "regression_cases.json")
_SPLIT = re.compile(r",\s*(?:and\s+)?|\s+and\s+")
_PREFIX = "The factual answer is: "


def _body(reply: str) -> str:
    return reply[len(_PREFIX) :] if reply.startswith(_PREFIX) else reply


def canon(reply: str) -> list[str]:
    """Order-insensitive form of a reply (sorted answer fragments)."""
    return sorted(part.strip() for part in _SPLIT.split(_body(reply)) if part.strip())


def covers(reply: str, items: list[str]) -> bool:
    """True if `reply` is exactly the `items` joined with commas/"and"."""
    rest = _body(reply)
    for item in sorted(items, key=len, reverse=True):
        if item not in rest:
            return False
        rest = rest.replace(item, "", 1)
    return re.sub(r"\band\b|[,\s]", "", rest) == ""


def load_cases() -> dict:
    """The regression file: {"pass": [...], "pending": [...]}."""
    with open(CASES_PATH, encoding="utf-8") as f:
        return json.load(f)
