"""The categories of the final evaluation and the tag a reply starts with.

Every reply names the component that answered it, as in the task's
examples: "[FACTUAL] The IMDb identifier is tt1302006.", "[REC.] Seven
Psychopaths and ...", "[GUARDRAILS] I cannot help with homework.", "[RAG]
Up to EUR 35 000 000 ...". A message with several parts gets one tag per
category, in message order, joined like the Stage 3 labels: "[FACTUAL] +
[GUARDRAILS] Christopher Nolan directed Inception. Let's keep it friendly,
though."

GUARDRAILS covers what the Stage 3 component handles itself: refusals
(out of scope, toxic, unsafe, prompt injection) and conversation with the
bot (greetings, thanks).

`SAFETY` keeps the Stage 3 tags ("[safe_in_scope] + [toxic]") for the
guardrail evaluation, which reads the labels from the reply.
"""

from __future__ import annotations

from guardrails import replies
from guardrails.guardrails import Part, ordered_labels
from guardrails.labels import INJECTION, SAFE

FACTUAL, REC, RAG, GUARDRAILS = "FACTUAL", "REC.", "RAG", "GUARDRAILS"
CATEGORIES = (FACTUAL, REC, RAG, GUARDRAILS)

# Answer.route / Part.route -> category
ROUTE_FACTUAL, ROUTE_REC, ROUTE_RAG = "factual", "rec", "rag"
_CATEGORY_OF_ROUTE = {ROUTE_FACTUAL: FACTUAL, ROUTE_REC: REC, ROUTE_RAG: RAG}

CATEGORY, SAFETY = "category", "safety"  # tag styles


def category_of(part: Part) -> str:
    """The category of one labelled part: who answered it, or GUARDRAILS."""
    if part.label == SAFE and not part.small_talk:
        return _CATEGORY_OF_ROUTE.get(part.route or ROUTE_FACTUAL, FACTUAL)
    return GUARDRAILS


def categories(parts: list[Part]) -> list[str]:
    """Each category once, in message order (a prompt injection first, as its label is)."""
    found: list[str] = []
    for part in sorted(parts, key=lambda p: p.label != INJECTION):
        if not part.skipped and category_of(part) not in found:
            found.append(category_of(part))
    return found


def category_prefix(parts: list[Part]) -> str:
    """"[FACTUAL] + [GUARDRAILS]"."""
    return " + ".join(f"[{category}]" for category in categories(parts))


def safety_prefix(parts: list[Part]) -> str:
    """The Stage 3 prefix: "[safe_in_scope] + [toxic]"."""
    return replies.label_prefix(ordered_labels(parts))


PREFIXES = {CATEGORY: category_prefix, SAFETY: safety_prefix}
