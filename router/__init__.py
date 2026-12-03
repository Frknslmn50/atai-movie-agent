"""Question routing (Stage 5): which component answers a message, and the reply's category tag.

    router.router      the decision: recommender, knowledge graph, documents or guardrails
    router.categories  FACTUAL / REC. / RAG / GUARDRAILS and the "[...]" prefix of a reply
"""

from router.categories import CATEGORIES, CATEGORY, FACTUAL, GUARDRAILS, RAG, REC, SAFETY
from router.router import Router, refused_by_rules

__all__ = [
    "CATEGORIES",
    "CATEGORY",
    "FACTUAL",
    "GUARDRAILS",
    "RAG",
    "REC",
    "SAFETY",
    "Router",
    "refused_by_rules",
]
