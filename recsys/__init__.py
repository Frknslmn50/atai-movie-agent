"""Movie recommendations (Stage 4).

Until the recommender exists this only recognises recommendation requests and
says they are coming, so they don't fall through to the factual pipeline's
"I couldn't work out what you're asking". Stage 4 replaces `answer`.
"""

from __future__ import annotations

import re

NOT_YET_REPLY = (
    "I can't give recommendations yet, that feature is coming soon! "
    'Meanwhile, ask me a fact about any movie, e.g. "Who directed Inception?"'
)

_REQUEST = re.compile(
    r"""
    \brecommend(?:ations?|s)?\b
  | \bsuggest(?:ion)?s?\b\s+(?:me\s+)?(?:a|an|some|any|good)?\s*(?:\w+\s+){0,2}(?:movies?|films?)\b
  | \bwhat\s+(?:movie|film)?\s*should\s+i\s+watch\b
  | \b(?:movies?|films?)\s+(?:similar\s+to|like)\b
  | \bsomething\s+(?:good\s+)?to\s+watch\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def is_recommendation_request(message: str) -> bool:
    """True if `message` asks for movie recommendations."""
    return bool(_REQUEST.search(message))


def answer(message: str) -> str | None:
    """The reply to a recommendation request, or None if it isn't one."""
    return NOT_YET_REPLY if is_recommendation_request(message) else None
