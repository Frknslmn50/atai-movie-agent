"""Movie recommendations (Stage 4).

The recommender itself lives in the submodules (imported where they are
used, so that this module stays light for the guardrails):

    recsys.catalog        films, their features and ratings, built from the graph
    recsys.recommender    constraints, what liked films share, ranking
    recsys.understanding  reading a message: films, people, genres, period, act
    recsys.dialogue       one multi-turn dialogue per chat room (state + policy)
    recsys.wording        the reply sentences
    recsys.phrasing       optional: the LLM labels unclear turns and rewords replies

This module only recognises recommendation requests. Without a recommender
(Stage 3 behaviour, and the guardrail tests) the guardrails still label
movie recommendation requests out_of_scope ("I can't recommend movies yet").

Only *movie* requests count. "Recommend me a crime novel" is about books
(the task's updated example 5 expects out_of_scope with "I cannot provide
recommendations of books"), so a genre word alone isn't enough when the
message also names something that isn't a film.
"""

from __future__ import annotations

import re

_ASKS_FOR_RECOMMENDATION = re.compile(
    r"""\brecommend(?:ations?|s|ed)?\b | \bsuggest(?:ions?|s)?\b | \bwhat\s+(?:movie\s+|film\s+)?should\s+i\s+watch\b
      | \bsomething\s+(?:good\s+)?to\s+watch\b | \b(?:movies?|films?)\s+(?:similar\s+to|like)\b""",
    re.IGNORECASE | re.VERBOSE,
)
_MOVIE_WORD = re.compile(r"\b(?:movies?|films?|cinema|watch(?:ing)?)\b", re.IGNORECASE)
_GENRE_WORD = re.compile(
    r"""\b(?:thrillers?|comed(?:y|ies)|horrors?|dramas?|westerns?|sci-?fi|science\s+fiction|documentar(?:y|ies)|
    animated|animations?|romances?|romantic\s+comed(?:y|ies)|rom-?coms?|action|crime|war|musicals?|anime|
    fantasy|myster(?:y|ies)|noir|blockbusters?|classics?|cartoons?)\b""",
    re.IGNORECASE | re.VERBOSE,
)
_NOT_A_MOVIE = re.compile(
    r"""\b(?:books?|novels?|read(?:ing)?|authors?|music|songs?|albums?|bands?|podcasts?|restaurants?|food|
    recipes?|games?|hotels?|places?|series\s+to\s+read|comics?|manga)\b""",
    re.IGNORECASE | re.VERBOSE,
)

NOT_YET_REPLY = 'I can\'t recommend movies yet. Ask me a fact about a movie instead, e.g. "Who directed Inception?"'


def is_recommendation_request(message: str) -> bool:
    """True if `message` asks for movie recommendations."""
    if not _ASKS_FOR_RECOMMENDATION.search(message):
        return False
    if _MOVIE_WORD.search(message):
        return True
    return bool(_GENRE_WORD.search(message)) and not _NOT_A_MOVIE.search(message)


def mentions_other_media(message: str) -> bool:
    """True if `message` is about books, music, games, food... rather than films."""
    return bool(_NOT_A_MOVIE.search(message))
