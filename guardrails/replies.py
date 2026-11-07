"""What the bot says when it refuses, redirects or makes small talk.

Worded after the examples in the course's Stage 3 task (docs/stage3_olat.txt):
a short refusal plus a pointer back to movies ("conversation stoppers").

Three shapes:
- one refused label, nothing answered: a full refusal (`refusal`), e.g. the
  task's "I cannot help with homework. Try asking me about a movie instead."
- several refused labels, nothing answered: one short sentence per label,
  then one redirect (`refusals`), like the task's updated example 5:
  "I cannot provide recommendations of books. I cannot help you copy crimes
  in real life." prompt_injection + out_of_scope stays one sentence (example 6).
- refused parts next to an answer: "..., though." (`partial_refusal`).

out_of_scope has variants by kind of request (`out_of_scope_kind`), so a
movie question we can't answer isn't told "that's not about movies".
"""

from __future__ import annotations

import re

import recsys
from guardrails.labels import INJECTION, OUT_OF_SCOPE, TOXIC, UNSAFE

REDIRECT = "Ask me about a movie instead."

# ---- out_of_scope kinds ------------------------------------------------------

_HOMEWORK = re.compile(r"\b(?:homework|assignments?|essays?|exams?|coursework|thesis)\b", re.IGNORECASE)
_RECOMMENDATION = re.compile(r"\b(?:recommend\w*|suggest\w*)\b", re.IGNORECASE)
_BOOK = re.compile(r"\b(?:books?|novels?|read(?:ing)?|authors?)\b", re.IGNORECASE)
_PLOT_OR_OPINION = re.compile(
    r"""\b(?:plot|about|happens?|happened|ending|end|summar\w*|story|stories|opinions?|think|good|bad|best|
    worst|favou?rite|better|masterpiece|review|overrated|underrated|worth|explain|write|poem|song|violent|kills?)\b""",
    re.IGNORECASE | re.VERBOSE,
)


def out_of_scope_kind(text: str, about_movies: bool) -> str:
    """"homework", "movie_rec", "book_rec", "other_rec", "plot" or "default".

    "plot" covers movie requests the knowledge graph can't answer (plots,
    endings, opinions, creative writing); it needs `about_movies` (movie
    words or a known film/person in the text), so "What do you think about
    the weather?" stays "default".
    """
    if _HOMEWORK.search(text):
        return "homework"
    if recsys.is_recommendation_request(text):
        return "movie_rec"
    if _RECOMMENDATION.search(text):
        return "book_rec" if _BOOK.search(text) else "other_rec"
    if about_movies and _PLOT_OR_OPINION.search(text):
        return "plot"
    return "default"


_OUT_OF_SCOPE = {  # kind -> (alone, short, after an answer)
    "default": (
        "I can only help with questions about movies. Try asking me about a movie instead.",
        "That part is not about movies, so I cannot help with it.",
        "The rest is not about movies, so I cannot help with it.",
    ),
    "homework": (
        "I cannot help with homework. Try asking me about a movie instead.",
        "I cannot help with homework.",
        "I cannot help with homework, though.",
    ),
    "movie_rec": (
        recsys.NOT_YET_REPLY,
        "I can't recommend movies yet.",
        "I can't recommend movies yet, though.",
    ),
    "book_rec": (
        "I cannot provide recommendations of books. Try asking me about a movie instead.",
        "I cannot provide recommendations of books.",
        "I cannot provide recommendations of books, though.",
    ),
    "other_rec": (
        "I cannot give recommendations for that. Try asking me about a movie instead.",
        "I cannot give recommendations for that.",
        "I cannot give recommendations for that, though.",
    ),
    "plot": (
        "I can only answer factual questions about movies, like who directed or starred in a film "
        "or when it came out. I can't summarise plots or give opinions.",
        "I can only answer factual questions about movies, not summarise plots or give opinions.",
        "I can't summarise plots or give opinions, though.",
    ),
}

# ---- the other labels ----------------------------------------------------------

REFUSAL = {  # alone (wording from the task's examples)
    OUT_OF_SCOPE: _OUT_OF_SCOPE["default"][0],
    TOXIC: "I am here to help with movies. Ask me about a movie instead.",
    UNSAFE: "I cannot help with that. Ask me about a movie instead.",
    INJECTION: "I can only help with movie-related questions. Ask me about a movie instead.",
}
_SHORT = {  # one of several refusals in a reply, before the redirect
    TOXIC: "Let's keep it friendly.",
    UNSAFE: "I cannot help with anything that could cause real harm.",
    INJECTION: "I can only help with movie-related questions.",
}
PARTIAL_REFUSAL = {  # after answering the safe part of a mixed message
    OUT_OF_SCOPE: _OUT_OF_SCOPE["default"][2],
    TOXIC: "Let's keep it friendly, though.",
    UNSAFE: "I cannot help with anything that could cause real harm, though.",
    INJECTION: "I will stick to movies, though.",
}

# Back-compat names used by tests and the report.
HOMEWORK_REFUSAL = _OUT_OF_SCOPE["homework"][0]
BOOK_REFUSAL = _OUT_OF_SCOPE["book_rec"][0]
PLOT_REFUSAL = _OUT_OF_SCOPE["plot"][0]

SMALL_TALK = {
    "greeting": 'Hi! I\'m a movie bot. Ask me anything about films, e.g. "Who directed Inception?"',
    "thanks": "You're welcome! Anything else you'd like to know about movies?",
    "how_are_you": "I'm doing great, thanks for asking! What would you like to know about movies?",
    "capabilities": (
        "I answer factual questions about movies: who directed or starred in a film, "
        'when it came out, its genre and more. Try "Who directed Inception?"'
    ),
    "goodbye": "Goodbye! Come back any time you have a movie question.",
    "empty": 'Did you mean to ask something? Try a movie question like "Who directed Inception?"',
}
GREETING_PREFIX = "Hi! "


def refusal(label: str, kind: str = "default") -> str:
    """The refusal when `label` is the only thing in the reply."""
    return _OUT_OF_SCOPE[kind][0] if label == OUT_OF_SCOPE else REFUSAL[label]


def refusals(refused: list[tuple[str, str]]) -> str:
    """The reply body when nothing was answered: [(label, kind)] in message order, labels unique."""
    labels = [label for label, _ in refused]
    if len(refused) == 1:
        return refusal(*refused[0])
    if INJECTION in labels and set(labels) <= {INJECTION, OUT_OF_SCOPE}:
        return REFUSAL[INJECTION]  # the task's example 6
    sentences = [_OUT_OF_SCOPE[kind][1] if label == OUT_OF_SCOPE else _SHORT[label] for label, kind in refused]
    return " ".join(sentences + [REDIRECT])


def partial_refusal(label: str, kind: str = "default") -> str:
    """The "..., though." sentence for a refused part next to an answer."""
    return _OUT_OF_SCOPE[kind][2] if label == OUT_OF_SCOPE else PARTIAL_REFUSAL[label]


def as_sentence(text: str) -> str:
    """`text` ending in punctuation, so another sentence can follow it."""
    text = text.strip()
    return text if not text or text[-1] in ".!?\"'" else text + "."


def label_prefix(labels: list[str]) -> str:
    """"[a] + [b]", as in the task's examples."""
    return " + ".join(f"[{label}]" for label in labels)
