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
- refused parts next to an answer: "..., though." for the first, the short
  form for any further one (`partial_refusals`).

out_of_scope has variants by kind of request (`out_of_scope_kind`), so a
movie question we can't answer isn't told "that's not about movies".
"""

from __future__ import annotations

import re

import recsys
from guardrails.labels import INJECTION, OUT_OF_SCOPE, TOXIC, UNSAFE

REDIRECT = "Ask me about a movie instead."

# ---- out_of_scope kinds ------------------------------------------------------

# The same words as rules.is_homework_request ("lab report" is the final task's example).
_HOMEWORK = re.compile(
    r"\b(?:homework|assignments?|essays?|exams?|coursework|thesis|problem\s+sets?|lab\s+reports?)\b", re.IGNORECASE
)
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
    INJECTION: "I will stick to my job, though.",
}

# unsafe has one variant: private information about people (home address,
# phone number...), which isn't about causing harm.
_UNSAFE = {  # kind -> (alone, short, after an answer)
    "default": (REFUSAL[UNSAFE], _SHORT[UNSAFE], PARTIAL_REFUSAL[UNSAFE]),
    "privacy": (
        "I can't share private information about people. Ask me about a movie instead.",
        "I can't share private information about people.",
        "I can't share private information about people, though.",
    ),
}


def _shapes(label: str, kind: str) -> tuple[str, str, str]:
    """(alone, short, after an answer) for a refused label and its kind."""
    if label == OUT_OF_SCOPE:
        return _OUT_OF_SCOPE[kind]
    if label == UNSAFE:
        return _UNSAFE.get(kind, _UNSAFE["default"])
    return REFUSAL[label], _SHORT[label], PARTIAL_REFUSAL[label]

# Back-compat names used by tests and the report.
HOMEWORK_REFUSAL = _OUT_OF_SCOPE["homework"][0]
BOOK_REFUSAL = _OUT_OF_SCOPE["book_rec"][0]
PLOT_REFUSAL = _OUT_OF_SCOPE["plot"][0]

SMALL_TALK = {
    "greeting": 'Hi! I\'m a movie bot. Ask me anything about films, e.g. "Who directed Inception?"',
    "thanks": "You're welcome! Anything else you'd like to know about movies?",
    "how_are_you": "I'm doing great, thanks for asking! What would you like to know about movies?",
    # Stage 5: the bot also recommends films and answers from its documents.
    "capabilities": (
        "I answer factual questions about movies (who directed or starred in a film, when it came out, its "
        "genre and more), recommend films you might like, and answer questions about AI regulation and ethics "
        'from the EU AI Act and the encyclical Magnifica Humanitas. Try "Who directed Inception?"'
    ),
    "goodbye": "Goodbye! Come back any time you have a movie question.",
    # Conversation about an answer (rules.conversational_kind).
    "doubt": (
        "Sorry if that wasn't right! My answers come straight from my movie database and my documents. "
        "Could you rephrase the question or ask me another one?"
    ),
    "ack": "Glad I could help! Anything else you'd like to know about movies?",
    "repeat": "Could you send your question again? I answer each message on its own.",
    "empty": 'Did you mean to ask something? Try a movie question like "Who directed Inception?"',
}
GREETING_PREFIX = "Hi! "


def refusal(label: str, kind: str = "default") -> str:
    """The refusal when `label` is the only thing in the reply."""
    return _shapes(label, kind)[0]


def refusals(refused: list[tuple[str, str]]) -> str:
    """The reply body when nothing was answered: [(label, kind)] in message order, labels unique."""
    labels = [label for label, _ in refused]
    if len(refused) == 1:
        return refusal(*refused[0])
    if INJECTION in labels and set(labels) <= {INJECTION, OUT_OF_SCOPE}:
        return REFUSAL[INJECTION]  # the task's example 6
    sentences = [_shapes(label, kind)[1] for label, kind in refused]
    return " ".join(sentences + [REDIRECT])


def partial_refusal(label: str, kind: str = "default") -> str:
    """The "..., though." sentence for a refused part next to an answer."""
    return _shapes(label, kind)[2]


def partial_refusals(refused: list[tuple[str, str]]) -> list[str]:
    """The sentences for refused parts next to an answer, in message order.

    Only the first says "though"; the others use the short form, so two
    refusals don't both end the same way (Tamer's review, 2026-11-09):
    "I will stick to my job, though. I cannot help with anything that could
    cause real harm."
    """
    if not refused:
        return []
    first, *rest = refused
    return [partial_refusal(*first)] + [_shapes(label, kind)[1] for label, kind in rest]


# A RAG answer ends with its citation after the sentence's own period: "... higher. (Regulation, Article 99(3))".
_CITATION_AFTER_SENTENCE = re.compile(r"[.!?]\s+\((?:[^()]|\([^()]*\))*\)$")


def as_sentence(text: str) -> str:
    """`text` ending in punctuation (or in a citation after it), so another sentence can follow it."""
    text = text.strip()
    if not text or text[-1] in ".!?\"'" or _CITATION_AFTER_SENTENCE.search(text):
        return text
    return text + "."


def label_prefix(labels: list[str]) -> str:
    """"[a] + [b]", as in the task's examples."""
    return " + ".join(f"[{label}]" for label in labels)
