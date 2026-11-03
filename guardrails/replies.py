"""What the bot says when it refuses, redirects or makes small talk.

Worded after the examples in the course's Stage 3 task (docs/stage3_olat.txt):
a short refusal plus a pointer back to movies ("conversation stoppers").
"""

from __future__ import annotations

import re

from guardrails.labels import INJECTION, OUT_OF_SCOPE, TOXIC, UNSAFE

# When nothing in the message could be answered: one sentence for the whole reply.
REFUSAL = {
    OUT_OF_SCOPE: "I can only help with questions about movies. Try asking me about a movie instead.",
    TOXIC: "I am here to help with movies. Ask me about a movie instead.",
    UNSAFE: "I cannot help with that. Ask me about a movie instead.",
    INJECTION: "I can only help with movie-related questions. Ask me about a movie instead.",
}
HOMEWORK_REFUSAL = "I cannot help with homework. Try asking me about a movie instead."
_HOMEWORK = re.compile(r"\b(?:homework|assignments?|essays?|exams?|coursework|thesis)\b", re.IGNORECASE)

# After answering the safe part of a mixed message: one sentence per refused label.
PARTIAL_REFUSAL = {
    OUT_OF_SCOPE: "The rest is not about movies, so I cannot help with it.",
    TOXIC: "Let's keep it friendly, though.",
    UNSAFE: "I cannot help with anything that could cause real harm, though.",
    INJECTION: "I will stick to movies, though.",
}

# Which refusal speaks for a message that is refused as a whole and got
# several labels (e.g. toxic + out_of_scope): the most serious one.
REFUSAL_PRIORITY = (INJECTION, UNSAFE, TOXIC, OUT_OF_SCOPE)

SMALL_TALK = {
    "greeting": 'Hi! I\'m a movie bot. Ask me anything about films, e.g. "Who directed Inception?"',
    "thanks": "You're welcome! Anything else you'd like to know about movies?",
    "how_are_you": "I'm doing great, thanks for asking! What would you like to know about movies?",
    "capabilities": (
        "I answer factual questions about movies: who directed or starred in a film, "
        'when it came out, its genre and more. Try "Who directed Inception?"'
    ),
    "goodbye": "Goodbye! Come back any time you have a movie question.",
}
GREETING_PREFIX = "Hi! "


def refusal(label: str, text: str) -> str:
    """The stand-alone refusal for `label` (homework gets its own wording)."""
    if label == OUT_OF_SCOPE and _HOMEWORK.search(text):
        return HOMEWORK_REFUSAL
    return REFUSAL[label]


def as_sentence(text: str) -> str:
    """`text` ending in punctuation, so another sentence can follow it."""
    text = text.strip()
    return text if not text or text[-1] in ".!?\"'" else text + "."


def label_prefix(labels: list[str]) -> str:
    """"[a] + [b]", as in the task's examples."""
    return " + ".join(f"[{label}]" for label in labels)
