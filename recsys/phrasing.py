"""The LLM's two small jobs in the recommendation dialogue (optional).

1. `classify_act`: what the user does in a turn the rules can't read
   ("Hmm, maybe something lighter"), by first-token scoring like the Stage 3
   guardrails: one forward pass, always one of the given labels.
2. `reword`: a more natural wording of a recommendation. The model only gets
   the titles and the reason the catalogue chose; its text is used only if
   it names every title, adds no number or year that wasn't given, and stays
   one short line. Otherwise the template sentence is sent.

In our GPU test (Qwen2.5-7B, RTX 3050) labelling took ~0.2 s and a reworded
reply ~1.1 s; on a CPU rewording takes several seconds, so it is used only
when the model runs on a GPU (Recommender.llm_replies).
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

logger = logging.getLogger(__name__)

ACT_MEANINGS = {
    "yes": "agrees with the bot's question or suggestion",
    "no": "rejects the bot's question or suggestion",
    "any": "has no preference for what the bot asked",
    "seen": "has already watched the suggested movies",
    "dislike": "did not like a suggested movie",
    "add": "answers with or adds a preference (genre, period, person, country, studio...)",
    "drop": "gives up a condition the bot mentioned",
    "more": "asks for more or other suggestions",
    "new": "starts a new request (names movies they like, or asks for a recommendation)",
    "other": "says something else",
}
ACT_LABELS = tuple(ACT_MEANINGS)
ACT_SYSTEM = (
    "You label the user's reply in a movie recommendation chat with exactly one word:\n"
    + "\n".join(f"{act}: the user {meaning}" for act, meaning in ACT_MEANINGS.items())
    + "\nIf several apply, choose the one that matters most for the next recommendation."
)
MIN_ACT_PROBABILITY = 0.5

REWORD_SYSTEM = (
    "You write the movie bot's next chat message. Use one or two short, friendly sentences. "
    "Mention every movie listed under MOVIES, exactly as written, and no other movie. "
    "Explain the choice only with REASON. Do not add plot details, opinions, years or any other facts."
)
REWORD_EXAMPLES = [
    ("USER SAID: I like The Witch, The Babadook, and Get Out.\nREASON: they are 2010s horror films\n"
     "MOVIES: A Quiet Place; It Follows",
     "Those are all 2010s horror films, so you might like A Quiet Place and It Follows."),
    ("USER SAID: I already watched all of them\nREASON: they are films starring Helena Bonham Carter\n"
     "MOVIES: Harry Potter and the Order of the Phoenix",
     "No problem! Since you like Helena Bonham Carter, how about Harry Potter and the Order of the Phoenix?"),
]
MAX_REPLY_CHARS = 350
_LEAKS = re.compile(r"USER SAID|REASON|MOVIES|<\|", re.I)


def classify_act(llm, user_text: str, bot_text: str) -> str | None:
    """The most likely act, or None when the model isn't sure (or fails)."""
    messages = [
        {"role": "system", "content": ACT_SYSTEM},
        {"role": "user", "content": f"Bot: {bot_text or '(nothing yet)'}\nUser: {user_text[:500]}"},
    ]
    try:
        probabilities = llm.score_labels(messages, ACT_LABELS)
    except Exception:
        logger.exception("Could not label the dialogue act of %r", user_text[:120])
        return None
    act, probability = next(iter(probabilities.items()))
    return act if probability >= MIN_ACT_PROBABILITY else None


def reword(llm, user_text: str, reason: str, titles: Sequence[str]) -> str | None:
    """The LLM's wording of a recommendation, or None if it fails the checks."""
    messages = [{"role": "system", "content": REWORD_SYSTEM}]
    for example_in, example_out in REWORD_EXAMPLES:
        messages += [{"role": "user", "content": example_in}, {"role": "assistant", "content": example_out}]
    messages.append({
        "role": "user",
        "content": f"USER SAID: {user_text[:300]}\nREASON: they are {reason}\nMOVIES: {'; '.join(titles)}",
    })
    try:
        text = llm.generate(messages, max_tokens=90).strip()
    except Exception:
        logger.exception("Could not reword a recommendation")
        return None
    return text if acceptable(text, reason, titles) else None


def acceptable(text: str, reason: str, titles: Sequence[str]) -> bool:
    """Every title present, nothing invented that looks like a fact, one short line."""
    if not text or len(text) > MAX_REPLY_CHARS or "\n" in text or _LEAKS.search(text):
        return False
    low = text.lower()
    if any(t.lower() not in low for t in titles):
        return False
    rest = low
    for given in list(titles) + [reason]:
        rest = rest.replace(given.lower(), " ")
    return not re.search(r"\d", rest)
