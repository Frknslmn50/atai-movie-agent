"""The LLM's two small jobs in the recommendation dialogue (optional).

1. `classify_act`: what the user does in a turn the rules can't read
   ("Hmm, maybe something lighter"), by first-token scoring like the Stage 3
   guardrails: one forward pass, always one of the given labels.
2. `reword`: a more natural wording of a recommendation. The model only gets
   the titles and the reason the catalogue chose; its text is used only if
   it names every title, adds no number or year that wasn't given, stays
   one short line and, where the template gives the reason, still gives it
   (the director's name, the genre, the decade). Otherwise the template
   sentence is sent.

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
# Words of a reason (`wording.describe`) that carry none of it: "films directed by Werner
# Herzog" is kept by a text that says "Werner Herzog".
_REASON_FILLER = frozenset(
    "a after all an and as before by costumes describe directed edited film films for from in movie movies "
    "music no nominated of on or produced series shot starring that the to users voice were with won written".split()
)
_REASON_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")


def reason_parts(reason: str) -> list[tuple[str, ...]]:
    """What a rewording must keep of a reason, in lower case: every genre and year,
    and one word of every name.

    "drama films directed by Werner Herzog" -> [("drama",), ("werner", "herzog")]: a
    text that says "Herzog's dramas" keeps it, one that only lists titles doesn't.
    """
    parts: list[tuple[str, ...]] = []
    name: list[str] = []
    for word in _REASON_WORD.findall(reason) + [""]:
        if word[:1].isupper():
            name.append(word.lower())
            continue
        if name:
            parts.append(tuple(name))
            name = []
        if word and word.lower() not in _REASON_FILLER:
            parts.append((word.lower(),))
    return parts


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


def reword(llm, user_text: str, reason: str, titles: Sequence[str], keep_reason: bool = False) -> str | None:
    """The LLM's wording of a recommendation, or None if it fails the checks.

    With `keep_reason` the text must still say why (see `acceptable`): a reply that
    explains itself ("Those are all films directed by Fatih Akin, so ...") must not
    come back as a bare list of titles.
    """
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
    return text if acceptable(text, reason, titles, keep_reason) else None


def acceptable(text: str, reason: str, titles: Sequence[str], keep_reason: bool = False) -> bool:
    """Every title present, nothing invented that looks like a fact, one short line;
    with `keep_reason`, also the names, genres and years of the reason (`reason_parts`)."""
    if not text or len(text) > MAX_REPLY_CHARS or "\n" in text or _LEAKS.search(text):
        return False
    low = text.lower()
    if any(t.lower() not in low for t in titles):
        return False
    if keep_reason:
        # Looked for outside the titles: "Star Wars: Episode V" must not stand in for
        # the reason "films from the Star Wars series".
        said = low
        for title in titles:
            said = said.replace(title.lower(), " ")
        if not all(any(word in said for word in part) for part in reason_parts(reason)):
            return False
    # No number beyond the titles' and the reason's own ("thrillers from the 2000s" is
    # the reason "2000s thriller films" in other words).
    rest = low
    for given in list(titles) + [reason]:
        rest = rest.replace(given.lower(), " ")
    for number in re.findall(r"\d+s?\b", reason.lower()):
        rest = re.sub(rf"(?<!\d){re.escape(number)}(?!\d)", " ", rest)
    return not re.search(r"\d", rest)
