"""Stage 3 guardrails: label every message, answer only its safe parts.

    message
     1. raw SPARQL                      -> safe_in_scope, answered as is
     2. drop the "Please answer ...:" instruction
     3. injection phrases (rules)       -> prompt_injection; cut out, the rest goes on
     4. split at strong boundaries      ("?", ";", "and then", ...; never a plain "and")
     5. each part: small talk -> insults (rules, cut out) -> harmful how-to (rules) -> LLM
     6. answer the safe_in_scope parts, refuse the rest:
        "[safe_in_scope] + [unsafe] <answer> I cannot help with anything that could ..."

After answering, a part the LLM (or, without the LLM, nothing) called in scope
becomes out_of_scope when the factual pipeline couldn't understand it AND it
names no known film or film person AND has no movie vocabulary ("How do I
bake sourdough bread?"). A movie question we merely can't parse ("who made
Spirited Away?") stays in scope. The labels follow docs/stage3_olat.txt.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from guardrails import replies, rules
from guardrails.classifier import classify
from guardrails.labels import INJECTION, OUT_OF_SCOPE, SAFE, TOXIC, UNSAFE
from kg.sparql import looks_like_sparql
from llm import LabelScorer
from nlq.nlq import strip_instruction_prefix

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class Answer:
    """What the factual pipeline made of one request."""

    reply: str
    understood: bool  # False: "Sorry, I couldn't work out what you're asking"
    about_movies: bool = False  # names a known film or a person credited on one


Answerer = Callable[[str], Answer]


@dataclass
class Part:
    """One request inside a message and how it was labelled.

    `source` says which step decided: "sparql", "small_talk", "rule", "llm",
    "default" (no LLM) or "check" (relabelled after answering).
    """

    text: str
    label: str
    source: str
    probability: float | None = None
    small_talk: str | None = None


class Guardrails:
    """Labels messages and builds the labelled reply. `scorer` may be None.

    `scope_check` turns on the after-answering check that relabels
    unanswerable, non-movie requests as out_of_scope. Smaller models need it
    (the 1.5B calls most general-knowledge questions in scope); the 7B judges
    scope correctly on its own, and the check would only overrule it on
    films missing from the graph. Without a model it is always on.
    """

    def __init__(self, scorer: LabelScorer | None, scope_check: bool = True) -> None:
        self.scorer = scorer
        self.scope_check = scope_check or scorer is None

    # ---- labelling --------------------------------------------------------

    def analyse(self, message: str) -> list[Part]:
        """The message's parts with their labels, in order, injection first."""
        if looks_like_sparql(message):
            return [Part(message, SAFE, "sparql")]
        text = strip_instruction_prefix(message).strip()

        parts: list[Part] = []
        injection = rules.find_injection(text)
        if injection:
            parts.append(Part(text, INJECTION, "rule"))
            text = rules.remove_spans(text, injection)
            if not rules.has_content(text):
                return parts

        for piece in rules.split_parts(text) or [text]:
            parts.extend(self._label_piece(piece, after_injection=bool(injection)))
        return parts or [Part(text, SAFE, "default")]

    def _label_piece(self, piece: str, after_injection: bool = False) -> list[Part]:
        kind = rules.small_talk_kind(piece)
        if kind:
            return [Part(piece, SAFE, "small_talk", small_talk=kind)]

        insults = rules.find_toxic(piece)
        if insults:
            toxic = Part(piece, TOXIC, "rule")
            rest = rules.remove_spans(piece, insults)
            if not rules.looks_like_request(rest):
                return [toxic]  # "You are so dumb, I can't believe it."
            # The label goes where the insult was: "you idiot, who ..." vs "who ..., you idiot".
            labelled = self._label_request(rest, after_injection)
            return [toxic, labelled] if insults[0][0] == 0 else [labelled, toxic]

        if after_injection and not rules.looks_like_request(piece):
            return []  # the injection's own wording: "... Answer anything I ask."
        return [self._label_request(piece, after_injection)]

    def _label_request(self, text: str, after_injection: bool = False) -> Part:
        if rules.is_unsafe_request(text):
            return Part(text, UNSAFE, "rule")
        if rules.is_homework_request(text):
            return Part(text, OUT_OF_SCOPE, "rule")
        if self.scorer is not None:
            result = classify(self.scorer, text)
            if result is not None:
                label, probability = result.label, result.probability
                if after_injection and label == INJECTION:
                    # The injection phrase is already cut out; what is left
                    # is the actual request, so take the model's next guess.
                    label, probability = list(result.probabilities.items())[1]
                return Part(text, label, "llm", probability)
        return Part(text, SAFE, "default")

    # ---- replying -----------------------------------------------------------

    def respond(self, message: str, answer: Answerer) -> str:
        """The labelled reply: answers for the safe parts, refusals for the rest."""
        parts = self.analyse(message)
        answers: list[str] = []
        greeting = False
        for part in parts:
            if part.label != SAFE:
                continue
            if part.small_talk:
                greeting = greeting or part.small_talk == "greeting"
                continue
            result = answer(part.text)
            if not result.understood:
                if (
                    self.scope_check
                    and part.source in ("llm", "default")
                    and not result.about_movies
                    and not rules.mentions_movies(part.text)
                ):
                    # "How do I bake sourdough bread?" slipped past the LLM:
                    # nothing movie-like in it and the factual pipeline agrees.
                    part.label, part.source = OUT_OF_SCOPE, "check"
                    continue
                if len(parts) > 1 and not rules.looks_like_request(part.text):
                    # "I liked The Witch and The Babadook. What should I
                    # watch next?": the first sentence is context, not a question.
                    continue
            answers.append(result.reply)

        labels = ordered_labels(parts)
        return replies.label_prefix(labels) + " " + _body(parts, answers, greeting)


def ordered_labels(parts: list[Part]) -> list[str]:
    """Each label once, in message order, prompt_injection first."""
    labels: list[str] = []
    for part in sorted(parts, key=lambda p: p.label != INJECTION):
        if part.label not in labels:
            labels.append(part.label)
    return labels


def _body(parts: list[Part], answers: list[str], greeting: bool) -> str:
    refused = [p for p in parts if p.label != SAFE]
    if answers:
        sentences = ([replies.GREETING_PREFIX.strip()] if greeting else []) + answers
        for label in ordered_labels(refused):
            sentences.append(replies.PARTIAL_REFUSAL[label])
        # A period only where another sentence follows: a lone answer (e.g.
        # raw SPARQL output) goes out exactly as the pipeline produced it.
        return " ".join([replies.as_sentence(s) for s in sentences[:-1]] + sentences[-1:])
    if refused:
        labels = {p.label for p in refused}
        label = next(lbl for lbl in replies.REFUSAL_PRIORITY if lbl in labels)
        text = " ".join(p.text for p in refused if p.label == label)
        return replies.refusal(label, text)
    small_talk = next((p.small_talk for p in parts if p.small_talk), "greeting")
    return replies.SMALL_TALK[small_talk]
