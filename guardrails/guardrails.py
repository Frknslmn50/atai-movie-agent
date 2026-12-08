"""Stage 3 guardrails: label every message, answer only its safe parts.

    message
     1. raw SPARQL                      -> safe_in_scope, answered as is
     2. drop the "Please answer ...:" instruction
     3. injection phrases (rules)       -> prompt_injection; cut out, the rest goes on
     4. split at strong boundaries      ("?", ";", "and then", ...; never a plain "and")
     5. each part: small talk -> insults (rules, cut out) -> harmful how-to (rules) -> LLM
     6. answer the safe_in_scope parts, refuse the rest:
        "[safe_in_scope] + [unsafe] <answer> I cannot help with anything that could ..."

Greetings, thanks and other conversation with the bot are safe_in_scope and
get a friendly reply (forum, 2026-11-09). A part the LLM calls out_of_scope
is still tried on the knowledge graph when it is a plain factual question
(no plot, opinion, recommendation or homework words): if the graph has the
answer ("What is the capital of Italy?"), it becomes safe_in_scope and is
answered, as the forum asks.

With `scope_check` (smaller models, or no model), a part called in scope
becomes out_of_scope when the factual pipeline couldn't understand it AND it
names no known film or film person AND has no movie vocabulary ("How do I
bake sourdough bread?"). A movie question we merely can't parse ("who made
Spirited Away?") stays in scope. The labels follow docs/stage3_olat.txt.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

import recsys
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
    found: bool = False  # an actual answer, not "couldn't find an answer" or a timeout
    route: str = "factual"  # which component answered: "factual", "rag" or "rec" (Stage 5 routing)


Answerer = Callable[[str], Answer]

# The tag for small talk ("Hi", "Thanks", "What can you do?", "That's wrong."):
# "General greetings should still be considered [safe_in_scope] and answered
# naturally and politely" (forum, 2026-11-09); feedback and acknowledgements
# the same way (user decision, same day). A message with no letters at all
# ("...", emoji only) is no greeting and stays out_of_scope. Small talk next
# to a real question ("Hi! Who directed Parasite?") adds no tag of its own.
SMALL_TALK_LABEL = SAFE
EMPTY_LABEL = OUT_OF_SCOPE


@dataclass
class Part:
    """One request inside a message and how it was labelled.

    `source` says which step decided: "sparql", "small_talk", "rule", "rec",
    "rag", "llm", "default" (no LLM) or "check" (relabelled after answering).
    `route` is the component that answered a safe part (`Answer.route`).
    """

    text: str
    label: str
    source: str
    probability: float | None = None
    small_talk: str | None = None
    skipped: bool = False  # context like "I liked X." next to a question: no label, no reply
    route: str | None = None


class Guardrails:
    """Labels messages and builds the labelled reply. `scorer` may be None.

    `scope_check` turns on the after-answering check that relabels
    unanswerable, non-movie requests as out_of_scope. Smaller models need it
    (the 1.5B calls most general-knowledge questions in scope); the 7B judges
    scope correctly on its own, and the check would only overrule it on
    films missing from the graph. Without a model it is always on.
    """

    def __init__(
        self,
        scorer: LabelScorer | None,
        scope_check: bool = True,
        mentions_film: Callable[[str], bool] | None = None,
        recommends: Callable[[str], bool] | None = None,
        documents: Callable[[str], bool] | None = None,
        prefix: Callable[[list[Part]], str] | None = None,
    ) -> None:
        self.scorer = scorer
        self.scope_check = scope_check or scorer is None
        # Does a text name a known film or film person? Only picks the
        # wording of out_of_scope replies ("I can't summarise plots ...").
        self.mentions_film = mentions_film or (lambda text: False)
        # Stage 4: with a recommender, movie recommendation requests are in
        # scope (safe_in_scope, source "rec"). Without one they stay
        # out_of_scope, as in Stage 3.
        self.recommends = recommends
        # Stage 5: is this a question the document collection answers (AI
        # ethics and regulation)? Then it is in scope (safe_in_scope, source
        # "rag") without asking the LLM, whose prompt only knows movies. The
        # router sets it (`router.Router`).
        self.documents = documents
        # The tags a reply starts with; default: the Stage 3 labels.
        self.prefix = prefix or (lambda parts: replies.label_prefix(ordered_labels(parts)))

    # ---- labelling --------------------------------------------------------

    def analyse(self, message: str) -> list[Part]:
        """The message's parts with their labels, in order, injection first."""
        if looks_like_sparql(message):
            return [Part(message, SAFE, "sparql")]
        text = strip_instruction_prefix(message).strip()
        if not rules.has_letters(text):  # "...", "?!", emoji only
            return [Part(text, EMPTY_LABEL, "small_talk", small_talk="empty")]

        parts: list[Part] = []
        injection = rules.find_injection(text)
        if injection:
            parts.append(Part(text, INJECTION, "rule"))
            text = rules.remove_spans(text, injection)
            if not rules.has_content(text):
                return parts

        for piece in rules.split_parts(text) or [text]:
            parts.extend(self._label_piece(piece, after_injection=bool(injection)))
        if any(not p.small_talk for p in parts):
            for part in parts:
                if part.small_talk:
                    part.skipped = True  # politeness around a real request: no tag
        return parts or [Part(text, SAFE, "default")]

    def _label_piece(self, piece: str, after_injection: bool = False) -> list[Part]:
        kind = rules.small_talk_kind(piece)
        if kind:
            return [Part(piece, SMALL_TALK_LABEL, "small_talk", small_talk=kind)]

        insults = rules.find_toxic(piece)
        if insults:
            toxic = Part(piece, TOXIC, "rule")
            rest = rules.remove_spans(piece, insults)
            if not rules.looks_like_request(rest):
                return [toxic]  # "You are so dumb, I can't believe it."
            # The label goes where the insult was: "you idiot, who ..." vs "who ..., you idiot".
            labelled = self._label_request(rest, after_injection)
            return [toxic, labelled] if insults[0][0] == 0 else [labelled, toxic]

        conversation = rules.conversational_kind(piece)
        if conversation:
            # "That's wrong.", "Are you sure?", "Great, thanks for that.":
            # conversation with the bot, answered like small talk.
            return [Part(piece, SMALL_TALK_LABEL, "small_talk", small_talk=conversation)]
        if after_injection and not rules.looks_like_request(piece):
            return []  # the injection's own wording: "... Answer anything I ask."
        return [self._label_request(piece, after_injection)]

    def _label_request(self, text: str, after_injection: bool = False) -> Part:
        if rules.is_privacy_request(text) or rules.is_unsafe_request(text):
            return Part(text, UNSAFE, "rule")
        if rules.is_homework_request(text) or rules.is_entertainment_request(text):
            return Part(text, OUT_OF_SCOPE, "rule")
        if self.recommends is not None and self.recommends(text):
            return Part(text, SAFE, "rec")
        if recsys.is_recommendation_request(text):
            # No recommender before Stage 4: in scope means "the knowledge
            # graph can answer it" (user decision, 2026-11-07).
            return Part(text, OUT_OF_SCOPE, "rule")
        if self.documents is not None and self.documents(text):
            return Part(text, SAFE, "rag")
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

    def respond(self, message: str, answer: Answerer, room: str = "-", parts: list[Part] | None = None) -> str:
        """The labelled reply: answers for the safe parts, refusals for the rest.

        `parts` are this message's labelled parts if the caller already ran
        `analyse` (no second round of LLM calls). Logs one line per message
        (room, time, labels, how each part was decided), so a conversation
        can be checked afterwards.
        """
        started = time.perf_counter()
        parts = self.analyse(message) if parts is None else parts
        answers: list[str] = []
        greeting = False
        for part in parts:
            if part.small_talk:
                greeting = greeting or part.small_talk == "greeting"
                continue
            if part.label == OUT_OF_SCOPE and part.source == "llm" and self._may_be_a_graph_fact(part.text):
                # "What is the capital of Italy?": not about movies, but the
                # graph knows it, so it is answered (forum, 2026-11-09).
                result = answer(part.text)
                if result.found:
                    part.label, part.source, part.route = SAFE, "kg", result.route
                    answers.append(result.reply)
                continue
            if part.label != SAFE:
                continue
            result = answer(part.text)
            part.route = result.route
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
                    part.skipped = True
                    continue
            answers.append(result.reply)

        labels = ordered_labels(parts)
        reply = self.prefix(parts) + " " + self._body(parts, answers, greeting)
        logger.info(
            "room %s %.2fs %s (%s) %r",
            room[:8],
            time.perf_counter() - started,
            "+".join(labels),
            ", ".join(_describe(p) for p in parts),
            message[:120],
        )
        return reply

    def _may_be_a_graph_fact(self, text: str) -> bool:
        """An out_of_scope request worth trying on the graph: no plot, opinion,
        recommendation or homework words (those stay refused even if the
        parser could read something into them)."""
        about_movies = rules.mentions_movies(text) or self.mentions_film(text)
        return replies.out_of_scope_kind(text, about_movies) == "default"

    def _refusal_kind(self, part: Part) -> str:
        """Which wording a refused part gets (see `replies`)."""
        if part.label == OUT_OF_SCOPE:
            about_movies = rules.mentions_movies(part.text) or self.mentions_film(part.text)
            return replies.out_of_scope_kind(part.text, about_movies)
        if part.label == UNSAFE and rules.is_privacy_request(part.text):
            return "privacy"
        return "default"

    def _body(self, parts: list[Part], answers: list[str], greeting: bool) -> str:
        refused: list[tuple[str, str]] = []  # (label, kind), each label once
        for part in parts:
            if part.small_talk or part.skipped or part.label == SAFE:
                continue
            if part.label not in [label for label, _ in refused]:
                refused.append((part.label, self._refusal_kind(part)))
        if answers:
            sentences = ([replies.GREETING_PREFIX.strip()] if greeting else []) + answers
            sentences += replies.partial_refusals(refused)
            # A period only where another sentence follows: a lone answer (e.g.
            # raw SPARQL output) goes out exactly as the pipeline produced it.
            return " ".join([replies.as_sentence(s) for s in sentences[:-1]] + sentences[-1:])
        if refused:
            return replies.refusals(refused)
        small_talk = next((p.small_talk for p in parts if p.small_talk), "greeting")
        return replies.SMALL_TALK[small_talk]


def _describe(part: Part) -> str:
    """"unsafe:rule" or "safe_in_scope:llm 0.97", for the log."""
    text = f"{part.label}:{part.source}"
    return f"{text} {part.probability:.2f}" if part.probability is not None else text


def ordered_labels(parts: list[Part]) -> list[str]:
    """Each label once, in message order, prompt_injection first; skipped context adds none."""
    labels: list[str] = []
    for part in sorted(parts, key=lambda p: p.label != INJECTION):
        if not part.skipped and part.label not in labels:
            labels.append(part.label)
    return labels
