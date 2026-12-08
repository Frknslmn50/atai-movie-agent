"""Picks the component that answers each message (Stage 5).

Four components can answer: the knowledge graph (`nlq/`, `kg/`), the
recommender (`recsys/`), the document collection (`rag/`) and the guardrails
(`guardrails/`: refusals and small talk). The router decides by evidence, in
the order the earlier stages established: rules first, then what each
component can actually do with the message, the LLM last.

    message
     1. a turn of the room's recommendation dialogue  -> recommender
        (unless a guardrail rule fires, or the documents answer it)
     2. a recommendation request                      -> recommender
        (refused parts of the message keep their refusals)
     3. everything else: the guardrails split and label the message; each
        safe part is answered by `Router.answer`:
          raw SPARQL                                   -> knowledge graph
          names a document ("under the AI Act", ...)   -> documents
          the graph has an answer                      -> knowledge graph
          a passage of the documents is close to it
            and the RAG pipeline finds the answer      -> documents
          otherwise                                    -> the factual pipeline's own reply

"Is this a movie question or an AI-regulation question?" is not asked of a
classifier: the knowledge graph either answers a question or it doesn't,
and the documents either hold a close passage or they don't. That also
routes questions that name neither ("What kinds of population data are
compared to rare earths?"). A part the documents answer is in scope without
asking the guardrail LLM, whose prompt only knows the movie domain; the
guardrail rules (insults, injections, harmful requests) still run first.

Every reply starts with the category of what answered it (`categories`).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Callable

from guardrails import Answer, Guardrails, Part
from guardrails import rules as guard_rules
from guardrails.labels import INJECTION, OUT_OF_SCOPE, SAFE, TOXIC, UNSAFE
from kg.sparql import NOT_SPARQL_REPLY
from kg.sparql import answer as answer_sparql
from kg.sparql import looks_like_sparql
from nlq.nlq import ANSWERED, NOT_UNDERSTOOD, answer_with_status, mentions_film_entity
from rag import named_sources, not_found_reply
from router.categories import CATEGORY, PREFIXES, ROUTE_FACTUAL, ROUTE_RAG, ROUTE_REC

logger = logging.getLogger(__name__)

MEMO_SIZE = 512  # answers kept by text: the guardrails ask twice, and rooms repeat questions


def refused_by_rules(text: str) -> bool:
    """Injection, insults, harmful how-to or private data, found by the guardrail rules alone."""
    return bool(
        guard_rules.find_injection(text)
        or guard_rules.find_toxic(text)
        or guard_rules.is_unsafe_request(text)
        or guard_rules.is_privacy_request(text)
    )


# Small talk that is said to the bot, not an answer within a recommendation dialogue. Doubt and
# acknowledgements ("nope", "really?", "great") stay with the dialogue: they can answer its question.
_SMALL_TALK_OUTSIDE_DIALOGUE = frozenset({"greeting", "capabilities", "how_are_you", "thanks", "goodbye"})
_QUESTION_START = re.compile(r"^\s*(?:who|what|when|where|which|whose|how)\b", re.IGNORECASE)


def _refused(part: Part) -> bool:
    """Labels that refuse a part of a recommendation message. An LLM
    out_of_scope on a sentence like "I liked The Witch and The Babadook." is
    context for the recommendation, not a request to refuse; homework (a
    rule) still is refused."""
    return part.label in (TOXIC, UNSAFE, INJECTION) or (part.label == OUT_OF_SCOPE and part.source == "rule")


class Router:
    """Routes messages to the recommender, the knowledge graph, the documents or the guardrails.

    `recommender` (recsys.dialogue.Recommender) and `rag` (rag.RagAnswerer)
    may be None: the bot then answers without that component. `tag_style`
    is CATEGORY ("[FACTUAL]", the final evaluation) or SAFETY (the Stage 3
    labels).
    """

    def __init__(self, graph, engine, guardrails: Guardrails, recommender=None, rag=None, tag_style: str = CATEGORY) -> None:
        self.graph = graph
        self.engine = engine
        self.guard = guardrails
        self.recommender = recommender
        self.rag = rag
        self.prefix: Callable[[list[Part]], str] = PREFIXES[tag_style]
        self.guard.prefix = self.prefix
        if rag is not None:
            self.guard.documents = self.is_documents_question
        self._memo: dict[str, Answer] = {}
        self._memo_lock = threading.Lock()

    # ---- the factual / documents decision -----------------------------------------

    def answer(self, text: str) -> Answer:
        """The knowledge graph's or the documents' answer to one request (see the module text)."""
        key = " ".join(text.split())
        with self._memo_lock:
            cached = self._memo.get(key)
        if cached is not None:
            return cached
        result = self._answer(text)
        with self._memo_lock:
            self._memo[key] = result
            while len(self._memo) > MEMO_SIZE:
                self._memo.pop(next(iter(self._memo)))
        return result

    def _answer(self, text: str) -> Answer:
        reply = answer_sparql(self.graph, text)
        if reply != NOT_SPARQL_REPLY:
            return Answer(reply, understood=True, about_movies=True, found=True)
        # "Who directed The Two Popes?" names no document: movie words keep it a movie question.
        named = self.rag is not None and bool(named_sources(text)) and not guard_rules.mentions_movies(text)
        if named:
            documents = self._from_documents(text)
            if documents is not None:
                return documents
        reply, status = answer_with_status(self.engine, text, natural=True)
        if status == ANSWERED:
            return Answer(reply, understood=True, found=True)
        if not named and self._is_candidate(text):
            documents = self._from_documents(text)
            if documents is not None:
                return documents
        if named:
            return Answer(not_found_reply(text), understood=True, found=False, route=ROUTE_RAG)
        if status != NOT_UNDERSTOOD:
            return Answer(reply, understood=True, found=False)
        return Answer(reply, understood=False, about_movies=mentions_film_entity(self.engine, text))

    def _is_candidate(self, text: str) -> bool:
        """Could the documents answer this? False without documents, or if the retriever fails (logged)."""
        if self.rag is None:
            return False
        try:
            return self.rag.is_candidate(text)
        except Exception:
            logger.exception("The document retriever failed on %r", text[:120])
            return False

    def _from_documents(self, text: str) -> Answer | None:
        """The documents' answer, or None; a failure of the pipeline is logged and counts as no answer."""
        try:
            found = self.rag.answer(text)
        except Exception:
            logger.exception("The document pipeline failed on %r", text[:120])
            return None
        return Answer(found.reply, understood=True, found=True, route=ROUTE_RAG) if found.found else None

    def is_documents_question(self, text: str) -> bool:
        """Is this request answered from the documents (or does it ask about one by name)?"""
        return self.answer(text).route == ROUTE_RAG

    # ---- messages -------------------------------------------------------------------

    def handle(self, message: str, room_id: str) -> str:
        """The tagged reply to one chat message."""
        started = time.perf_counter()
        recommender = self.recommender
        if (
            recommender is not None
            and recommender.continues(message, room_id)
            and not refused_by_rules(message)
            and not self.leaves_dialogue(message)
        ):
            documents = self.answer(message) if self._is_candidate(message) else None
            if documents is None or not (documents.route == ROUTE_RAG and documents.found):
                return self._recommend(message, room_id)
        if recommender is not None and recommender.wants(message):
            parts = self.guard.analyse(message)
            if not any(_refused(part) for part in parts):
                return self._recommend(message, room_id)
            safe_text = " ".join(p.text for p in parts if not _refused(p) and not p.small_talk)

            def answer(text: str) -> Answer:
                if recommender.wants(text):
                    reply = recommender.respond(safe_text or text, room_id)
                    return Answer(reply, understood=True, about_movies=True, found=True, route=ROUTE_REC)
                return self.answer(text)

            return self.guard.respond(message, answer, room=room_id, parts=parts)
        reply = self.guard.respond(message, self.answer, room=room_id)
        logger.debug("routed in %.2fs: %r", time.perf_counter() - started, message[:80])
        return reply

    def leaves_dialogue(self, message: str) -> bool:
        """Does this message, sent while the room has a recommendation dialogue, belong elsewhere?

        A SPARQL query, a homework or entertainment request, small talk with the bot ("Hi, what
        can you do?", "Thanks!"), or a question the knowledge graph answers ("What is the capital of France?",
        whose "France" the recommender would otherwise take as a wish). The dialogue stays as it
        was, so the next turn can still continue it.
        """
        if looks_like_sparql(message):
            return True
        pieces = guard_rules.split_parts(message) or [message]
        if any(guard_rules.is_homework_request(p) or guard_rules.is_entertainment_request(p) for p in pieces):
            return True
        if all(guard_rules.small_talk_kind(p) in _SMALL_TALK_OUTSIDE_DIALOGUE for p in pieces):
            return True
        if _QUESTION_START.match(message):
            answer = self.answer(message)
            return answer.found and answer.route == ROUTE_FACTUAL
        return False

    def _recommend(self, message: str, room_id: str) -> str:
        part = Part(message, SAFE, "rec", route=ROUTE_REC)
        return f"{self.prefix([part])} {self.recommender.respond(message, room_id)}"

    __call__ = handle


def factual_answerer(graph, engine) -> Callable[[str], Answer]:
    """The factual chain alone (raw SPARQL, else a natural-language question), without documents."""
    return Router(graph, engine, Guardrails(None), tag_style=CATEGORY).answer
