"""Stage 4: a multi-turn recommendation dialogue per chat room.

A task-oriented dialogue in the sense of the course (forum, 2026-11-18):
slot filling, state tracking and a dialogue policy.

    message --Reader--> what it names + what the user does (act)
            --state-->  liked films, constraints, period, excluded and shown films,
                        the question the bot is waiting for
            --policy--> ask one clarification question | recommend | pivot | relax
            --reply-->  template sentence (or the LLM's wording, checked)

- Liked films: what they share (recsys.recommender.common_features) becomes
  the query, and the bot recommends at once ("Those are all drama films
  directed by Werner Herzog, so you might like ...").
- Preferences only ("Recommend me a drama"): with many matching films the
  bot asks one question first (the period, or a frequent studio/director).
- Feedback: "already watched", "didn't like it" exclude films; "I don't mind"
  closes the question; "even if he didn't win an award" drops that
  constraint; "more" shows the next films. When the user has seen every
  match, the bot suggests the actor who appears in most of those films.
- Nothing matches: the bot says so and offers what meets fewer wishes
  (forum, 2026-11-23).

Films and facts come only from the catalogue. The LLM, when it runs on a
GPU, may reword a recommendation; its text is used only if it names exactly
the films it was given (recsys.phrasing).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from rdflib import URIRef

import recsys
from nlq.entities import normalize
from recsys import wording
from recsys.catalog import PERSON_KINDS, Catalog
from recsys.recommender import (
    KIND_WEIGHT,
    Constraint,
    Query,
    common_features,
    frequent_collaborator,
    matching,
    most_common,
    query_from_features,
    rank_for,
)
from recsys.understanding import Reader, Understood

logger = logging.getLogger(__name__)

ACTIVE_SECONDS = 20 * 60  # a room's dialogue is forgotten after 20 quiet minutes
SHOW = 3  # films per recommendation
ASK_LIMIT = 40  # more matches than this from preferences alone: ask one question first
ACTS = ("yes", "no", "any", "seen", "dislike", "add", "drop", "more", "new", "thanks", "other")
FALLBACK_REPLY = "Sorry, something went wrong on my side. Could you tell me again what you'd like to watch?"

_FACTUAL_START = re.compile(
    r"^\s*(?:who|what|when|where|which|whose|how\s+(?:many|much|old|long)|is|was|were|did|does|has|have)\b", re.I
)
_TOPIC_KINDS = {"genre", "company", "country", "series"} | set(PERSON_KINDS)
_AWARD_WORDS = re.compile(r"\b(?:awards?|oscars?|won|win|winning|nominat\w*|prize)\b", re.I)
_GENRE_WORDS = re.compile(r"\b(?:genre|kind|type)\b", re.I)
_PERIOD_WORDS = re.compile(r"\b(?:year|years|decade|period|old|older|new|newer|recent|era)\b", re.I)


@dataclass
class Pending:
    """The question the bot is waiting for."""

    kind: str  # "period" | "suggest" | "open"
    constraint: Constraint | None = None
    replaces: Constraint | None = None  # pivot: the suggested person replaces this one


@dataclass
class State:
    """One room's recommendation dialogue."""

    query: Query = field(default_factory=Query)
    seeds: list[URIRef] = field(default_factory=list)
    excluded: set[URIRef] = field(default_factory=set)
    shown: list[URIRef] = field(default_factory=list)
    last: list[URIRef] = field(default_factory=list)  # the films of the latest reply
    pending: Pending | None = None
    questions: int = 0
    from_seeds: bool = False
    updated: float = 0.0
    suggested: list[Constraint] = field(default_factory=list)  # people already offered as another way in


class Recommender:
    """Holds every room's dialogue and answers recommendation turns.

    `llm` is optional: anything with `score_labels(messages, labels)`,
    `generate(messages, max_tokens)` and `on_gpu` (llm.LlamaCppLabelScorer).
    It labels what the user does when the rules say nothing, and rewords
    recommendations when it runs on a GPU.
    """

    def __init__(
        self,
        catalog: Catalog,
        reader: Reader | None = None,
        llm=None,
        clock: Callable[[], float] = time.time,
        llm_replies: bool | None = None,
    ) -> None:
        self.catalog = catalog
        self.reader = reader or Reader(catalog)
        self.llm = llm
        self.clock = clock
        self.rooms: dict[str, State] = {}
        self.llm_replies = bool(llm is not None and getattr(llm, "on_gpu", False)) if llm_replies is None else llm_replies

    # ---- routing ------------------------------------------------------------------

    def wants(self, text: str) -> bool:
        """Does this message ask for movie recommendations?"""
        if recsys.is_recommendation_request(text):
            return True
        u = self.reader.read(text)
        return u.asks and not recsys.mentions_other_media(text) and (
            bool(u.films) or u.has_preferences() or u.likes or len(text.split()) <= 6
        )

    def is_active(self, room: str) -> bool:
        state = self.rooms.get(room)
        return state is not None and self.clock() - state.updated < ACTIVE_SECONDS

    def continues(self, text: str, room: str) -> bool:
        """Is this message a turn of the room's ongoing recommendation dialogue?

        A factual question in between ("Who directed Fitzcarraldo?") is not:
        it goes to the factual pipeline and the dialogue stays as it was.
        """
        if not self.is_active(room):
            return False
        u = self.reader.read(text)
        if _FACTUAL_START.match(text) and not (u.asks or u.likes or u.act or u.period or u.constraints):
            return False
        return True

    # ---- answering ----------------------------------------------------------------

    def respond(self, text: str, room: str = "-") -> str:
        """The bot's reply to one turn; never raises."""
        started = time.perf_counter()
        try:
            reply, act = self._respond(text, room)
        except Exception:
            logger.exception("Recommender failed on %r", text[:200])
            return FALLBACK_REPLY
        state = self.rooms.get(room)
        logger.info(
            "rec room %s %.2fs act=%s query=[%s] shown=%d %r",
            room[:8], time.perf_counter() - started, act,
            wording.describe(state.query) if state else "-", len(state.shown) if state else 0, text[:120],
        )
        return reply

    def _respond(self, text: str, room: str) -> tuple[str, str]:
        u = self.reader.read(text)
        state = self.rooms.get(room) if self.is_active(room) else None
        act = self._act(u, state, text)
        if state is None or act == "new":
            state = State()
            self.rooms[room] = state
            act = "new"
        state.updated = self.clock()
        state.last = []
        state.excluded.update(u.negative_films)
        self._last_user_text = text
        handler = getattr(self, f"_on_{act}")
        reply = handler(state, u, text)
        notes = ([wording.unknown_names(u.unknown)] if u.unknown else []) + (
            [wording.LENGTH_NOTE] if "length" in u.unsupported else []
        )
        if notes:
            reply = " ".join(notes + [reply.removeprefix("Sure! ")])
        return reply, act

    def _act(self, u: Understood, state: State | None, text: str) -> str:
        if state is None:
            return "new"
        if u.act is not None:
            return u.act
        if u.films and (u.likes or u.asks):
            return "new"
        topic = any(c.kind in _TOPIC_KINDS for c in u.constraints)
        if u.asks and topic and state.pending is None:
            return "new"  # "Recommend me a comedy instead": a new request
        if u.has_preferences() or u.negative_films:
            return "add"
        if u.asks:
            return "more"
        return self._llm_act(text, state)

    def _llm_act(self, text: str, state: State) -> str:
        if self.llm is None:
            return "other"
        from recsys.phrasing import classify_act  # only needed with a model

        act = classify_act(self.llm, text, self._last_bot_message(state))
        return act if act in ACTS and act not in ("add", "new") else "other"

    # ---- one handler per act ------------------------------------------------------------

    def _on_new(self, state: State, u: Understood, text: str) -> str:
        state.excluded.update(u.films)
        if u.act == "seen" and u.has_preferences():
            # "Recommend a Christopher Nolan film. I've already seen Inception
            # and Interstellar.": those films are to be left out, not liked.
            self._apply(state, u, with_films=False)
            return self._recommend_or_ask(state, "first")
        state.seeds = list(u.films)
        if u.films:
            features = common_features(self.catalog, u.films, state.excluded)
            state.query = query_from_features(self.catalog, features)
            state.from_seeds = True
            if not features:
                return self._similar_to_seeds(state)
        self._apply(state, u)
        if state.query.is_empty():
            state.pending = Pending("open")
            state.questions += 1
            return wording.OPEN_QUESTION
        return self._recommend_or_ask(state, "first")

    def _on_add(self, state: State, u: Understood, text: str) -> str:
        state.pending = None
        self._apply(state, u)
        return self._recommend_or_ask(state, "after_feedback" if state.shown else "first")

    def _on_yes(self, state: State, u: Understood, text: str) -> str:
        pending, state.pending = state.pending, None
        self._apply(state, u)
        if pending is not None and pending.kind == "suggest" and pending.constraint is not None:
            if pending.replaces is not None:
                state.query.constraints = [c for c in state.query.constraints if c != pending.replaces]
            state.query.constraints.append(pending.constraint)
            return self._recommend(state, "after_feedback")
        if pending is not None and pending.kind == "open":
            state.pending = pending
            return wording.OPEN_QUESTION
        if pending is None and state.shown and not u.has_preferences():
            return wording.CLOSING
        return self._recommend(state, "first" if not state.shown else "after_feedback")

    def _on_no(self, state: State, u: Understood, text: str) -> str:
        pending, state.pending = state.pending, None
        self._apply(state, u)
        if pending is not None and pending.kind == "suggest" and pending.constraint is not None:
            if pending.replaces is None:
                state.query.negatives.append(pending.constraint)
            return self._recommend(state, "after_feedback")
        if pending is None and state.shown and not u.has_preferences():
            state.excluded.update(state.shown)
        return self._recommend(state, "after_feedback")

    def _on_any(self, state: State, u: Understood, text: str) -> str:
        pending, state.pending = state.pending, None
        self._apply(state, u)
        if state.query.is_empty() and not state.from_seeds:
            # "I don't mind" to "what are you in the mood for?": nothing to go on yet.
            state.pending = pending or Pending("open")
            return wording.OPEN_QUESTION
        return self._recommend(state, "first" if not state.shown else "after_feedback")

    def _on_seen(self, state: State, u: Understood, text: str) -> str:
        """The films are left out. "I already watched all of them" (no film
        named) also asks for another way in: the bot names the actor most of
        those films share and asks about them, as in the course's dialogues
        (Evaluation 4: "Most of those Douglas Sirk movies star Rock Hudson. Do
        you like this actor?"). Without such an actor the next films follow."""
        state.pending = None
        all_of_them = not u.films and bool(state.shown)
        state.excluded.update(u.films or state.shown[-SHOW:])
        self._apply(state, u, with_films=False)
        if all_of_them and not u.has_preferences():
            pivot = self._pivot(state)
            if pivot:
                return pivot
        return self._recommend(state, "after_feedback")

    def _on_dislike(self, state: State, u: Understood, text: str) -> str:
        state.pending = None
        state.excluded.update(u.films or state.shown[-SHOW:])
        self._apply(state, u, with_films=False)
        return self._recommend(state, "after_feedback")

    def _on_drop(self, state: State, u: Understood, text: str) -> str:
        state.pending = None
        dropped = self._dropped(state, u, text)
        if dropped == "period":
            state.query.period = None
        elif dropped is not None:
            state.query.constraints = [c for c in state.query.constraints if c != dropped]
        self._apply(state, u, with_films=False)
        return self._recommend(state, "after_feedback")

    def _on_thanks(self, state: State, u: Understood, text: str) -> str:
        """Gratitude: close the dialogue, or repeat the open question politely."""
        if u.has_preferences():
            return self._on_add(state, u, text)
        if state.pending is not None:
            return "You're welcome! " + self._on_other(state, u, text).removeprefix("Sure! ")
        if state.shown:
            return wording.CLOSING
        return "You're welcome! " + wording.UNSURE

    def _on_more(self, state: State, u: Understood, text: str) -> str:
        state.pending = None
        if state.from_seeds and any(c.kind in PERSON_KINDS for c in u.constraints):
            # "I'd be interested in other movies Danny Glicker worked on": the
            # wish is now said outright, so what was only inferred from the
            # liked films (their decade, an award) no longer narrows it.
            state.query = Query([], list(state.query.negatives), None)
        self._apply(state, u, with_films=False)
        return self._recommend(state, "more")

    def _on_other(self, state: State, u: Understood, text: str) -> str:
        if state.pending is not None and state.pending.kind == "period":
            return wording.PERIOD_QUESTION
        if state.pending is not None and state.pending.kind == "suggest" and state.pending.constraint is not None:
            return wording.suggestion_question(state.pending.constraint)
        if state.query.is_empty():
            return wording.OPEN_QUESTION
        return wording.UNSURE

    # ---- state updates ------------------------------------------------------------------

    def _apply(self, state: State, u: Understood, with_films: bool = True) -> None:
        """Add what the message asks for.

        A genre, country, language or studio named now replaces the one asked
        for earlier ("I would prefer dramas"); several named in one message
        all hold ("a funny animated movie"). People add up.
        """
        query = state.query
        replaced = {c.kind for c in u.constraints} & {"genre", "country", "language", "company"}
        query.constraints = [x for x in query.constraints if x.kind not in replaced]
        for c in u.constraints:
            if all((x.kind, x.values) != (c.kind, c.values) for x in query.constraints):
                query.constraints.append(c)
            query.negatives = [x for x in query.negatives if (x.kind, x.values) != (c.kind, c.values)]
        for c in u.negatives:
            query.constraints = [x for x in query.constraints if (x.kind, x.values) != (c.kind, c.values)]
            if all((x.kind, x.values) != (c.kind, c.values) for x in query.negatives):
                query.negatives.append(c)
        if u.period is not None:
            query.period = u.period
        if with_films and u.films and state.from_seeds:
            state.excluded.update(u.films)

    def _dropped(self, state: State, u: Understood, text: str):
        """Which wish "even if ..." / "doesn't have to ..." gives up."""
        constraints = state.query.constraints
        if _AWARD_WORDS.search(text):
            awards = [c for c in constraints if c.kind == "award"]
            if awards:
                return awards[0]
        if _GENRE_WORDS.search(text) or any(c.kind == "genre" for c in u.constraints):
            genres = [c for c in constraints if c.kind == "genre"]
            if genres:
                return genres[0]
        if state.query.period is not None and (_PERIOD_WORDS.search(text) or u.period):
            return "period"
        if _AWARD_WORDS.search(text):
            return None  # "even if he didn't win an award" when no award was asked for: nothing to drop
        # No word says which: the least telling wish that isn't a person (the
        # person is usually what the user still wants: "the movies he worked on").
        others = [c for c in constraints if c.kind not in PERSON_KINDS]
        if not others:
            return None
        return min(others, key=lambda c: KIND_WEIGHT.get(c.kind, 0.3))

    # ---- policy -----------------------------------------------------------------------

    def _recommend_or_ask(self, state: State, turn: str) -> str:
        candidates = matching(self.catalog, state.query, state.excluded)
        if not state.from_seeds and state.questions == 0 and len(candidates) > ASK_LIMIT:
            question = self._question(state, candidates)
            if question:
                return question
        return self._recommend(state, turn)

    def _question(self, state: State, candidates: set[URIRef]) -> str | None:
        if state.query.period is None:
            state.pending = Pending("period")
            state.questions += 1
            return wording.PERIOD_QUESTION
        top = rank_for(self.catalog, state.query, candidates)[:40]
        suggestion = most_common(self.catalog, top, ("company", "director", "cast"), skip=state.query.constraints)
        if suggestion is None:
            return None
        state.pending = Pending("suggest", suggestion)
        state.questions += 1
        return wording.suggestion_question(suggestion)

    def _recommend(self, state: State, turn: str) -> str:
        query = state.query
        candidates = matching(self.catalog, query, state.excluded)
        ranked = rank_for(self.catalog, query, candidates)
        if turn == "more":
            ranked = [f for f in ranked if f not in state.shown]
            if not ranked and candidates:
                return wording.NOTHING_MORE.format(wording.describe(query))
        if not ranked:
            # Everything matching is seen: offer another way in. Nothing
            # matching at all: say so and relax the wishes instead.
            pivot = self._pivot(state) if matching(self.catalog, query) else None
            if pivot:
                return pivot
            relaxed = self._relax(state)
            if relaxed is None:
                return wording.no_match(query, None, [])
            picks = rank_for(self.catalog, relaxed, matching(self.catalog, relaxed, state.excluded))[:SHOW]
            self._show(state, picks)
            return wording.no_match(query, relaxed, self._titles(picks))
        picks = ranked[:SHOW]
        self._show(state, picks)
        titles = self._titles(picks)
        template = wording.recommendation(titles, query, state.from_seeds, turn)
        if self.llm_replies and turn != "more":
            from recsys.phrasing import reword

            # The template gives the reason except after feedback ("Then you might like ...").
            reworded = reword(
                self.llm, self._last_user_text, wording.describe(query), titles, keep_reason=turn != "after_feedback"
            )
            if reworded:
                return reworded
        return template

    def _pivot(self, state: State) -> str | None:
        """Another way in: the actor who appears most in the films of the person
        asked for (or, without a person, in the films shown so far). Only if
        that actor has films the user hasn't seen, and once per actor."""
        query = state.query
        person = next((c for c in query.constraints if c.kind in PERSON_KINDS), None)
        if person is not None:
            base = matching(self.catalog, Query([person], period=query.period))
            found = frequent_collaborator(self.catalog, base, "cast", skip=person.values)
        else:
            found = frequent_collaborator(self.catalog, state.shown, "cast")
        if found is None:
            return None
        value, count = found
        actor = Constraint("cast", frozenset([value]), self.catalog.label(value))
        if actor in query.constraints or actor in state.suggested:
            return None
        rest = [c for c in query.constraints if c != person]
        if not matching(self.catalog, Query(rest + [actor], list(query.negatives), query.period), state.excluded):
            return None
        state.suggested.append(actor)
        state.pending = Pending("suggest", actor, replaces=person)
        return wording.pivot_question(person.label if person is not None else None, actor.label, count)

    def _relax(self, state: State) -> Query | None:
        """The query without its least telling wish (or the period, or the negatives) that has matches."""
        query = state.query
        options: list[Query] = []
        for c in sorted(query.constraints, key=lambda c: (c.kind in PERSON_KINDS, KIND_WEIGHT.get(c.kind, 0.3))):
            options.append(Query([x for x in query.constraints if x != c], list(query.negatives), query.period))
        if query.period is not None:
            options.append(Query(list(query.constraints), list(query.negatives), None))
        if query.negatives:
            options.append(Query(list(query.constraints), [], query.period))
        for option in options:
            if not option.is_empty() and matching(self.catalog, option, state.excluded):
                return option
        return None

    def _similar_to_seeds(self, state: State) -> str:
        """The liked films share nothing telling: recommend films that share the most with them."""
        scores: dict[URIRef, float] = {}
        n_films = len(self.catalog)
        for seed in state.seeds:
            for feature in self.catalog.features[seed]:
                if self.catalog.df(feature) > 0.25 * n_films:
                    continue
                weight = KIND_WEIGHT.get(feature[0], 0.3) * self.catalog.idf(feature)
                for film in self.catalog.films_with(feature):
                    if film not in state.excluded:
                        scores[film] = scores.get(film, 0.0) + weight
        best = sorted(scores, key=lambda f: (-scores[f], -self.catalog.films[f].score))[:SHOW]
        if not best:
            return wording.OPEN_QUESTION
        self._show(state, best)
        return f"Those films don't have much in common, but you might like {wording.join(self._titles(best))}."

    # ---- helpers ------------------------------------------------------------------------

    def _show(self, state: State, films: list[URIRef]) -> None:
        state.last = list(films)
        for film in films:
            if film not in state.shown:
                state.shown.append(film)

    def _titles(self, films: list[URIRef]) -> list[str]:
        """Labels, with the year when several films share the title."""
        titles = []
        for film in films:
            label = self.catalog.films[film].label
            year = self.catalog.films[film].year
            if year and len(self.reader.titles.get(normalize(label), [])) > 1:
                label = f"{label} ({year})"
            titles.append(label)
        return titles

    _last_user_text = ""

    def _last_bot_message(self, state: State) -> str:
        if state.pending is not None and state.pending.kind == "period":
            return wording.PERIOD_QUESTION
        if state.pending is not None and state.pending.constraint is not None:
            return wording.suggestion_question(state.pending.constraint)
        if state.shown:
            return "You might like " + wording.join(self._titles(state.shown[-SHOW:])) + "."
        return ""
