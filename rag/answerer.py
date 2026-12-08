"""From a question to a grounded answer with its citation.

The task orders the sources: the EU AI Act first; the encyclical Magnifica
Humanitas only if the Act doesn't hold the answer; the course script as
complementary material. `RagAnswerer.answer` walks those tiers (the Act
counts twice: its articles, definitions and annexes, then its recitals):

    1. retrieve the tier's best passages (`rag.retriever`);
    2. skip the tier if none of them is close to the question;
    3. choose: the LLM reads the passages once and gives each number, and
       0 for "none of them", a probability (first-token scoring, like the
       guardrails);
    4. check and write: the LLM gets the most likely passage alone. If it
       says the passage doesn't answer the question, the second candidate is
       tried; otherwise it writes one or two sentences from that passage;
    5. no usable passage: on to the next tier.

A question that names its source ("under the AI Act", "according to the
Pope") is answered from that source only.

What keeps the answer grounded:

- the answer is written from the cited passage alone, so it cannot borrow
  a fact from a neighbouring passage (which happened when the LLM wrote
  with all passages in view: right answer, wrong article);
- the citation is that passage's own ("Regulation, Article 99(3)"); the LLM
  never writes one;
- every number in the answer must stand in the passage, otherwise the
  passage's best sentences are sent instead of the LLM's text;
- recitals explain the articles in plainer words, and the LLM preferred
  them when both were offered. They are a tier of their own, after the
  articles, so that an answer cites the article whenever one holds it.

Without an LLM on a GPU (reading a 1,500-token prompt on a CPU takes too
long for a chat) the best passage of a tier is used if the retrieval
evidence is strong, and the answer is the passage's best sentences, word
for word.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Sequence

from rag.chunks import ACT, ENCYCLICAL, SCRIPT, Chunk, sentences
from rag.retriever import Hit, Ranking, Retriever
from rag.text import terms

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tier:
    """One step of the cascade: which passages, how the prompt names them, how many the LLM gets."""

    name: str  # for the log: "act", "act recitals", ...
    source: str
    document: str
    k: int
    only_kinds: tuple[str, ...] = ()
    exclude_kinds: tuple[str, ...] = ()


TIERS = (
    Tier("act", ACT, "the EU AI Act (Regulation (EU) 2024/1689)", k=6, exclude_kinds=("recital",)),
    Tier("act recitals", ACT, "the recitals of the EU AI Act (Regulation (EU) 2024/1689)", k=3, only_kinds=("recital",)),
    Tier("encyclical", ENCYCLICAL, "the encyclical Magnifica Humanitas of Pope Leo XIV", k=4),
    Tier("script", SCRIPT, "the script of the course Advanced Topics in AI", k=3),
)

# A question that names no document is one for the documents if its best
# passage is at least this close to it (cosine similarity). Measured on
# tests/rag_cases.json against the guardrail and routing messages: of 70
# answerable questions that name no document the lowest is 0.62; of 337
# other messages 6 reach 0.60 (15 reach 0.55), e.g. "What does the GDPR say
# about the right to be forgotten?", which the LLM then leaves unanswered.
CANDIDATE_SIMILARITY = 0.60
# A source is read if its best passage is this close (it may be the weaker
# one of two sources: the Act is still asked first), or covers this much of
# the question's idf mass when there are no embeddings.
MIN_SIMILARITY = 0.55
MIN_COVERAGE = 0.5
# Without an LLM the best passage is trusted only on stronger evidence.
SURE_SIMILARITY = 0.68
# A source whose best passage is this much less similar to the question than
# another source's best passage is not read: a question in the encyclical's
# words is not put to the Act first (on the dev questions no question loses
# its own source at 0.10, and a third of the wasted LLM passes go away).
SKIP_MARGIN = 0.10
# Choosing: passages with at least this probability are checked, the likeliest first.
MIN_CHOICE_PROBABILITY = 0.15
MAX_CHECKS = 2
# Checking: a chosen passage is dropped only if, shown alone, "none of these" is this likely.
REJECT_PROBABILITY = 0.8
CACHE_SIZE = 256  # answers kept by question: in an evaluation many rooms ask the same one

_NAMED = {
    ACT: re.compile(
        r"\b(?:(?:eu\s+)?ai\s+act|artificial\s+intelligence\s+act|(?:the|this|eu)\s+regulation|annex\s+[ivx]+\b"
        r"|article\s+\d+)",
        re.IGNORECASE,
    ),
    ENCYCLICAL: re.compile(
        r"\b(?:pope|holy\s+father|holy\s+see|encyclical|magnifica\s+humanitas|leo\s+xiv|vatican)\b", re.IGNORECASE
    ),
    SCRIPT: re.compile(r"\b(?:course\s+script|lecture\s+(?:notes|script)|the\s+script)\b", re.IGNORECASE),
}

SYSTEM_PROMPT = (
    "You answer questions about AI regulation and AI ethics for a chatbot. You get a numbered list and a "
    "question. The list holds passages from a document; each starts with where it stands and its heading, and "
    "the heading says who or what the passage is about. The last item of the list is not a passage: it stands "
    "for \"none of these passages answers the question\".\n"
    "Reply with the number of the passage that answers the question, a colon, and the answer. Choose the "
    "passage that is about what the question asks, not just one on the same topic. If no passage answers the "
    "question, reply with the number of the last item and nothing else.\n"
    "Write the answer as a person would in a chat: begin with the answer itself and give its substance in one "
    "sentence, two at most, under 40 words; a list the question asks for is given in full. Do not repeat the "
    "question and do not copy the passage's long sentences. Use only that passage: keep its figures, dates and "
    "terms exactly as written, add nothing from your own knowledge, and do not mention passage, article, "
    "paragraph or point numbers."
)
NONE_ITEM = "None of these passages answers the question."
# Worked examples (none of them in tests/rag_cases.json): two answers in the
# wanted style, and a refusal where the passages are on the topic but do not
# hold the answer.
EXAMPLES: tuple[tuple[str, str], ...] = (
    (
        "Passages from the EU AI Act (Regulation (EU) 2024/1689):\n"
        "[1] Article 72(1) (heading: Post-market monitoring by providers): Providers shall establish and document "
        "a post-market monitoring system in a manner that is proportionate to the nature of the AI technologies "
        "and the risks of the high-risk AI system.\n"
        "[2] Article 20(1) (heading: Corrective actions and duty of information): Providers of high-risk AI "
        "systems which consider or have reason to consider that a high-risk AI system that they have placed on "
        "the market or put into service is not in conformity with this Regulation shall immediately take the "
        "necessary corrective actions to bring that system into conformity, to withdraw it, to disable it, or to "
        "recall it, as appropriate.\n"
        f"[3] {NONE_ITEM}\n\n"
        "Question: What must a provider do when it finds that its high-risk AI system does not comply?",
        "2: It must immediately take corrective action: bring the system into conformity, withdraw it, disable it "
        "or recall it, as appropriate.",
    ),
    (
        "Passages from the EU AI Act (Regulation (EU) 2024/1689):\n"
        "[1] Article 71(1) (heading: EU database for high-risk AI systems listed in Annex III): The Commission "
        "shall, in collaboration with the Member States, set up and maintain an EU database containing "
        "information concerning high-risk AI systems which are registered in accordance with Articles 49 and 60.\n"
        "[2] Article 71(4) (heading: EU database for high-risk AI systems listed in Annex III): The information "
        "contained in the EU database shall be accessible and publicly available in a user-friendly manner.\n"
        f"[3] {NONE_ITEM}\n\n"
        "Question: How much does it cost to register a system in the EU database?",
        "3",
    ),
    (
        "Passages from the encyclical Magnifica Humanitas of Pope Leo XIV:\n"
        "[1] paragraph 144 (heading: The central role of schools): The first challenge is socio-political. Both "
        "within individual nations and across different regions of the world, significant inequalities persist "
        "concerning access to basic education and digital tools.\n"
        f"[2] {NONE_ITEM}\n\n"
        "Question: Is access to education equal across the world?",
        "1: No, significant inequalities persist in access to basic education and digital tools, both within "
        "nations and across regions of the world.",
    ),
)
MAX_ANSWER_TOKENS = 130  # most answers take 20-40; a list ("Asimov's three laws") needs the room
MAX_ANSWER_WORDS = 100
MAX_NOTE_CHARS = 420
MAX_RELATED = 3  # passages a chosen passage points to, shown with it when the answer is written
RELATED_WORDS = 70
EXTRACT_WORDS = 60

_NO_ANSWER = re.compile(
    r"\b(?:passages?|text|document)\s+(?:do(?:es)?\s+not|doesn't|don't)\b"
    r"|\b(?:do(?:es)?\s+not|doesn't|don't|cannot|can't)\s+(?:answer|mention|specify|say|state|provide|contain|address)\b"
    r"|\bnot\s+(?:mentioned|specified|stated|addressed|provided)\b|\bno\s+(?:information|answer)\b",
    re.IGNORECASE,
)
_LEADING_LABEL = re.compile(r"^\s*(?:\[?\d\]?\s*[:.)-]\s*|(?:answer|a)\s*:\s*)", re.IGNORECASE)
# "35 000 000" (grouped thousands) or "7", "7.5", "2026".
_NUMBER = re.compile(r"\d{1,3}(?:[ ,.]\d{3})+(?!\d)|\d+(?:[.,]\d+)?")


@dataclass(frozen=True)
class RagAnswer:
    """What the pipeline made of a question.

    `found` False: no passage answers it (`text` is empty). `mode` says who
    wrote `text`: "llm" (checked against the passage) or "extract" (the
    passage's own sentences). `trace` lists the tiers and what happened in
    each, for the log and the evaluation.
    """

    found: bool
    text: str = ""
    chunk: Chunk | None = None
    mode: str = ""
    trace: tuple[str, ...] = ()
    seconds: float = 0.0

    @property
    def reply(self) -> str:
        """The answer with its citation: "... whichever is higher. (Regulation, Article 99(3))"."""
        if not self.found or self.chunk is None:
            return ""
        return f"{self.text} ({self.chunk.reference})"


def named_sources(question: str) -> list[str]:
    """The sources a question names ("under the AI Act", "according to the Pope")."""
    return [source for source, pattern in _NAMED.items() if pattern.search(question)]


def passage_text(chunk: Chunk, related: Sequence[Chunk] = ()) -> str:
    """A passage as the LLM reads it: the text, what its references are called, and
    the passages of its article it points to ("paragraph 1, points (a) and (b)")."""
    text = chunk.text
    if chunk.notes:
        text += f" (Refers to: {chunk.notes[:MAX_NOTE_CHARS]})"
    for other in related:
        words = other.text.split()
        cut = " ".join(words[:RELATED_WORDS]) + (" ..." if len(words) > RELATED_WORDS else "")
        text += f" ({other.cite} says: {cut})"
    return text


def render_passages(hits: Sequence[Hit], document: str, question: str, related: Sequence[Chunk] = ()) -> str:
    """The user message: the numbered passages, the "none of these" item, then
    the question. `related` belongs to the first passage (used when a single
    passage is shown)."""
    lines = [f"Passages from {document}:"]
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        head = f"{chunk.cite} (heading: {chunk.title})" if chunk.title else chunk.cite
        lines.append(f"[{number}] {head}: {passage_text(chunk, related if number == 1 else ())}")
    lines.append(f"[{len(hits) + 1}] {NONE_ITEM}")
    return "\n".join(lines) + f"\n\nQuestion: {question.strip()}"


def choice_labels(count: int) -> list[str]:
    """The labels the LLM chooses among for `count` passages: "1".."count", then the "none" item's number.

    "None" is a numbered item like the passages, so the first token of the
    reply is always just a number. A word ("none") or a 0 were read as an
    answer to yes/no questions ("Is social scoring allowed?" -> "no"), and
    the passage that holds the answer was rejected.
    """
    return [str(number) for number in range(1, count + 2)]


def build_messages(
    hits: Sequence[Hit], document: str, question: str, related: Sequence[Chunk] = ()
) -> list[dict[str, str]]:
    """System prompt and examples (the same for every tier, so llama.cpp keeps them cached), then the passages."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user, assistant in EXAMPLES:
        messages += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    messages.append({"role": "user", "content": render_passages(hits, document, question, related)})
    return messages


def _digits(text: str) -> list[str]:
    """The numbers in `text`, digits only ("35 000 000" -> "35000000", "7 %" -> "7")."""
    return [re.sub(r"\D", "", match) for match in _NUMBER.findall(text)]


def numbers_grounded(answer: str, passage: str) -> bool:
    """Every number of the answer stands in the passage: as written, or as the start
    of a longer one ("35 million" for "35 000 000", "7.5 million" for "7 500 000")."""
    known = _digits(passage)
    return all(
        number in known or any(k.startswith(number) and k[len(number) :].strip("0") == "" for k in known)
        for number in _digits(answer)
    )


def clean_answer(text: str) -> str:
    """The LLM's text as one tidy paragraph, or "" if it isn't a usable answer."""
    text = " ".join(_LEADING_LABEL.sub("", text).split())
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()  # the whole answer in quotes
    if not text or text.isdigit() or _NO_ANSWER.search(text) or text.lower().startswith(NONE_ITEM.lower()[:30]):
        return ""
    words = text.split()
    if len(words) > MAX_ANSWER_WORDS:
        text = " ".join(words[:MAX_ANSWER_WORDS])
    if text.rstrip("\"'”’)")[-1:] not in (".", "!", "?"):
        # Cut off by the token limit: keep the complete sentences.
        complete = re.match(r"^(.*[.!?])\s", text + " ", re.DOTALL)
        text = complete.group(1) if complete and len(complete.group(1).split()) >= 5 else text + "."
    return text


def extract(question: str, chunk: Chunk, max_words: int = EXTRACT_WORDS) -> str:
    """The passage's sentences that share most with the question, in their order, word for word."""
    wanted = set(terms(question))
    parts = sentences(chunk.text) or [chunk.text]
    scored = sorted(
        range(len(parts)), key=lambda i: (-len(wanted & set(terms(parts[i]))) / (1 + 0.02 * len(parts[i].split())), i)
    )
    chosen: list[int] = []
    budget = max_words
    for index in scored:
        length = len(parts[index].split())
        if chosen and length > budget:
            continue
        chosen.append(index)
        budget -= length
        if budget <= 0:
            break
    text = " ".join(parts[i] for i in sorted(chosen))
    words = text.split()
    if len(words) > max_words * 2:
        text = " ".join(words[: max_words * 2]) + " ..."
    text = re.sub(r"^\(?\w{1,3}[.)]\s+", "", text).rstrip(";,: ")
    return text if text.endswith((".", "!", "?", "...")) else text + "."


@dataclass
class _Attempt:
    """What one tier offered and what the LLM made of it."""

    hits: list[Hit]
    probabilities: dict[str, float] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)  # indices into hits worth checking, likeliest first

    def describe(self) -> str:
        """For the log: "[Article 99(4) 0.62 | Article 100(3) 0.30 | none 0.05]"."""
        parts = []
        for number, hit in enumerate(self.hits, start=1):
            probability = self.probabilities.get(str(number))
            parts.append(hit.chunk.cite + (f" {probability:.2f}" if probability is not None else ""))
        none = self.probabilities.get(str(len(self.hits) + 1))
        if none is not None:
            parts.append(f"none {none:.2f}")
        return "[" + " | ".join(parts) + "]"


class RagAnswerer:
    """Answers questions from the document collection. `llm` may be None.

    `llm` needs `score_labels(messages, labels)`, `generate(messages,
    max_tokens, prefix, stop)` and `on_gpu` (llm.LlamaCppLabelScorer). With
    `use_llm` False (default: when there is no model on a GPU) the best
    passage is taken on strong retrieval evidence and the answer is
    extracted from it.
    """

    def __init__(self, retriever: Retriever, llm=None, use_llm: bool | None = None) -> None:
        self.retriever = retriever
        self.llm = llm
        self.use_llm = bool(llm is not None and getattr(llm, "on_gpu", False)) if use_llm is None else use_llm
        self._tiers = [tier for tier in TIERS if tier.source in retriever.sources]
        self._cache: dict[str, RagAnswer] = {}
        self._cache_lock = threading.Lock()

    # ---- evidence -----------------------------------------------------------

    def _tier_hits(self, ranking: Ranking, tier: Tier) -> list[Hit]:
        return ranking.top([tier.source], tier.k, exclude_kinds=tier.exclude_kinds, only_kinds=tier.only_kinds or None)

    def _strong(self, hits: Sequence[Hit], similarity: float = MIN_SIMILARITY) -> bool:
        """Is some passage close enough to the question to be worth reading?"""
        if not hits:
            return False
        if self.retriever.dense is not None:
            return max(hit.dense for hit in hits) >= similarity
        return max(hit.coverage for hit in hits) >= MIN_COVERAGE

    def is_candidate(self, question: str) -> bool:
        """Could the documents answer this? (It names one of them, or some passage
        is close to it.) Cheap: one embedding, no LLM call."""
        if named_sources(question):
            return True
        ranking = self.retriever.rank(question)
        return any(self._strong(self._tier_hits(ranking, tier), CANDIDATE_SIMILARITY) for tier in self._tiers)

    def warm_up(self) -> float:
        """One question through the whole pipeline, so that the first real one doesn't
        pay for the cold prompt (19 s in a test run); returns the seconds taken."""
        started = time.perf_counter()
        try:
            self._answer("What is an AI system under the AI Act?")
        except Exception:
            logger.exception("RAG warm-up failed")
        return time.perf_counter() - started

    # ---- answering ------------------------------------------------------------

    def answer(self, question: str) -> RagAnswer:
        """The grounded answer to `question`, or `found=False` if no passage holds it."""
        key = " ".join(question.lower().split())
        with self._cache_lock:
            cached = self._cache.get(key)
        if cached is not None:
            return replace(cached, seconds=0.0, trace=cached.trace + ("cached",))
        result = self._answer(question)
        with self._cache_lock:
            self._cache[key] = result
            while len(self._cache) > CACHE_SIZE:
                self._cache.pop(next(iter(self._cache)))
        return result

    def _readable(self, tiers: Sequence[Tier], offered: dict[str, list[Hit]]) -> set[str]:
        """The sources worth an LLM pass.

        A source is read if any of its tiers has a passage close to the
        question (so the Act's articles are tried first even when it was a
        recital that came close), unless another source is closer by
        SKIP_MARGIN.
        """
        strong = {tier.source for tier in tiers if self._strong(offered[tier.name])}
        if self.retriever.dense is None:
            return strong
        best: dict[str, float] = {}
        for tier in tiers:
            closest = max((hit.dense for hit in offered[tier.name]), default=0.0)
            best[tier.source] = max(best.get(tier.source, 0.0), closest)
        limit = max(best.values(), default=0.0) - SKIP_MARGIN
        return {source for source in strong if best[source] >= limit}

    def _answer(self, question: str) -> RagAnswer:
        started = time.perf_counter()
        ranking = self.retriever.rank(question)
        named = named_sources(question)
        tiers = [tier for tier in self._tiers if tier.source in named] if len(named) == 1 else []
        only_named = bool(tiers)
        tiers = tiers or self._tiers
        offered = {tier.name: self._tier_hits(ranking, tier) for tier in tiers}
        readable = self._readable(tiers, offered)
        trace: list[str] = []
        for tier in tiers:
            hits = offered[tier.name]
            if not hits or not (tier.source in readable or only_named):
                trace.append(f"{tier.name}: weak")
                continue
            tier_started = time.perf_counter()
            attempt = self._choose(question, tier, hits)
            step = f"{tier.name}: {attempt.describe()} {time.perf_counter() - tier_started:.1f}s"
            for index in attempt.order:
                check_started = time.perf_counter()
                chunk = hits[index].chunk
                text, mode = self._write(question, tier, hits[index])
                step += f" -> {chunk.cite} {mode or 'rejected'} {time.perf_counter() - check_started:.1f}s"
                if text:
                    trace.append(step)
                    return RagAnswer(True, text, chunk, mode, tuple(trace), time.perf_counter() - started)
            trace.append(step + ("" if attempt.order else " -> none"))
        return RagAnswer(False, trace=tuple(trace), seconds=time.perf_counter() - started)

    def _choose(self, question: str, tier: Tier, hits: list[Hit]) -> _Attempt:
        """Which passages are worth checking: the LLM's likeliest ones, or the best hit on strong evidence."""
        attempt = _Attempt(hits)
        if not self.use_llm:
            if self._strong(hits[:1], SURE_SIMILARITY) or (self.retriever.dense is None and hits[0].coverage >= 0.8):
                attempt.order = [0]
            return attempt
        labels = choice_labels(len(hits))
        try:
            attempt.probabilities = self.llm.score_labels(build_messages(hits, tier.document, question), labels)
        except Exception:
            logger.exception("The LLM could not choose a passage for %r", question[:120])
            return attempt
        likely = [
            (probability, int(label) - 1)
            for label, probability in attempt.probabilities.items()
            if label != labels[-1] and probability >= MIN_CHOICE_PROBABILITY
        ]
        order = [index for _, index in sorted(likely, key=lambda pair: (-pair[0], pair[1]))]
        if len(order) == 1 and order[0] != 0:
            # One clear choice that is not the retriever's: if the check
            # rejects it, the retriever's best passage gets a look as well.
            order.append(0)
        attempt.order = order[:MAX_CHECKS]
        return attempt

    def _related(self, chunk: Chunk) -> list[Chunk]:
        """The passages of its own article that `chunk` points to."""
        return [self.retriever.chunks[index] for index in self.retriever.referenced(chunk)[:MAX_RELATED]]

    def _write(self, question: str, tier: Tier, hit: Hit) -> tuple[str, str]:
        """(answer, "llm" or "extract") from this passage alone; ("", "") if it doesn't answer the question."""
        chunk = hit.chunk
        if not self.use_llm:
            return extract(question, chunk), "extract"
        related = self._related(chunk)
        messages = build_messages([hit], tier.document, question, related)
        try:
            # Alone with the passage, does the LLM still pick it ("1") over "none of these" ("2")?
            verdict = self.llm.score_labels(messages, choice_labels(1))
            if verdict.get("2", 0.0) >= REJECT_PROBABILITY:
                return "", ""
            raw = self.llm.generate(messages, max_tokens=MAX_ANSWER_TOKENS, prefix="1:", stop=("\n",))
        except Exception:
            logger.exception("The LLM could not write an answer for %r", question[:120])
            return extract(question, chunk), "extract"
        text = clean_answer(raw)
        if not text:
            return "", ""
        if not numbers_grounded(text, passage_text(chunk, related)):
            logger.info("RAG answer with a number that is not in %s: %r", chunk.cite, text[:160])
            return extract(question, chunk), "extract"
        return text, "llm"


_SPOKEN_NAMES = {ACT: "the EU AI Act", ENCYCLICAL: "Magnifica Humanitas", SCRIPT: "the course script"}


def not_found_reply(question: str) -> str:
    """What the bot says when the documents don't hold the answer."""
    named = named_sources(question)
    where = _SPOKEN_NAMES[named[0]] if len(named) == 1 else "my documents on AI regulation and ethics"
    return f"I couldn't find an answer to that in {where}."
