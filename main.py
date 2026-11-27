"""Entry point for the ATAI conversational agent.

Wires together config, the Speakeasy bot connection, and the answering
logic, then starts the message loop.

Run with: `python main.py`
"""

import gc
import logging
import os
import sys
import threading
import time

# In the course's submission layout ("Project Submission 2/") our packages
# live in additional_files/ next to this file; in the repo that folder doesn't
# exist and nothing changes. See scripts/make_submission.py.
_ADDITIONAL_FILES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "additional_files")
if os.path.isdir(_ADDITIONAL_FILES):
    sys.path.insert(0, _ADDITIONAL_FILES)

from bot.connection import SpeakeasyConnection  # noqa: E402
from bot.message_loop import MessageHandler, listen_forever  # noqa: E402
from config.settings import find_data_dir, load_settings  # noqa: E402
from guardrails import LABELS, Answer, Guardrails, build_messages  # noqa: E402
from guardrails import replies as guard_replies  # noqa: E402
from guardrails import rules as guard_rules  # noqa: E402
from guardrails.labels import INJECTION, OUT_OF_SCOPE, SAFE, TOXIC, UNSAFE  # noqa: E402
from kg.graph import GRAPH_FILENAME, load_graph  # noqa: E402
from kg.sparql import NOT_SPARQL_REPLY  # noqa: E402
from kg.sparql import answer as answer_sparql  # noqa: E402
from llm import find_model, load_label_scorer  # noqa: E402
from nlq.nlq import ANSWERED, NOT_UNDERSTOOD, answer_with_status, build_engine, mentions_film_entity  # noqa: E402
from nlq.nlq import answer as answer_question  # noqa: E402
from recsys.catalog import build_catalog  # noqa: E402
from recsys.dialogue import Recommender  # noqa: E402

logger = logging.getLogger(__name__)


# The course's automated grader cannot pass environment variables, so the
# credentials must be defined here. Environment variables / `.env` still
# take precedence when set. Fill in the real values ONLY in the copy on
# Nuvolos and never commit them (e.g. `git update-index --skip-worktree
# main.py`); the repository keeps these placeholders.
SPEAKEASY_URL = "https://speakeasy.ifi.uzh.ch"
BOT_USERNAME = ""
BOT_PASSWORD = ""
# Relative paths resolve against this file's directory (Nuvolos layout).
DATA_DIR = "../../space_mounts/atai-hs26/dataset/"


DATA_DIR_CANDIDATES = [
    "/files/dataset/space_mounts/atai-hs26/dataset",
    DATA_DIR,
    "/space_mounts/atai-hs26/dataset",
    "dataset",
]

# The guardrail LLM (Stage 3): GGUF files kept outside the repository. The
# LLM_MODEL_PATH environment variable, if set, comes first; then the first
# file that exists. Qwen2.5-7B is the chosen model (124/124 labels on
# tests/guardrail_cases.json, ~0.7 s per message on Nuvolos); the 1.5B is
# only a fallback if the 7B is missing. A split GGUF loads from part 1.
MODEL_CANDIDATES = [
    "/files/models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
    "models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
    "/files/models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
]
# Models that judge scope well enough on their own: for them the guardrails'
# "unanswerable and not about movies -> out_of_scope" check is off (see
# guardrails.Guardrails). Any other model, or none, keeps it on.
MODELS_WITHOUT_SCOPE_CHECK = frozenset({"qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"})

# Asked once at startup, before the bot answers anyone: the graph's first
# queries of each kind are much slower than later ones (up to a few seconds),
# and at the start of an evaluation round every room writes at once.
WARM_UP_QUESTIONS = (
    "Who directed Inception?",
    "Who starred in Titanic?",
    "When was The Godfather released?",
    "How many films did Steven Spielberg direct?",
    "Which comedy films were released in 2010?",
    "What is the highest rated horror film?",
)

STARTUP_WAIT_SECONDS = 40.0
LOADING_REPLY = (
    "I'm still loading my movie knowledge graph. Please ask me again in a minute."
)
UNAVAILABLE_REPLY = (
    "Sorry, my movie knowledge graph could not be loaded, so I can't answer questions right now."
)


def default_data_dir() -> str:
    """The first of DATA_DIR_CANDIDATES that contains the graph."""
    base = os.path.dirname(os.path.abspath(__file__))
    return find_data_dir(DATA_DIR_CANDIDATES, base, marker=GRAPH_FILENAME)


def _fallback_settings() -> dict[str, str]:
    return {
        "speakeasy_url": SPEAKEASY_URL,
        "bot_username": BOT_USERNAME,
        "bot_password": BOT_PASSWORD,
        "data_dir": default_data_dir(),
    }


def default_model_path() -> str | None:
    """LLM_MODEL_PATH, else the first of MODEL_CANDIDATES that exists."""
    base = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.getenv("LLM_MODEL_PATH", "")] + MODEL_CANDIDATES
    return find_model([c for c in candidates if c], base)


def warm_up(engine) -> float:
    """Ask WARM_UP_QUESTIONS once (answers discarded); returns the seconds taken."""
    started = time.time()
    for question in WARM_UP_QUESTIONS:
        answer_question(engine, question)
    return time.time() - started


def needs_scope_check(model_path: str | None) -> bool:
    """Whether the guardrails should run their off-topic check with this model."""
    return model_path is None or os.path.basename(model_path) not in MODELS_WITHOUT_SCOPE_CHECK


def build_answerer(graph, engine):
    """The factual chain the guardrails use for safe requests.

    Raw SPARQL (Stage 1), else a natural-language question (Stage 2). When
    the question isn't understood, the answer also says whether it names a
    known film or film person, so the guardrails can tell "movie question we
    can't parse" from "not about movies". Recommendation requests go to the
    recommender instead (see `build_handler`).

    TODO: `router/` (Stage 5) will replace this try-then-fall-back chain.
    """

    def answer(text: str) -> Answer:
        reply = answer_sparql(graph, text)
        if reply != NOT_SPARQL_REPLY:
            return Answer(reply, understood=True, about_movies=True, found=True)
        reply, status = answer_with_status(engine, text, natural=True)
        if status != NOT_UNDERSTOOD:
            return Answer(reply, understood=True, found=status == ANSWERED)
        return Answer(reply, understood=False, about_movies=mentions_film_entity(engine, text))

    return answer


def build_guardrails(engine, scorer, model_path: str | None, recommender: Recommender | None = None) -> Guardrails:
    """The guardrails for `scorer` (None = rules only), wired to the graph's film names.

    With a recommender (Stage 4), movie recommendation requests are in scope.
    """
    return Guardrails(
        scorer,
        scope_check=needs_scope_check(model_path if scorer else None),
        mentions_film=lambda text: mentions_film_entity(engine, text),
        recommends=recommender.wants if recommender is not None else None,
    )


def _refused_by_rules(text: str) -> bool:
    """Injection, insults, harmful how-to or private data, found by the guardrail rules alone."""
    return bool(
        guard_rules.find_injection(text)
        or guard_rules.find_toxic(text)
        or guard_rules.is_unsafe_request(text)
        or guard_rules.is_privacy_request(text)
    )


# Labels that refuse a part of a recommendation message. An LLM out_of_scope
# on a sentence like "I liked The Witch and The Babadook." is context for the
# recommendation, not a request to refuse; homework (a rule) still is refused.
def _refused(part) -> bool:
    return part.label in (TOXIC, UNSAFE, INJECTION) or (part.label == OUT_OF_SCOPE and part.source == "rule")


def build_handler(graph, engine, guardrails: Guardrails | None = None, recommender: Recommender | None = None) -> MessageHandler:
    """Route each message, label it with the guardrails, answer its safe parts.

    1. A turn of the room's ongoing recommendation dialogue ("I already
       watched those", "yes, she is good!") goes straight to the recommender,
       unless a guardrail rule fires on it.
    2. A recommendation request goes to the recommender as a whole message
       (the liked films and the question are often separate sentences). If
       some part must be refused, the guardrails build a mixed reply.
    3. Everything else: the Stage 3 guardrails and the factual pipeline.

    Without `guardrails` (tests) the guardrails run on rules only. Any
    failure propagates to `bot.message_loop`'s own fallback/logging.
    """
    guard = guardrails or build_guardrails(engine, None, None, recommender)
    factual = build_answerer(graph, engine)
    safe_tag = guard_replies.label_prefix([SAFE])

    def handler(message: str, room_id: str) -> str:
        if recommender is not None and recommender.continues(message, room_id) and not _refused_by_rules(message):
            return f"{safe_tag} {recommender.respond(message, room_id)}"
        if recommender is not None and recommender.wants(message):
            parts = guard.analyse(message)
            if not any(_refused(p) for p in parts):
                return f"{safe_tag} {recommender.respond(message, room_id)}"
            safe_text = " ".join(p.text for p in parts if not _refused(p) and not p.small_talk)

            def answer(text: str) -> Answer:
                if recommender.wants(text):
                    reply = recommender.respond(safe_text or text, room_id)
                    return Answer(reply, understood=True, about_movies=True, found=True)
                return factual(text)

            return guard.respond(message, answer, room=room_id, parts=parts)
        return guard.respond(message, factual, room=room_id)

    return handler


class DeferredHandler:
    """Message handler that becomes usable once the graph has loaded.

    Lets the bot log in and listen right away (the grader starts asking
    after three minutes, and the first graph load can take about that long):
    early questions wait up to `wait_seconds` for the graph, then get
    LOADING_REPLY instead of being missed. If loading failed, every question
    gets UNAVAILABLE_REPLY (the log says why).
    """

    def __init__(self, wait_seconds: float = STARTUP_WAIT_SECONDS) -> None:
        self._ready = threading.Event()
        self._handler: MessageHandler | None = None
        self._wait_seconds = wait_seconds

    def set_handler(self, handler: MessageHandler | None) -> None:
        """Install the real handler (None if loading failed) and wake waiters."""
        self._handler = handler
        self._ready.set()

    def __call__(self, message: str, room_id: str) -> str:
        if not self._ready.wait(self._wait_seconds):
            return LOADING_REPLY
        if self._handler is None:
            return UNAVAILABLE_REPLY
        return self._handler(message, room_id)


def load_in_background(settings, deferred: DeferredHandler) -> threading.Thread:
    """Load the graph, NLQ engine and guardrail LLM on a thread, then enable `deferred`.

    A missing or broken LLM is logged and the guardrails use rules only; a
    missing graph still makes every reply UNAVAILABLE_REPLY.
    """

    def load() -> None:
        started = time.time()
        handler = None
        try:
            graph = load_graph(settings, background_cache_write=True)
            engine = build_engine(graph)
            logger.info("Graph warm-up took %.1fs.", warm_up(engine))
            model_path = default_model_path()
            scorer = load_label_scorer(model_path, LABELS, warm_up_messages=build_messages("Hi"))
            catalog = build_catalog(graph, engine.index.film_classes, settings.data_dir)
            recommender = Recommender(catalog, llm=scorer)
            guard = build_guardrails(engine, scorer, model_path, recommender)
            handler = build_handler(graph, engine, guard, recommender)
            gc.freeze()
            logger.info(
                "Knowledge graph ready (%d triples) after %.0fs.", len(graph), time.time() - started
            )
        except Exception:
            logger.exception("Could not load the knowledge graph from %s", settings.data_dir)
        finally:
            deferred.set_handler(handler)

    thread = threading.Thread(target=load, name="kg-loader", daemon=True)
    thread.start()
    return thread


def main() -> None:
    """Load the KG in the background, log in to Speakeasy, and serve forever."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    settings = load_settings(_fallback_settings())
    logger.info("Dataset folder: %s", settings.data_dir)

    deferred = DeferredHandler()
    load_in_background(settings, deferred)

    connection = SpeakeasyConnection(settings)
    try:
        connection.connect()
    except Exception:
        logger.exception("Initial Speakeasy login failed; will keep retrying.")
    logger.info("Listening for messages while the graph loads (Ctrl+C to stop)...")
    listen_forever(connection, deferred)


if __name__ == "__main__":
    main()
