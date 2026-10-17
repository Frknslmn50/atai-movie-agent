"""Entry point for the ATAI conversational agent.

Wires together config, the Speakeasy bot connection, and the answering
logic, then starts the message loop.

Run with: `python main.py`
"""

import gc
import logging
import os
import threading
import time

from bot.connection import SpeakeasyConnection
from bot.message_loop import MessageHandler, listen_forever
from config.settings import find_data_dir, load_settings
from kg.graph import GRAPH_FILENAME, load_graph
from kg.sparql import NOT_SPARQL_REPLY
from kg.sparql import answer as answer_sparql
from nlq.nlq import answer as answer_question
from nlq.nlq import build_engine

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


# Where the course dataset may be mounted; the first folder that contains
# graph.nt wins (DATA_DIR in the environment overrides all of them).
DATA_DIR_CANDIDATES = [
    "/files/dataset/space_mounts/atai-hs26/dataset",
    DATA_DIR,
    "/space_mounts/atai-hs26/dataset",
    "dataset",
]

# While the graph is still loading, a question waits this long for it before
# getting LOADING_REPLY. Messages are handled one at a time, so a longer wait
# saves more early questions; the grader allows 60 s per question, and a
# typical answer then takes well under a second.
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


def build_handler(graph, engine) -> MessageHandler:
    """Answer raw SPARQL (Stage 1) or else a natural-language question.

    `kg.sparql.answer` returns NOT_SPARQL_REPLY when the message isn't
    SPARQL, in which case it goes to `nlq` (Stage 2). Any other failure
    propagates to `bot.message_loop`'s own fallback/logging.

    TODO: `router/` (Stage 5) will replace this try-then-fall-back chain.
    """

    def handler(message: str, room_id: str) -> str:
        reply = answer_sparql(graph, message)
        if reply == NOT_SPARQL_REPLY:
            return answer_question(engine, message)
        return reply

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
    """Load the graph and NLQ engine on a thread, then enable `deferred`."""

    def load() -> None:
        started = time.time()
        handler = None
        try:
            graph = load_graph(settings, background_cache_write=True)
            engine = build_engine(graph)
            handler = build_handler(graph, engine)
            # The graph lives for the whole run: keep the cyclic GC from
            # rescanning its millions of objects (shorter pauses).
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
    load_in_background(settings, deferred)  # does not wait for the network

    connection = SpeakeasyConnection(settings)
    try:
        connection.connect()
    except Exception:
        logger.exception("Initial Speakeasy login failed; will keep retrying.")
    logger.info("Listening for messages while the graph loads (Ctrl+C to stop)...")
    listen_forever(connection, deferred)


if __name__ == "__main__":
    main()
