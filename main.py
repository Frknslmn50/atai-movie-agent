"""Entry point for the ATAI conversational agent.

Wires together config, the Speakeasy bot connection, and the answering
logic, then starts the message loop.

Run with: `python main.py`
"""

import os
import time

from bot.connection import SpeakeasyConnection
from bot.message_loop import run_message_loop
from config.settings import load_settings
from kg.graph import load_graph
from kg.sparql import NOT_SPARQL_REPLY
from kg.sparql import answer as answer_sparql
from nlq.nlq import answer as answer_question
from nlq.nlq import build_engine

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


def _fallback_settings() -> dict[str, str]:
    base = os.path.dirname(os.path.abspath(__file__))
    return {
        "speakeasy_url": SPEAKEASY_URL,
        "bot_username": BOT_USERNAME,
        "bot_password": BOT_PASSWORD,
        "data_dir": os.path.normpath(os.path.join(base, DATA_DIR)),
    }


def main() -> None:
    """Load settings/KG, connect to Speakeasy, and start the message loop."""
    settings = load_settings(_fallback_settings())

    started = time.time()
    print("Loading knowledge graph (~15 s cached, ~2 min on first run)...")
    graph = load_graph(settings)
    print(f"Knowledge graph loaded ({len(graph)} triples).")
    engine = build_engine(graph)
    print(f"Ready to answer questions after {time.time() - started:.0f}s.")

    def handler(message: str, room_id: str) -> str:
        """Answer raw SPARQL (Stage 1) or else a natural-language question.

        `kg.sparql.answer` returns NOT_SPARQL_REPLY when the message isn't
        SPARQL, in which case it goes to `nlq` (Stage 2). Any other failure
        propagates to `bot.message_loop`'s own fallback/logging.

        TODO: `router/` (Stage 5) will replace this try-then-fall-back chain.
        """
        reply = answer_sparql(graph, message)
        if reply == NOT_SPARQL_REPLY:
            return answer_question(engine, message)
        return reply

    connection = SpeakeasyConnection(settings)
    connection.connect()
    print("Connected. Listening for messages (Ctrl+C to stop)...")

    run_message_loop(connection, handler)


if __name__ == "__main__":
    main()
