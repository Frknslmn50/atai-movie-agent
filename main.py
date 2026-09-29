"""Entry point for the ATAI conversational agent.

Wires together config, the Speakeasy bot connection, and the answering
logic, then starts the message loop.

Run with: `python main.py`
"""

from bot.connection import SpeakeasyConnection
from bot.message_loop import run_message_loop
from config.settings import load_settings
from kg.graph import load_graph
from kg.sparql import answer as answer_sparql


def main() -> None:
    """Load settings/KG, connect to Speakeasy, and start the message loop."""
    settings = load_settings()

    print("Loading knowledge graph (~2 minutes for the full dataset)...")
    graph = load_graph(settings)
    print(f"Knowledge graph loaded ({len(graph)} triples).")

    def sparql_handler(message: str, room_id: str) -> str:
        """Stage 1 handler: treat the message itself as a SPARQL query.

        Per the course project spec, Stage 1 questions arrive as raw
        SPARQL (NL -> SPARQL parsing is Stage 2's `nlq/`, not this).
        `kg.sparql.answer` handles both a real answer and a friendly
        "that's not valid SPARQL" reply; any other failure still
        propagates to `bot.message_loop`'s own fallback/logging.

        TODO: once `nlq/` (Stage 2) and `router/` (Stage 5) exist, this
        direct wiring will be replaced/extended to route between them.
        """
        return answer_sparql(graph, message)

    connection = SpeakeasyConnection(settings)
    connection.connect()
    print("Connected. Listening for messages (Ctrl+C to stop)...")

    run_message_loop(connection, sparql_handler)


if __name__ == "__main__":
    main()
