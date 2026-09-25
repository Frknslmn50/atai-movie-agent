"""Entry point for the ATAI conversational agent.

Wires together config, the Speakeasy bot connection, and the answering
logic, then starts the message loop.

Run with: `python main.py`
"""

from bot.connection import SpeakeasyConnection
from bot.message_loop import run_message_loop
from config.settings import load_settings


def echo_handler(message: str, room_id: str) -> str:
    """Temporary connectivity smoke-test handler: echoes the message back.

    TODO: replace with real routing into `kg` (Stage 1 SPARQL answering)
    once the knowledge graph dataset is available, and later `router/`
    (Stage 5) once multiple answering modules exist.
    """
    return f"Echo: {message}"


def main() -> None:
    """Load settings, connect to Speakeasy, and start the message loop."""
    settings = load_settings()

    connection = SpeakeasyConnection(settings)
    connection.connect()
    print("Connected. Listening for messages (Ctrl+C to stop)...")

    run_message_loop(connection, echo_handler)


if __name__ == "__main__":
    main()
