"""Entry point for the ATAI conversational agent.

Wires together config, the Speakeasy bot connection, and the answering
logic, then starts the message loop.

Run with: `python main.py`
"""

from config.settings import load_settings


def main() -> None:
    """Load settings and start the bot.

    TODO: construct a `bot.connection.SpeakeasyConnection`, connect it,
    and start `bot.message_loop.run_message_loop` with a handler that
    dispatches to `kg` (Stage 1) / later stages' answering modules.
    """
    settings = load_settings()
    print("ATAI agent stub: settings loaded, bot wiring not implemented yet.")
    # TODO: replace the print above with real connect + message loop startup.


if __name__ == "__main__":
    main()
