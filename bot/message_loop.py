"""Speakeasy room polling and message send/receive loop.

Owns the loop that watches chatrooms for new messages and dispatches them
to an answering handler, then sends the reply back. Contains no answering
logic itself — it only calls out to a handler function.

Must support multiple chatrooms concurrently and must never crash on bad
input: handler calls should be wrapped so a bad message logs an error and
gets a friendly fallback reply instead of taking the bot down.
"""

from typing import Callable

from bot.connection import SpeakeasyConnection

# A handler takes an incoming message string and a room id, and returns the
# natural-language reply to send back.
MessageHandler = Callable[[str, str], str]


def run_message_loop(connection: SpeakeasyConnection, handler: MessageHandler) -> None:
    """Poll all active rooms for new messages and reply via `handler`.

    TODO: implement room polling against Speakeasy, concurrent handling of
    multiple rooms, and wrapping `handler` calls so exceptions are logged
    and answered with a friendly fallback instead of crashing the bot.
    """
    raise NotImplementedError


def send_message(connection: SpeakeasyConnection, room_id: str, text: str) -> None:
    """Send `text` to the given room.

    TODO: implement once the Speakeasy send-message API is known.
    """
    raise NotImplementedError
