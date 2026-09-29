"""Speakeasy message loop: registers a handler and starts listening for events.

Wraps `speakeasypy`'s event-driven SSE client. `speakeasy.start_listening()`
dispatches events for every active room from a single call, so this
naturally serves multiple chatrooms concurrently. Contains no answering
logic itself -- it only calls out to a handler function.

Must never crash on bad input: handler calls are wrapped so a handler
error is logged and answered with a friendly fallback reply instead of
taking the bot down. Sending the reply is wrapped separately too --
speakeasypy's own event loop has no exception handling around callbacks,
so an unhandled error here would otherwise kill the whole bot, not just
this one reply.
"""

import logging
from typing import Callable

from speakeasypy import Chatroom, EventType

from bot.connection import SpeakeasyConnection

logger = logging.getLogger(__name__)

# A handler takes the incoming message text and the room id, and returns
# the natural-language reply to send back.
MessageHandler = Callable[[str, str], str]

FALLBACK_REPLY = "Sorry, I ran into a problem answering that. Please try again."


def run_message_loop(connection: SpeakeasyConnection, handler: MessageHandler) -> None:
    """Register `handler` for incoming messages and start listening (blocks).

    Must be called after `connection.connect()`.
    """
    if connection.client is None:
        raise RuntimeError("Call connection.connect() before starting the message loop.")

    def _on_message(message: str, room: Chatroom) -> None:
        try:
            reply = handler(message, room.room_id)
        except Exception:
            logger.exception("Handler failed for room %s", room.room_id)
            reply = FALLBACK_REPLY

        try:
            room.post_messages(reply)
        except Exception:
            # Never let a failed send (network blip, expired room, etc.)
            # escape into speakeasypy's unprotected event loop and take
            # down the whole bot.
            logger.exception("Failed to post a reply to room %s", room.room_id)

    connection.client.register_callback(_on_message, EventType.MESSAGE)
    connection.client.start_listening()


def send_message(connection: SpeakeasyConnection, room_id: str, text: str) -> None:
    """Proactively send `text` to the room with the given `room_id`."""
    if connection.client is None:
        raise RuntimeError("Call connection.connect() before sending messages.")

    for room in connection.client.get_rooms():
        if room.room_id == room_id:
            room.post_messages(text)
            return
    raise ValueError(f"No active room found with id {room_id!r}")
