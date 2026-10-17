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
this one reply. Failures of the event stream itself (network drops, an
expired session, unknown rooms) are handled by `listen_forever`, which logs
in again and resumes listening.
"""

import logging
import time
from typing import Callable

from speakeasypy import Chatroom, EventType

from bot.connection import SpeakeasyConnection

logger = logging.getLogger(__name__)

# A handler takes the incoming message text and the room id, and returns
# the natural-language reply to send back.
MessageHandler = Callable[[str, str], str]

FALLBACK_REPLY = "Sorry, I ran into a problem answering that. Please try again."


class SessionExpiredError(RuntimeError):
    """Speakeasy rejected our session (HTTP 401): log in again. `unsent`
    holds the (room id, reply) pairs that could not be posted."""

    def __init__(self, message: str, unsent: list[tuple[str, str]] | None = None) -> None:
        super().__init__(message)
        self.unsent = list(unsent or [])


def _is_unauthorized(error: Exception) -> bool:
    return getattr(error, "status", None) == 401 or type(error).__name__ == "UnauthorizedException"


def run_message_loop(connection: SpeakeasyConnection, handler: MessageHandler) -> None:
    """Register `handler` for incoming messages and start listening (blocks).

    Must be called after `connection.connect()`. Raises SessionExpiredError
    when posting a reply shows that the session has expired.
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
        except Exception as error:
            if _is_unauthorized(error):
                # Every later reply would fail too: leave the event loop so
                # listen_forever logs in again and posts this reply then.
                raise SessionExpiredError(
                    "Speakeasy session expired", [(room.room_id, reply)]
                ) from error
            # Never let a failed send (network blip, expired room, etc.)
            # escape into speakeasypy's unprotected event loop and take
            # down the whole bot.
            logger.exception("Failed to post a reply to room %s", room.room_id)

    connection.client.register_callback(_on_message, EventType.MESSAGE)
    connection.client.start_listening()


def listen_forever(
    connection: SpeakeasyConnection,
    handler: MessageHandler,
    *,
    max_restarts: int | None = None,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    healthy_after: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Run the message loop and keep it running (blocks).

    Whenever the event stream ends or fails, the bot logs in again (a fresh
    client) and resumes, waiting `base_delay` seconds, doubling up to
    `max_delay` while failures repeat. A session that ran for
    `healthy_after` seconds resets the delay. A reply that an expired
    session could not post is posted after the next login. `max_restarts`
    (None = no limit) exists for tests; Ctrl+C still stops the bot.
    """
    delay = base_delay
    restarts = 0
    unsent: list[tuple[str, str]] = []
    while True:
        started = clock()
        try:
            if connection.client is None:
                connection.connect()
            _post_unsent(connection, unsent)
            run_message_loop(connection, handler)
            logger.warning("Speakeasy event stream ended.")
        except KeyboardInterrupt:
            raise
        except SessionExpiredError as error:
            logger.warning("Speakeasy session expired; logging in again.")
            unsent.extend(error.unsent)
        except Exception:
            logger.exception("Speakeasy listener failed.")
        if max_restarts is not None and restarts >= max_restarts:
            logger.error("Giving up after %d restarts.", restarts)
            return
        restarts += 1
        if clock() - started >= healthy_after:
            delay = base_delay
        logger.info("Reconnecting to Speakeasy in %.0fs...", delay)
        sleep(delay)
        delay = min(delay * 2, max_delay)
        connection.reset()


def _post_unsent(connection: SpeakeasyConnection, unsent: list[tuple[str, str]]) -> None:
    """Post the replies an expired session could not; each is tried once."""
    while unsent:
        room_id, text = unsent.pop(0)
        try:
            send_message(connection, room_id, text)
        except Exception:
            logger.exception("Could not post a delayed reply to room %s", room_id)


def send_message(connection: SpeakeasyConnection, room_id: str, text: str) -> None:
    """Proactively send `text` to the room with the given `room_id`."""
    if connection.client is None:
        raise RuntimeError("Call connection.connect() before sending messages.")

    for room in connection.client.get_rooms():
        if room.room_id == room_id:
            room.post_messages(text)
            return
    raise ValueError(f"No active room found with id {room_id!r}")
