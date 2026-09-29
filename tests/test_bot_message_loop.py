"""Tests for bot.message_loop's error-handling behavior.

Per CLAUDE.md, the bot must never crash on bad input: a handler that
raises should be caught, logged, and answered with a friendly fallback
instead of taking the bot down. These tests use a mocked speakeasypy
client/room -- no real Speakeasy connection or credentials involved.
"""

from unittest.mock import Mock

import pytest

from bot.connection import SpeakeasyConnection
from bot.message_loop import FALLBACK_REPLY, run_message_loop


class _FakeSettings:
    speakeasy_url = "https://example.invalid"
    bot_username = "test-bot"
    bot_password = "test-password"


def _connected_fake_connection():
    """Build a SpeakeasyConnection with a mocked, already-"connected" client.

    Returns the connection plus a dict that will hold the registered
    on-message callback once `run_message_loop` registers it.
    """
    connection = SpeakeasyConnection(_FakeSettings())
    fake_client = Mock()
    captured = {}
    fake_client.register_callback.side_effect = (
        lambda callback, event_type: captured.__setitem__("on_message", callback)
    )
    fake_client.start_listening.side_effect = lambda: None  # don't block in tests
    connection.client = fake_client
    return connection, captured


def test_run_message_loop_replies_with_handler_result():
    connection, captured = _connected_fake_connection()

    def echo_handler(message: str, room_id: str) -> str:
        return f"echo: {message}"

    run_message_loop(connection, echo_handler)

    fake_room = Mock()
    fake_room.room_id = "room-1"
    captured["on_message"]("hi", fake_room)

    fake_room.post_messages.assert_called_once_with("echo: hi")


def test_run_message_loop_falls_back_when_handler_raises():
    connection, captured = _connected_fake_connection()

    def failing_handler(message: str, room_id: str) -> str:
        raise ValueError("boom")

    run_message_loop(connection, failing_handler)

    fake_room = Mock()
    fake_room.room_id = "room-2"
    captured["on_message"]("this breaks the handler", fake_room)

    fake_room.post_messages.assert_called_once_with(FALLBACK_REPLY)


def test_run_message_loop_survives_a_failed_send():
    """A room.post_messages() failure (network blip, expired room, etc.)
    must not escape _on_message -- speakeasypy's own event loop has no
    exception handling around callbacks, so an escaped exception here
    would crash the whole bot, not just this one reply."""
    connection, captured = _connected_fake_connection()

    def echo_handler(message: str, room_id: str) -> str:
        return f"echo: {message}"

    run_message_loop(connection, echo_handler)

    fake_room = Mock()
    fake_room.room_id = "room-3"
    fake_room.post_messages.side_effect = ConnectionError("send failed")

    # Must not raise.
    captured["on_message"]("hi", fake_room)

    fake_room.post_messages.assert_called_once_with("echo: hi")


def test_run_message_loop_requires_a_connected_client():
    connection = SpeakeasyConnection(_FakeSettings())  # connect() never called

    with pytest.raises(RuntimeError):
        run_message_loop(connection, lambda message, room_id: "unused")
