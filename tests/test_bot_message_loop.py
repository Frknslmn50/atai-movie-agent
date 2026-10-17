"""Tests for bot.message_loop's error-handling behavior.

Per CLAUDE.md, the bot must never crash on bad input: a handler that
raises should be caught, logged, and answered with a friendly fallback
instead of taking the bot down. These tests use a mocked speakeasypy
client/room -- no real Speakeasy connection or credentials involved.
"""

from unittest.mock import Mock

import pytest

from bot.connection import SpeakeasyConnection
from bot.message_loop import (
    FALLBACK_REPLY,
    SessionExpiredError,
    listen_forever,
    run_message_loop,
)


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


class _Unauthorized(Exception):
    """Like speakeasypy's UnauthorizedException: carries the HTTP status."""

    status = 401


def test_expired_session_on_send_leaves_the_loop_to_log_in_again():
    connection, captured = _connected_fake_connection()
    run_message_loop(connection, lambda message, room_id: "reply")

    fake_room = Mock()
    fake_room.room_id = "room-4"
    fake_room.post_messages.side_effect = _Unauthorized("401")

    with pytest.raises(SessionExpiredError) as raised:
        captured["on_message"]("hi", fake_room)
    assert raised.value.unsent == [("room-4", "reply")]  # posted after the next login


def test_run_message_loop_requires_a_connected_client():
    connection = SpeakeasyConnection(_FakeSettings())  # connect() never called

    with pytest.raises(RuntimeError):
        run_message_loop(connection, lambda message, room_id: "unused")


class _ReconnectingConnection:
    """Stand-in for SpeakeasyConnection: each connect() makes a fresh mocked
    client whose start_listening() runs the next scripted session."""

    def __init__(self, sessions, failing_logins=0):
        self.client = None
        self.connects = 0
        self.resets = 0
        self._sessions = list(sessions)
        self._failing_logins = failing_logins

    def connect(self):
        self.connects += 1
        if self._failing_logins:
            self._failing_logins -= 1
            raise ConnectionError("login failed")
        client = Mock()
        client.start_listening.side_effect = self._sessions.pop(0)
        self.client = client
        return client

    def reset(self):
        self.resets += 1
        self.client = None


def _stream_drops():
    raise ConnectionError("event stream dropped")


def _stream_ends():
    return None


def test_listen_forever_logs_in_again_after_the_stream_fails():
    connection = _ReconnectingConnection([_stream_drops, _stream_ends])
    sleeps = []

    listen_forever(connection, lambda m, r: "unused", max_restarts=1, sleep=sleeps.append)

    assert connection.connects == 2
    assert connection.resets == 1
    assert sleeps == [1.0]


def test_listen_forever_backs_off_up_to_a_maximum():
    connection = _ReconnectingConnection([_stream_drops] * 4)
    sleeps = []

    listen_forever(
        connection, lambda m, r: "unused", max_restarts=3, max_delay=3.0, sleep=sleeps.append
    )

    assert sleeps == [1.0, 2.0, 3.0]


def test_listen_forever_retries_a_failed_login():
    connection = _ReconnectingConnection([_stream_ends], failing_logins=1)
    sleeps = []

    listen_forever(connection, lambda m, r: "unused", max_restarts=1, sleep=sleeps.append)

    assert connection.connects == 2
    assert sleeps == [1.0]


def test_listen_forever_resets_the_delay_after_a_healthy_session():
    connection = _ReconnectingConnection([_stream_drops, _stream_drops, _stream_drops])
    sleeps = []
    times = iter([0.0, 1.0, 1.0, 500.0, 500.0, 501.0])

    listen_forever(
        connection,
        lambda m, r: "unused",
        max_restarts=2,
        sleep=sleeps.append,
        clock=lambda: next(times),
    )

    # First failure after 1s -> 1s delay; second session ran 499s (healthy)
    # -> the delay goes back to 1s instead of doubling to 2s.
    assert sleeps == [1.0, 1.0]


def test_listen_forever_posts_a_reply_lost_to_an_expired_session():
    def expired():
        raise SessionExpiredError("401", [("room-9", "The factual answer is: X")])

    connection = _ReconnectingConnection([expired, _stream_ends])
    room = Mock()
    room.room_id = "room-9"

    def connect_with_rooms():
        client = _ReconnectingConnection.connect(connection)
        client.get_rooms.return_value = [room]
        return client

    connection.connect = connect_with_rooms
    listen_forever(connection, lambda m, r: "unused", max_restarts=1, sleep=lambda s: None)

    room.post_messages.assert_called_once_with("The factual answer is: X")


def test_reset_drops_the_old_client_without_leaking_it(monkeypatch):
    unregistered = []
    monkeypatch.setattr("bot.connection.atexit.unregister", unregistered.append)
    connection = SpeakeasyConnection(_FakeSettings())
    old = Mock()
    connection.client = old

    connection.reset()

    assert connection.client is None
    assert unregistered == [old.logout]  # no logout request at exit for a dead session
    old.sse_client.resp.close.assert_called_once_with()  # its event stream is closed
    old.logout.assert_not_called()


def test_listen_forever_stops_on_ctrl_c():
    def interrupted():
        raise KeyboardInterrupt

    connection = _ReconnectingConnection([interrupted])
    with pytest.raises(KeyboardInterrupt):
        listen_forever(connection, lambda m, r: "unused", sleep=lambda s: None)
