"""Speakeasy connection handling.

Wraps the official `speakeasypy` client: authenticates the bot against
Speakeasy and holds the resulting client for `bot.message_loop` to use.
Contains no answering logic.
"""

import atexit
import logging

from speakeasypy import Speakeasy

from config.settings import Settings

logger = logging.getLogger(__name__)


class SpeakeasyConnection:
    """Holds an authenticated `speakeasypy.Speakeasy` client."""

    def __init__(self, settings: Settings) -> None:
        """Store the settings needed to authenticate (URL, username, password)."""
        self.settings = settings
        self.client: Speakeasy | None = None

    def connect(self) -> Speakeasy:
        """Create and log in the Speakeasy client using SPEAKEASY_URL / BOT_USERNAME / BOT_PASSWORD."""
        kwargs = {
            "host": self.settings.speakeasy_url,
            "username": self.settings.bot_username,
            "password": self.settings.bot_password,
        }
        try:
            # Newer speakeasypy builds crash in `get_logger()` (missing `name`)
            # unless a logger is supplied, so always provide one.
            client = Speakeasy(**kwargs, logger=logging.getLogger("speakeasy"))
        except TypeError:
            # Older (pinned) builds may not accept a `logger` argument.
            client = Speakeasy(**kwargs)
        client.login()  # only keep a client that is actually logged in
        self.client = client
        return client

    def disconnect(self) -> None:
        """Log out the Speakeasy client, if connected.

        `speakeasypy` also registers its own `atexit` logout, so this is
        mainly useful for explicit cleanup (e.g. in tests).
        """
        if self.client is not None:
            self.client.logout()

    def reset(self) -> None:
        """Drop the current client so the next `connect()` starts a fresh
        session -- used when reconnecting.

        No logout request: the old session is usually dead already, and that
        request has no timeout. Instead the client's exit-time logout is
        unregistered and its event stream closed, so that reconnects don't
        pile up clients and open connections.
        """
        client, self.client = self.client, None
        if client is None:
            return
        atexit.unregister(client.logout)
        stream = getattr(client, "sse_client", None)
        response = getattr(stream, "resp", None)
        if response is not None:
            try:
                response.close()
            except Exception:
                logger.debug("Closing the old event stream failed", exc_info=True)
        client.session_token = None
