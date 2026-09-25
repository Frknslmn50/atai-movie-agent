"""Speakeasy connection handling.

Wraps the official `speakeasypy` client: authenticates the bot against
Speakeasy and holds the resulting client for `bot.message_loop` to use.
Contains no answering logic.
"""

from speakeasypy import Speakeasy

from config.settings import Settings


class SpeakeasyConnection:
    """Holds an authenticated `speakeasypy.Speakeasy` client."""

    def __init__(self, settings: Settings) -> None:
        """Store the settings needed to authenticate (URL, username, password)."""
        self.settings = settings
        self.client: Speakeasy | None = None

    def connect(self) -> Speakeasy:
        """Create and log in the Speakeasy client using SPEAKEASY_URL / BOT_USERNAME / BOT_PASSWORD."""
        self.client = Speakeasy(
            host=self.settings.speakeasy_url,
            username=self.settings.bot_username,
            password=self.settings.bot_password,
        )
        self.client.login()
        return self.client

    def disconnect(self) -> None:
        """Log out the Speakeasy client, if connected.

        `speakeasypy` also registers its own `atexit` logout, so this is
        mainly useful for explicit cleanup (e.g. in tests).
        """
        if self.client is not None:
            self.client.logout()
