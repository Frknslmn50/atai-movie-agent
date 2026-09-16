"""Speakeasy connection handling.

Responsible for authenticating the bot against Speakeasy and holding
whatever session/client object the rest of `bot/` needs to poll rooms
and send messages. Contains no answering logic.
"""

from config.settings import Settings


class SpeakeasyConnection:
    """Represents an authenticated session with the Speakeasy platform.

    TODO: figure out the actual Speakeasy client/SDK (or raw HTTP API) once
    available, and replace this stub with real login/session handling.
    """

    def __init__(self, settings: Settings) -> None:
        """Store the settings needed to authenticate (URL, username, password).

        TODO: validate settings and open a session/client here once the
        Speakeasy API details are known.
        """
        self.settings = settings

    def connect(self) -> None:
        """Authenticate against Speakeasy using SPEAKEASY_URL / BOT_USERNAME / BOT_PASSWORD.

        TODO: implement the actual login call against Speakeasy.
        """
        raise NotImplementedError

    def disconnect(self) -> None:
        """Close the session/client cleanly.

        TODO: implement once a real session object exists.
        """
        raise NotImplementedError
