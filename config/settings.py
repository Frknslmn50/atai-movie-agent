"""Application settings, loaded from `.env` via python-dotenv.

Credentials must never be committed: real values live in a git-ignored
`.env` file (see `.env.example` for the expected keys).
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# Maps each Settings field to the .env variable name it comes from.
_REQUIRED_ENV_VARS = {
    "speakeasy_url": "SPEAKEASY_URL",
    "bot_username": "BOT_USERNAME",
    "bot_password": "BOT_PASSWORD",
    "data_dir": "DATA_DIR",
}


@dataclass(frozen=True)
class Settings:
    """Bot and data configuration read from environment variables."""

    speakeasy_url: str
    bot_username: str
    bot_password: str
    data_dir: str


class MissingSettingError(RuntimeError):
    """Raised when a required `.env` variable is missing or empty."""


def find_data_dir(candidates: list[str], base: str, marker: str = "graph.nt") -> str:
    """First candidate folder that contains `marker`, else the first candidate.

    Relative candidates resolve against `base` (absolute ones are kept).
    """
    paths = [os.path.normpath(os.path.join(base, c)) for c in candidates]
    for path in paths:
        if os.path.isfile(os.path.join(path, marker)):
            return path
    return paths[0]


def load_settings(fallbacks: dict[str, str] | None = None) -> Settings:
    """Read settings from the environment (populated from `.env`).

    `fallbacks` (keyed by Settings field name) fills in anything the
    environment doesn't provide. The course's automated grader can't pass
    environment variables, so `main.py` supplies its credentials this way.

    Raises:
        MissingSettingError: if any required variable is missing/empty --
            fails fast with a clear message rather than letting downstream
            code (e.g. rdflib trying to open an empty DATA_DIR path) fail
            with a confusing, unrelated-looking error.
    """
    fallbacks = fallbacks or {}
    values = {
        field: os.getenv(env_name, "") or fallbacks.get(field, "")
        for field, env_name in _REQUIRED_ENV_VARS.items()
    }

    missing = [
        env_name for field, env_name in _REQUIRED_ENV_VARS.items() if not values[field]
    ]
    if missing:
        raise MissingSettingError(
            "Missing required .env value(s): "
            + ", ".join(missing)
            + ". Copy .env.example to .env and fill them in."
        )

    return Settings(**values)
