"""Application settings, loaded from `.env` via python-dotenv.

Credentials must never be committed: real values live in a git-ignored
`.env` file (see `.env.example` for the expected keys).
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Bot and data configuration read from environment variables."""

    speakeasy_url: str
    bot_username: str
    bot_password: str
    data_dir: str


def load_settings() -> Settings:
    """Read settings from the environment (populated from `.env`).

    TODO: add validation/error handling for missing or empty variables
    once the bot actually needs to fail fast on misconfiguration.
    """
    return Settings(
        speakeasy_url=os.getenv("SPEAKEASY_URL", ""),
        bot_username=os.getenv("BOT_USERNAME", ""),
        bot_password=os.getenv("BOT_PASSWORD", ""),
        data_dir=os.getenv("DATA_DIR", ""),
    )
