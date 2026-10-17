"""Smoke test: confirm the Stage 1 skeleton imports cleanly.

Real Stage 1 test cases (course example questions/SPARQL queries) live in
tests/test_kg_sparql.py.
"""

import pytest

from config.settings import MissingSettingError, load_settings

_ENV = {
    "SPEAKEASY_URL": "https://example.invalid",
    "BOT_USERNAME": "test-bot",
    "BOT_PASSWORD": "test-password",
    "DATA_DIR": "/data",
}


def test_load_settings_returns_settings_object(monkeypatch):
    """With every variable set, this should return a proper Settings
    instance with every field filled in (no real .env needed)."""
    for name, value in _ENV.items():
        monkeypatch.setenv(name, value)
    settings = load_settings()
    assert settings.speakeasy_url == "https://example.invalid"
    assert settings.bot_username == "test-bot"
    assert settings.bot_password == "test-password"
    assert settings.data_dir == "/data"


def test_load_settings_uses_fallbacks_when_the_environment_is_empty(monkeypatch):
    """The grader can't pass environment variables: main.py's constants are
    passed as fallbacks instead."""
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    settings = load_settings(
        {"speakeasy_url": "u", "bot_username": "b", "bot_password": "p", "data_dir": "d"}
    )
    assert (settings.speakeasy_url, settings.bot_username, settings.data_dir) == ("u", "b", "d")


def test_load_settings_raises_when_a_required_value_is_missing(monkeypatch):
    """A missing/empty required .env value should fail fast and clearly,
    rather than silently becoming "" and causing a confusing error deep in
    some other module later (this happened for real with DATA_DIR)."""
    monkeypatch.setenv("SPEAKEASY_URL", "https://example.invalid")
    monkeypatch.setenv("BOT_USERNAME", "test-bot")
    monkeypatch.setenv("BOT_PASSWORD", "test-password")
    monkeypatch.delenv("DATA_DIR", raising=False)

    with pytest.raises(MissingSettingError, match="DATA_DIR"):
        load_settings()


def test_modules_import_cleanly():
    """`bot/`, `kg/`, `nlq/` and `main` should import without error.

    Their behavior is covered by real tests elsewhere: bot.message_loop in
    test_bot_message_loop.py (mocked), kg.graph/kg.sparql in
    test_kg_graph.py / test_kg_sparql.py, nlq in test_nlq.py.
    """
    import bot.connection  # noqa: F401
    import bot.message_loop  # noqa: F401
    import kg.graph  # noqa: F401
    import kg.sparql  # noqa: F401
    import main  # noqa: F401
    import nlq.nlq  # noqa: F401
