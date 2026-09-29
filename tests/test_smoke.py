"""Smoke test: confirm the Stage 1 skeleton imports cleanly.

Real Stage 1 test cases (course example questions/SPARQL queries) live in
tests/test_kg_sparql.py.
"""

import pytest

from config.settings import MissingSettingError, load_settings


def test_load_settings_returns_settings_object():
    """With a fully-populated .env (the dev setup's real state), this
    should return a proper Settings instance with every field filled in."""
    settings = load_settings()
    assert settings.speakeasy_url
    assert settings.bot_username
    assert settings.bot_password
    assert settings.data_dir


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
    """`bot/` and `kg/` should import without error (as `main.py` does).

    Their behavior is covered by real tests elsewhere: bot.message_loop in
    test_bot_message_loop.py (mocked), kg.graph/kg.sparql in
    test_kg_sparql.py (real dataset, slow).
    """
    import bot.connection  # noqa: F401
    import bot.message_loop  # noqa: F401
    import kg.graph  # noqa: F401
    import kg.sparql  # noqa: F401
