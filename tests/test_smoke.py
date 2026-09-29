"""Smoke test: confirm the Stage 1 skeleton imports cleanly.

Real Stage 1 test cases (course example questions/SPARQL queries) live in
tests/test_kg_sparql.py.
"""

from config.settings import load_settings


def test_load_settings_returns_settings_object():
    """`load_settings` should always return a `Settings` instance.

    Missing `.env` values just become empty strings at this stage;
    validation is left as a TODO in `config.settings`.
    """
    settings = load_settings()
    assert hasattr(settings, "speakeasy_url")
    assert hasattr(settings, "bot_username")
    assert hasattr(settings, "bot_password")
    assert hasattr(settings, "data_dir")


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
