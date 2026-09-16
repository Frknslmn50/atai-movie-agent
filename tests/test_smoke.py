"""Smoke test: confirm the Stage 1 skeleton imports cleanly.

TODO: replace/extend with real test cases built from the example
questions and SPARQL queries on the course project page, once
`kg.graph` and `kg.sparql` are implemented.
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


def test_stub_modules_import_cleanly():
    """The Stage 1 stub modules should import without error.

    Their functions raise `NotImplementedError` when *called*, but simply
    importing them (as `main.py` will) must not fail.
    """
    import bot.connection  # noqa: F401
    import bot.message_loop  # noqa: F401
    import kg.graph  # noqa: F401
    import kg.sparql  # noqa: F401
