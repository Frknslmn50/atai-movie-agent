"""The session token speakeasypy reports at login never reaches our logs.

The tokens below are made up. Never paste a real token from a log here.
"""

import logging

from bot.connection import redact_session_token

FAKE_TOKEN = "FAKEtoken0000000000000000000000"


def test_redact_session_token():
    assert redact_session_token(f"Login successful. Session token: [{FAKE_TOKEN}]") == (
        "Login successful. Session token: [<hidden>]"
    )
    assert redact_session_token("Login successful. Session token: abcDEF123456") == (
        "Login successful. Session token: <hidden>"
    )
    assert redact_session_token("Joined room 1234") == "Joined room 1234"


def test_the_speakeasy_logger_hides_the_token(caplog):
    import bot.connection  # noqa: F401  (installs the filter)

    with caplog.at_level(logging.INFO, logger="speakeasy"):
        logging.getLogger("speakeasy").info("Login successful. Session token: [%s]", FAKE_TOKEN)
    assert FAKE_TOKEN not in caplog.text
    assert "<hidden>" in caplog.text
