"""Repository hygiene checks.

A regex in nlq/relations.py once contained literal backspace characters
(written where `\\b` was meant), which silently disabled the decade filter.
Invisible control characters never belong in source files.
"""

import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".cache", "logs", "dataset"}
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _source_files():
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            if name.endswith((".py", ".md", ".txt", ".ini", ".example")):
                yield os.path.join(root, name)


@pytest.mark.parametrize("path", sorted(_source_files()), ids=lambda p: os.path.relpath(p, REPO))
def test_no_invisible_control_characters(path):
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            assert not CONTROL.search(line), f"control character on line {number}: {line!r}"
