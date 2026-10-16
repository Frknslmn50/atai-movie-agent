"""Regression set: questions the bot answered correctly when it was built.

`tests/regression_cases.json` holds two lists:
- "pass": question -> the reply that was verified against ground truth
  computed independently of `nlq/` (by the nlq-tester agents). These must
  never break.
- "pending": known failures with the expected answers. Not asserted here;
  `python -m scripts.regress` reports which ones a change has fixed.

Ratchet: when you fix a pending case, move it to "pass" in the same commit.
"""

import pytest

from nlq.nlq import answer
from tests.regression_utils import canon, load_cases

CASES = load_cases()


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES["pass"], ids=lambda c: c["q"][:70])
def test_previously_correct_answers_still_correct(real_engine, case):
    reply = answer(real_engine, case["q"])
    assert canon(reply) == canon(case["expected"]), (
        f"{case['q']!r}\n  expected: {case['expected'][:200]}\n  got:      {reply[:200]}"
    )
