"""Replay the regression set and show what a change did.

Run from the repo root:

    python -m scripts.regress            # report only
    python -m scripts.regress --accept   # also save today's answers as the baseline

Reports four lists:
    REGRESSIONS   passed before, wrong now (blocks a commit)
    FIXED         known failures (pending) that now pass: move them to "pass"
    CHANGED       any answer that differs from the saved baseline; read these
                  by hand, a wrong answer is worse than "couldn't find"
    SLOW          answers that took more than 3 seconds

The baseline lives in logs/regress_baseline.json (git-ignored).
"""

import gc
import json
import os
import sys
import time

from config.settings import Settings
from kg.graph import load_graph
from main import default_data_dir
from nlq.nlq import answer, build_engine
from tests.regression_utils import canon, covers, load_cases

BASELINE_PATH = os.path.join("logs", "regress_baseline.json")
SLOW_SECONDS = 3.0


def main() -> None:
    cases = load_cases()
    data_dir = os.getenv("DATA_DIR") or default_data_dir()
    engine = build_engine(load_graph(Settings("", "", "", data_dir)))
    # As in main.py: without this, a multi-second garbage collection over the
    # graph's objects lands on one early question and shows up as SLOW.
    gc.freeze()

    baseline = {}
    if os.path.exists(BASELINE_PATH):
        with open(BASELINE_PATH, encoding="utf-8") as f:
            baseline = json.load(f)

    today: dict[str, str] = {}
    regressions, fixed, changed, slow = [], [], [], []
    for case in cases["pass"] + cases["pending"]:
        question = case["q"]
        start = time.time()
        reply = answer(engine, question)
        elapsed = time.time() - start
        today[question] = reply
        if elapsed > SLOW_SECONDS:
            slow.append((question, elapsed))
        if "expected" in case:
            if canon(reply) != canon(case["expected"]):
                regressions.append((question, case["expected"], reply))
        elif covers(reply, case["expected_items"]):
            fixed.append(question)
        if question in baseline and canon(baseline[question]) != canon(reply):
            changed.append((question, baseline[question], reply))

    def show(title: str, rows, fmt) -> None:
        print(f"\n== {title}: {len(rows)}")
        for row in rows:
            print(fmt(row))

    clip = lambda text: text[:110]  # noqa: E731
    show("REGRESSIONS", regressions, lambda r: f"- {r[0]}\n    was: {clip(r[1])}\n    now: {clip(r[2])}")
    show("FIXED (move to pass)", fixed, lambda q: f"- {q}")
    show("CHANGED vs baseline", changed, lambda r: f"- {r[0]}\n    was: {clip(r[1])}\n    now: {clip(r[2])}")
    show("SLOW", slow, lambda r: f"- {r[1]:.1f}s {r[0]}")
    print(f"\n{len(cases['pass'])} must-pass, {len(cases['pending'])} pending replayed.")

    if "--accept" in sys.argv:
        os.makedirs("logs", exist_ok=True)
        with open(BASELINE_PATH, "w", encoding="utf-8") as f:
            json.dump(today, f, ensure_ascii=False, indent=1)
        print(f"Baseline saved to {BASELINE_PATH}.")
    if regressions:
        sys.exit(1)


if __name__ == "__main__":
    main()
