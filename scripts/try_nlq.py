"""Interactive tester for the Stage 2 question answering (no bot, no network).

Run: python -m scripts.try_nlq   (from the repo root)

Every question/answer (with a short id) is appended to logs/qa_log.jsonl (git-ignored) for
later review (see scripts/review_log.py). Commands at the prompt:
    !bad [note]    flag the last answer as wrong, optionally with a note
    !good          flag the last answer as correct
    quit / exit    leave
"""

import json
import os
import time
import uuid
from datetime import datetime

from config.settings import Settings
from kg.graph import load_graph
from main import default_data_dir
from nlq.nlq import answer, build_engine

LOG_PATH = os.path.join("logs", "qa_log.jsonl")


def log(record: dict) -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    data_dir = os.getenv("DATA_DIR") or default_data_dir()
    print(f"Loading graph from {data_dir} (first run ~2 min, then ~15-30 s from cache)...")
    # Only the data path matters here; no bot credentials are needed.
    g = load_graph(Settings("", "", "", data_dir), background_cache_write=False)
    e = build_engine(g)
    print("Ready. Type a question (!bad / !good to flag the last answer, quit to exit).")
    last: dict | None = None
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() in ("quit", "exit"):
            break
        if q.startswith(("!bad", "!good")):
            if last is None:
                print("Nothing to flag yet.")
                continue
            verdict, _, note = q[1:].partition(" ")
            log({"time": datetime.now().isoformat(timespec="seconds"),
                 "flag": verdict, "note": note.strip(), "id": last["id"],
                 "question": last["question"], "answer": last["answer"]})
            print(f"Flagged as {verdict}.")
            continue
        start = time.time()
        reply = answer(e, q)
        elapsed = round(time.time() - start, 3)
        print(reply)
        last = {"time": datetime.now().isoformat(timespec="seconds"),
                "id": uuid.uuid4().hex[:8], "question": q, "answer": reply, "seconds": elapsed}
        log(last)


if __name__ == "__main__":
    main()
