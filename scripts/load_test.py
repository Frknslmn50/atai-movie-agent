"""How long do students wait when several chat rooms talk to the bot at once?

speakeasypy answers messages one at a time, in arrival order. This simulates
N rooms whose students each send messages from tests/guardrail_cases.json
with a typing pause in between, all answered by ONE worker running the real
handler (graph + guardrails + LLM). A student's wait is the time from
sending a message to getting the reply, so it includes the queue.

Run from the repo root (loads the graph and the model like main.py):

    python -m scripts.load_test                        # 6 rooms, 8 messages each, 10-40 s pauses
    python -m scripts.load_test --rooms 10 --pause 5 20
    python -m scripts.load_test --rooms 8 --burst-only # only the round start: all rooms at once

Every room sends its first message at t=0 (a round starting), so the first
line of the report is the worst burst. Pauses run in real time by default, so
a run takes a few minutes. --speed > 1 shortens the pauses but NOT the
answering, which makes the load that many times heavier than real students:
use it only as a stress test.
"""

from __future__ import annotations

import argparse
import gc
import queue
import random
import statistics
import threading
import time

from scripts.eval_guardrails import load_cases


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def main() -> int:
    parser = argparse.ArgumentParser(description="Simulate several chat rooms talking to the bot.")
    parser.add_argument("--rooms", type=int, default=6)
    parser.add_argument("--messages", type=int, default=6, help="messages per room")
    parser.add_argument("--pause", type=float, nargs=2, default=(10.0, 40.0), metavar=("MIN", "MAX"),
                        help="seconds a student takes to read the reply and type the next message")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="divide the pauses by this (>1 = heavier than real: a stress test)")
    parser.add_argument("--burst-only", action="store_true", help="only the first message of every room")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-warm-up", action="store_true", help="skip main.warm_up (to measure its effect)")
    args = parser.parse_args()

    from config.settings import Settings
    from guardrails import LABELS, Guardrails, build_messages
    from kg.graph import load_graph
    from llm import load_label_scorer
    from main import build_handler, default_data_dir, default_model_path, needs_scope_check, warm_up
    from nlq.nlq import build_engine

    print("Loading the graph and the model ...")
    graph = load_graph(Settings("", "", "", default_data_dir()))
    engine = build_engine(graph)
    if not args.no_warm_up:
        print(f"Graph warm-up: {warm_up(engine):.1f} s")
    model = default_model_path()
    scorer = load_label_scorer(model, LABELS, warm_up_messages=build_messages("Hi"))
    handler = build_handler(graph, engine, Guardrails(scorer, scope_check=needs_scope_check(model if scorer else None)))

    gc.freeze()  # as main.py does after loading
    rng = random.Random(args.seed)
    texts = [case["text"] for case in load_cases()]
    per_room = 1 if args.burst_only else args.messages
    inbox: queue.Queue = queue.Queue()
    waits: list[tuple[int, int, float, float]] = []  # (room, n, wait, service)
    replied = {room: threading.Event() for room in range(args.rooms)}
    done = threading.Event()

    def worker() -> None:  # speakeasypy: one message at a time, in arrival order
        while not done.is_set():
            try:
                room, n, text, sent = inbox.get(timeout=0.1)
            except queue.Empty:
                continue
            started = time.perf_counter()
            handler(text, f"room{room}")
            finished = time.perf_counter()
            waits.append((room, n, finished - sent, finished - started))
            replied[room].set()

    def student(room: int) -> None:
        for n in range(per_room):
            if n:
                time.sleep(rng.uniform(*args.pause) / args.speed)
            replied[room].clear()
            inbox.put((room, n, rng.choice(texts), time.perf_counter()))
            replied[room].wait()  # read the reply before typing the next message

    threading.Thread(target=worker, daemon=True).start()
    students = [threading.Thread(target=student, args=(r,)) for r in range(args.rooms)]
    for s in students:
        s.start()
    for s in students:
        s.join()
    done.set()

    first = [w for _, n, w, _ in waits if n == 0]
    rest = [w for _, n, w, _ in waits if n > 0]
    service = [s for *_, s in waits]
    print(f"\n== {args.rooms} rooms, {per_room} message(s) each, pauses {args.pause[0]:.0f}-{args.pause[1]:.0f} s")
    print(f"answering alone   p50 {statistics.median(service):.2f} s, p90 {percentile(service, 0.9):.2f} s, max {max(service):.2f} s")
    print(f"round start burst all {len(first)} rooms at once: wait p50 {statistics.median(first):.2f} s, max {max(first):.2f} s")
    if rest:
        print(f"during the round  wait p50 {statistics.median(rest):.2f} s, p90 {percentile(rest, 0.9):.2f} s, "
              f"max {max(rest):.2f} s  ({len(rest)} messages)")
        slow = sum(w > 3.0 for w in rest)
        print(f"slower than 3 s   {slow}/{len(rest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
