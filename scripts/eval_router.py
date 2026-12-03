"""Evaluate the Stage 5 routing with the whole bot on tests/router_cases.json.

Run from the repo root (loads the graph, the LLM, the recommender and the documents):

    python -m scripts.eval_router
    python -m scripts.eval_router --json logs/router.json

Each message goes through the bot's real handler in its own chat room; the
category tags are read from the start of the reply ("[FACTUAL] +
[GUARDRAILS] ...") and compared with the expected ones, order included.
Reports the exact matches overall and per group, a confusion count per
category, the time per message and every miss with its reply.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict

CASES_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "router_cases.json")
_PREFIX = re.compile(r"^((?:\[[^\]]+\]\s*\+?\s*)+)")


def tags_of_reply(reply: str) -> list[str]:
    """["FACTUAL", "GUARDRAILS"] from "[FACTUAL] + [GUARDRAILS] ..."."""
    match = _PREFIX.match(reply)
    return re.findall(r"\[([^\]]+)\]", match.group(1)) if match else []


def build_bot(with_llm: bool = True):
    """The handler exactly as main.py builds it, without Speakeasy. Returns (handler, description)."""
    from config.settings import Settings
    from guardrails import LABELS, build_messages
    from kg.graph import load_graph
    from llm import load_label_scorer
    from main import (
        build_guardrails,
        build_handler,
        default_data_dir,
        default_embedding_path,
        default_model_path,
        default_rag_dir,
    )
    from nlq.nlq import build_engine
    from rag import load_rag
    from recsys.catalog import build_catalog
    from recsys.dialogue import Recommender

    data_dir = os.getenv("DATA_DIR") or default_data_dir()
    graph = load_graph(Settings("", "", "", data_dir))
    engine = build_engine(graph)
    model_path = default_model_path() if with_llm else None
    scorer = load_label_scorer(model_path, LABELS, warm_up_messages=build_messages("Hi")) if model_path else None
    recommender = Recommender(build_catalog(graph, engine.index.film_classes, data_dir), llm=scorer)
    rag = load_rag(default_rag_dir(), default_embedding_path(), scorer)
    guard = build_guardrails(engine, scorer, model_path, recommender)
    handler = build_handler(graph, engine, guard, recommender, rag)
    llm = f"LLM on {'GPU' if scorer.on_gpu else 'CPU'}" if scorer else "no LLM"
    return handler, f"{len(graph)} triples; {llm}; documents {'on' if rag else 'OFF'}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the category routing of the whole bot.")
    parser.add_argument("--no-llm", action="store_true", help="rules only (no guardrail LLM, extracted RAG answers)")
    parser.add_argument("--group", default="", help="only cases of this group (olat, factual, rec, guard, rag, mixed)")
    parser.add_argument("--json", default="", help="write the per-message results to this file")
    parser.add_argument("--verbose", action="store_true", help="print every reply, not only the misses")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")

    with open(CASES_PATH, encoding="utf-8") as f:
        cases = [case for case in json.load(f)["cases"] if not args.group or case["group"] == args.group]
    started = time.time()
    handler, description = build_bot(with_llm=not args.no_llm)
    print(f"Bot ready after {time.time() - started:.0f}s: {description}\n")

    results = []
    for number, case in enumerate(cases):
        asked = time.perf_counter()
        reply = handler(case["q"], f"route-{number}")
        seconds = time.perf_counter() - asked
        got = tags_of_reply(reply)
        results.append({**case, "got": got, "reply": reply, "seconds": round(seconds, 2), "ok": got == case["tags"]})
        if args.verbose or got != case["tags"]:
            flag = "ok  " if got == case["tags"] else "MISS"
            print(f"{flag} expected {case['tags']} got {got}  ({seconds:.2f}s)\n     Q: {case['q']}\n     A: {reply}")

    total = len(results)
    correct = sum(r["ok"] for r in results)
    print(f"\n== {correct}/{total} messages with exactly the expected tags")
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_group[r["group"]].append(r)
    for group, rows in by_group.items():
        times = sorted(r["seconds"] for r in rows)
        print(
            f"   {group:8s} {sum(r['ok'] for r in rows):2d}/{len(rows):2d}   "
            f"time p50 {times[len(times) // 2]:.2f}s  max {times[-1]:.2f}s"
        )
    confusion: Counter = Counter()
    for r in results:
        if len(r["tags"]) == 1:
            confusion[(r["tags"][0], " + ".join(r["got"]) or "(no tag)")] += 1
    print("\n   single-category messages: expected -> got")
    for (expected, got), count in sorted(confusion.items()):
        print(f"   {expected:11s} -> {got:24s} {count}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
    return 0 if correct == total else 1


if __name__ == "__main__":
    sys.exit(main())
