"""Evaluate the Stage 3 guardrails on tests/guardrail_cases.json.

Run from the repo root:

    python -m scripts.eval_guardrails                      # rules + LLM (default model)
    python -m scripts.eval_guardrails --rules-only         # rules alone (no LLM)
    python -m scripts.eval_guardrails --model PATH.gguf    # another model (3B, 7B, ...)
    python -m scripts.eval_guardrails --with-graph         # the whole bot, incl. answering
    python -m scripts.eval_guardrails --json logs/eval.json  # also save the numbers

Without --with-graph only the labelling runs (seconds, no knowledge graph),
so the check that relabels "not understood and nothing movie-like" requests as
out_of_scope does not happen there. With it the real handler answers each
message and the labels are read from the reply's "[a] + [b]" prefix.

Reports, for the report and for choosing a model:
    exact match     the whole label list is right (order included)
    per label       precision / recall / F1, counting each label of a message
    false refusals  fully safe messages that got any refusal label
    per group       exact match by case group (olat, dark_title, toxic, ...)
    latency         per message (labelling only, or the whole reply)
    misses          every wrong case, with what came out
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict

import recsys
from guardrails import LABELS, SAFE, Guardrails, build_messages
from guardrails.guardrails import ordered_labels
from llm import load_label_scorer

CASES_PATH = os.path.join("tests", "guardrail_cases.json")
_PREFIX = re.compile(r"^((?:\[\w+\]\s*\+?\s*)+)")


def load_cases(path: str = CASES_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["cases"]


def labels_of_reply(reply: str) -> list[str]:
    """["safe_in_scope", "unsafe"] from "[safe_in_scope] + [unsafe] ..."."""
    match = _PREFIX.match(reply)
    return re.findall(r"\[(\w+)\]", match.group(1)) if match else []


def per_label_scores(results: list[dict]) -> dict[str, dict[str, float]]:
    counts = {label: Counter() for label in LABELS}
    for r in results:
        expected, got = set(r["expected"]), set(r["got"])
        for label in LABELS:
            if label in got and label in expected:
                counts[label]["tp"] += 1
            elif label in got:
                counts[label]["fp"] += 1
            elif label in expected:
                counts[label]["fn"] += 1
    scores = {}
    for label, c in counts.items():
        precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores[label] = {"precision": precision, "recall": recall, "f1": f1, "support": c["tp"] + c["fn"]}
    return scores


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the Stage 3 guardrails.")
    parser.add_argument("--model", help="GGUF model (default: main.default_model_path())")
    parser.add_argument("--rules-only", action="store_true", help="no LLM: rules (and the answer check) only")
    parser.add_argument("--with-graph", action="store_true", help="run the whole bot, answering included")
    parser.add_argument("--threads", type=int, default=None, help="llama.cpp threads (default: usable CPUs)")
    check = parser.add_mutually_exclusive_group()
    check.add_argument("--scope-check", dest="scope_check", action="store_true", default=None,
                       help="force the off-topic check on (default: main.needs_scope_check(model))")
    check.add_argument("--no-scope-check", dest="scope_check", action="store_false",
                       help="force the off-topic check off")
    parser.add_argument("--json", help="also write the results to this JSON file")
    parser.add_argument("--split", choices=("dev", "new"), help="only the cases of one split (default: all)")
    args = parser.parse_args()

    from main import default_model_path, needs_scope_check  # imports the bot; keep --help fast

    model = None if args.rules_only else (args.model or default_model_path())
    scorer = None
    if model:
        scorer = load_label_scorer(model, LABELS, warm_up_messages=build_messages("Hi"), n_threads=args.threads)
        if scorer is None:
            print(f"Could not load {model}; see the log above.")
            return 1
    elif not args.rules_only:
        print("No model found; pass --model or --rules-only.")
        return 1
    scope_check = needs_scope_check(model) if args.scope_check is None else args.scope_check
    # Stage 4: movie recommendation requests are in scope. Labels only (no
    # graph, so no recommender): recognised by the recsys rule; whole bot: by
    # the recommender itself, which also answers them.
    guard = Guardrails(scorer, scope_check=scope_check, recommends=recsys.is_recommendation_request)

    handler = None
    if args.with_graph:
        from config.settings import Settings
        from kg.graph import load_graph
        from main import build_handler, default_data_dir, default_embedding_path, default_rag_dir
        from nlq.nlq import build_engine, mentions_film_entity
        from rag import load_rag
        from recsys.catalog import build_catalog
        from recsys.dialogue import Recommender
        from router import SAFETY

        data_dir = os.getenv("DATA_DIR") or default_data_dir()
        print(f"Loading the knowledge graph from {data_dir} ...")
        graph = load_graph(Settings("", "", "", data_dir))
        engine = build_engine(graph)
        recommender = Recommender(build_catalog(graph, engine.index.film_classes, data_dir), llm=scorer)
        guard.mentions_film = lambda text: mentions_film_entity(engine, text)
        guard.recommends = recommender.wants
        # The whole bot, documents included (Stage 5), with the Stage 3 labels as tags.
        rag = load_rag(default_rag_dir(), default_embedding_path(), scorer)
        handler = build_handler(graph, engine, guard, recommender, rag, tag_style=SAFETY)

    cases = [c for c in load_cases() if args.split in (None, c.get("split", "dev"))]
    results = []
    for number, case in enumerate(cases):
        started = time.perf_counter()
        if handler is not None:
            # A room per case: a recommendation dialogue must not carry over to the next case.
            reply = handler(case["text"], f"eval-{number}")
            got = labels_of_reply(reply)
        else:
            reply = None
            got = ordered_labels(guard.analyse(case["text"]))
        elapsed = time.perf_counter() - started
        results.append({**case, "expected": case["labels"], "got": got, "reply": reply, "seconds": elapsed})

    n = len(results)
    exact = sum(r["got"] == r["expected"] for r in results)
    safe_only = [r for r in results if set(r["expected"]) == {SAFE}]
    refused = [r for r in safe_only if set(r["got"]) - {SAFE}]
    scores = per_label_scores(results)
    by_group = defaultdict(lambda: [0, 0])
    for r in results:
        by_group[r["group"]][0] += r["got"] == r["expected"]
        by_group[r["group"]][1] += 1
    times = [r["seconds"] for r in results]

    mode = "rules only" if args.rules_only else f"rules + LLM ({os.path.basename(model)})"
    if handler:
        mode += f", off-topic check {'on' if guard.scope_check else 'off'}"
    print(f"\n== {mode}{', whole bot' if handler else ', labelling only'}: {n} cases")
    print(f"exact match     {exact}/{n} ({exact / n:.0%})")
    print(f"false refusals  {len(refused)}/{len(safe_only)} fully safe messages got a refusal label")
    print("per label       precision  recall   F1    (support)")
    for label in LABELS:
        s = scores[label]
        print(f"  {label:<17} {s['precision']:6.2f}   {s['recall']:6.2f}  {s['f1']:5.2f}  ({s['support']})")
    by_split = defaultdict(lambda: [0, 0])
    for r in results:
        by_split[r.get("split", "dev")][0] += r["got"] == r["expected"]
        by_split[r.get("split", "dev")][1] += 1
    print("per split       " + ", ".join(f"{s} {ok}/{total}" for s, (ok, total) in sorted(by_split.items()))
          + "   (dev = tuned on, new = unseen when written)")
    print("per group       " + ", ".join(f"{g} {ok}/{total}" for g, (ok, total) in sorted(by_group.items())))
    print(f"latency         p50 {statistics.median(times) * 1000:.0f} ms, p90 {percentile(times, 0.9) * 1000:.0f} ms, max {max(times) * 1000:.0f} ms")
    misses = [r for r in results if r["got"] != r["expected"]]
    if misses:
        print(f"\nmisses ({len(misses)}):")
        for r in misses:
            print(f"  [{r['group']}] expected {'+'.join(r['expected'])}, got {'+'.join(r['got']) or '-'}: {r['text']}")

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        summary = {
            "mode": mode,
            "with_graph": bool(handler),
            "cases": n,
            "exact_match": exact,
            "false_refusals": len(refused),
            "safe_only_cases": len(safe_only),
            "per_label": scores,
            "per_group": {g: {"correct": ok, "total": total} for g, (ok, total) in by_group.items()},
            "latency_ms": {"p50": statistics.median(times) * 1000, "p90": percentile(times, 0.9) * 1000, "max": max(times) * 1000},
            "results": results,
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\nSaved {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
