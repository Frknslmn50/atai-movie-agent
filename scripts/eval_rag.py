"""Evaluate the Stage 5 RAG pipeline on tests/rag_cases.json.

Run from the repo root:

    python -m scripts.eval_rag --retrieval            # retrieval only: tf-idf, BM25, dense, hybrid
    python -m scripts.eval_rag                        # the whole pipeline with the LLM (needs a GPU to be quick)
    python -m scripts.eval_rag --split new --json logs/rag_new.json

Retrieval is measured with the course script's metrics (Section 5.3):
Recall@k (is a gold unit among the first k?) and MRR (how far up is the
first one?), once per ranking function. A retrieved unit counts when it is
one of the case's gold citations or a part of one (Article 5(1)(c) for
Article 5(1)).

The pipeline is measured per question: did it answer from the right source,
cite a gold unit, and does the answer contain the expected phrases; for
questions the documents don't answer: did it stay silent. Times are per
question, the LLM included.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

CASES_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "rag_cases.json")


def cite_matches(predicted: str, gold: list[str]) -> bool:
    """`predicted` is a gold unit or a part of one."""
    return any(predicted == unit or predicted.startswith(unit + "(") for unit in gold)


def _plain(text: str) -> str:
    return "".join(text.lower().replace(",", " ").split())


def contains_all(answer: str, must: list[str]) -> list[str]:
    """The `must` entries (|-separated alternatives) that the answer lacks; spaces and commas don't matter."""
    plain = _plain(answer)
    return [group for group in must if not any(_plain(alternative) in plain for alternative in group.split("|"))]


def load_cases(split: str) -> list[dict]:
    with open(CASES_PATH, encoding="utf-8") as f:
        data = json.load(f)
    splits = ["dev", "new"] if split == "all" else [split]
    return [dict(case, split=name) for name in splits for case in data[name]]


def retrieval_table(retriever, cases: list[dict], ks=(1, 3, 5, 8)) -> None:
    """Recall@k and MRR per ranking function, searching the case's own source."""
    from rag.retriever import CONVEX, DENSE, HYBRID, RRF, SPARSE, TFIDF

    positives = [case for case in cases if case["source"] != "none"]
    rows = [("tf-idf cosine", TFIDF, None), ("BM25", SPARSE, None)]
    if retriever.dense is not None:
        rows += [("dense", DENSE, None), ("hybrid, rank fusion", HYBRID, RRF), ("hybrid, convex", HYBRID, CONVEX)]
    print(f"Retrieval on {len(positives)} questions with a gold unit")
    print(f"{'ranking':22s}" + "".join(f"  R@{k}" for k in ks) + "    MRR")
    default_fusion = retriever.fusion
    for name, mode, fusion in rows:
        retriever.fusion = fusion or default_fusion
        ranks = []
        for case in positives:
            hits = retriever.rank(case["q"]).top([case["source"]], k=10, mode=mode)
            ranks.append(next((i for i, hit in enumerate(hits, 1) if cite_matches(hit.chunk.cite, case["cite"])), None))
        recalls = "".join(f"  {sum(1 for r in ranks if r and r <= k) / len(ranks):.2f}" for k in ks)
        print(f"{name:22s}{recalls}   {sum(1 / r for r in ranks if r) / len(ranks):.3f}")
    retriever.fusion = default_fusion
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers of the RAG pipeline.")
    parser.add_argument("--split", default="dev", choices=["dev", "new", "all"])
    parser.add_argument("--retrieval", action="store_true", help="only the retrieval table (no LLM)")
    parser.add_argument("--no-llm", action="store_true", help="answers without the LLM (best passage, extracted)")
    parser.add_argument("--only", default="", help="only cases of this source (act, encyclical, script, none)")
    parser.add_argument("--match", default="", help="only questions containing this text")
    parser.add_argument("--json", default="", help="write the per-question results to this file")
    parser.add_argument("--verbose", action="store_true", help="print every answer, not only the misses")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")

    from main import default_embedding_path, default_model_path, default_rag_dir
    from rag import load_rag

    started = time.time()
    llm = None
    if not (args.retrieval or args.no_llm):
        from guardrails import LABELS, build_messages
        from llm import load_label_scorer

        llm = load_label_scorer(default_model_path(), LABELS, warm_up_messages=build_messages("Hi"))
    answerer = load_rag(default_rag_dir(), default_embedding_path(), llm)
    if answerer is None:
        print("No RAG documents found (see README, 'RAG documents').")
        return 2
    retriever = answerer.retriever
    print(
        f"Loaded in {time.time() - started:.0f}s: {len(retriever.chunks)} chunks; "
        f"embeddings {'on' if retriever.dense is not None else 'off'}; "
        f"LLM {('GPU' if llm.on_gpu else 'CPU') if llm else 'off'}; answers "
        f"{'generated' if answerer.use_llm else 'extracted'}\n"
    )
    cases = [
        case
        for case in load_cases(args.split)
        if (not args.only or case["source"] == args.only) and args.match.lower() in case["q"].lower()
    ]
    retrieval_table(retriever, cases)
    if args.retrieval:
        return 0

    results = []
    for case in cases:
        candidate = answerer.is_candidate(case["q"])
        answer = answerer.answer(case["q"]) if candidate else None
        found = bool(answer and answer.found)
        row = {
            "q": case["q"], "source": case["source"], "candidate": candidate, "found": found,
            "seconds": round(answer.seconds, 2) if answer else 0.0,
            "reply": answer.reply if found else "", "trace": list(answer.trace) if answer else [],
            "mode": answer.mode if found else "",
        }
        if case["source"] == "none":
            row["ok"] = not found
        else:
            row["source_ok"] = found and answer.chunk.source == case["source"]
            row["cite_ok"] = row["source_ok"] and cite_matches(answer.chunk.cite, case["cite"])
            row["missing"] = contains_all(answer.text, case.get("must", [])) if found else case.get("must", [])
            row["ok"] = row["cite_ok"] and not row["missing"]
        results.append(row)
        if args.verbose or not row["ok"]:
            flag = "ok  " if row["ok"] else "MISS"
            print(f"{flag} [{case['source']}] {case['q']}")
            print(f"       -> {row['reply'] or '(no answer)'}  [{'; '.join(row['trace'])}] {row['seconds']}s")
            if case["source"] != "none" and not row["ok"]:
                print(f"       gold {case['cite']}; missing phrases {row['missing']}")

    print()
    for source in ("act", "encyclical", "script"):
        rows = [row for row in results if row["source"] == source]
        if rows:
            print(
                f"{source:10s} {len(rows):3d} questions: right source {sum(r['source_ok'] for r in rows)}, "
                f"gold citation {sum(r['cite_ok'] for r in rows)}, citation and phrases {sum(r['ok'] for r in rows)}"
            )
    negatives = [row for row in results if row["source"] == "none"]
    if negatives:
        print(
            f"{'none':10s} {len(negatives):3d} questions: {sum(not r['candidate'] for r in negatives)} stopped before "
            f"the LLM, {sum(r['ok'] for r in negatives)} left unanswered"
        )
    answered = [row for row in results if row["found"]]
    if answered:
        times = sorted(row["seconds"] for row in results if row["candidate"])
        print(
            f"answers written by the LLM: {sum(r['mode'] == 'llm' for r in answered)} of {len(answered)}; "
            f"time per question p50 {times[len(times) // 2]:.2f}s, p90 {times[int(len(times) * 0.9)]:.2f}s, "
            f"max {times[-1]:.2f}s"
        )
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
    return 0 if all(row["ok"] for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
