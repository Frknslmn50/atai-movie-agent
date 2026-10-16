"""Print flagged Q&A pairs from logs/qa_log.jsonl.

Run: python -m scripts.review_log [bad|good|all]   (default: bad)

Flags are matched to their answer by id; older flags without an id are
matched to the latest earlier answer to the same question.
"""

import json
import sys

LOG_PATH = "logs/qa_log.jsonl"


def main(want: str = "bad") -> None:
    answers: dict[str, dict] = {}
    latest_by_question: dict[str, dict] = {}
    flags = []
    with open(LOG_PATH, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if "flag" in rec:
                flags.append(rec)
            else:
                if "id" in rec:
                    answers[rec["id"]] = rec
                latest_by_question[rec["question"]] = rec
    shown = 0
    for flag in flags:
        if want != "all" and flag["flag"] != want:
            continue
        match = answers.get(flag.get("id")) or latest_by_question.get(flag["question"], {})
        print(f"[{flag['flag'].upper()}] {flag['question']}")
        print(f"  answer: {flag.get('answer') or match.get('answer', '?')}")
        if flag["note"]:
            print(f"  note:   {flag['note']}")
        shown += 1
    print(f"\n{shown} flagged ({len(flags)} flags, {len(latest_by_question)} distinct questions logged).")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bad")
