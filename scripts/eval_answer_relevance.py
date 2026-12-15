#!/usr/bin/env python3
"""Check whether answers actually address the question, not only whether the system answers.

eval_abstention.py counts any SUPPORTED answer to an answerable question as a success, even when the
quoted passage is about something else (a letterhead, an unrelated regulation). This script judges
the content. In data/benchmark/relevance_probe.jsonl each answerable question carries a `must_match`
regex for a passage that really answers it (checked to exist in the corpus); in the train, dev and
magang/MBKM sets the answer must cite one of the question's gold_doc_ids. Each response is one of:

  correct        answerable, SUPPORTED, and the answer matches must_match / cites a gold document
  wrong_confident SUPPORTED but off-topic: answerable without a match, or unanswerable at all
  abstained      answerable, but the system declined
  correct_abstain unanswerable and declined

wrong_confident is the number to drive down: it is a confident answer the user cannot trust.
The locked test split is never read here.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_abstention import build_runner  # noqa: E402
from src.eval_harness import load_jsonl_rows  # noqa: E402

DEFAULT_SETS = (
    "data/benchmark/relevance_probe.jsonl",
    "data/benchmark/magang_mbkm_eval.jsonl",
    "data/benchmark/dev.jsonl",
    "data/benchmark/train.jsonl",
)


def classify(row: dict, resp) -> str:
    supported = resp.verdict == "supported"
    if row["answerability"] == "unanswerable":
        return "wrong_confident" if supported else "correct_abstain"
    if not supported:
        return "abstained"
    if row.get("must_match"):
        ok = re.search(row["must_match"], resp.answer, re.IGNORECASE)
    else:
        ok = {c.doc_id for c in resp.citations} & set(row.get("gold_doc_ids") or [])
    return "correct" if ok else "wrong_confident"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="B6", choices=["B4", "B5", "B6"])
    parser.add_argument("--sets", nargs="+", default=list(DEFAULT_SETS))
    parser.add_argument("--out", default=None, help="Optional path for the JSON report")
    parser.add_argument("--show", action="store_true", help="Print every answer")
    args = parser.parse_args()

    runner = build_runner()
    results = []
    for path in args.sets:
        for row in load_jsonl_rows(path):
            resp = runner.run(config_id=args.config, query=row["query"], as_of_date=row.get("as_of_date"))
            results.append({"set": Path(path).stem, "query_id": row["query_id"], "query": row["query"],
                            "answerability": row["answerability"], "label": classify(row, resp),
                            "verdict": resp.verdict, "abstain_reason": resp.abstain_reason, "answer": resp.answer})

    counts: dict[str, int] = {}
    print(f"{'set':<20} {'correct':>8} {'abstain(ans)':>13} {'wrong_conf':>11} {'abstain(una)':>13}")
    for set_name in dict.fromkeys(r["set"] for r in results):
        rs = [r for r in results if r["set"] == set_name]
        c = {k: sum(1 for r in rs if r["label"] == k) for k in ("correct", "abstained", "wrong_confident", "correct_abstain")}
        n_ans = sum(1 for r in rs if r["answerability"] == "answerable")
        print(f"{set_name:<20} {c['correct']:>4}/{n_ans:<3} {c['abstained']:>9}/{n_ans:<3} {c['wrong_confident']:>7}/{len(rs):<3} "
              f"{c['correct_abstain']:>9}/{len(rs) - n_ans:<3}")
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + v
    print(f"TOTAL wrong_confident: {counts.get('wrong_confident', 0)}/{len(results)}   "
          f"correct: {counts.get('correct', 0)}   correct_abstain: {counts.get('correct_abstain', 0)}")
    for r in results:
        if args.show or r["label"] not in ("correct", "correct_abstain"):
            print(f"  [{r['label']}] {r['set']}/{r['query_id']} {r['query'][:110]!r} reason={r['abstain_reason']!r}")
            if args.show:
                print("      " + r["answer"][:300].replace("\n", " / "))
    if args.out:
        Path(args.out).write_text(json.dumps({"counts": counts, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
