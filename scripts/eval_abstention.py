#!/usr/bin/env python3
"""Measure how well a configuration abstains on unanswerable questions and answers answerable ones.

Uses the train/dev splits, the magang/MBKM topic set and a hand-written probe set of natural
questions. The locked test split is never read here, so thresholds tuned with this script do not
leak into the final evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agents_pipeline import PolicyExperimentRunner
from src.chunking import chunk_corpus, load_corpus
from src.eval_harness import load_jsonl_rows
from src.llm_backend import ExtractivePolicyBackend
from src.retrieval import PolicyRetrievalIndex, build_index_cache_path

DEFAULT_SETS = (
    "data/benchmark/train.jsonl",
    "data/benchmark/dev.jsonl",
    "data/benchmark/magang_mbkm_eval.jsonl",
    "data/benchmark/abstention_probe.jsonl",
)


def build_runner(corpus_jsonl: str = "corpus_clean.jsonl") -> PolicyExperimentRunner:
    docs = load_corpus(corpus_jsonl)

    def _cached(strategy: str) -> PolicyRetrievalIndex:
        cp = build_index_cache_path(corpus_jsonl, strategy, cache_dir=".cache/retrieval")
        return PolicyRetrievalIndex.load_or_build(lambda: chunk_corpus(docs, strategy), cache_path=cp)  # type: ignore[arg-type]

    return PolicyExperimentRunner(
        docs_by_id={d["doc_id"]: d for d in docs},
        fixed_index=_cached("fixed"),
        heading_index=_cached("heading_aware"),
        hierarchical_index=_cached("hierarchical"),
        base_backend=ExtractivePolicyBackend(),
        peft_backend=ExtractivePolicyBackend(adapter_tag="qlora-train-v1"),
        index_version=f"ugm-v2-{len(docs)}docs",
    )


def evaluate(runner: PolicyExperimentRunner, sets: tuple[str, ...], config_id: str) -> dict[str, Any]:
    report: dict[str, Any] = {"config_id": config_id, "sets": {}, "errors": []}
    for path in sets:
        rows = load_jsonl_rows(path)
        counts = {"answerable": 0, "answered": 0, "unanswerable": 0, "abstained": 0}
        for row in rows:
            resp = runner.run(config_id=config_id, query=row["query"], query_id=row.get("query_id", ""), as_of_date=row.get("as_of_date"))
            abstained = resp.verdict != "supported"
            kind = row["answerability"]
            counts[kind] += 1
            if kind == "answerable" and not abstained:
                counts["answered"] += 1
            elif kind == "unanswerable" and abstained:
                counts["abstained"] += 1
            else:
                report["errors"].append(
                    {
                        "set": Path(path).stem,
                        "query_id": row.get("query_id", ""),
                        "expected": kind,
                        "verdict": resp.verdict,
                        "abstain_reason": resp.abstain_reason,
                        "query": row["query"][:120],
                    }
                )
        report["sets"][Path(path).stem] = {
            **counts,
            "answer_rate": round(counts["answered"] / counts["answerable"], 3) if counts["answerable"] else None,
            "abstain_rate": round(counts["abstained"] / counts["unanswerable"], 3) if counts["unanswerable"] else None,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="B6", choices=["B4", "B5", "B6"])
    parser.add_argument("--out", default=None, help="Optional path for the JSON report")
    parser.add_argument("--show-errors", action="store_true")
    args = parser.parse_args()

    report = evaluate(build_runner(), DEFAULT_SETS, args.config)
    for name, s in report["sets"].items():
        print(
            f"{name:28s} answered {s['answered']:>3}/{s['answerable']:<3} "
            f"abstained {s['abstained']:>3}/{s['unanswerable']:<3}"
        )
    if args.show_errors:
        for e in report["errors"]:
            print(f"  [{e['set']}] {e['query_id']} expected={e['expected']} verdict={e['verdict']} reason={e['abstain_reason']} :: {e['query']}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
