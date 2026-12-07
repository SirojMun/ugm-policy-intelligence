#!/usr/bin/env python3
"""Evaluate retrieval & QA quality specifically on Magang, Kerja Praktik/PKL, and MBKM topics."""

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
from src.eval_harness import aggregate_scores, load_jsonl_rows, score_response
from src.llm_backend import BaseLLMBackend, ExtractivePolicyBackend, HuggingFaceCausalBackend
from src.retrieval import PolicyRetrievalIndex, build_index_cache_path


def evaluate_magang_topic(
    eval_jsonl: str | Path = "data/benchmark/magang_mbkm_eval.jsonl",
    corpus_jsonl: str | Path = "corpus_clean.jsonl",
    out_path: str | Path = "reports/magang_mbkm_eval_report.json",
    configs: tuple[str, ...] = ("B2", "B3", "B4", "B6"),
    backend_mode: str = "extractive",
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    adapter_dir: str | None = None,
    dense_model_name: str | None = None,
    reranker_model_name: str | None = None,
) -> dict[str, Any]:
    """Run topic evaluation cleanly using cached indices without touching locked benchmark splits."""
    docs = load_corpus(corpus_jsonl)
    docs_by_id = {d["doc_id"]: d for d in docs}
    eval_rows = load_jsonl_rows(eval_jsonl)

    def _cached(strategy: str) -> PolicyRetrievalIndex:
        cp = build_index_cache_path(
            corpus_jsonl,
            strategy,
            cache_dir=".cache/retrieval",
            dense_model_name=dense_model_name,
            reranker_model_name=reranker_model_name,
        )
        return PolicyRetrievalIndex.load_or_build(
            lambda: chunk_corpus(docs, strategy),  # type: ignore[arg-type]
            cache_path=cp,
            dense_model_name=dense_model_name,
            reranker_model_name=reranker_model_name,
        )

    idx_fixed = _cached("fixed")
    idx_head = _cached("heading_aware")
    idx_hier = _cached("hierarchical")

    if backend_mode == "hf":
        base_be: BaseLLMBackend = HuggingFaceCausalBackend(base_model, adapter_dir=None)
        peft_be: BaseLLMBackend = HuggingFaceCausalBackend(base_model, adapter_dir=adapter_dir) if adapter_dir else base_be
    else:
        base_be = ExtractivePolicyBackend()
        peft_be = ExtractivePolicyBackend(adapter_tag="qlora-train-v1")

    runner = PolicyExperimentRunner(
        docs_by_id=docs_by_id,
        fixed_index=idx_fixed,
        heading_index=idx_head,
        hierarchical_index=idx_hier,
        base_backend=base_be,
        peft_backend=peft_be,
        index_version=f"ugm-v2-{len(docs)}docs",
    )

    summary: dict[str, Any] = {}
    cases: dict[str, list[dict[str, Any]]] = {}
    for cfg in configs:
        rows_scored: list[dict[str, Any]] = []
        cfg_cases: list[dict[str, Any]] = []
        for item in eval_rows:
            resp = runner.run(cfg, item["query"], item["query_id"], as_of_date="2026-12-07")  # type: ignore[arg-type]
            sc = score_response(item, resp)
            rows_scored.append(sc)
            cfg_cases.append(
                {
                    "query_id": item["query_id"],
                    "verdict": resp.verdict,
                    "gold_verdict": item["gold_verdict"],
                    "cited_docs": sorted({c.doc_id for c in resp.citations}),
                    "gold_docs": item.get("gold_doc_ids", []),
                    "correctness": sc["correctness"],
                    "evidence_recall": sc["evidence_recall"],
                }
            )
        summary[cfg] = aggregate_scores(rows_scored)
        cases[cfg] = cfg_cases

    payload = {
        "eval_file": str(eval_jsonl),
        "corpus_documents": len(docs),
        "total_queries": len(eval_rows),
        "summary": summary,
        "cases": cases,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate topic-specific Magang/PKL/MBKM queries.")
    parser.add_argument("--eval-jsonl", default="data/benchmark/magang_mbkm_eval.jsonl")
    parser.add_argument("--out", default="reports/magang_mbkm_eval_report.json")
    parser.add_argument("--backend", choices=("extractive", "hf"), default="extractive")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--dense-model", default=None)
    parser.add_argument("--reranker-model", default=None)
    args = parser.parse_args()
    res = evaluate_magang_topic(
        eval_jsonl=args.eval_jsonl,
        out_path=args.out,
        backend_mode=args.backend,
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        dense_model_name=args.dense_model,
        reranker_model_name=args.reranker_model,
    )
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
