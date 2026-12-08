"""FastAPI application factory with UI, structured JSONL tracing, and BM25 fallback."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from src.agents_pipeline import PolicyExperimentRunner, resolve_as_of_date
from src.chunking import chunk_corpus, load_corpus
from src.eval_harness import load_jsonl_rows
from src.llm_backend import BaseLLMBackend, ExtractivePolicyBackend, HuggingFaceCausalBackend
from src.retrieval import PolicyRetrievalIndex, build_index_cache_path
from src.schemas import PolicyResponse, TraceSpan

TRACE_LOG_PATH = Path("logs/api_traces.jsonl")
STATIC_INDEX_PATH = Path(__file__).parent / "static" / "index.html"
_DEFAULT_CACHE_DIR: Any = object()


class _LazyRetrievalIndex:
    """Thread-safe lazy proxy for secondary retrieval indexes built/loaded only on first access."""

    def __init__(self, builder: Callable[[], PolicyRetrievalIndex]) -> None:
        self._builder = builder
        self._lock = threading.Lock()
        self._instance: PolicyRetrievalIndex | None = None

    def _get(self) -> PolicyRetrievalIndex:
        if self._instance is None:
            with self._lock:
                if self._instance is None:
                    self._instance = self._builder()
        return self._instance

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get(), name)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    config_id: Literal["B0", "B1", "B2", "B3", "B4", "B5", "B6"] = "B6"
    as_of_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    top_k: int = Field(default=5, ge=1, le=10)
    max_context_tokens: int = Field(default=4000, ge=500, le=8000)


def create_app(
    corpus_jsonl: str | Path = "corpus_clean.jsonl",
    train_jsonl: str | Path = "data/benchmark/train.jsonl",
    backend_mode: str | None = None,
    trace_log_path: str | Path = TRACE_LOG_PATH,
    allow_hf_fallback: bool = True,
    index_cache_dir: str | Path | None = _DEFAULT_CACHE_DIR,
) -> FastAPI:
    app = FastAPI(title="UGM Academic Policy Intelligence API", version="1.1.0")
    trace_file = Path(trace_log_path)

    docs = load_corpus(corpus_jsonl)
    docs_by_id = {d["doc_id"]: d for d in docs}

    eff_cache_dir: str | Path | None = (
        (".cache/retrieval" if len(docs) >= 20 else None)
        if index_cache_dir is _DEFAULT_CACHE_DIR
        else index_cache_dir
    )

    def _load_strategy(strategy: Literal["fixed", "heading_aware", "hierarchical"]) -> PolicyRetrievalIndex:
        cache_path = (
            build_index_cache_path(corpus_jsonl, strategy, cache_dir=eff_cache_dir)
            if eff_cache_dir is not None
            else None
        )
        return PolicyRetrievalIndex.load_or_build(
            lambda: chunk_corpus(docs, strategy),
            cache_path=cache_path,
        )

    idx_hier = _load_strategy("hierarchical")
    idx_fixed: Any = _LazyRetrievalIndex(lambda: _load_strategy("fixed"))
    idx_head: Any = _LazyRetrievalIndex(lambda: _load_strategy("heading_aware"))

    train_examples: list[dict[str, str]] = []
    if Path(train_jsonl).exists():
        train_rows = load_jsonl_rows(train_jsonl)
        train_examples = [
            {"query": r["query"], "answer": r["gold_answer"]}
            for r in train_rows
            if r.get("answerability") == "answerable"
        ][:3]

    mode = backend_mode or os.getenv("UGM_POLICY_BACKEND", "extractive")
    base_model = os.getenv("UGM_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    adapter_dir = os.getenv("UGM_QLORA_ADAPTER")

    base_be: BaseLLMBackend
    peft_be: BaseLLMBackend
    actual_backend_type = "extractive"
    backend_init_fallback = False
    backend_fallback_reason = ""

    if mode == "hf":
        try:
            base_be = HuggingFaceCausalBackend(base_model, adapter_dir=None)
            peft_be = HuggingFaceCausalBackend(base_model, adapter_dir=adapter_dir) if adapter_dir else base_be
            actual_backend_type = "huggingface"
        except Exception as exc:
            if not allow_hf_fallback:
                raise
            backend_init_fallback = True
            backend_fallback_reason = f"{type(exc).__name__}: {exc}"
            actual_backend_type = "extractive_fallback"
            base_be = ExtractivePolicyBackend()
            peft_be = ExtractivePolicyBackend(adapter_tag="qlora-fallback")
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
        train_examples=train_examples,
        index_version=f"ugm-v2-{len(docs)}docs",
    )

    def _runtime_metadata() -> dict[str, Any]:
        return {
            "backend": actual_backend_type,
            "configured_backend": mode,
            "model": base_be.model_id,
            "adapter": peft_be.model_id,
            "retrieval_backend": idx_hier.retrieval_metadata(),
            "fallback_used": backend_init_fallback or idx_hier.fallback_used,
            "fallback_reason": backend_fallback_reason,
        }

    def _log_trace(req: QueryRequest, resp: PolicyResponse) -> None:
        trace_file.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "config_id": req.config_id,
            "query": req.query,
            "as_of_date": resp.as_of_date or resolve_as_of_date(req.as_of_date),
            "backend": resp.backend_type or actual_backend_type,
            "retrieval_backend": resp.retrieval_backend or idx_hier.dense_backend,
            "verdict": resp.verdict,
            "valid_time": resp.valid_time,
            "abstain_reason": resp.abstain_reason,
            "citations_count": len(resp.citations),
            "latency_ms": resp.latency_ms,
            "fallback_used": resp.fallback_used,
            "trace": [t.model_dump() for t in resp.trace],
        }
        with trace_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        if STATIC_INDEX_PATH.exists():
            return HTMLResponse(STATIC_INDEX_PATH.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>UGM Academic Policy Intelligence API</h1>")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "corpus_documents": len(docs),
            "hierarchical_searchable_chunks": len(idx_hier.chunks),
            "dense_backend": idx_hier.dense_backend,
            "base_model": base_be.model_id,
            "peft_model": peft_be.model_id,
            **_runtime_metadata(),
        }

    @app.get("/ready")
    def ready() -> JSONResponse:
        is_ready = bool(docs and idx_hier.chunks)
        payload = {
            "status": "ready" if is_ready else "not_ready",
            "ready": is_ready,
            "corpus_documents": len(docs),
            "hierarchical_searchable_chunks": len(idx_hier.chunks),
            **_runtime_metadata(),
        }
        return JSONResponse(status_code=200 if is_ready else 503, content=payload)

    @app.post("/api/query", response_model=PolicyResponse)
    def query_policy(req: QueryRequest) -> PolicyResponse:
        effective_date = resolve_as_of_date(req.as_of_date)
        try:
            resp = runner.run(
                config_id=req.config_id,
                query=req.query,
                as_of_date=effective_date,
                top_k=req.top_k,
                max_context_tokens=req.max_context_tokens,
            )
            resp.backend_type = actual_backend_type
            resp.retrieval_backend = idx_hier.dense_backend if req.config_id != "B2" else idx_fixed.dense_backend
            resp.as_of_date = effective_date
            if backend_init_fallback:
                resp.fallback_used = True
                resp.trace.append(TraceSpan(step="backend_fallback", detail=backend_fallback_reason[:160]))
        except Exception as exc:
            hits = idx_hier.retrieve(req.query, mode="bm25", top_k=3)
            resp = PolicyResponse(
                config_id=req.config_id,
                query=req.query,
                answer="Terjadi gangguan pada backend generasi; berikut fallback aman atau penolakan terverifikasi."
                if not hits
                else f"Fallback BM25 ({hits[0].chunk.doc_id}): {hits[0].chunk.text[:280]}",
                verdict="unknown",
                abstain_reason=f"fallback_triggered:{type(exc).__name__}",
                backend_type="bm25_error_fallback",
                retrieval_backend="bm25",
                as_of_date=effective_date,
                fallback_used=True,
                trace=[TraceSpan(step="fallback_handler", detail=str(exc))],
            )
        _log_trace(req, resp)
        return resp

    @app.get("/api/traces")
    def get_recent_traces(limit: int = 20) -> dict[str, Any]:
        if not trace_file.exists():
            return {"traces": []}
        lines = [l for l in trace_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        return {"traces": [json.loads(l) for l in lines[-limit:][::-1]]}

    @app.get("/api/document/{doc_id}")
    def get_document(doc_id: str) -> dict[str, Any]:
        doc = docs_by_id.get(doc_id)
        if not doc:
            md_path = Path("corpus_md") / f"{doc_id}.md"
            if not md_path.exists():
                raise HTTPException(status_code=404, detail=f"Dokumen {doc_id} tidak ditemukan.")
            return {
                "doc_id": doc_id,
                "title": doc_id,
                "content": md_path.read_text(encoding="utf-8"),
            }

        content = (
            doc.get("text")
            or doc.get("content")
            or doc.get("body")
            or doc.get("markdown")
            or ""
        )
        if not content:
            md_path = Path("corpus_md") / f"{doc_id}.md"
            if md_path.exists():
                content = md_path.read_text(encoding="utf-8")

        return {
            "doc_id": doc_id,
            "title": doc.get("title") or doc_id,
            "valid_time": doc.get("valid_time") or doc.get("effective_date"),
            "status": doc.get("status"),
            "content": content,
        }
    
    return app
