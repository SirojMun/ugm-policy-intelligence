"""Ablation A2 & B2-B6 Retrieval Engine: BM25, Dense, Hybrid RRF, Reranking, and Evaluation Metrics."""

from __future__ import annotations

import hashlib
import math
import os
import pickle
import re
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.schemas import ChunkRecord, QrelEntry

TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_SHARED_ENCODER_CACHE: dict[tuple[str, str], Any] = {}


def _sha256_file_prefix(path: Path, length: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:length]


def build_index_cache_path(
    corpus_path: str | Path,
    strategy: str,
    cache_dir: str | Path = ".cache/retrieval",
    dense_model_name: str | None = None,
    reranker_model_name: str | None = None,
    strict_mode: bool = False,
) -> Path | None:
    """Compute a deterministic cache file path keyed by corpus hash and index configuration."""
    cp = Path(corpus_path)
    if not cp.is_file():
        return None
    corpus_sig = _sha256_file_prefix(cp)
    cfg_sig = hashlib.sha256(
        f"v{PolicyRetrievalIndex.CACHE_FORMAT_VERSION}::{strategy}::{dense_model_name or 'tfidf_svd_lsa'}::{reranker_model_name or 'lexical_cross_scorer'}::{int(strict_mode)}".encode("utf-8")
    ).hexdigest()[:12]
    return Path(cache_dir) / f"{corpus_sig}_{strategy}_{cfg_sig}.pkl"


def tokenize_id(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer suitable for Indonesian legal terminology."""
    return TOKEN_RE.findall((text or "").lower())


@dataclass
class RetrievalConfig:
    """Explicit retrieval backend and strict-mode experiment configuration."""

    embedding_backend: str = "auto"
    embedding_model: str | None = None
    reranker_backend: str = "auto"
    reranker_model: str | None = None
    fallback_enabled: bool = True
    strict_experiment_mode: bool = False


@dataclass
class RetrievalFilters:
    """Optional metadata filters for B3-B6 temporal/category-aware retrieval."""

    doc_type: str | None = None
    year_min: int | None = None
    year_max: int | None = None
    exclude_statuses: tuple[str, ...] = ()
    only_statuses: tuple[str, ...] = ()
    # Documents to leave out, e.g. those not in force on the query's as-of date (src/temporal.py).
    exclude_doc_ids: frozenset[str] = frozenset()


@dataclass
class ScoredChunk:
    """Retrieved chunk paired with score and retriever provenance."""

    chunk: ChunkRecord
    score: float
    source_retriever: str
    parent_text: str = ""


def matches_year(chunk: ChunkRecord, year_min: int | None = None, year_max: int | None = None) -> bool:
    """Enforce strict year bounds so unknown-year chunks never bypass temporal filters."""
    if year_min is None and year_max is None:
        return True
    if chunk.year is None:
        return False
    if year_min is not None and chunk.year < year_min:
        return False
    if year_max is not None and chunk.year > year_max:
        return False
    return True


def _matches_filters(chunk: ChunkRecord, filters: RetrievalFilters | None) -> bool:
    if filters is None:
        return True
    if filters.doc_type and chunk.doc_type.lower() != filters.doc_type.lower():
        return False
    if not matches_year(chunk, filters.year_min, filters.year_max):
        return False
    if filters.exclude_statuses and chunk.status in filters.exclude_statuses:
        return False
    if filters.only_statuses and chunk.status not in filters.only_statuses:
        return False
    if filters.exclude_doc_ids and chunk.doc_id in filters.exclude_doc_ids:
        return False
    return True


class PolicyRetrievalIndex:
    """Unified index supporting BM25, Dense (SentenceTransformer or LSA CPU), Hybrid RRF, and Reranking."""

    # 3: chunks built from cleaned text (src/text_cleaning.py: letterheads, letter spacing,
    #    glued separators, symbol garbage).
    CACHE_FORMAT_VERSION = 3

    def __init__(
        self,
        chunks: list[ChunkRecord],
        dense_model_name: str | None = None,
        reranker_model_name: str | None = None,
        lsa_dim: int = 256,
        config: RetrievalConfig | None = None,
        strict_mode: bool = False,
    ) -> None:
        cfg = config or RetrievalConfig(
            embedding_backend="sentence_transformers" if dense_model_name else "tfidf_svd_lsa",
            embedding_model=dense_model_name,
            reranker_backend="cross_encoder" if reranker_model_name else "lexical_cross_scorer",
            reranker_model=reranker_model_name,
            fallback_enabled=not strict_mode,
            strict_experiment_mode=strict_mode,
        )
        eff_dense_model = dense_model_name or cfg.embedding_model
        eff_rerank_model = reranker_model_name or cfg.reranker_model
        self._configured_dense_arg = eff_dense_model
        self._configured_rerank_arg = eff_rerank_model
        self.strict_experiment_mode = bool(strict_mode or cfg.strict_experiment_mode or not cfg.fallback_enabled)
        self.embedding_model = eff_dense_model or "tfidf_svd_lsa"
        self.reranker_model = eff_rerank_model or "lexical_cross_scorer"
        self.configured_dense_backend = "sentence_transformers" if eff_dense_model else "tfidf_svd_lsa"
        self.configured_reranker_backend = "cross_encoder" if eff_rerank_model else "lexical_cross_scorer"
        self.dense_fallback_used = False
        self.reranker_fallback_used = False

        # Index leaf/searchable chunks (child or single), keeping parent lookup table for hierarchical expansion
        self.parent_map: dict[str, ChunkRecord] = {
            c.chunk_id: c for c in chunks if c.level == "parent"
        }
        self.chunks: list[ChunkRecord] = [c for c in chunks if c.level != "parent"]
        if not self.chunks:
            self.chunks = list(chunks)

        # 1. Build BM25 index
        tokenized_docs = [tokenize_id(f"{c.title} {c.section_path} {c.text}") for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_docs)

        # 2. Build Dense index (SentenceTransformer when requested; fail loudly in strict mode)
        self.dense_backend = "tfidf_svd_256"
        self._st_model = None
        self._tfidf = None
        self._svd = None

        if eff_dense_model:
            self._init_dense_encoder(eff_dense_model)
            if self._st_model is not None:
                texts = [f"{c.section_path}\n{c.text[:1500]}" for c in self.chunks]
                emb = self._st_model.encode(
                    texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
                )
                self.dense_matrix = np.asarray(emb, dtype=np.float32)
                self.dense_backend = f"sentence_transformers:{eff_dense_model}"

        if self._st_model is None:
            texts = [f"{c.title} {c.section_path} {c.text}" for c in self.chunks]
            self._tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
            tfidf_mat = self._tfidf.fit_transform(texts)
            actual_dim = max(2, min(lsa_dim, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1))
            self._svd = TruncatedSVD(n_components=actual_dim, random_state=42)
            emb = self._svd.fit_transform(tfidf_mat)
            self.dense_matrix = normalize(emb, norm="l2").astype(np.float32)
            self.dense_backend = f"tfidf_svd_{actual_dim}"

        # 3. Optional Cross-Encoder Reranker
        self._cross_encoder = None
        self.reranker_backend = "lexical_cross_scorer"
        if eff_rerank_model:
            self._init_cross_encoder(eff_rerank_model)

        self.fallback_used = bool(self.dense_fallback_used or self.reranker_fallback_used)
        self._init_runtime_caches()

    def _init_dense_encoder(self, model_name: str) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            cache_key = (f"st:{model_name}", device)
            if cache_key not in _SHARED_ENCODER_CACHE:
                m = SentenceTransformer(model_name, device=device)
                if device == "cuda":
                    m = m.half()
                _SHARED_ENCODER_CACHE[cache_key] = m
            self._st_model = _SHARED_ENCODER_CACHE[cache_key]
        except Exception as exc:
            self._st_model = None
            if self.strict_experiment_mode:
                raise RuntimeError(
                    f"Strict retrieval mode failed loading dense model '{model_name}': {exc}"
                ) from exc
            self.dense_fallback_used = True

    def _init_cross_encoder(self, model_name: str) -> None:
        try:
            import torch
            from sentence_transformers import CrossEncoder

            device = "cuda" if torch.cuda.is_available() else "cpu"
            cache_key = (f"ce:{model_name}", device)
            if cache_key not in _SHARED_ENCODER_CACHE:
                _SHARED_ENCODER_CACHE[cache_key] = CrossEncoder(model_name, device=device, max_length=512)
            self._cross_encoder = _SHARED_ENCODER_CACHE[cache_key]
            self.reranker_backend = f"cross_encoder:{model_name}"
        except Exception as exc:
            self._cross_encoder = None
            if self.strict_experiment_mode:
                raise RuntimeError(
                    f"Strict retrieval mode failed loading reranker '{model_name}': {exc}"
                ) from exc
            self.reranker_fallback_used = True

    def _init_runtime_caches(self) -> None:
        """Precompute compact metadata arrays so filter masks run without per-chunk Python loops."""
        self._doc_types_lower = tuple((c.doc_type or "").lower() for c in self.chunks)
        self._years_arr = np.array(
            [-1 if c.year is None else int(c.year) for c in self.chunks],
            dtype=np.int32,
        )
        self._statuses = tuple(c.status for c in self.chunks)
        self._doc_ids = tuple(c.doc_id for c in self.chunks)

    def _build_filter_mask(self, filters: RetrievalFilters | None) -> np.ndarray | None:
        if filters is None:
            return None
        n = len(self.chunks)
        if n == 0:
            return np.zeros(0, dtype=bool)
        mask = np.ones(n, dtype=bool)
        if filters.year_min is not None:
            mask &= (self._years_arr >= 0) & (self._years_arr >= filters.year_min)
        if filters.year_max is not None:
            mask &= (self._years_arr >= 0) & (self._years_arr <= filters.year_max)
        if filters.doc_type:
            target_dt = filters.doc_type.lower()
            mask &= np.fromiter((dt == target_dt for dt in self._doc_types_lower), dtype=bool, count=n)
        if filters.exclude_statuses:
            excl = set(filters.exclude_statuses)
            mask &= np.fromiter((st not in excl for st in self._statuses), dtype=bool, count=n)
        if filters.only_statuses:
            incl = set(filters.only_statuses)
            mask &= np.fromiter((st in incl for st in self._statuses), dtype=bool, count=n)
        if filters.exclude_doc_ids:
            excl_docs = filters.exclude_doc_ids
            mask &= np.fromiter((d not in excl_docs for d in self._doc_ids), dtype=bool, count=n)
        return mask

    def save_cache(self, cache_path: str | Path) -> Path:
        """Persist serialized BM25, TF-IDF/SVD, dense matrix, and chunks to disk atomically."""
        target = Path(cache_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.CACHE_FORMAT_VERSION,
            "chunks": self.chunks,
            "parent_map": self.parent_map,
            "bm25": self.bm25,
            "dense_matrix": self.dense_matrix,
            "_tfidf": self._tfidf,
            "_svd": self._svd,
            "embedding_model": self.embedding_model,
            "reranker_model": self.reranker_model,
            "configured_dense_backend": self.configured_dense_backend,
            "configured_reranker_backend": self.configured_reranker_backend,
            "dense_backend": self.dense_backend,
            "reranker_backend": self.reranker_backend,
            "dense_fallback_used": self.dense_fallback_used,
            "reranker_fallback_used": self.reranker_fallback_used,
            "fallback_used": self.fallback_used,
            "strict_experiment_mode": self.strict_experiment_mode,
            "_configured_dense_arg": self._configured_dense_arg,
            "_configured_rerank_arg": self._configured_rerank_arg,
        }
        tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")
        with tmp_path.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, target)
        return target

    @classmethod
    def load_cache(cls, cache_path: str | Path) -> PolicyRetrievalIndex:
        """Restore an index cached via `save_cache`, reattaching optional encoders."""
        with Path(cache_path).open("rb") as fh:
            payload = pickle.load(fh)
        if not isinstance(payload, dict) or payload.get("version") != cls.CACHE_FORMAT_VERSION:
            raise ValueError(f"Unsupported retrieval cache format in {cache_path}")

        obj = cls.__new__(cls)
        obj.chunks = payload["chunks"]
        obj.parent_map = payload["parent_map"]
        obj.bm25 = payload["bm25"]
        obj.dense_matrix = payload["dense_matrix"]
        obj._tfidf = payload["_tfidf"]
        obj._svd = payload["_svd"]
        obj.embedding_model = payload["embedding_model"]
        obj.reranker_model = payload["reranker_model"]
        obj.configured_dense_backend = payload["configured_dense_backend"]
        obj.configured_reranker_backend = payload["configured_reranker_backend"]
        obj.dense_backend = payload["dense_backend"]
        obj.reranker_backend = payload["reranker_backend"]
        obj.dense_fallback_used = payload["dense_fallback_used"]
        obj.reranker_fallback_used = payload["reranker_fallback_used"]
        obj.fallback_used = payload["fallback_used"]
        obj.strict_experiment_mode = payload["strict_experiment_mode"]
        obj._configured_dense_arg = payload.get("_configured_dense_arg")
        obj._configured_rerank_arg = payload.get("_configured_rerank_arg")
        obj._st_model = None
        obj._cross_encoder = None

        if obj._configured_dense_arg and not obj.dense_fallback_used:
            obj._init_dense_encoder(obj._configured_dense_arg)
        if obj._configured_rerank_arg and not obj.reranker_fallback_used:
            obj._init_cross_encoder(obj._configured_rerank_arg)

        obj.fallback_used = bool(obj.dense_fallback_used or obj.reranker_fallback_used)
        obj._init_runtime_caches()
        return obj

    @classmethod
    def load_or_build(
        cls,
        chunks_or_factory: list[ChunkRecord] | Callable[[], list[ChunkRecord]],
        cache_path: str | Path | None = None,
        *,
        dense_model_name: str | None = None,
        reranker_model_name: str | None = None,
        lsa_dim: int = 256,
        config: RetrievalConfig | None = None,
        strict_mode: bool = False,
    ) -> PolicyRetrievalIndex:
        """Load cached index from disk if valid, otherwise chunk/build and persist atomically."""
        cp = Path(cache_path) if cache_path is not None else None
        if cp is not None and cp.is_file():
            try:
                return cls.load_cache(cp)
            except Exception:
                pass
        chunks = chunks_or_factory() if callable(chunks_or_factory) else chunks_or_factory
        idx = cls(
            chunks,
            dense_model_name=dense_model_name,
            reranker_model_name=reranker_model_name,
            lsa_dim=lsa_dim,
            config=config,
            strict_mode=strict_mode,
        )
        if cp is not None:
            idx.save_cache(cp)
        return idx

    def retrieval_metadata(self) -> dict[str, Any]:
        """Expose configured vs actual retrieval backends and fallback provenance."""
        return {
            "configured_backend": self.configured_dense_backend,
            "actual_backend": self.dense_backend,
            "embedding_model": self.embedding_model,
            "reranker_configured_backend": self.configured_reranker_backend,
            "reranker_actual_backend": self.reranker_backend,
            "reranker_model": self.reranker_model,
            "fallback_used": self.fallback_used,
            "strict_experiment_mode": self.strict_experiment_mode,
        }

    def _encode_query(self, query: str) -> np.ndarray:
        if self._st_model is not None:
            vec = self._st_model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            return np.asarray(vec, dtype=np.float32)
        assert self._tfidf is not None and self._svd is not None
        q_tfidf = self._tfidf.transform([query])
        q_emb = self._svd.transform(q_tfidf)
        return normalize(q_emb, norm="l2")[0].astype(np.float32)

    def _expand_parent(self, chunk: ChunkRecord) -> str:
        if chunk.parent_id and chunk.parent_id in self.parent_map:
            return self.parent_map[chunk.parent_id].text
        return ""

    def _select_top_scored(
        self,
        scores: np.ndarray,
        top_k: int,
        filters: RetrievalFilters | None,
        source_retriever: str,
    ) -> list[ScoredChunk]:
        """Select top-k filtered chunks in O(N) via np.argpartition rather than full O(N log N) sort."""
        if top_k <= 0 or scores.size == 0:
            return []
        mask = self._build_filter_mask(filters)
        if mask is not None:
            valid_idx = np.flatnonzero(mask)
            if valid_idx.size == 0:
                return []
            sub = scores[valid_idx]
            k = min(top_k, sub.size)
            if sub.size > k:
                part = np.argpartition(sub, -k)[-k:]
                order = part[np.argsort(-sub[part], kind="stable")]
            else:
                order = np.argsort(-sub, kind="stable")
            top_indices = valid_idx[order]
        else:
            k = min(top_k, scores.size)
            if scores.size > k:
                part = np.argpartition(scores, -k)[-k:]
                top_indices = part[np.argsort(-scores[part], kind="stable")]
            else:
                top_indices = np.argsort(-scores, kind="stable")

        return [
            ScoredChunk(
                chunk=self.chunks[int(idx)],
                score=float(scores[int(idx)]),
                source_retriever=source_retriever,
                parent_text=self._expand_parent(self.chunks[int(idx)]),
            )
            for idx in top_indices
        ]

    def search_bm25(
        self,
        query: str,
        top_k: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[ScoredChunk]:
        scores = np.asarray(self.bm25.get_scores(tokenize_id(query)), dtype=np.float32)
        return self._select_top_scored(scores, top_k=top_k, filters=filters, source_retriever="bm25")

    def search_dense(
        self,
        query: str,
        top_k: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[ScoredChunk]:
        q_vec = self._encode_query(query)
        scores = self.dense_matrix @ q_vec
        return self._select_top_scored(scores, top_k=top_k, filters=filters, source_retriever="dense")

    def search_hybrid(
        self,
        query: str,
        top_k: int = 10,
        filters: RetrievalFilters | None = None,
        rrf_k: int = 60,
        candidate_pool: int = 40,
    ) -> list[ScoredChunk]:
        """Fuse BM25 and Dense via Reciprocal Rank Fusion (RRF)."""
        bm25_hits = self.search_bm25(query, top_k=candidate_pool, filters=filters)
        dense_hits = self.search_dense(query, top_k=candidate_pool, filters=filters)

        rrf_scores: dict[str, float] = defaultdict(float)
        chunk_by_id: dict[str, ScoredChunk] = {}

        for rank, item in enumerate(bm25_hits, start=1):
            cid = item.chunk.chunk_id
            rrf_scores[cid] += 1.0 / (rrf_k + rank)
            chunk_by_id[cid] = item

        for rank, item in enumerate(dense_hits, start=1):
            cid = item.chunk.chunk_id
            rrf_scores[cid] += 1.0 / (rrf_k + rank)
            if cid not in chunk_by_id:
                chunk_by_id[cid] = item

        ordered = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            ScoredChunk(
                chunk=chunk_by_id[cid].chunk,
                score=float(score),
                source_retriever="hybrid_rrf",
                parent_text=chunk_by_id[cid].parent_text,
            )
            for cid, score in ordered
        ]

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int = 10) -> list[ScoredChunk]:
        """Rerank fused candidates using CrossEncoder or bigram/pasal-aware lexical cross-scorer."""
        if not candidates:
            return []

        if self._cross_encoder is not None:
            pairs = [(query, c.chunk.text[:1500]) for c in candidates]
            scores = self._cross_encoder.predict(pairs)
            rescored = [
                ScoredChunk(
                    chunk=c.chunk,
                    score=float(s),
                    source_retriever="hybrid_rerank",
                    parent_text=c.parent_text,
                )
                for c, s in zip(candidates, scores)
            ]
            return sorted(rescored, key=lambda x: x.score, reverse=True)[:top_k]

        # Deterministic CPU lexical+bigram+pasal-mention cross-scorer
        ql = query.lower()
        filler = {"apa", "saja", "yang", "dan", "atau", "dalam", "untuk", "bagaimana", "sebutkan", "jelaskan", "menurut", "ugm"}
        q_raw_toks = tokenize_id(query)
        q_tokens = set(t for t in q_raw_toks if t not in filler) or set(q_raw_toks)
        q_bigrams = set(zip(q_raw_toks, q_raw_toks[1:]))
        is_list_query = any(k in ql for k in ("apa saja", "sebutkan", "daftar", "meliputi", "jenis", "macam"))
        is_rule_query = any(k in ql for k in ("syarat", "persyaratan", "prosedur", "ketentuan", "tata cara", "konversi", "sks", "wajib", "bagaimana"))
        wants_template = any(k in ql for k in ("lampiran", "template", "formulir", "borang", "format", "contoh", "sampul", "pengesahan"))
        wants_contact = any(k in ql for k in ("narahubung", "kontak", "email", "telepon", "wa"))
        mentions_pensiun = any(k in ql for k in ("pensiun", "purna tugas"))
        rescored: list[ScoredChunk] = []
        for rank_idx, item in enumerate(candidates):
            doc_text = f"{item.chunk.title} {item.chunk.section_path} {item.chunk.text[:1800]}"
            body_l = item.chunk.text.lower()
            title_l = item.chunk.title.lower()
            sec_l = item.chunk.section_path.lower()
            d_tokens = tokenize_id(doc_text)
            d_set = set(d_tokens)
            title_set = set(tokenize_id(title_l))
            d_bigrams = set(zip(d_tokens, d_tokens[1:]))

            uni_overlap = len(q_tokens & d_set) / max(1, len(q_tokens))
            title_overlap = len(q_tokens & title_set) / max(1, len(q_tokens))
            bi_overlap = len(q_bigrams & d_bigrams) / max(1, len(q_bigrams)) if q_bigrams else 0.0
            pasal_bonus = 0.15 if (item.chunk.pasal and item.chunk.pasal.lower() in ql) else 0.0
            list_bonus = 0.10 if (is_list_query and re.search(r"\b(?:meliputi|terdiri atas)\s*:", body_l)) else 0.0
            overview_bonus = 0.08 if (is_list_query and re.search(r"\bpasal\s+[123]\b", (item.chunk.pasal or "").lower()) and re.search(r"\b(?:meliputi|terdiri atas)\s*:", body_l)) else 0.0
            rule_bonus = (
                0.10
                if (
                    is_rule_query
                    and re.search(r"\b(?:persyaratan|syarat peserta|ketentuan umum|konversi|minimal\s+\d+\s*sks|ipk\s*[≥>=])", body_l)
                )
                else 0.0
            )
            boilerplate_penalty = 0.0
            if not wants_template:
                if "lampiran" in sec_l:
                    boilerplate_penalty -= 0.08
                if re.search(r"(?:\.{6,}|-{5,}|_{5,}|halaman pengesahan|contoh sampul|disusun oleh\s*[:\-]|\[nama mahasiswa\])", body_l):
                    boilerplate_penalty -= 0.22
                if "daftar isi" in body_l and body_l.count("...") >= 2:
                    boilerplate_penalty -= 0.20
            if not wants_contact and is_rule_query and "narahubung" in body_l and "syarat" not in body_l:
                boilerplate_penalty -= 0.10
            audience_penalty = -0.10 if (not mentions_pensiun and "pensiunan" in sec_l and "dosen tetap" in ql) else (
                -0.06 if (not mentions_pensiun and "pensiunan" in sec_l and "dosen" in ql) else 0.0
            )
            rrf_prior = 1.0 / (10.0 + rank_idx)
            final_score = (
                0.48 * uni_overlap
                + 0.15 * title_overlap
                + 0.25 * bi_overlap
                + pasal_bonus
                + list_bonus
                + overview_bonus
                + rule_bonus
                + boilerplate_penalty
                + audience_penalty
                + 0.12 * rrf_prior
            )

            rescored.append(
                ScoredChunk(
                    chunk=item.chunk,
                    score=round(float(final_score), 6),
                    source_retriever="hybrid_rerank",
                    parent_text=item.parent_text,
                )
            )
        return sorted(rescored, key=lambda x: x.score, reverse=True)[:top_k]

    def retrieve(
        self,
        query: str,
        mode: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = "hybrid_rerank",
        top_k: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[ScoredChunk]:
        if mode == "bm25":
            return self.search_bm25(query, top_k=top_k, filters=filters)
        if mode == "dense":
            return self.search_dense(query, top_k=top_k, filters=filters)
        if mode == "hybrid":
            return self.search_hybrid(query, top_k=top_k, filters=filters)
        if mode == "hybrid_rerank":
            fused = self.search_hybrid(query, top_k=max(top_k * 5, 40), filters=filters)
            return self.rerank(query, fused, top_k=top_k)
        raise ValueError(f"Unsupported retrieval mode: {mode}")


def evaluate_retrieval(
    index: PolicyRetrievalIndex,
    queries: list[dict[str, Any]],
    qrels: list[QrelEntry],
    mode: Literal["bm25", "dense", "hybrid", "hybrid_rerank"],
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute Recall@5, Recall@10, nDCG@10, MRR@10, and latency on identical qrels."""
    qrel_by_qid: dict[str, dict[str, int]] = defaultdict(dict)
    qrel_pasals_by_qid: dict[str, set[tuple[str, str]]] = defaultdict(set)
    qrel_docs_by_qid: dict[str, set[str]] = defaultdict(set)
    all_qrel_chunk_ids: set[str] = set()
    for qr in qrels:
        if qr.relevance > 0:
            all_qrel_chunk_ids.add(qr.chunk_id)
            qrel_by_qid[qr.query_id][qr.chunk_id] = max(qrel_by_qid[qr.query_id].get(qr.chunk_id, 0), qr.relevance)
            qrel_docs_by_qid[qr.query_id].add(qr.doc_id)
            if qr.pasal:
                qrel_pasals_by_qid[qr.query_id].add((qr.doc_id, qr.pasal.lower()))

    index_chunk_ids = {c.chunk_id for c in index.chunks}
    match_by_exact_chunk = bool(index_chunk_ids & all_qrel_chunk_ids)

    recall5_list: list[float] = []
    recall10_list: list[float] = []
    ndcg10_list: list[float] = []
    mrr10_list: list[float] = []
    latencies_ms: list[float] = []

    for q in queries:
        qid = q["query_id"]
        rel_chunks = qrel_by_qid.get(qid, {})
        rel_pasals = qrel_pasals_by_qid.get(qid, set())
        rel_docs = qrel_docs_by_qid.get(qid, set())
        if not rel_chunks and not rel_docs:
            continue

        t0 = time.perf_counter()
        hits = index.retrieve(q["query"], mode=mode, top_k=max(10, top_k))
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        gains: list[int] = []
        matched_targets: set[Any] = set()

        def _hit_target(h: ScoredChunk) -> tuple[Any, int]:
            if match_by_exact_chunk:
                g = rel_chunks.get(h.chunk.chunk_id, 0)
                return (h.chunk.chunk_id if g > 0 else None), g
            # Cross-chunker comparison (Ablation A1): match exact (doc_id, pasal) when pasal is known
            if rel_pasals:
                key = (h.chunk.doc_id, (h.chunk.pasal or "").lower())
                if key in rel_pasals:
                    return key, 2
                # Fallback check if pasal text appears inside fixed chunk window
                for d_id, p_str in rel_pasals:
                    if h.chunk.doc_id == d_id and p_str in h.chunk.text.lower():
                        return (d_id, p_str), 1
                return None, 0
            if h.chunk.doc_id in rel_docs:
                return h.chunk.doc_id, 1
            return None, 0

        for h in hits[:10]:
            tgt, g = _hit_target(h)
            if tgt is not None and tgt not in matched_targets:
                gains.append(g)
                matched_targets.add(tgt)
            else:
                gains.append(0)

        if match_by_exact_chunk:
            denom = max(1, len(rel_chunks))
        elif rel_pasals:
            denom = max(1, len(rel_pasals))
        else:
            denom = max(1, len(rel_docs))

        hits_5 = set()
        for h in hits[:5]:
            tgt, _ = _hit_target(h)
            if tgt is not None:
                hits_5.add(tgt)

        recall5_list.append(min(1.0, len(hits_5) / denom))
        recall10_list.append(min(1.0, len(matched_targets) / denom))

        rr = 0.0
        for rank, g in enumerate(gains, start=1):
            if g > 0:
                rr = 1.0 / rank
                break
        mrr10_list.append(rr)

        dcg = sum((2**g - 1) / math.log2(rank + 1) for rank, g in enumerate(gains, start=1) if g > 0)
        ideal_gains = sorted(rel_chunks.values(), reverse=True)[:10] if match_by_exact_chunk else [2 if rel_pasals else 1] * min(10, denom)
        idcg = sum((2**g - 1) / math.log2(rank + 1) for rank, g in enumerate(ideal_gains, start=1))
        ndcg10_list.append(dcg / idcg if idcg > 0 else 0.0)

    lat_sorted = sorted(latencies_ms) if latencies_ms else [0.0]
    p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))

    return {
        **index.retrieval_metadata(),
        "mode": mode,
        "dense_backend": index.dense_backend,
        "reranker_backend": index.reranker_backend,
        "evaluated_queries": len(recall10_list),
        "Recall@5": round(float(np.mean(recall5_list)) if recall5_list else 0.0, 4),
        "Recall@10": round(float(np.mean(recall10_list)) if recall10_list else 0.0, 4),
        "nDCG@10": round(float(np.mean(ndcg10_list)) if ndcg10_list else 0.0, 4),
        "MRR@10": round(float(np.mean(mrr10_list)) if mrr10_list else 0.0, 4),
        "avg_latency_ms": round(float(np.mean(lat_sorted)), 2),
        "p95_latency_ms": round(float(lat_sorted[p95_idx]), 2),
    }
