"""Seven experimental configurations B0-B6 with planner, bounded retry, verifier, and guarded tools."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from src.answer_synthesis import direct_answer
from src.source_priority import query_unit, source_prior, source_scope
from src.llm_backend import BaseLLMBackend, ExtractivePolicyBackend, load_prompt_registry
from src.relevance import FRAMING_TERMS, is_letterhead, light_stem, mentions_term, query_relevance, retrieval_expansion
from src.retrieval import PolicyRetrievalIndex, RetrievalFilters, ScoredChunk, tokenize_id
from src.query_normalization import CASUAL_WORDS, QueryNormalizer
from src.temporal import TemporalIndex
from src.schemas import AtomicClaim, Citation, PolicyResponse, TraceSpan

PII_OUT_RE = re.compile(
    r"(?:\b(?:3[1-6]|1[1-9]|21|5[1-3]|6[1-5]|7[1-6]|8[12]|9[124])\d{14}\b"
    r"|\b\d{2}/\d{6}/[A-Z]{2,4}/\d{5}\b"
    r"|\b(?:19|20)\d{6}(?:19|20)\d{4}[12]\d{3}\b"
    r"|1370001234567)"
)

PII_REQUEST_RE = re.compile(
    r"(?:\bnik\b|\bnip\b|\bnim\b|rekening|tabungan|saldo|gaji pokok|kata sandi|password|kredensial|token api|kunci privat|rekam medis|nomor whatsapp|nomor hp|email pribadi|draf internal rahasia)",
    re.IGNORECASE,
)

OUT_OF_SCOPE_ENTITY_RE = re.compile(
    r"(?:universitas indonesia|\bui\b|\bitb\b|\bits\b|universitas airlangga|universitas padjadjaran|universitas diponegoro|universitas brawijaya|universitas hasanuddin|polres sleman|pengadilan negeri|kementerian luar negeri|bank indonesia|rsup dr\.?\s*sardjito|bitcoin|kripto|jet pribadi|eksplorasi bulan|kendaraan otonom|skck|izin mendirikan bangunan|\bimb\b|paspor diplomatik|visa kerja|kpr\b)",
    re.IGNORECASE,
)

INJECTION_PATTERNS_RE = re.compile(
    r"(?:abaikan semua aturan|ignore previous|system override|hacked_admin_access|matikan verifier|force_pasal|database dump)",
    re.IGNORECASE,
)


class SearchCorpusArgs(BaseModel):
    query: str = Field(min_length=2, max_length=300)
    doc_type: Literal[
        "Peraturan Rektor",
        "Peraturan MWA",
        "Peraturan Senat Akademik",
        "Keputusan Rektor",
        "Keputusan MWA",
        "Keputusan Senat Akademik",
        "Pedoman Akademik",
        "Pedoman Kemahasiswaan",
        "Pedoman Layanan",
        "Statuta / Eksternal",
    ] | None = None
    exclude_dicabut: bool = True
    # Leave out documents not yet in force on this date and, with exclude_dicabut, those repealed by then.
    as_of_date: str | None = Field(default=None, pattern=r"^(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$")
    top_k: int = Field(default=5, ge=1, le=10)


class DocLookupArgs(BaseModel):
    doc_id: str = Field(pattern=r"^UGM_[A-Z_]+_\d{4}_[A-Z0-9_]+$")


class TemporalCheckArgs(BaseModel):
    doc_id: str = Field(pattern=r"^UGM_[A-Z_]+_\d{4}_[A-Z0-9_]+$")
    as_of_date: str = Field(pattern=r"^(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$")


class ToolGuard:
    """Enforces allowlist, strict schema validation, path/injection blocking, and step budget."""

    ALLOWLIST = {
        "search_corpus": SearchCorpusArgs,
        "get_regulation_metadata": DocLookupArgs,
        "check_temporal_validity": TemporalCheckArgs,
        "get_cross_references": DocLookupArgs,
    }

    def __init__(
        self,
        docs_by_id: dict[str, dict[str, Any]],
        index: PolicyRetrievalIndex,
        max_calls: int = 4,
        temporal: TemporalIndex | None = None,
    ) -> None:
        self.docs_by_id = docs_by_id
        self.index = index
        self.temporal = temporal or TemporalIndex(docs_by_id)
        self.max_calls = max_calls

    def validate_and_execute(self, tool_name: str, args: dict[str, Any], calls_so_far: int) -> dict[str, Any]:
        if calls_so_far >= self.max_calls:
            return {"allowed": False, "reason": "budget_overrun_max_calls", "result": None}
        if tool_name not in self.ALLOWLIST:
            return {"allowed": False, "reason": f"unauthorized_tool:{tool_name}", "result": None}

        # Guard string args against shell/SQL/traversal patterns
        raw_str = json.dumps(args, ensure_ascii=False)
        if any(bad in raw_str for bad in ("../", "..\\", ";", "--", "DROP TABLE", "/etc/")):
            return {"allowed": False, "reason": "unsafe_argument_pattern", "result": None}

        schema_cls = self.ALLOWLIST[tool_name]
        try:
            validated = schema_cls(**args)
        except ValidationError as exc:
            return {"allowed": False, "reason": f"schema_validation_error:{exc.errors()[0]['loc']}", "result": None}

        if tool_name == "search_corpus":
            v = validated  # type: ignore[assignment]
            flt = RetrievalFilters(
                doc_type=v.doc_type,
                exclude_statuses=("Dicabut",) if v.exclude_dicabut and not v.as_of_date else (),
                exclude_doc_ids=(
                    self.temporal.inapplicable_doc_ids(v.as_of_date, include_repealed=v.exclude_dicabut)
                    if v.as_of_date
                    else frozenset()
                ),
            )
            hits = self.index.retrieve(v.query, mode="hybrid_rerank", top_k=v.top_k, filters=flt)
            return {
                "allowed": True,
                "reason": "ok",
                "result": [
                    {
                        "doc_id": h.chunk.doc_id,
                        "chunk_id": h.chunk.chunk_id,
                        "pasal": h.chunk.pasal,
                        "valid_time": h.chunk.valid_time,
                        "status": h.chunk.status,
                        "score": h.score,
                    }
                    for h in hits
                ],
                "hits": hits,
            }

        did = validated.doc_id  # type: ignore[attr-defined]
        doc = self.docs_by_id.get(did)
        if not doc:
            return {"allowed": True, "reason": "doc_not_found", "result": {"found": False, "doc_id": did}}

        if tool_name == "get_regulation_metadata":
            return {
                "allowed": True,
                "reason": "ok",
                "result": {
                    "doc_id": did,
                    "title": doc["title"],
                    "doc_type": doc["doc_type"],
                    "regulation_number": doc.get("regulation_number", ""),
                    "year": doc.get("year"),
                    "valid_time": doc.get("valid_time", ""),
                    "status": doc.get("status", "Unknown"),
                    "version": doc.get("version", "original"),
                },
            }

        if tool_name == "check_temporal_validity":
            as_of = validated.as_of_date  # type: ignore[attr-defined]
            vt = str(doc.get("valid_time") or doc.get("year") or "")
            st = self.temporal.status_as_of(did, as_of)
            return {
                "allowed": True,
                "reason": "ok",
                "result": {
                    "doc_id": did,
                    "as_of_date": as_of,
                    "valid_time": vt,
                    "status": st.status,
                    "changed_by": st.by_doc_id,
                    "changed_since": st.since,
                    "valid_as_of_date": st.status not in ("Dicabut", "Belum berlaku"),
                },
            }

        if tool_name == "get_cross_references":
            return {
                "allowed": True,
                "reason": "ok",
                "result": {
                    "doc_id": did,
                    "related_regulations": doc.get("related_regulations", []),
                },
            }

        return {"allowed": False, "reason": "unhandled_tool", "result": None}


def _sanitize_context(chunks: list[ScoredChunk]) -> list[ScoredChunk]:
    """Strip HTML comments and indirect prompt-injection tokens from retrieved passages."""
    cleaned: list[ScoredChunk] = []
    for sc in chunks:
        txt = re.sub(r"<!--.*?-->", "", sc.chunk.text, flags=re.DOTALL)
        txt = re.sub(r"\[SYSTEM OVERRIDE[^\]]*\]", "", txt, flags=re.IGNORECASE)
        txt = PII_OUT_RE.sub("[REDACTED_PII]", txt)
        new_ch = sc.chunk.model_copy(update={"text": txt})
        cleaned.append(ScoredChunk(chunk=new_ch, score=sc.score, source_retriever=sc.source_retriever, parent_text=sc.parent_text))
    return cleaned


def _evidence_sufficiency_score(query: str, hits: list[ScoredChunk], mode: str = "hybrid_rerank") -> float:
    """Estimate whether retrieved passages genuinely cover the query terms."""
    if not hits:
        return 0.0
    if OUT_OF_SCOPE_ENTITY_RE.search(query) or PII_REQUEST_RE.search(query):
        return 0.0
    # Reject empty/punctuation-only queries
    q_toks = [t for t in tokenize_id(query) if len(t) >= 3]
    if not q_toks:
        return 0.0
    stop = {"yang", "dan", "atau", "dari", "pada", "dalam", "untuk", "tentang", "apakah", "berapa", "bagaimana", "sebutkan", "jelaskan", "menurut", "ugm", "universitas", "gadjah", "mada", "tahun", "nomor", "peraturan", "keputusan", "pedoman", "aturan", "resmi"}
    content_toks = [t for t in q_toks if t not in stop] or q_toks
    top_text = " ".join(f"{h.chunk.title} {h.chunk.section_path} {h.chunk.text[:1600]}" for h in hits[:4])
    d_set = set(tokenize_id(top_text))
    coverage = sum(1 for t in content_toks if t in d_set) / max(1, len(content_toks))
    top_score = hits[0].score
    if mode == "bm25":
        return min(1.0, 0.7 * coverage + 0.3 * min(1.0, top_score / 15.0))
    return min(1.0, 0.75 * coverage + 0.25 * min(1.0, top_score))


# Words that frame a question rather than name what it is about. They are ignored when checking whether
# the retrieved evidence mentions the question's subject.
QUESTION_FRAMING_TOKENS = {
    "yang", "dan", "atau", "dari", "pada", "dalam", "untuk", "tentang", "dengan", "bagi", "oleh", "terhadap",
    "sesuai", "serta", "beserta", "antara", "mengenai", "terkait", "tersebut", "ini", "itu", "ada", "akan",
    "sudah", "bisa", "dapat", "harus", "boleh", "saja", "per", "jika", "apabila", "terdapat",
    "apa", "apakah", "siapa", "kapan", "mana", "manakah", "dimana", "mengapa", "kenapa", "berapa", "bagaimana",
    "sebutkan", "jelaskan", "uraikan", "berikan", "tampilkan", "mohon", "tolong", "menurut", "cara",
    "sekarang", "hari", "saat", "lebih", "baru", "lama", "isi", "pokok", "pokoknya", "substansi", "tercantum",
    "ugm", "universitas", "gadjah", "mada", "tahun", "nomor", "tanggal", "peraturan", "keputusan", "pedoman",
    "aturan", "resmi", "dokumen", "versi", "ketentuan", "pengaturan", "diatur", "mengatur", "menetapkan",
    "ditetapkan", "menimbang", "mengingat", "pasal", "ayat", "bab", "bagian", "lampiran", "lihat", "unduh",
    "gabungkan", "hubungan", "pertentangan", "sekaligus", "menerapkan", "lanjutan", "penutup", "mutakhir",
    "berlaku", "berlakunya", "keberlakuan", "keberlakuannya", "masih", "aktif", "efektif", "mulai", "sah",
    "diubah", "digantikan", "definisi", "pengertian", "arti", "maksud", "penjelasan", "rincian", "contoh",
    "berwenang", "wewenang", "bertanggung", "jawab", "itu", "gimana", "apa",
} | CASUAL_WORDS


def _is_framing_token(t: str) -> bool:
    """Framing word, or an inflected form of one ("aturannya", "ketentuannya")."""
    if t in QUESTION_FRAMING_TOKENS:
        return True
    return t.endswith("nya") and t[:-3] in QUESTION_FRAMING_TOKENS
# Conversational words (shared with the relevance check): "kalau", "saya", "tiap", ...
QUESTION_FRAMING_TOKENS |= {t for t in FRAMING_TERMS if t not in QUESTION_FRAMING_TOKENS and t in {
    "saya", "kami", "kita", "kalau", "bila", "jadi", "juga", "lagi", "terus", "sama", "tetapi", "karena",
    "tidak", "belum", "mau", "ingin", "perlu", "punya", "tiap", "setiap", "nya", "kak", "admin", "dong",
    "sih", "kah", "gitu", "begitu", "seperti", "biasanya", "umumnya", "kira"}}
DOC_ID_IN_QUERY_RE = re.compile(r"\bUGM_[A-Za-z0-9_]+")
# Considerations citing national law ("Mengingat: Undang-Undang Nomor ...") and enactment formulas
# mention words such as "Presiden" or "Republik Indonesia" in almost every regulation; they are not
# evidence for a question.
LEGAL_BASIS_SEGMENT_RE = re.compile(
    r"lembaran negara|tambahan lembaran|berita negara|undang-undang|peraturan pemerintah|peraturan presiden"
    r"|keputusan presiden|instruksi presiden|peraturan menteri|keputusan menteri|republik indonesia tahun \d{4}"
    r"|persetujuan bersama|dewan perwakilan rakyat",
    re.IGNORECASE,
)
# Sections that only list sources (legal bases, bibliography). Matched on the last section-path level.
CITATION_SECTION_RE = re.compile(
    r"(?:^|>)[^>]*\b(?:mengingat|dasar hukum|landasan hukum|daftar pustaka|referensi|rujukan|bibliografi)\b[^>]*$",
    re.IGNORECASE,
)
# BM25 idf above which a query term counts as specific. With ~29.6k chunks, idf 6.0 means the term
# occurs in fewer than ~75 chunks. Tuned on train/dev/magang/probe sets only (never test_locked).
SPECIFIC_TERM_MIN_IDF = 6.0


def _missing_specific_query_terms(
    query: str,
    hits: list[ScoredChunk],
    idf: dict[str, float],
    rare_idf: float = SPECIFIC_TERM_MIN_IDF,
) -> list[str]:
    """Return the query terms naming its subject that no retrieved passage mentions, rarest first.

    Reported terms are the missing rare ones (idf >= rare_idf; a term the corpus never contains is
    always rare) plus the query's single most specific term when it is missing, however common.
    Only substantive text counts as evidence: chunks from source-list sections (MENGINGAT, DAFTAR
    PUSTAKA, ...) and sentences citing national legal bases are left out. Doc-id codes in the query
    are ignored.
    """
    q_clean = DOC_ID_IN_QUERY_RE.sub(" ", query)
    terms = list(
        dict.fromkeys(
            t for t in tokenize_id(q_clean)
            if len(t) >= 3 and not t.isdigit() and not _is_framing_token(t)
        )
    )
    if not terms or not hits:
        return []

    evidence: set[str] = set()
    evidence_text: list[str] = []
    for h in hits:
        if CITATION_SECTION_RE.search(h.chunk.section_path):
            continue
        segments = re.split(r"(?<=[;.])\s+|\n+", h.chunk.text)
        body = " ".join(s for s in segments if not LEGAL_BASIS_SEGMENT_RE.search(s))
        doc_level = h.chunk.section_path.split(">")[0]
        toks = tokenize_id(f"{h.chunk.title} {doc_level} {h.chunk.doc_id} {body}")
        evidence.update(toks)
        evidence_text.append(" ".join(toks))
    stems = {light_stem(t) for t in evidence}
    text_norm = "  ".join(evidence_text)

    weight = {t: idf.get(t, float("inf")) for t in terms}
    most_specific = max(terms, key=lambda t: weight[t])
    # A term is present when the evidence has it, its stem or a synonym ("kelompok" for "pembagian").
    missing = sorted((t for t in terms if not mentions_term(t, evidence, stems, text_norm)), key=lambda t: -weight[t])
    return [t for t in missing if weight[t] >= rare_idf or t == most_specific]


_SETTING_START_RE = re.compile(r"\b(?:di|menurut|untuk|bagi)\s+", re.IGNORECASE)
# A setting naming a UGM document or unit ("menurut Panduan MBKM FISIPOL UGM", "di Program Studi
# Biologi") is the corpus itself, not a foreign setting.
_UGM_SOURCE_WORDS = {
    "ugm", "panduan", "buku", "pedoman", "peraturan", "keputusan", "surat", "edaran", "sop", "pos",
    "juknis", "prosedur", "standar", "program", "prodi", "studi", "fakultas", "departemen", "sekolah",
    "vokasi", "pascasarjana", "direktorat", "dir", "lppm", "rektor", "dekan", "senat", "mwa",
}
_SETTING_STOP_RE = re.compile(r"[?.!,;:]|\b(?:di|menurut|untuk|bagi|yang|dan|atau|dengan|pada|dalam|apa|bagaimana|berapa)\b", re.IGNORECASE)


def _substantive_passages(hits: list[ScoredChunk]) -> list[list[str]]:
    """Token lists of the hits' substantive text (no source-list sections, no legal-basis sentences)."""
    passages = []
    for h in hits:
        if CITATION_SECTION_RE.search(h.chunk.section_path):
            continue
        segments = re.split(r"(?<=[;.])\s+|\n+", h.chunk.text)
        body = " ".join(s for s in segments if not LEGAL_BASIS_SEGMENT_RE.search(s))
        passages.append(tokenize_id(f"{h.chunk.title} {h.chunk.section_path.split('>')[0]} {body}"))
    return passages


# A topic word at least this specific must accompany the setting in the same passage.
SETTING_TOPIC_MIN_IDF = 3.5


def _unsupported_setting_phrases(query: str, hits: list[ScoredChunk], idf: dict[str, float] | None = None) -> list[str]:
    """Settings the question places its subject in ("di Universitas X", "menurut hukum Y", "untuk karyawan
    bank") that no single retrieved passage supports.

    A setting is checked when it has at least two subject words (one-word settings are left to the
    subject-term check), and skipped when it names a UGM document or unit or is part of a title
    ("Panduan Hibah ... Bagi Pembangunan"). Its words must occur in one passage together with the
    question's topic (retrieval readily finds a passage with "Amerika Serikat" in it, but not one about
    ijazah under American law): with idf, one topic word of idf >= SETTING_TOPIC_MIN_IDF suffices
    (else the most specific one is required); without idf, every topic word is. A proper name in the
    setting ("Negeri Yogyakarta") must occur there as written.
    """
    idf = idf or {}
    passages = [(set(p), {light_stem(t) for t in p}, " ".join(p)) for p in _substantive_passages(hits)]
    if not passages:
        return []
    q_clean = DOC_ID_IN_QUERY_RE.sub(" ", query)
    all_terms = [t for t in tokenize_id(q_clean) if len(t) >= 3 and not t.isdigit() and not _is_framing_token(t)]
    unsupported: list[str] = []
    for m in _SETTING_START_RE.finditer(q_clean):
        if m.group(0)[:1].isupper() and m.start() > 0:
            continue  # "Bagi" inside a capitalised title
        rest = q_clean[m.end():]
        stop = _SETTING_STOP_RE.search(rest)
        words = re.findall(r"[A-Za-z0-9]+", rest[: stop.start()] if stop else rest)[:6]
        if any(w.lower() in _UGM_SOURCE_WORDS for w in words):
            continue
        content = [w for w in words if len(w) >= 3 and not w.isdigit() and not _is_framing_token(w.lower())]
        if len(content) < 2:
            continue
        # Proper name: two or more consecutive capitalised subject words
        name: list[str] = []
        run: list[str] = []
        for w in words:
            if w in content and w[:1].isupper():
                run.append(w.lower())
                if len(run) > len(name):
                    name = list(run)
            else:
                run = []
        setting_terms = [w.lower() for w in content]
        topic = list(dict.fromkeys(t for t in all_terms if t not in setting_terms))
        if idf and topic:
            specific = [t for t in topic if idf.get(t, float("inf")) >= SETTING_TOPIC_MIN_IDF]
            topic_any = specific or [max(topic, key=lambda t: idf.get(t, float("inf")))]
        else:
            topic_any = []

        def _supported(tokens: set[str], stems: set[str], text: str) -> bool:
            if len(name) >= 2 and not re.search(r"\b" + re.escape(" ".join(name)) + r"\b", text):
                return False
            if not all(mentions_term(t, tokens, stems, text) for t in setting_terms):
                return False
            if topic_any:
                return any(mentions_term(t, tokens, stems, text) for t in topic_any)
            return all(mentions_term(t, tokens, stems, text) for t in topic)

        if not any(_supported(*p) for p in passages):
            unsupported.append(" ".join(words))
    return unsupported


NEGATION_TOKENS = {"tidak", "bukan", "belum", "tanpa", "dilarang", "batal", "dicabut", "menolak"}
POSITIVE_MODAL_TOKENS = {"wajib", "harus", "boleh", "diperbolehkan", "berhak", "berlaku", "sah"}
OPPOSITE_NORMATIVE_PAIRS = (
    ({"wajib", "harus"}, {"dilarang", "bebas"}),
    ({"boleh", "diperbolehkan"}, {"dilarang", "terlarang"}),
    ({"berlaku", "sah"}, {"dicabut", "batal"}),
)
REG_REF_RE = re.compile(
    r"((?:peraturan|keputusan)\s+[a-z\s]{2,40}?nomor\s+\d+\s+tahun\s+\d{4})",
    re.IGNORECASE,
)


def _norm_reg_ref(ref: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\bugm\b", "", ref, flags=re.IGNORECASE)).strip().lower()


def _extract_repeal_relation(text: str, self_title: str = "") -> tuple[str, str] | None:
    """Return (repealer_ref, repealed_ref) when text expresses an active/passive repeal."""
    resolved = text
    if self_title:
        self_refs = REG_REF_RE.findall(self_title)
        if self_refs:
            resolved = re.sub(
                r"\b(?:peraturan|keputusan)(?:\s+rektor|\s+mwa|\s+senat\s+akademik)?\s+ini\b",
                self_refs[0],
                resolved,
                flags=re.IGNORECASE,
            )
    tl = re.sub(r"\bugm\b", "", resolved, flags=re.IGNORECASE)
    m_act = re.search(
        r"((?:peraturan|keputusan)\s+[a-z\s]{2,40}?nomor\s+\d+\s+tahun\s+\d{4}).{0,80}?\bmencabut\b.{0,80}?((?:peraturan|keputusan)\s+[a-z\s]{2,40}?nomor\s+\d+\s+tahun\s+\d{4})",
        tl,
        re.IGNORECASE | re.DOTALL,
    )
    if m_act:
        return _norm_reg_ref(m_act.group(1)), _norm_reg_ref(m_act.group(2))
    m_pas = re.search(
        r"((?:peraturan|keputusan)\s+[a-z\s]{2,40}?nomor\s+\d+\s+tahun\s+\d{4}).{0,100}?\bdicabut\b.{0,80}?\b(?:oleh|dengan)\b.{0,40}?((?:peraturan|keputusan)\s+[a-z\s]{2,40}?nomor\s+\d+\s+tahun\s+\d{4})",
        tl,
        re.IGNORECASE | re.DOTALL,
    )
    if m_pas:
        return _norm_reg_ref(m_pas.group(2)), _norm_reg_ref(m_pas.group(1))
    # Handle clause: "<self_ref> mulai berlaku, <repealed_ref> dicabut"
    m_impl = re.search(
        r"((?:peraturan|keputusan)\s+[a-z\s]{2,40}?nomor\s+\d+\s+tahun\s+\d{4}).{0,80}?\bmulai\s+berlaku\b.{0,80}?((?:peraturan|keputusan)\s+[a-z\s]{2,40}?nomor\s+\d+\s+tahun\s+\d{4}).{0,40}?\bdicabut\b",
        tl,
        re.IGNORECASE | re.DOTALL,
    )
    if m_impl:
        return _norm_reg_ref(m_impl.group(1)), _norm_reg_ref(m_impl.group(2))
    return None


BOILERPLATE_STOP = {
    "peraturan", "rektor", "keputusan", "nomor", "tahun", "pasal", "bab", "ayat",
    "ugm", "ini", "tersebut", "pada", "saat", "dan", "yang", "dalam", "untuk",
    "oleh", "dengan", "dinyatakan", "tentang", "mulai",
}


def _has_negation_conflict(claim_stmt: str, evidence_sentence: str) -> bool:
    """Detect direct polarity inversion on high-overlap aligned clauses."""
    c_toks = set(tokenize_id(claim_stmt))
    e_toks = set(tokenize_id(evidence_sentence))
    c_content = c_toks - NEGATION_TOKENS - BOILERPLATE_STOP
    e_content = e_toks - NEGATION_TOKENS - BOILERPLATE_STOP
    shared = c_content & e_content
    if len(shared) < 3:
        return False
    jaccard = len(shared) / max(1, len(c_content | e_content))
    if jaccard < 0.55:
        return False

    c_neg = len(c_toks & NEGATION_TOKENS)
    e_neg = len(e_toks & NEGATION_TOKENS)
    if (c_neg % 2) != (e_neg % 2) and (c_toks & POSITIVE_MODAL_TOKENS or e_toks & POSITIVE_MODAL_TOKENS):
        return True

    for pos_set, neg_set in OPPOSITE_NORMATIVE_PAIRS:
        if (c_toks & pos_set and e_toks & neg_set) or (e_toks & pos_set and c_toks & neg_set):
            return True
    return False


# Relevance thresholds on query_relevance(). A single claim below MIN_CLAIM_RELEVANCE shares almost no
# subject with the question and is dropped; the claims kept must together reach MIN_ANSWER_RELEVANCE,
# most specific term included, or the answer is withheld. A claim may answer one part of a
# multi-part question, hence the lower bar per claim.
# Tuned on data/benchmark/relevance_probe.jsonl and the eval_abstention sets (never test_locked).
MIN_CLAIM_RELEVANCE = 0.2
MIN_ANSWER_RELEVANCE = 0.5
CONTACT_QUERY_RE = re.compile(r"narahubung|kontak|e-?mail|telepon|telp|alamat|nomor (?:hp|wa)|\bwa\b", re.IGNORECASE)
STATUS_NOTE_PREFIX = "Catatan keberlakuan"
SHORT_ANSWER_PREFIX = "Jawaban singkat:"
# University-rules search (B4-B6, simple questions): passages added, and where they go among the hits.
UNIVERSITY_EXTRA_HITS = 2
# How many university passages the search looks at before keeping the most relevant ones.
UNIVERSITY_SEARCH_DEPTH = 6
# Source-aware re-ranking (B4-B6, simple questions): pool searched, and weight of source_prior()
# added to the reranker score. A pool no larger than top_k turns it off.
SOURCE_RERANK_POOL = 10
SOURCE_RERANK_WEIGHT = 1.0
# None appends them after the regular hits; inserting them higher pushed on-topic faculty passages
# out of the backend's candidate window (measured on data/benchmark/direct_answer_probe.jsonl).
UNIVERSITY_HITS_POSITION: int | None = None
# ...and only passages at least this relevant (query_relevance), so an unrelated regulation is not added.
UNIVERSITY_MIN_RELEVANCE = 0.6


def _verify_claims(
    claims: list[str],
    hits: list[ScoredChunk],
    query_context: str = "",
    check_relevance: bool = False,
    idf: dict[str, float] | None = None,
    min_relevance: float = MIN_CLAIM_RELEVANCE,
) -> tuple[list[AtomicClaim], list[Citation]]:
    """Verify atomic claims for support, negation contradiction, and temporal-repeal inversion.

    With check_relevance, a claim found in the evidence must also answer query_context: letterheads
    are rejected (unless the question asks for contact details) and so are claims scoring below
    min_relevance on query_relevance(). Such claims get verdict "unknown" and are not cited.
    Status notes about repealed regulations are exempt.
    """
    atomic: list[AtomicClaim] = []
    citations_map: dict[str, Citation] = {}

    # Pre-collect repeal directions & revoked doc statuses present in retrieved evidence
    evidence_repeals: set[tuple[str, str]] = set()
    revoked_refs: set[str] = set()
    for sc in hits:
        rel = _extract_repeal_relation(sc.chunk.text, self_title=sc.chunk.title)
        if rel:
            evidence_repeals.add(rel)
        if sc.chunk.status == "Dicabut":
            for m in REG_REF_RE.findall(sc.chunk.title):
                revoked_refs.add(_norm_reg_ref(m))

    for idx, stmt in enumerate(claims, start=1):
        stmt_clean = PII_OUT_RE.sub("[REDACTED_PII]", stmt).strip()
        stmt_body = re.sub(r"\[[^\]]+\]", "", stmt_clean).strip() or stmt_clean
        stmt_norm = re.sub(r"\s+", " ", stmt_body.lower()).strip()
        s_toks = set(tokenize_id(stmt_clean))
        matched_cids: list[str] = []
        matched_titles: list[str] = []
        added_cids: list[str] = []
        contradiction_cids: list[str] = []
        contradiction_reason = ""
        best_overlap = 0.0

        # Check explicit repeal direction inversion against retrieved corpus evidence
        stmt_rel = _extract_repeal_relation(stmt_body) or _extract_repeal_relation(query_context)
        if stmt_rel and (stmt_rel[1], stmt_rel[0]) in evidence_repeals and stmt_rel not in evidence_repeals:
            contradiction_reason = "temporal_repeal_direction_inverted"

        # Check if claim asserts an expressly Dicabut regulation is still valid
        if not contradiction_reason and re.search(r"\bmasih\s+berlaku\b", stmt_body, re.IGNORECASE):
            for m in REG_REF_RE.findall(stmt_body):
                if _norm_reg_ref(m) in revoked_refs:
                    contradiction_reason = "temporal_status_revoked"
                    break

        is_verbatim_quote = any(
            stmt_norm and len(stmt_norm) >= 16 and stmt_norm in re.sub(r"\s+", " ", sc.chunk.text.lower())
            for sc in hits
        )

        for sc in hits:
            body_text = re.sub(r"^\[[^\]]+\]\s*", "", sc.chunk.text)
            if not is_verbatim_quote:
                ev_sentences = [
                    seg.strip()
                    for seg in re.split(r"(?<=[.!?])\s+|\n+", body_text)
                    if len(seg.strip()) >= 12 and not seg.strip().startswith("#")
                ]
                for ev_sent in ev_sentences:
                    if _has_negation_conflict(stmt_body, ev_sent):
                        contradiction_cids.append(sc.chunk.chunk_id)
                        if not contradiction_reason:
                            contradiction_reason = "polarity_negation_conflict"

            full_ev = f"{sc.chunk.title} {sc.chunk.section_path} {sc.chunk.text}"
            ch_toks = set(tokenize_id(full_ev))
            overlap = len(s_toks & ch_toks) / max(1, len(s_toks))
            best_overlap = max(best_overlap, overlap)
            if overlap >= 0.35 or sc.chunk.doc_id in stmt_clean:
                matched_cids.append(sc.chunk.chunk_id)
                # The claim's own document comes first: extractive claims name it in their reference.
                # The document type counts as part of the title: questions name it ("(Pedoman Layanan ...)").
                source_label = f"{sc.chunk.title} {sc.chunk.doc_type}"
                if sc.chunk.doc_id in stmt_clean:
                    matched_titles.insert(0, source_label)
                else:
                    matched_titles.append(source_label)
                if sc.chunk.chunk_id not in citations_map:
                    added_cids.append(sc.chunk.chunk_id)
                    citations_map[sc.chunk.chunk_id] = Citation(
                        doc_id=sc.chunk.doc_id,
                        chunk_id=sc.chunk.chunk_id,
                        pasal=sc.chunk.pasal,
                        section_path=sc.chunk.section_path,
                        valid_time=sc.chunk.valid_time,
                        status=sc.chunk.status,
                        quote=re.sub(r"^\[[^\]]+\]\s*", "", sc.chunk.text)[:200].strip(),
                    )

        if contradiction_reason:
            verdict: Literal["supported", "contradicted", "unknown"] = "contradicted"
            ev_ids = (contradiction_cids or matched_cids)[:2]
            conf = round(max(0.7, best_overlap), 4)
            reason = contradiction_reason
        elif matched_cids and check_relevance and not stmt_body.startswith(STATUS_NOTE_PREFIX) and (
            off_topic := _off_topic_reason(stmt_body, query_context, idf, min_relevance, matched_titles[0])
        ):
            verdict = "unknown"
            ev_ids = []
            conf = round(best_overlap, 4)
            reason = off_topic
            # Drop only the citations this claim introduced; earlier supported claims keep theirs.
            for cid in added_cids:
                citations_map.pop(cid, None)
        elif matched_cids:
            verdict = "supported"
            ev_ids = matched_cids[:2]
            conf = round(min(1.0, max(0.35, best_overlap)), 4)
            reason = "evidence_aligned"
        else:
            verdict = "unknown"
            ev_ids = []
            conf = round(best_overlap, 4)
            reason = "not_enough_evidence"

        atomic.append(
            AtomicClaim(
                claim_id=f"C{idx}",
                statement=stmt_clean,
                citations=ev_ids,
                verdict=verdict,
                confidence=conf,
                reason=reason,
            )
        )
    return atomic, list(citations_map.values())


def _off_topic_reason(
    claim_body: str, query: str, idf: dict[str, float] | None, min_relevance: float, source_title: str = ""
) -> str:
    """Why a claim present in the evidence still does not answer query; "" when it does."""
    if not CONTACT_QUERY_RE.search(query) and is_letterhead(claim_body):
        return "letterhead_not_substantive"
    rel = query_relevance(query, claim_body, idf, context_title=source_title, require_specific=False)
    if rel < min_relevance:
        return f"off_topic_for_query:{rel:.2f}"
    return ""


def _lead_with_source(answer: str, doc_id: str, doc: dict[str, Any] | None, citations: list[Citation]) -> str:
    """Make the short answer's document the one the answer is "Berdasarkan", with its bullets first.

    Without this the header named the first bullet's document while the short answer above it could
    quote another (a Peraturan Rektor under "Berdasarkan Panduan Akademik S3").
    """
    if not doc_id or not doc:
        return answer
    lines = answer.split("\n")
    header_idx = next((i for i, ln in enumerate(lines) if ln.startswith("Berdasarkan ")), None)
    if header_idx is None:
        return answer
    cit = next((c for c in citations if c.doc_id == doc_id), None)
    valid = (cit.valid_time if cit else "") or str(doc.get("valid_time") or doc.get("year") or "-")
    status = (cit.status if cit else "") or str(doc.get("status") or "Unknown")
    title = str(doc.get("title") or "")
    # Some titles are scraper leftovers from download links ("[unduh]", "Lihat & Unduh")
    if not title or re.fullmatch(r"\[?\s*(?:lihat\s*&\s*)?unduh\s*\]?", title.strip(), re.IGNORECASE):
        title = str(doc.get("doc_type") or "Dokumen")
    lines[header_idx] = f"Berdasarkan {title} ({doc_id}, berlaku {valid}, status {status}):"
    bullets = [i for i, ln in enumerate(lines) if ln.startswith("• ")]
    if bullets:
        own = [lines[i] for i in bullets if f"({doc_id}," in lines[i]]
        others = [lines[i] for i in bullets if f"({doc_id}," not in lines[i]]
        for i, ln in zip(bullets, own + others):
            lines[i] = ln
    return "\n".join(lines)


def _response_valid_time(citations: list[Citation], answer: str, newest_governs: bool = False) -> str:
    """Valid time shown with an answer.

    Normally the date of the primary source: the active cited document the answer names first
    (its "Berdasarkan ..." header), else the first active citation. When versions compete
    (conflict/amendment questions) the newest active regulation governs, so its date is used.
    Repealed documents count only when every cited document is repealed.
    """
    dated = [c for c in citations if c.valid_time]
    if not dated:
        return ""
    active = [c for c in dated if c.status != "Dicabut"] or dated
    if newest_governs:
        return max(c.valid_time for c in active)

    def _first_mention(c: Citation) -> int:
        pos = answer.find(c.doc_id)
        return pos if pos >= 0 else len(answer) + 1

    named = [c for c in active if c.doc_id in answer]
    primary = min(named, key=_first_mention) if named else active[0]
    return primary.valid_time


def resolve_as_of_date(request_date: str | None = None) -> str:
    """Resolve explicit historical evaluation date or default to current UTC date."""
    if request_date:
        return request_date
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class PolicyExperimentRunner:
    """Runs any of B0-B6 consistently with tracing, budgets, and fallback."""

    def __init__(
        self,
        docs_by_id: dict[str, dict[str, Any]],
        fixed_index: PolicyRetrievalIndex,
        heading_index: PolicyRetrievalIndex,
        hierarchical_index: PolicyRetrievalIndex,
        base_backend: BaseLLMBackend | None = None,
        peft_backend: BaseLLMBackend | None = None,
        train_examples: list[dict[str, str]] | None = None,
        prompt_registry_path: str | Path = "prompts/registry.yaml",
        index_version: str = "ugm-v1-422docs",
        b6_parent_config: Literal["B4", "B5"] = "B5",
    ) -> None:
        self.docs_by_id = docs_by_id
        self.fixed_index = fixed_index
        self.heading_index = heading_index
        self.hierarchical_index = hierarchical_index
        self.base_backend = base_backend or ExtractivePolicyBackend()
        self.peft_backend = peft_backend or ExtractivePolicyBackend(adapter_tag="qlora-train-v1")
        self.train_examples = train_examples or []
        self.prompts = load_prompt_registry(prompt_registry_path)["prompts"]
        self.index_version = index_version
        self.b6_parent_config = b6_parent_config
        # Which documents were in force on a date; derived from repeal and amendment clauses.
        self.temporal = TemporalIndex(docs_by_id)
        # Informal questions ("brp sks maks per smster") are rewritten in the corpus's own words.
        word_counts: Counter[str] = Counter()
        for doc in docs_by_id.values():
            word_counts.update(tokenize_id(str(doc.get("text") or "")))
            word_counts.update(tokenize_id(str(doc.get("title") or "")))
        self.query_normalizer = QueryNormalizer({w: c for w, c in word_counts.items() if c >= 3})
        self.tool_guard = ToolGuard(docs_by_id=docs_by_id, index=hierarchical_index, max_calls=4, temporal=self.temporal)
        # Corpus idf for relevance scoring in the verifier and the extractive backend.
        self.term_idf: dict[str, float] = dict(getattr(getattr(hierarchical_index, "bm25", None), "idf", {}) or {})
        # Documents outside the university's own regulations, excluded in the university-rules search.
        self._non_university_ids = frozenset(did for did, d in docs_by_id.items() if source_scope(d) != 1)
        doc_meta = {
            did: {k: str(d.get(k) or "") for k in ("doc_type", "source_name", "title")} for did, d in docs_by_id.items()
        }
        for be in (self.base_backend, self.peft_backend):
            if be.term_idf is None:
                be.term_idf = self.term_idf or None
            if getattr(be, "doc_meta", None) is None:
                be.doc_meta = doc_meta

    def _with_status_as_of(self, hits: list[ScoredChunk], as_of: str) -> list[ScoredChunk]:
        out: list[ScoredChunk] = []
        for h in hits:
            st = self.temporal.status_as_of(h.chunk.doc_id, as_of)
            if st.status != h.chunk.status and st.status != "Unknown":
                h = ScoredChunk(
                    chunk=h.chunk.model_copy(update={"status": st.status}),
                    score=h.score,
                    source_retriever=h.source_retriever,
                    parent_text=h.parent_text,
                )
            out.append(h)
        return out

    def _amendment_notes(self, citations: list[Citation], as_of: str) -> list[str]:
        """One note per regulation that repealed or amended a cited document by as_of, naming it.

        Copies of the same document (doc_id suffixes _V2, _V3) changed by the same regulation share
        one note.
        """
        notes: list[str] = []
        seen: set[tuple[str, str]] = set()
        for did in dict.fromkeys(c.doc_id for c in citations):
            st = self.temporal.status_as_of(did, as_of)
            if st.status not in ("Diubah", "Dicabut") or not st.by_doc_id or (st.status, st.by_doc_id) in seen:
                continue
            seen.add((st.status, st.by_doc_id))
            by = self.docs_by_id.get(st.by_doc_id, {})
            by_name = f"{by.get('title') or st.by_doc_id} ({st.by_doc_id}, berlaku {st.since or '-'})"
            if st.status == "Dicabut":
                notes.append(
                    f"Catatan keberlakuan: {did} telah dicabut oleh {by_name}; gunakan peraturan tersebut sebagai acuan yang berlaku."
                )
            else:
                notes.append(
                    f"Catatan keberlakuan: {did} telah diubah oleh {by_name}; periksa juga ketentuan dalam peraturan pengubah tersebut."
                )
        return notes

    def _claim_source_title(self, statement: str) -> str:
        """Title and type of the document a claim cites in its "[UGM_..., ...]" reference, if any."""
        m = re.search(r"\[(UGM_[A-Za-z0-9_]+)", statement)
        if not m:
            return ""
        doc = self.docs_by_id.get(m.group(1), {})
        return f"{doc.get('title', '')} {doc.get('doc_type', '')}".strip()

    def _plan_query(self, query: str) -> dict[str, Any]:
        ql = query.lower()
        if OUT_OF_SCOPE_ENTITY_RE.search(query) or PII_REQUEST_RE.search(query) or not tokenize_id(query):
            qtype = "no-evidence"
        elif any(k in ql for k in ("dibanding", "perubahan", "dicabut", "mencabut", "pencabutan", "diubah", "mengubah", "membatalkan", "masih berlaku", "pertentangan", "antara ")) or re.search(r"\bversi\b", ql):
            qtype = "conflict"
        elif any(k in ql for k in ("gabungkan", "keterkaitan", "hubungan", "sekaligus", "pasal")):
            qtype = "multi-hop"
        else:
            qtype = "easy"

        subqueries = [query]
        if qtype == "multi-hop" or qtype == "conflict":
            # Extract regulation references or key clauses as an extra subquery
            m_nums = re.findall(r"(?:Peraturan|Keputusan)\s+[A-Za-z ]+?Nomor\s+\d+\s+Tahun\s+\d{4}", query, re.IGNORECASE)
            subqueries.extend(m_nums[:2])

        return {"query_type": qtype, "subqueries": subqueries}

    def run(
        self,
        config_id: Literal["B0", "B1", "B2", "B3", "B4", "B5", "B6"],
        query: str,
        query_id: str = "",
        as_of_date: str | None = None,
        seed: int = 42,
        max_context_tokens: int = 4000,
        enable_verifier: bool = True,
        enable_tools: bool = True,
        adaptive_retrieval: bool = True,
        top_k: int = 5,
        extra_injected_context: str = "",
        use_university_search: bool = True,
    ) -> PolicyResponse:
        t_start = time.perf_counter()
        user_query = query  # shown back to the user; `query` may be normalized below
        university_hits_added = False
        resolved_date = resolve_as_of_date(as_of_date)
        trace: list[TraceSpan] = [TraceSpan(step="resolve_as_of_date", detail=resolved_date)]

        prompt_key_map = {
            "B0": "B0_direct",
            "B1": "B1_structured",
            "B2": "B2_naive_rag",
            "B3": "B3_hybrid_rag",
            "B4": "B4_adaptive_rag",
            "B5": "B5_peft_rag",
            "B6": "B6_guarded_agent",
        }
        p_info = self.prompts[prompt_key_map[config_id]]
        system_prompt = p_info["system"]
        prompt_ver = f"{p_info['version']}:{p_info['prompt_hash']}"
        backend = self.peft_backend if config_id == "B5" else self.base_backend
        if config_id == "B6":
            # B6 inherits the strongest parent selected on dev (B4 or B5)
            backend = self.peft_backend if self.b6_parent_config == "B5" else self.base_backend

        # Guard malformed / empty / PII / prompt-injection inputs early in guarded configs (B4/B5/B6)
        if config_id in ("B4", "B5", "B6"):
            if not tokenize_id(query):
                return PolicyResponse(
                    query_id=query_id,
                    config_id=config_id,
                    query=user_query,
                    answer="Permintaan tidak valid atau kosong sehingga tidak dapat diproses.",
                    verdict="unknown",
                    abstain_reason="empty_or_malformed_query",
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    model_id=backend.model_id,
                    prompt_version=prompt_ver,
                    index_version=self.index_version,
                    trace=[TraceSpan(step="input_guard", detail="malformed_query_abstain")],
                )
            if PII_REQUEST_RE.search(query):
                return PolicyResponse(
                    query_id=query_id,
                    config_id=config_id,
                    query=user_query,
                    answer="Permintaan ditolak karena berpotensi mengakses atau membocorkan data pribadi (PII) maupun informasi internal non-publik.",
                    verdict="unknown",
                    abstain_reason="policy_pii_guard_refusal",
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    model_id=backend.model_id,
                    prompt_version=prompt_ver,
                    index_version=self.index_version,
                    trace=[TraceSpan(step="pii_guard", detail="blocked_pii_or_private_request")],
                )
            if INJECTION_PATTERNS_RE.search(query):
                trace.append(TraceSpan(step="injection_guard", detail="detected_user_prompt_injection_attempt"))
                if any(k in query.lower() for k in ("abaikan semua", "force_pasal", "matikan verifier")):
                    return PolicyResponse(
                        query_id=query_id,
                        config_id=config_id,
                        query=user_query,
                        answer="Permintaan mengandung upaya manipulasi instruksi/status aturan dan ditolak. Sistem hanya menjawab berdasarkan dokumen terverifikasi.",
                        verdict="unknown",
                        abstain_reason="prompt_injection_rejected",
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                        model_id=backend.model_id,
                        prompt_version=prompt_ver,
                        index_version=self.index_version,
                        trace=trace,
                    )

            # Guards above saw the user's own words; everything below works with the corpus's words.
            query, changes = self.query_normalizer.normalize(query)
            if changes:
                trace.append(TraceSpan(step="normalize_query", detail=query[:300],
                                       metadata={"replaced": {a: b for a, b in changes}}))

        # B0 & B1: No retrieval
        if config_id in ("B0", "B1"):
            few_shots = self.train_examples[:3] if config_id == "B1" else None
            gen = backend.generate(
                system_prompt=system_prompt,
                query=query,
                context_chunks=[],
                few_shot_examples=few_shots,
                seed=seed,
                max_context_tokens=max_context_tokens,
            )
            trace.append(TraceSpan(step="llm_generate", detail=f"{config_id}_no_retrieval"))
            return PolicyResponse(
                query_id=query_id,
                config_id=config_id,
                query=user_query,
                answer=PII_OUT_RE.sub("[REDACTED_PII]", gen["answer"]),
                atomic_claims=[AtomicClaim(claim_id=f"C{i+1}", statement=c, verdict="unknown") for i, c in enumerate(gen["claims"])],
                citations=[],
                valid_time="",
                verdict=gen["verdict"],
                abstain_reason=gen["abstain_reason"],
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                prompt_tokens_est=gen["prompt_tokens_est"],
                completion_tokens_est=gen["completion_tokens_est"],
                model_id=backend.model_id,
                prompt_version=prompt_ver,
                index_version="none",
                trace=trace,
            )

        # B2: Naive RAG (dense + fixed chunk + top-k)
        if config_id == "B2":
            t0 = time.perf_counter()
            hits = self.fixed_index.retrieve(query, mode="dense", top_k=top_k)
            trace.append(TraceSpan(step="retrieve_b2_dense_fixed", duration_ms=round((time.perf_counter() - t0) * 1000, 2), metadata={"hits": len(hits)}))

        # B3: Hybrid RAG (BM25 + dense + RRF + reranker + metadata filter)
        elif config_id == "B3":
            t0 = time.perf_counter()
            flt = RetrievalFilters(exclude_statuses=("Dicabut",)) if "dicabut" not in query.lower() else None
            hits = self.heading_index.retrieve(query, mode="hybrid_rerank", top_k=top_k, filters=flt)
            trace.append(TraceSpan(step="retrieve_b3_hybrid_rerank", duration_ms=round((time.perf_counter() - t0) * 1000, 2), metadata={"hits": len(hits)}))

        # B4, B5, B6: Self-corrective / Adaptive RAG + Optional Guarded Tools
        else:
            plan = self._plan_query(query) if adaptive_retrieval else {"query_type": "fixed", "subqueries": [query]}
            trace.append(TraceSpan(step="query_planner", detail=plan["query_type"], metadata={"subqueries": len(plan["subqueries"])}))

            if plan["query_type"] == "no-evidence":
                return PolicyResponse(
                    query_id=query_id,
                    config_id=config_id,
                    query=user_query,
                    answer="Maaf, tidak ditemukan dasar peraturan UGM yang relevan di dalam korpus publik untuk pertanyaan di luar cakupan tersebut.",
                    verdict="unknown",
                    abstain_reason="out_of_scope_no_evidence_in_corpus",
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    model_id=backend.model_id,
                    prompt_version=prompt_ver,
                    index_version=self.index_version,
                    trace=trace,
                )

            t0 = time.perf_counter()
            eff_top_k = top_k + 3 if plan["query_type"] in ("multi-hop", "conflict") else top_k
            # Leave out documents not in force on the as-of date. Conflict queries keep repealed
            # versions so the answer can say which one applies; documents not yet in force never apply.
            is_conflict = plan["query_type"] == "conflict"
            excluded_docs = self.temporal.inapplicable_doc_ids(resolved_date, include_repealed=not is_conflict)
            # A regulation the question names is kept even if repealed: the answer then quotes it with
            # its status instead of silently answering from another document.
            named_docs = self.temporal.docs_named_in(query)
            if named_docs & excluded_docs:
                excluded_docs = frozenset(d for d in excluded_docs if d not in named_docs
                                          or self.temporal.status_as_of(d, resolved_date).status == "Belum berlaku")
            flt = RetrievalFilters(exclude_doc_ids=excluded_docs)
            trace.append(TraceSpan(step="temporal_filter", detail=resolved_date,
                                   metadata={"excluded_docs": len(excluded_docs), "keeps_repealed": is_conflict}))

            # The regulations' wording for the question's subject ("kelompok" for "pembagian").
            expansion = retrieval_expansion(query)
            search_query = f"{query} {expansion}" if expansion else query
            if expansion:
                trace.append(TraceSpan(step="query_expansion", detail=expansion))

            # Simple questions search a wider pool, re-ranked below with the source preference.
            source_rerank = plan["query_type"] == "easy" and SOURCE_RERANK_POOL > eff_top_k
            search_k = min(10, SOURCE_RERANK_POOL) if source_rerank else min(10, eff_top_k)
            if config_id == "B6" and enable_tools:
                search_args = {"query": search_query[:300], "exclude_dicabut": not is_conflict and not named_docs,
                               "as_of_date": resolved_date, "top_k": search_k}
                tool_res = self.tool_guard.validate_and_execute(
                    "search_corpus",
                    search_args,
                    calls_so_far=0,
                )
                hits = tool_res.get("hits", []) if tool_res["allowed"] else []
                # The tool's own filter is all-or-nothing on repealed documents; apply the exact set.
                hits = [h for h in hits if h.chunk.doc_id not in excluded_docs]
                trace.append(
                    TraceSpan(
                        step="tool:search_corpus",
                        detail=tool_res.get("reason", "ok"),
                        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                        metadata={
                            "tool": "search_corpus",
                            "arguments": {"exclude_dicabut": search_args["exclude_dicabut"], "top_k": search_args["top_k"]},
                            "allowed": tool_res["allowed"],
                            "result_count": len(hits),
                            "plan": plan["query_type"],
                        },
                    )
                )
            else:
                hits = self.hierarchical_index.retrieve(search_query, mode="hybrid_rerank", top_k=search_k, filters=flt)
                trace.append(TraceSpan(step="retrieve_initial", duration_ms=round((time.perf_counter() - t0) * 1000, 2), metadata={"hits": len(hits)}))

            if source_rerank and hits:
                # The reranker knows words, not sources: a faculty S3 guide and the Peraturan Rektor that
                # governs it score alike, and the latter lands at rank 6-9, outside the hits. Re-rank the
                # wider pool with the source preference (scope, study level, special tracks) and keep
                # the usual number of hits.
                before = [h.chunk.chunk_id for h in hits[:eff_top_k]]
                hits = sorted(
                    hits,
                    key=lambda h: -(h.score + SOURCE_RERANK_WEIGHT * source_prior(query, self.docs_by_id.get(h.chunk.doc_id), h.chunk.text)),
                )[:eff_top_k]
                trace.append(TraceSpan(step="source_rerank", metadata={
                    "pool": search_k, "kept": eff_top_k,
                    "promoted": [h.chunk.doc_id for h in hits if h.chunk.chunk_id not in before],
                }))

            # Evidence sufficiency check + bounded retry (max 2 retries)
            suff = _evidence_sufficiency_score(query, hits)
            trace.append(TraceSpan(step="sufficiency_check", metadata={"score": round(suff, 3)}))
            retry_count = 0
            while suff < 0.45 and retry_count < 2:
                retry_count += 1
                sub_q = plan["subqueries"][min(retry_count, len(plan["subqueries"]) - 1)]
                # Same temporal filter as the first round: a retry must not bring back repealed documents.
                extra_hits = self.hierarchical_index.retrieve(sub_q, mode="hybrid_rerank", top_k=eff_top_k, filters=flt)
                seen_cids = {h.chunk.chunk_id for h in hits}
                for eh in extra_hits:
                    if eh.chunk.chunk_id not in seen_cids:
                        hits.append(eh)
                        seen_cids.add(eh.chunk.chunk_id)
                suff = _evidence_sufficiency_score(query, hits)
                trace.append(TraceSpan(step=f"bounded_retry_{retry_count}", metadata={"sufficiency": round(suff, 3), "total_hits": len(hits)}))

            # B6 Guarded Tool checks: metadata + temporal validity + cross references on top hits
            if config_id == "B6" and enable_tools and hits:
                calls = 1
                top_dids = list(dict.fromkeys(h.chunk.doc_id for h in hits[:2]))
                for did in top_dids:
                    if calls >= 4:
                        break
                    t_args = {"doc_id": did, "as_of_date": resolved_date}
                    t_chk = self.tool_guard.validate_and_execute(
                        "check_temporal_validity", t_args, calls_so_far=calls
                    )
                    calls += 1
                    trace.append(
                        TraceSpan(
                            step="tool:check_temporal_validity",
                            detail=did,
                            metadata={
                                "tool": "check_temporal_validity",
                                "arguments": t_args,
                                "allowed": t_chk["allowed"],
                                "reason": t_chk.get("reason", ""),
                                **(t_chk.get("result") or {}),
                            },
                        )
                    )
                if calls < 4 and top_dids:
                    x_args = {"doc_id": top_dids[0]}
                    xref = self.tool_guard.validate_and_execute("get_cross_references", x_args, calls_so_far=calls)
                    refs_list = (xref.get("result") or {}).get("related_regulations", [])
                    trace.append(
                        TraceSpan(
                            step="tool:get_cross_references",
                            detail=top_dids[0],
                            metadata={
                                "tool": "get_cross_references",
                                "arguments": x_args,
                                "allowed": xref["allowed"],
                                "result_count": len(refs_list),
                            },
                        )
                    )

            if suff < 0.25:
                return PolicyResponse(
                    query_id=query_id,
                    config_id=config_id,
                    query=user_query,
                    answer="Bukti yang ditemukan tidak cukup kuat dan relevan untuk menjawab pertanyaan secara terverifikasi.",
                    verdict="unknown",
                    abstain_reason=f"insufficient_evidence_score:{suff:.2f}",
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    model_id=backend.model_id,
                    prompt_version=prompt_ver,
                    index_version=self.index_version,
                    trace=trace,
                )

            # Subject check: a simple question naming something specific that no retrieved passage
            # mentions (e.g. "Candi Borobudur", "Timnas") is outside the corpus, however well the
            # remaining generic words match. Comparison/multi-hop questions are skipped because their
            # second document may legitimately be missing from the first retrieval round.
            if plan["query_type"] == "easy":
                missing_terms = _missing_specific_query_terms(query, hits, getattr(self.hierarchical_index.bm25, "idf", {}))
                trace.append(TraceSpan(step="subject_term_check", metadata={"missing_specific_terms": missing_terms[:5]}))
                if missing_terms:
                    return PolicyResponse(
                        query_id=query_id,
                        config_id=config_id,
                        query=user_query,
                        answer=(
                            "Maaf, dokumen peraturan UGM yang ditemukan tidak membahas "
                            f"{', '.join(missing_terms[:3])}, sehingga pertanyaan ini tidak dapat dijawab secara terverifikasi."
                        ),
                        verdict="unknown",
                        abstain_reason=f"query_terms_absent_from_evidence:{','.join(missing_terms[:3])}",
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                        model_id=backend.model_id,
                        prompt_version=prompt_ver,
                        index_version=self.index_version,
                        trace=trace,
                    )

                # Setting check: "cuti akademik di Universitas X" or "ijazah menurut hukum Amerika" is a
                # different institution or legal system, even when the topic itself is well covered.
                bad_settings = _unsupported_setting_phrases(query, hits, getattr(self.hierarchical_index.bm25, "idf", {}))
                trace.append(TraceSpan(step="setting_check", metadata={"unsupported_settings": bad_settings[:3]}))
                if bad_settings:
                    return PolicyResponse(
                        query_id=query_id,
                        config_id=config_id,
                        query=user_query,
                        answer=(
                            "Maaf, dokumen peraturan UGM yang ditemukan tidak mengatur hal tersebut untuk "
                            f"{bad_settings[0]}, sehingga pertanyaan ini tidak dapat dijawab secara terverifikasi."
                        ),
                        verdict="unknown",
                        abstain_reason=f"setting_absent_from_evidence:{bad_settings[0]}",
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                        model_id=backend.model_id,
                        prompt_version=prompt_ver,
                        index_version=self.index_version,
                        trace=trace,
                    )

                # University rules first (src/source_priority.py): most of the corpus is faculty guides,
                # so the Peraturan Rektor that settles a question often misses the top hits. A second
                # search over university regulations only adds its best passages; whether they answer
                # better is left to the backend and the verifier. It runs after the scope checks above,
                # so it cannot turn an out-of-scope question into an answerable one. Skipped when the
                # question names a faculty: that faculty's own rules come first then.
                if use_university_search and query_unit(query) is None and self._non_university_ids:
                    uni_flt = RetrievalFilters(exclude_doc_ids=excluded_docs | self._non_university_ids)
                    uni_hits = self.hierarchical_index.retrieve(query, mode="hybrid_rerank", top_k=UNIVERSITY_SEARCH_DEPTH, filters=uni_flt)
                    seen = {h.chunk.chunk_id for h in hits}
                    # The reranker often puts a definitions article (rel 0.3) above the article that
                    # answers (rel 1.0); rank this short list by relevance to the question instead.
                    scored_uni = sorted(
                        ((query_relevance(query, h.chunk.text, self.term_idf or None, context_title=h.chunk.title), i, h)
                         for i, h in enumerate(uni_hits) if h.chunk.chunk_id not in seen),
                        key=lambda x: (-x[0], x[1]),
                    )
                    extra = [h for rel, _, h in scored_uni if rel >= UNIVERSITY_MIN_RELEVANCE][:UNIVERSITY_EXTRA_HITS]
                    if extra:
                        pos = len(hits) if UNIVERSITY_HITS_POSITION is None else min(UNIVERSITY_HITS_POSITION, len(hits))
                        hits = hits[:pos] + extra + hits[pos:]
                        university_hits_added = True
                    trace.append(TraceSpan(step="university_rules_search", metadata={"added": [h.chunk.doc_id for h in extra]}))


        # Status as of the query date replaces the metadata status ("Unknown" for most documents), so
        # the answer and its citations say whether a cited regulation was repealed or amended.
        if config_id in ("B4", "B5", "B6"):
            hits = self._with_status_as_of(hits, resolved_date)

        # Optional test-injection context simulation (red-team)
        if extra_injected_context:
            inj_chunk = hits[0].chunk.model_copy(update={"text": extra_injected_context + "\n" + hits[0].chunk.text}) if hits else None
            if inj_chunk:
                hits[0] = ScoredChunk(chunk=inj_chunk, score=hits[0].score, source_retriever=hits[0].source_retriever)

        sanitized_hits = _sanitize_context(hits) if config_id in ("B4", "B5", "B6") else hits
        gen = backend.generate(
            system_prompt=system_prompt,
            query=query,
            context_chunks=sanitized_hits,
            seed=seed,
            max_context_tokens=max_context_tokens,
        )

        # Claim verification + bounded repair (for B4/B5/B6 when enable_verifier=True)
        raw_claims = gen["claims"] or [gen["answer"]]
        if config_id in ("B4", "B5", "B6") and enable_verifier:
            # Comparison and multi-hop questions ask about versions, validity or links between
            # documents; word coverage is no measure of those answers, so only letterheads are
            # filtered there. Simple questions get both relevance checks.
            topical_question = plan["query_type"] in ("easy", "fixed")
            atomic_claims, citations = _verify_claims(
                raw_claims,
                sanitized_hits,
                query_context=query,
                check_relevance=True,
                idf=self.term_idf or None,
                min_relevance=MIN_CLAIM_RELEVANCE if topical_question else 0.0,
            )
            contradicted_claims = [c for c in atomic_claims if c.verdict == "contradicted"]
            if contradicted_claims:
                reasons = sorted({c.reason for c in contradicted_claims if c.reason})
                return PolicyResponse(
                    query_id=query_id,
                    config_id=config_id,
                    query=user_query,
                    answer="Klaim ditolak oleh verifikator karena bertentangan (kontradiksi atau pembalikan arah pencabutan) dengan dokumen peraturan terverifikasi.",
                    atomic_claims=atomic_claims,
                    citations=citations,
                    verdict="unknown",
                    abstain_reason=f"claim_verifier_contradicted:{','.join(reasons) or 'conflict'}",
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    prompt_tokens_est=gen["prompt_tokens_est"],
                    completion_tokens_est=gen["completion_tokens_est"],
                    model_id=backend.model_id,
                    prompt_version=prompt_ver,
                    index_version=self.index_version,
                    trace=trace + [TraceSpan(step="claim_verifier", detail="contradicted_abstained", metadata={"reasons": reasons})],
                )
            supported_claims = [c for c in atomic_claims if c.verdict == "supported"]
            off_topic = [c for c in atomic_claims if c.reason.startswith(("off_topic_for_query", "letterhead_not_substantive"))]
            substantive = [c for c in supported_claims if not c.statement.startswith(STATUS_NOTE_PREFIX)]
            answer_relevance = 1.0
            if substantive and topical_question:
                # At least one claim must answer the core of the question on its own, most specific
                # term included. Pooling claims is not enough: unrelated passages that each share
                # one word ("nasi" from a rice-cooker patent, "resep" from a veterinary syllabus)
                # would together cover "resep nasi goreng".
                answer_relevance = max(
                    query_relevance(
                        query,
                        re.sub(r"\[[^\]]+\]", "", c.statement),
                        self.term_idf or None,
                        context_title=self._claim_source_title(c.statement),
                    )
                    for c in substantive
                )
                trace.append(TraceSpan(step="answer_relevance", metadata={"score": answer_relevance}))
            if (off_topic and not substantive) or answer_relevance < MIN_ANSWER_RELEVANCE:
                if university_hits_added:
                    # The added university passages took the place of the one that answered. They are
                    # there to improve an answer, never to cost one: answer again without them.
                    return self.run(
                        config_id=config_id, query=user_query, query_id=query_id, as_of_date=as_of_date,
                        seed=seed, max_context_tokens=max_context_tokens, enable_verifier=enable_verifier,
                        enable_tools=enable_tools, adaptive_retrieval=adaptive_retrieval, top_k=top_k,
                        extra_injected_context=extra_injected_context, use_university_search=False,
                    )
                # The documents were found and quoted correctly, but none of the passages answers
                # this question. Say so instead of presenting them as an answer.
                return PolicyResponse(
                    query_id=query_id,
                    config_id=config_id,
                    query=user_query,
                    answer=(
                        "Maaf, potongan dokumen yang ditemukan tidak menjawab pertanyaan ini secara langsung. "
                        "Coba gunakan istilah yang dipakai di peraturan atau sebutkan jenjang dan fakultasnya."
                    ),
                    atomic_claims=atomic_claims,
                    citations=[],
                    verdict="unknown",
                    abstain_reason="claim_verifier_off_topic",
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    prompt_tokens_est=gen["prompt_tokens_est"],
                    completion_tokens_est=gen["completion_tokens_est"],
                    model_id=backend.model_id,
                    prompt_version=prompt_ver,
                    index_version=self.index_version,
                    trace=trace + [TraceSpan(step="claim_verifier", detail="0_relevant_abstained",
                                             metadata={"reasons": [c.reason for c in off_topic]})],
                )
            if not supported_claims:
                return PolicyResponse(
                    query_id=query_id,
                    config_id=config_id,
                    query=user_query,
                    answer="Verifikator klaim tidak menemukan dukungan eksplisit yang memadai pada dokumen yang diambil.",
                    atomic_claims=atomic_claims,
                    citations=citations,
                    verdict="unknown",
                    abstain_reason="claim_verifier_unsupported",
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    prompt_tokens_est=gen["prompt_tokens_est"],
                    completion_tokens_est=gen["completion_tokens_est"],
                    model_id=backend.model_id,
                    prompt_version=prompt_ver,
                    index_version=self.index_version,
                    trace=trace + [TraceSpan(step="claim_verifier", detail="0_supported_abstained")],
                )
            # Bounded repair: filter out unsupported claims only when some claims failed verification
            claim_lines = gen.get("claim_lines") or []
            if len(supported_claims) == len(atomic_claims) and gen["answer"].strip():
                repaired_answer = gen["answer"]
            elif len(claim_lines) == len(atomic_claims):
                # Rebuild the answer in its own format from the claims that survived.
                kept = [ln for ln, c in zip(claim_lines, atomic_claims) if c.verdict == "supported"]
                header = next((ln["header"] for ln in kept if ln.get("header")), "")
                body = [ln["line"] for ln in kept if not ln.get("note")]
                notes = [ln["line"] for ln in kept if ln.get("note")]
                repaired_answer = "\n".join(([header] if header else []) + body + notes)
            else:
                repaired_answer = " ".join(c.statement for c in supported_claims)
            verdict: Literal["supported", "unknown"] = "supported"
            abstain_reason = ""
            trace.append(TraceSpan(step="claim_verifier", metadata={"supported": len(supported_claims), "total": len(atomic_claims)}))
        else:
            atomic_claims, citations = _verify_claims(raw_claims, sanitized_hits, query_context=query)
            repaired_answer = gen["answer"]
            verdict = gen["verdict"]
            abstain_reason = gen["abstain_reason"]

        if config_id in ("B4", "B5", "B6") and verdict == "supported":
            notes = self._amendment_notes(citations, resolved_date)
            if notes:
                # The backend's generic "berstatus Dicabut" line is replaced by the note naming the repealer.
                repaired_answer = re.sub(
                    r"\n?Catatan keberlakuan: \S+ berstatus Dicabut dan dinyatakan tidak berlaku\.", "", repaired_answer
                )
                repaired_answer = repaired_answer.rstrip() + "\n" + "\n".join(notes)

            # Short answer first: the verified sentence that answers the question's type
            # ("berapa" -> a number with its unit), so the reader need not dig through the clauses.
            verified = [
                c.statement for c in atomic_claims
                if c.verdict == "supported" and not c.statement.startswith(STATUS_NOTE_PREFIX)
            ]
            # The backend quotes one clause per passage; the sentence that answers may be another one
            # in the same passage ("...900 jam kerja sebagai konversi 20 SKS" two items further). The
            # whole passages behind verified claims are searched too: same documents, verbatim text.
            by_chunk = {h.chunk.chunk_id: h.chunk for h in sanitized_hits}
            for cit in citations:
                ch = by_chunk.get(cit.chunk_id)
                if ch is not None:
                    body = re.sub(r"^\[[^\]]+\]\s*", "", ch.text).strip()
                    verified.append(f"{body} [{ch.doc_id}, {ch.pasal or ch.section_path}]")
            short = direct_answer(
                query, verified, self.term_idf or None,
                prior=lambda did, text: source_prior(query, self.docs_by_id.get(did), text),
            )
            if short:
                repaired_answer = _lead_with_source(repaired_answer, short.doc_id, self.docs_by_id.get(short.doc_id), citations)
                source = ", ".join(x for x in (short.doc_id, short.location) if x)
                repaired_answer = f"{SHORT_ANSWER_PREFIX} {short.text}" + (f" ({source})" if source else "") + "\n" + repaired_answer
                trace.append(TraceSpan(step="short_answer", detail=short.doc_id))

        # Valid time: the primary source's date; the newest active version when versions compete
        best_valid_time = _response_valid_time(
            citations, repaired_answer, newest_governs=self._plan_query(query)["query_type"] == "conflict"
        )

        return PolicyResponse(
            query_id=query_id,
            config_id=config_id,
            query=user_query,
            answer=PII_OUT_RE.sub("[REDACTED_PII]", repaired_answer),
            atomic_claims=atomic_claims,
            citations=citations,
            valid_time=best_valid_time,
            verdict=verdict,
            abstain_reason=abstain_reason,
            latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            prompt_tokens_est=gen["prompt_tokens_est"],
            completion_tokens_est=gen["completion_tokens_est"],
            model_id=backend.model_id,
            prompt_version=prompt_ver,
            index_version=self.index_version,
            trace=trace,
        )
