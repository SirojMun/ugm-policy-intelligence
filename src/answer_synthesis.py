"""A short, direct answer placed above the quoted evidence.

The extractive backend answers with whole clauses copied from regulations; the fact asked for is
often in the middle of a 500-character paragraph. This module picks, from the clauses that passed
verification, the single sentence or list item that answers the question's type:

* quantity ("berapa", "berapa lama", "batas maksimal"): a sentence stating a number with its unit,
  preferably on the side the question asks about (maksimal vs minimal);
* condition ("kapan"): a sentence stating when or under which condition;
* actor ("siapa"): a sentence naming an office or person;
* list ("apa syarat", "apa saja", "bagaimana prosedur"): the stem that introduces the list, with
  its items;
* general: the sentence covering the question best.

The text is a substring of a verified claim (plus, for a list item, the stem it belongs to), so the
short answer is as grounded as the claims it comes from. When no sentence fits, there is no short
answer: an empty line is better than a confident wrong one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.relevance import query_relevance

_REF_RE = re.compile(r"\s*\[(UGM_[A-Za-z0-9_]+),\s*([^,\]]*)[^\]]*\]\s*$")
_UNIT = r"(?:semester|tahun|bulan|minggu|hari|jam|sks|kali|persen|%)"
_NUMBER_RE = re.compile(
    rf"\b\d+(?:[.,]\d+)?\s*(?:\([a-z\s-]+\)\s*)?{_UNIT}\b|\b\d,\d{{1,2}}\b|\b\d{{3}}\b",
    re.IGNORECASE,
)
_MAX_WORDS_RE = re.compile(r"\b(?:maksimal|maksimum|paling lama|paling banyak|selama-lamanya|batas|sebanyak-banyaknya)\b", re.I)
_MIN_WORDS_RE = re.compile(r"\b(?:minimal|minimum|sekurang-kurangnya|paling sedikit|paling sedikitnya|sedikitnya)\b", re.I)
_CONDITION_RE = re.compile(r"\b(?:apabila|jika|bila|dalam hal|yang tidak|setelah|sebelum|paling lambat|selambat-lambatnya)\b", re.I)
_ACTOR_RE = re.compile(
    r"\b(?:rektor|wakil rektor|dekan|wakil dekan|ketua|kaprodi|kepala|direktur|sekretaris|senat|dosen pembimbing|"
    r"pembimbing|panitia|tim|komisi|pimpinan|pejabat)\b",
    re.I,
)
# Enumeration and ayat markers at the start of a unit: "(6)", "a.", "12.", "J." (a section letter).
_MARKER_RE = re.compile(r"^(?:\(\d+\)|[a-zA-Z]\.|\d{1,2}\.|[-•])\s+")
_ITEM_START_RE = re.compile(r"\s(?=(?:[a-z]|\d{1,2})\.\s+\S)")

MIN_RELEVANCE = 0.35
MAX_CHARS = 300
LIST_MAX_CHARS = 420


@dataclass
class ShortAnswer:
    text: str
    doc_id: str
    location: str


def question_type(query: str) -> str:
    ql = query.lower()
    if re.search(r"\bsiapa\b", ql):
        return "actor"
    if re.search(r"\bkapan\b", ql):
        return "condition"
    if re.search(r"\bberapa\b|\bjumlah\b|\bbatas\b", ql):
        return "quantity"
    if re.search(r"\bapa saja\b|\bsebutkan\b|\bsyarat\b|\bpersyaratan\b|\bprosedur\b|\btata cara\b|\blangkah\b|\btahapan\b", ql):
        return "list"
    return "general"


def _units(body: str) -> list[tuple[str, str, bool]]:
    """(unit text, stem it belongs to or "", starts mid-sentence) for each sentence / ayat / list item."""
    units: list[tuple[str, str, bool]] = []
    # Split at sentence ends and before ayat "(2)", but keep a list ("...berikut: a. ...; b. ...") whole:
    # never after an item marker such as "b." and never at ";" (the items are split below).
    sentences = re.split(
        r"(?<!\b[a-zA-Z]\.)(?<!\b\d\.)(?<!\b\d\d\.)(?<!\bNo\.)(?<=[.!?])\s+(?=[A-Z(])|\s+(?=\(\d+\)\s)"
        r"|\s+(?=[A-Z]\.\s+[A-Z][a-z])",  # section letters: "... SP 3. J. Masa studi ..."
        body
    )
    for s_idx, sent in enumerate(sentences):
        sent = sent.strip()
        if len(sent) < 15:
            continue
        fragment = s_idx == 0 and sent[:1].islower()
        if ":" in sent:
            stem, _, rest = sent.partition(":")
            items = [i.strip() for i in _ITEM_START_RE.split(" " + rest) if i.strip()]
            units.append((sent, "", fragment))  # the whole list, for list questions
            if len(items) > 1:
                for item in items:
                    units.append((item, stem.strip(), False))
            continue
        units.append((sent, "", fragment))
    return units


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    while _MARKER_RE.match(text):
        text = _MARKER_RE.sub("", text, count=1)
    text = text.rstrip(" ;,:")
    if text and text[-1] not in ".!?)":
        text += "."
    return text[:1].upper() + text[1:]


def _trim(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    # Keep the clause holding the first number when there is one, else cut at a word boundary.
    m = _NUMBER_RE.search(text)
    if m and m.end() > limit:
        start = max(text.rfind(",", 0, m.start()), text.rfind(";", 0, m.start()))
        piece = text[start + 1:].strip() if start >= 0 else text[m.start() - limit // 2:]
        return _trim(piece, limit)
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + " …"


def direct_answer(query: str, claims: list[str], idf: dict[str, float] | None) -> ShortAnswer | None:
    """The best short answer drawn from verified claims (each ending in its "[doc, location, ...]" ref)."""
    qtype = question_type(query)
    wants_max = bool(_MAX_WORDS_RE.search(query)) or bool(re.search(r"\bberapa lama\b", query, re.I))
    wants_min = bool(_MIN_WORDS_RE.search(query))
    best: tuple[float, str, str, str] | None = None
    for claim in claims:
        m = _REF_RE.search(claim)
        doc_id, location = (m.group(1), m.group(2).strip()) if m else ("", "")
        body = _REF_RE.sub("", claim).strip()
        for unit, stem, fragment in _units(body):
            text = f"{stem}: {_clean(unit)}" if stem else unit
            rel = query_relevance(query, text, idf, require_specific=False)
            if rel < MIN_RELEVANCE:
                continue
            score = rel
            limit = MAX_CHARS
            if qtype == "quantity":
                if not _NUMBER_RE.search(unit):
                    continue
                score += 0.4
                if wants_max and _MAX_WORDS_RE.search(unit):
                    score += 0.2
                if wants_min and _MIN_WORDS_RE.search(unit):
                    score += 0.2
            elif qtype == "condition":
                score += 0.3 if _CONDITION_RE.search(unit) else 0.0
            elif qtype == "actor":
                if not _ACTOR_RE.search(unit):
                    continue
                score += 0.4
            elif qtype == "list":
                limit = LIST_MAX_CHARS
                if ":" in unit and not stem:
                    score += 0.3
            if fragment:
                score -= 0.3
            if len(text) > limit:
                score -= 0.15 * (len(text) - limit) / limit
            if best is None or score > best[0]:
                best = (score, text, doc_id, location)
    if best is None:
        return None
    _, text, doc_id, location = best
    limit = LIST_MAX_CHARS if qtype == "list" else MAX_CHARS
    return ShortAnswer(text=_clean(_trim(_clean(text), limit)), doc_id=doc_id, location=location)
