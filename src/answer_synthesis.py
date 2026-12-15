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
from collections.abc import Callable
from dataclasses import dataclass

from src.relevance import FRAMING_TERMS, light_stem, query_content_terms, query_relevance
from src.retrieval import tokenize_id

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
# A sentence that only points elsewhere ("ketentuan sebagaimana dimaksud pada huruf a") names no answer.
_CROSS_REFERENCE_RE = re.compile(r"\bsebagaimana dimaksud\b|\bketentuan tersebut\b|\bhal tersebut\b", re.I)
_MARKER_RE = re.compile(r"^(?:\(\d+\)|[a-zA-Z]\.|\d{1,2}\.|[-•])\s+")

MIN_RELEVANCE = 0.35
# A quantity answer naming specific things the question does not ("konversi MBKM" for a question on
# the SKS load, "predikat pujian" for one on study length) states a neighbouring rule.
EXTRA_SUBJECT_MIN_IDF = 5.0
EXTRA_SUBJECT_PENALTY = 0.1
EXTRA_SUBJECT_MAX_PENALTY = 0.3
# National legal bases listed by a regulation ("diatur ... pada: a. Undang-Undang No. 20 ...") are where
# the rule comes from, not the rule; unless the question asks for its legal basis.
_LEGAL_BASIS_RE = re.compile(r"\bundang-?undang\b|\bperaturan (?:menteri|pemerintah|presiden)\b|\blembaran negara\b", re.I)
_ASKS_LEGAL_BASIS_RE = re.compile(r"dasar hukum|landasan hukum|undang-?undang|peraturan menteri", re.I)
LEGAL_BASIS_PENALTY = 0.4
QUERY_NUMBER_BONUS = 0.3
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


# A possible list marker: "a.", "b)", "(1)", "12." preceded by a space or the start.
_ITEM_MARKER_RE = re.compile(r"(?:(?<=\s)|^)\(?([a-z]|\d{1,2})[.)]\s+(?=\S)")


def _next_marker(key: str) -> str:
    return str(int(key) + 1) if key.isdigit() else chr(ord(key) + 1)


def _split_items(text: str) -> tuple[str, list[str]]:
    """(stem, items) when text holds a sequential enumeration ("a. .. b. .." or "2. .. 3. ..").

    Only markers that continue the sequence count, so the "7." of "di semester 7. Mata Kuliah" is
    not taken for an item. Fewer than two items: (text, []).
    """
    found = list(_ITEM_MARKER_RE.finditer(text))
    chain: list[re.Match[str]] = []
    for i, m in enumerate(found):
        cur = [m]
        expect = _next_marker(m.group(1))
        for m2 in found[i + 1:]:
            if m2.group(1) == expect:
                cur.append(m2)
                expect = _next_marker(expect)
        if len(cur) > len(chain):
            chain = cur
    if len(chain) < 2:
        return text, []
    # The stem is the clause right before the list, not everything before it: in "...dinyatakan
    # drop-out; b. Evaluasi tahap akhir: 1. ... 2. ..." it is "Evaluasi tahap akhir".
    prefix = text[: chain[0].start()].strip()
    # A prefix closed by "." or ";" is a finished sentence or item, not an introduction to this list.
    stem = "" if prefix.endswith((".", ";")) else re.split(r"(?<=[;.])\s+(?:\(?(?:[a-z]|\d{1,2})[.)]\s+)?", prefix)[-1].strip()
    items = [text[a.end(): b.start()].strip() for a, b in zip(chain, chain[1:])] + [text[chain[-1].end():].strip()]
    return stem, [i for i in items if i]


def _units(body: str) -> list[tuple[str, str, bool, bool]]:
    """(text, stem, starts mid-sentence, is a whole list) for each sentence / ayat / list item."""
    units: list[tuple[str, str, bool, bool]] = []
    # Split at sentence ends and before ayat "(2)" (not "ayat (1)"), but keep a list ("...berikut: a. ...;
    # b. ...") whole: never after an item marker such as "b." (the items are split below).
    sentences = re.split(
        r"(?<!\b[a-zA-Z]\.)(?<!\b\d\.)(?<!\b\d\d\.)(?<!\bNo\.)(?<=[.!?])\s+(?=[A-Z(])"
        r"|(?<!ayat)(?<!huruf)\s+(?=\(\d+\)\s)"
        r"|\s+(?=[A-Z]\.\s+[A-Z][a-z])",  # section letters: "... SP 3. J. Masa studi ..."
        body,
    )
    for s_idx, sent in enumerate(sentences):
        sent = sent.strip()
        if len(sent) < 15:
            continue
        fragment = s_idx == 0 and sent[:1].islower()
        stem, items = _split_items(sent)
        units.append((sent, "", fragment, bool(items)))
        # A stem that is itself a fragment of the previous chunk says nothing; the items stand alone.
        item_stem = "" if (not stem or stem[:1].islower()) else stem
        for item in items:
            units.append((item, item_stem, False, False))
    return units


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    while _MARKER_RE.match(text):
        text = _MARKER_RE.sub("", text, count=1)
    # A heading repeated by the sentence it introduces: "Masa studi Masa studi berdasarkan ..."
    text = re.sub(r"^((?:\w+\s+){0,3}\w+)\s+\1\b", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"[;,]?\s*\b(?:dan|atau)$", "", text.rstrip(" ;,:")).rstrip(" ;,:")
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


def direct_answer(
    query: str,
    claims: list[str],
    idf: dict[str, float] | None,
    prior: Callable[[str, str], float] | None = None,
) -> ShortAnswer | None:
    """The best short answer drawn from verified claims (each ending in its "[doc, location, ...]" ref).

    prior(doc_id, text), when given, adds a source preference (src/source_priority.py).
    """
    qtype = question_type(query)
    q_terms = set(query_content_terms(query))
    q_stems = {light_stem(t) for t in q_terms}
    asks_legal_basis = bool(_ASKS_LEGAL_BASIS_RE.search(query))
    # Numbers the question itself names ("setara 20 SKS") pin which rule it is about.
    query_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", query))

    def _extra_subjects(text: str) -> int:
        if not idf:
            return 0
        # Spelled-out numbers ("14 (empat belas)") are the answer, not another subject.
        text = re.sub(r"\([a-z\s-]+\)", " ", text)
        extra = {
            t for t in tokenize_id(text)
            if len(t) >= 3 and not t.isdigit() and t not in FRAMING_TERMS and t not in q_terms
            and light_stem(t) not in q_stems and idf.get(t, 0.0) >= EXTRA_SUBJECT_MIN_IDF
        }
        return len(extra)

    wants_max = bool(_MAX_WORDS_RE.search(query)) or bool(re.search(r"\bberapa lama\b", query, re.I))
    wants_min = bool(_MIN_WORDS_RE.search(query))
    best: tuple[float, str, str, str] | None = None
    for claim in claims:
        m = _REF_RE.search(claim)
        doc_id, location = (m.group(1), m.group(2).strip()) if m else ("", "")
        body = _REF_RE.sub("", claim).strip()
        for unit, stem, fragment, whole_list in _units(body):
            text = f"{stem.rstrip(' :')}: {_clean(unit)}" if stem else unit
            rel = query_relevance(query, text, idf, require_specific=False)
            if rel < MIN_RELEVANCE:
                continue
            score = rel
            limit = MAX_CHARS
            if qtype == "quantity":
                if not _NUMBER_RE.search(text):
                    continue
                score += 0.4
                if wants_max and _MAX_WORDS_RE.search(text):
                    score += 0.2
                if wants_min and _MIN_WORDS_RE.search(text):
                    score += 0.2
                score -= min(EXTRA_SUBJECT_MAX_PENALTY, EXTRA_SUBJECT_PENALTY * _extra_subjects(text))
                if query_numbers and query_numbers & set(re.findall(r"\b\d+(?:[.,]\d+)?\b", text)):
                    score += QUERY_NUMBER_BONUS
            elif qtype == "condition":
                score += 0.3 if _CONDITION_RE.search(text) else 0.0
                score += 0.15 if _NUMBER_RE.search(text) else 0.0  # a concrete limit or date
            elif qtype == "actor":
                if not _ACTOR_RE.search(text):
                    continue
                score += 0.4
            elif qtype == "list":
                limit = LIST_MAX_CHARS
                if whole_list:
                    score += 0.3
            if whole_list and qtype in ("quantity", "condition", "actor"):
                score -= 0.15  # one item answers these; the whole list is the long way round
            if _CROSS_REFERENCE_RE.search(unit):
                score -= 0.15
            if not asks_legal_basis and _LEGAL_BASIS_RE.search(text):
                score -= LEGAL_BASIS_PENALTY
            if fragment:
                score -= 0.3
            if prior is not None:
                score += rel * prior(doc_id, text)  # a preference among sentences that answer
            if len(text) > limit:
                score -= 0.15 * (len(text) - limit) / limit
            if best is None or score > best[0]:
                best = (score, text, doc_id, location)
    if best is None:
        return None
    _, text, doc_id, location = best
    limit = LIST_MAX_CHARS if qtype == "list" else MAX_CHARS
    return ShortAnswer(text=_clean(_trim(_clean(text), limit)), doc_id=doc_id, location=location)
