"""Which regulations were in force on a given date.

The corpus metadata leaves `status` as "Unknown" for almost every document, and the as-of date of a
query used to be recorded in the trace without affecting the answer. This module derives status from
the regulations themselves and makes it a function of the date:

* Repeal: a regulation stating "Pada saat Peraturan Rektor ini mulai berlaku, Peraturan Rektor Nomor 8
  Tahun 2020 ... dicabut dan dinyatakan tidak berlaku" (or "... mencabut Peraturan Rektor Nomor ...")
  repeals the regulation it names, from its own effective date.
* Amendment: a regulation titled "Perubahan atas Peraturan Rektor Nomor 7 Tahun 2022" amends that one,
  which stays in force as amended ("Diubah").
* Not yet in force: a document whose effective date is after the as-of date.

References are resolved to documents by (kind, number, year), read from the title ("Peraturan Rektor
Nomor 2 Tahun 2022 tentang ...") or, for decrees, from regulation_number and year. References to
regulations outside the corpus are ignored. A status written in the metadata (Berlaku, Diubah,
Dicabut) is kept when no event in the corpus says otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_KIND = (
    r"(peraturan|keputusan)\s+(rektor|majelis\s+wali\s+amanat|mwa|senat\s+akademik|dewan\s+guru\s+besar)"
)
REG_REF_RE = re.compile(
    _KIND + r"(?:\s+universitas\s+gadjah\s+mada|\s+ugm)?\s+nomor\s+(\d+)(?:/[\w./-]+)?\s+tahun\s+(\d{4})",
    re.IGNORECASE,
)
_REPEALED_RE = re.compile(r"dicabut\s+dan\s+dinyatakan\s+tidak\s+berlaku", re.IGNORECASE)
_REPEALS_RE = re.compile(r"\bmencabut\b", re.IGNORECASE)
_AMENDS_RE = re.compile(r"perubahan\s+(?:\w+\s+)?atas\s+", re.IGNORECASE)
# The clause naming what is repealed starts at one of these, before "dicabut ...".
_CLAUSE_START_RE = re.compile(r"pada\s+saat|dengan\s+berlakunya|###|\n\n", re.IGNORECASE)

# Only regulations and decrees can repeal or amend; a guide that quotes a repeal does not.
REGULATION_DOC_TYPES = {
    "Peraturan Rektor", "Keputusan Rektor", "Peraturan MWA", "Keputusan MWA", "Peraturan Senat Akademik",
    "Keputusan Senat Akademik", "Statuta / Eksternal",
}

_DOC_TYPE_KIND = {
    "Peraturan Rektor": "peraturan rektor",
    "Keputusan Rektor": "keputusan rektor",
    "Peraturan MWA": "peraturan majelis wali amanat",
    "Keputusan MWA": "keputusan majelis wali amanat",
    "Keputusan Senat Akademik": "keputusan senat akademik",
}

RegKey = tuple[str, int, int]


def _norm_kind(kind: str, body: str) -> str:
    body = re.sub(r"\s+", " ", body.lower())
    return f"{kind.lower()} {'majelis wali amanat' if body == 'mwa' else body}"


def _key(m: re.Match[str]) -> RegKey:
    return (_norm_kind(m.group(1), m.group(2)), int(m.group(3)), int(m.group(4)))


def effective_date(doc: dict[str, Any]) -> str:
    """ISO date from which a document applies: effective_date, else valid_time, else ""."""
    return str(doc.get("effective_date") or doc.get("valid_time") or "")[:10]


@dataclass(frozen=True)
class StatusEvent:
    doc_id: str  # the document affected
    by_doc_id: str  # the document that repeals or amends it
    kind: str  # "Dicabut" or "Diubah"
    effective: str  # ISO date the event takes effect ("" when unknown: assumed long in force)


@dataclass(frozen=True)
class StatusAsOf:
    status: str  # "Berlaku", "Diubah", "Dicabut", "Belum berlaku" or the metadata value (often "Unknown")
    by_doc_id: str = ""
    since: str = ""


class TemporalIndex:
    """Repeal and amendment events between corpus documents, queried by date."""

    def __init__(self, docs_by_id: dict[str, dict[str, Any]]) -> None:
        self.docs_by_id = docs_by_id
        self.keys: dict[RegKey, list[str]] = {}
        for did, doc in docs_by_id.items():
            for k in self._own_keys(doc):
                self.keys.setdefault(k, [])
                if did not in self.keys[k]:
                    self.keys[k].append(did)
        self.events: dict[str, list[StatusEvent]] = {}
        self._inapplicable_cache: dict[tuple[str, bool], frozenset[str]] = {}
        for did, doc in docs_by_id.items():
            if doc.get("doc_type") not in REGULATION_DOC_TYPES:
                continue
            for ev in self._events_from(did, doc):
                lst = self.events.setdefault(ev.doc_id, [])
                if ev not in lst:
                    lst.append(ev)

    @staticmethod
    def _own_keys(doc: dict[str, Any]) -> list[RegKey]:
        keys: list[RegKey] = []
        m = REG_REF_RE.search(str(doc.get("title") or ""))
        # A title "Perubahan atas Peraturan Rektor Nomor 7 ..." names the amended regulation, not itself.
        if m and not _AMENDS_RE.search(str(doc.get("title") or "")[: m.start()]):
            keys.append(_key(m))
        kind = _DOC_TYPE_KIND.get(str(doc.get("doc_type") or ""))
        num = re.match(r"\s*(\d+)\s*/", str(doc.get("regulation_number") or ""))
        if kind and num and doc.get("year"):
            k = (kind, int(num.group(1)), int(doc["year"]))
            if k not in keys:
                keys.append(k)
        return keys

    def _resolve(self, key: RegKey, exclude: str) -> list[str]:
        return [d for d in self.keys.get(key, []) if d != exclude]

    def _events_from(self, did: str, doc: dict[str, Any]) -> list[StatusEvent]:
        text = str(doc.get("text") or "")
        own = set(self._own_keys(doc))
        eff = effective_date(doc)
        events: list[StatusEvent] = []

        def _add(m: re.Match[str], kind: str) -> None:
            k = _key(m)
            if k in own:
                return
            for target in self._resolve(k, did):
                events.append(StatusEvent(target, did, kind, eff))

        # "... <references> dicabut dan dinyatakan tidak berlaku": references between the start of the
        # clause and the phrase.
        for m in _REPEALED_RE.finditer(text):
            lo = max(0, m.start() - 1500)
            starts = list(_CLAUSE_START_RE.finditer(text, lo, m.start()))
            clause_start = starts[-1].start() if starts else max(0, m.start() - 600)
            for r in REG_REF_RE.finditer(text, clause_start, m.start()):
                _add(r, "Dicabut")
        # "... mencabut <reference>": the reference right after the verb, within the sentence.
        for m in _REPEALS_RE.finditer(text):
            end = text.find(".", m.end(), m.end() + 400)
            for r in REG_REF_RE.finditer(text, m.end(), end if end > 0 else m.end() + 400):
                _add(r, "Dicabut")
                break
        # Title "Perubahan atas <reference>".
        title = str(doc.get("title") or "")
        am = _AMENDS_RE.search(title)
        if am:
            r = REG_REF_RE.search(title, am.end())
            if r:
                _add(r, "Diubah")
        return events

    def docs_named_in(self, text: str) -> set[str]:
        """Documents a text names by reference ("Peraturan Rektor Nomor 13 Tahun 2020")."""
        named: set[str] = set()
        for m in REG_REF_RE.finditer(text):
            named.update(self.keys.get(_key(m), []))
        return named

    def status_as_of(self, doc_id: str, as_of: str) -> StatusAsOf:
        """Status of doc_id on as_of (ISO date). Events in the corpus override the metadata status."""
        doc = self.docs_by_id.get(doc_id, {})
        start = effective_date(doc)
        if start and as_of and start > as_of:
            return StatusAsOf("Belum berlaku", since=start)
        applied = [e for e in self.events.get(doc_id, []) if not e.effective or not as_of or e.effective <= as_of]
        repeal = [e for e in applied if e.kind == "Dicabut"]
        if repeal:
            first = min(repeal, key=lambda e: e.effective or "0000")
            return StatusAsOf("Dicabut", first.by_doc_id, first.effective)
        amend = [e for e in applied if e.kind == "Diubah"]
        if amend:
            last = max(amend, key=lambda e: e.effective or "0000")
            return StatusAsOf("Diubah", last.by_doc_id, last.effective)
        meta = str(doc.get("status") or "Unknown")
        if self.events.get(doc_id) and meta in ("Dicabut", "Diubah"):
            # The metadata reflects an event that, on as_of, had not happened yet.
            return StatusAsOf("Berlaku")
        return StatusAsOf(meta)

    def inapplicable_doc_ids(self, as_of: str, include_repealed: bool = True) -> frozenset[str]:
        """Documents that did not apply on as_of: not yet in force, and (optionally) repealed."""
        cache_key = (as_of, include_repealed)
        if cache_key in self._inapplicable_cache:
            return self._inapplicable_cache[cache_key]
        out: set[str] = set()
        for did, doc in self.docs_by_id.items():
            start = effective_date(doc)
            if start and as_of and start > as_of:
                out.add(did)
        if include_repealed:
            for did in self.events:
                if self.status_as_of(did, as_of).status == "Dicabut":
                    out.add(did)
            for did, doc in self.docs_by_id.items():
                if doc.get("status") == "Dicabut" and did not in self.events:
                    out.add(did)
        result = frozenset(out)
        if len(self._inapplicable_cache) > 64:
            self._inapplicable_cache.clear()
        self._inapplicable_cache[cache_key] = result
        return result
