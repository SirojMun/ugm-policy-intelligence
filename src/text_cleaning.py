"""Remove letterheads and cover-letter boilerplate from document text before it is indexed.

Scanned decrees often open with the issuing unit's letterhead (address, phone, fax, email, website)
and a cover letter ("Nomor : ... Lamp. : ... Yth. ... Dengan hormat, bersama ini kami sampaikan ...").
OCR runs these into the first paragraph, so they end up in the first chunk of the document, where they
match the document's subject words and get retrieved, then quoted, as if they were a rule.

Only real letterheads are removed: a cluster of at least three markers lying close together that holds
a phone or fax number with digits, an email address or website, and either letter metadata (Nomor :,
Lamp. :, Hal :, Yth., Dengan hormat) or a place at the very start of the document. That leaves alone
  * contact blocks in guides ("Narahubung", the agency to send a proposal to), which are information;
  * blank forms listing the fields "Email", "Nomor Telepon/HP" without values;
  * examples of letterheads in the regulation on official letters ("Contoh bentuk kepala naskah ..."),
    and any document about "naskah dinas".

The stored document text is not changed; only the text that is chunked and indexed is.
"""

from __future__ import annotations

import re

_MARKER_RE = re.compile(
    r"\btelp\.?|\btelepon\b|\bfax\.?|\bfaks(?:imile)?\b|\blaman\s*:|\bwebsite\s*:|\be-?mail\s*:|\bpos-el\s*:"
    r"|[\w.-]+@[\w-]+(?:\.[\w-]+)*\.(?:ac|co|go|or)\.id\b|\bnomor\s*:|\blamp(?:iran)?\.?\s*:|\bhal\s*:"
    r"|\bperihal\s*:|\byth\b\.?|\bkode pos\b|\bdengan hormat\b|\bbersama ini kami\b|\bkami sampaikan\b"
    r"|\batas perhatian\b",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(r"(?:telp\.?|telepon|fax\.?|faks(?:imile)?)\s*[.:]*\s*\(?\+?\d[\d\s().,-]{5,}", re.IGNORECASE)
_WEB_RE = re.compile(r"[\w.-]+@[\w-]+(?:\.[\w-]+)*\.(?:ac|co|go|or)\.id\b|\blaman\s*:|\bwebsite\s*:|\bwww\.", re.IGNORECASE)
_LETTER_META_RE = re.compile(
    r"\bnomor\s*:|\blamp(?:iran)?\.?\s*:|\bhal\s*:|\bperihal\s*:|\byth\b|\bdengan hormat\b|\bkami sampaikan\b",
    re.IGNORECASE,
)
_EXAMPLE_RE = re.compile(r"\bcontoh\b|\bformat\b|\btemplate\b", re.IGNORECASE)
_NASKAH_DINAS_RE = re.compile(r"naskah\s+dinas", re.IGNORECASE)
# A letterhead within this many characters of the start of a document needs no letter metadata.
DOC_START_WINDOW = 400

# Contact details and letter numbers: the only parts of a letterhead that are removed. The subject
# line (Hal, Perihal), the addressee and the cover-letter sentences say what the letter is about and
# stay in the index.
_REMOVABLE_RE = re.compile(
    r"\btelp\.?|\btelepon\b|\bfax\.?|\bfaks(?:imile)?\b|\blaman\s*:|\bwebsite\s*:|\be-?mail\s*:|\bpos-el\s*:"
    r"|[\w.-]+@[\w-]+(?:\.[\w-]+)*\.(?:ac|co|go|or)\.id\b|\bwww\.[\w.-]+"
    # Letter fields are capitalised labels; "nomor:" inside a sentence is a reference, not a field.
    r"|(?-i:\b(?:Nomor|NOMOR|No\.?|Lamp(?:iran)?\.?|LAMPIRAN))\s*:",
    re.IGNORECASE,
)
# A run is removed only if it holds contact details, not a lone letter field or email address.
_CONTACT_RE = re.compile(
    r"\btelp|\btelepon|\bfax|\bfaks|\blaman\s*:|\bwebsite\s*:|\be-?mail\s*:|\bpos-el\s*:|\bwww\.", re.IGNORECASE
)
# Where the value of a letter field or contact field ends.
_FIELD_STOP_RE = re.compile(
    r"\s{2,}|\n|\s\|\s|\s(?=(?:Lamp|LAMP|Hal\b|Halt|HAL\b|Perihal|PERIHAL|Yth|YTH)\b)|[.;](?=\s+[A-Z])"
)
# Contact details introduced as whom to contact are information, wherever they appear.
_CONTACT_INVITE_RE = re.compile(
    r"narahubung|hubungi|kontak|contact person|\bcp\b|informasi lebih lanjut|informasi lebih lengkap", re.IGNORECASE
)

# Markers further apart than this belong to different clusters.
MAX_MARKER_GAP = 150
# Removable markers further apart than this are removed as separate runs, so that text between
# them (a heading, a requirement that mentions an email address) is kept.
MAX_REMOVABLE_GAP = 60
MIN_CLUSTER_MARKERS = 3


_COVER_LETTER_RE = re.compile(r"dengan hormat|bersama ini kami|kami sampaikan|atas perhatian", re.IGNORECASE)
_FIELD_RE = re.compile(r"nomor|lamp|hal|perihal|telp|telepon|fax|faks|laman|website|e-?mail|pos-el", re.IGNORECASE)


def _marker_end(text: str, m: re.Match[str]) -> int:
    """Where the value of a marker ends: an email or website runs to the next space; a field such
    as "Nomor : 12/UN1/2022" or "Telp. (0274) 541020, 582598" to the next double space or line end,
    at most 70 characters; a cover-letter phrase to the end of its sentence."""
    word = m.group(0)
    if _COVER_LETTER_RE.match(word):
        return _span_end(text, m.end())
    if "@" in word:
        return m.end()
    if _FIELD_RE.match(word):
        stop = _FIELD_STOP_RE.search(text, m.end(), min(len(text), m.end() + 70))
        return stop.start() if stop else min(len(text), m.end() + 70)
    return m.end()


def _cluster_markers(text: str) -> list[tuple[int, int, int]]:
    """(start, end, marker count) of each run of markers lying close together; end is where the last
    marker's value ends."""
    clusters: list[tuple[int, int, int]] = []
    start = end = -1
    count = 0
    for m in _MARKER_RE.finditer(text):
        if count and m.start() - end > MAX_MARKER_GAP:
            clusters.append((start, end, count))
            count = 0
        if not count:
            start = m.start()
        end = max(end, _marker_end(text, m)) if count else _marker_end(text, m)
        count += 1
    if count:
        clusters.append((start, end, count))
    return clusters


def _span_start(text: str, pos: int) -> int:
    """Start of the sentence or line holding pos, looking back at most 200 characters."""
    floor = max(0, pos - 200)
    cut = max(text.rfind("\n", floor, pos), text.rfind(". ", floor, pos))
    return cut + 1 if cut >= 0 else floor


def _span_end(text: str, pos: int) -> int:
    """End of the sentence or line after pos, looking ahead at most 300 characters."""
    ceil = min(len(text), pos + 300)
    m = re.compile(r"\.(?=\s+[A-Z(]|\s*$)|\n").search(text, pos, ceil)
    return m.end() if m else pos


def find_letterhead_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) character spans of the letterhead and cover-letter blocks in text."""
    spans: list[tuple[int, int]] = []
    if len(_NASKAH_DINAS_RE.findall(text)) >= 2:
        return spans
    for c_start, c_end, count in _cluster_markers(text):
        if count < MIN_CLUSTER_MARKERS:
            continue
        block = text[c_start:c_end]
        if not (_PHONE_RE.search(block) and _WEB_RE.search(block)):
            continue
        if not (_LETTER_META_RE.search(block) or c_start < DOC_START_WINDOW):
            continue
        if _EXAMPLE_RE.search(text[max(0, c_start - 120):c_start]):
            continue
        if _CONTACT_INVITE_RE.search(text[max(0, c_start - 120):c_end]):
            continue
        spans.extend(_removable_runs(text, c_start, c_end))
    return spans


def _removable_runs(text: str, c_start: int, c_end: int) -> list[tuple[int, int]]:
    """Spans of contact details and letter-number fields inside a detected letterhead."""
    runs: list[tuple[int, int]] = []
    r_start = r_end = -1
    for m in _REMOVABLE_RE.finditer(text, c_start, min(len(text), c_end + 80)):
        end = m.end() if "@" in m.group(0) or m.group(0).lower().startswith("www") else _marker_end(text, m)
        end = min(end, c_end) if end > c_end else end
        if r_start >= 0 and m.start() - r_end <= MAX_REMOVABLE_GAP:
            r_end = max(r_end, end)
            continue
        if r_start >= 0:
            runs.append((r_start, r_end))
        r_start, r_end = m.start(), end
    if r_start >= 0:
        runs.append((r_start, r_end))
    runs = [(s, e) for s, e in runs if _CONTACT_RE.search(text, s, e)]
    if runs:
        # The address before the first contact field belongs to the letterhead too.
        runs[0] = (_span_start(text, runs[0][0]), runs[0][1])
    return runs


def remove_letterheads(text: str) -> tuple[str, int]:
    """Text without letterhead and cover-letter blocks, and how many blocks were removed."""
    spans = find_letterhead_spans(text)
    if not spans:
        return text, 0
    out: list[str] = []
    last = 0
    for s, e in spans:
        if s < last:
            s = last
        out.append(text[last:s])
        last = max(last, e)
    out.append(text[last:])
    cleaned = re.sub(r"[ \t]{2,}", " ", "".join(out))
    return cleaned, len(spans)


# ---------------------------------------------------------------------------------------------
# OCR and PDF-extraction artefacts
# ---------------------------------------------------------------------------------------------
#
# Three artefacts are repaired before indexing:
#   * letter-spaced text ("d i m a k s u d  h u r u f"): PDF text drawn one glyph at a time comes out
#     with a space after every letter. Each run of single letters is joined and split back into words
#     with the corpus's own vocabulary; it is rewritten only when every piece is a known word.
#   * "$", "&" or "!" used for spaces ("Buku$ Panduan$", "Dekan&Bidang", "Jumlah!SKS!") in documents
#     where it happens throughout; each character is judged on its own.
#   * font-encoded garbage ("3(1*868/$1 3(1<(/(.6,$1", "$~1• J r r t"): runs of tokens made mostly
#     of symbols are removed.

import math  # noqa: E402
from collections import Counter  # noqa: E402

_LETTER_RUN_RE = re.compile(r"(?<!\S)(?:[A-Za-z] ){4,}[A-Za-z](?!\S)")
_WORD_RE = re.compile(r"[a-z]{2,}")
# Separator -> what must follow it to count towards detection. "!" must sit between two words
# ("Jumlah!SKS"); after a capitalised word it is an OCR misreading of "I" ("MENTER! KEUANGAN").
# Once a document is found to use a separator as a space, every use after a word is replaced.
GLUED_SPACE_CHARS = {"$": r"(?=\s|\w|$)", "&": r"(?=\s|\w|$)", "!": r"(?=\w)"}
GLUED_SPACE_MIN = 100
_OCR_EXCLAMATION_I_RE = re.compile(r"(?<=[A-Z]{2})!(?=[\s,.;:)]|$)")
# "=" and "*" are left out: formulas use them.
_SYMBOL_TOKEN_RE = re.compile(r"[~!{}<>^`\\|\[\]$•þ]")
# Joined words longer than this need many occurrences to count as one word ("sekolahpascasarjana"
# comes from email addresses and would otherwise beat "sekolah pascasarjana").
LONG_WORD = 13
LONG_WORD_MIN_COUNT = 50
MAX_SEGMENT_WORD = 24
MIN_GARBAGE_RUN = 6


class Vocabulary:
    """Word frequencies of a corpus, for splitting joined letters back into words."""

    def __init__(self, texts: list[str], min_count: int = 3) -> None:
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(_WORD_RE.findall(t.lower()))
        self.counts = {
            w: c for w, c in counts.items()
            if c >= min_count and (len(w) <= LONG_WORD or c >= LONG_WORD_MIN_COUNT)
        }
        self.total = float(sum(self.counts.values()) or 1)

    def cost(self, word: str) -> float | None:
        c = self.counts.get(word)
        return -math.log(c / self.total) if c else None

    def segment(self, letters: str) -> list[str] | None:
        """Most probable split of letters (lowercase, no spaces) into known words, or None."""
        n = len(letters)
        best: list[tuple[float, int]] = [(0.0, 0)] + [(math.inf, 0)] * n
        for i in range(1, n + 1):
            for j in range(max(0, i - MAX_SEGMENT_WORD), i):
                if best[j][0] == math.inf:
                    continue
                c = self.cost(letters[j:i])
                if c is not None and best[j][0] + c < best[i][0]:
                    best[i] = (best[j][0] + c, j)
        if best[n][0] == math.inf:
            return None
        words: list[str] = []
        i = n
        while i > 0:
            j = best[i][1]
            words.append(letters[j:i])
            i = j
        return words[::-1]


def rejoin_letter_spacing(text: str, vocab: Vocabulary) -> tuple[str, int]:
    """Rewrite runs of space-separated single letters as words; return text and runs rewritten."""
    fixed = 0

    def _fix(m: re.Match[str]) -> str:
        nonlocal fixed
        glyphs = m.group(0).split(" ")
        words = vocab.segment("".join(glyphs).lower())
        # Reject splits into many short pieces: those are more likely letters of a table or a list.
        if not words or sum(len(w) for w in words) / len(words) < 3:
            return m.group(0)
        out, k = [], 0
        for w in words:
            out.append("".join(glyphs[k:k + len(w)]))  # keep the original capitalisation
            k += len(w)
        fixed += 1
        return " ".join(out)

    return _LETTER_RUN_RE.sub(_fix, text), fixed


def fix_glued_spaces(text: str) -> str:
    """Replace "$", "&" or "!" used as a space, each only where a document uses it so throughout
    (at least GLUED_SPACE_MIN times right after a word)."""
    changed = False
    for ch, follow in GLUED_SPACE_CHARS.items():
        detect = re.compile(r"(?<=[\w.,):])" + re.escape(ch) + follow)
        if len(detect.findall(text)) >= GLUED_SPACE_MIN:
            text = re.sub(r"(?<=[\w.,):])" + re.escape(ch) + r"(?=\s|\w|$)", " ", text)
            # Lone separators left on their own lines or between spaces.
            text = re.sub(r"(?m)(?<!\S)" + re.escape(ch) + r"+(?!\S)", " ", text)
            changed = True
    return re.sub(r"[ \t]{2,}", " ", text) if changed else text


def fix_ocr_exclamation_i(text: str) -> str:
    """'MENTER! KEUANGAN' -> 'MENTERI KEUANGAN', 'TN!' -> 'TNI': "!" read for "I" after capitals."""
    return _OCR_EXCLAMATION_I_RE.sub("I", text)


def remove_symbol_garbage(text: str) -> tuple[str, int]:
    """Remove runs of at least MIN_GARBAGE_RUN tokens that are mostly symbols."""
    toks = list(re.finditer(r"\S+", text))

    def _bad(t: str) -> bool:
        if len(t) == 1:
            return bool(_SYMBOL_TOKEN_RE.match(t)) or t in "Jrt"
        # Unclosed brackets count as odd symbols too: "3(1*868/$1" is garbage, "(f(t+1))" is not.
        unclosed = max(0, t.count("(") - t.count(")")) + max(0, t.count(")") - t.count("("))
        return len(_SYMBOL_TOKEN_RE.findall(t)) + unclosed >= 2

    flags = [_bad(m.group(0)) for m in toks]
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(toks):
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(toks) and flags[j + 1]:
            j += 1
        if j - i + 1 >= MIN_GARBAGE_RUN:
            spans.append((toks[i].start(), toks[j].end()))
        i = j + 1
    if not spans:
        return text, 0
    out, last = [], 0
    for s, e in spans:
        out.append(text[last:s])
        last = e
    out.append(text[last:])
    return "".join(out), len(spans)


def clean_for_index(text: str, vocab: Vocabulary | None = None) -> tuple[str, dict[str, int]]:
    """All index-time cleaning in order; returns the text and how many fixes of each kind applied."""
    stats: dict[str, int] = {}
    text = fix_glued_spaces(text)
    text = fix_ocr_exclamation_i(text)
    text, stats["letterheads"] = remove_letterheads(text)
    text, stats["symbol_garbage"] = remove_symbol_garbage(text)
    if vocab is not None:
        text, stats["letter_spacing"] = rejoin_letter_spacing(text, vocab)
    return text, stats
