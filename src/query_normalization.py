"""Turn an informal question into the words the regulations use.

People type "brp sks maks per smster?"; the regulations say "berapa sks maksimal per semester". Unseen
words get no weight in BM25 or in the relevance check, so "smster" was simply ignored and the question
lost its subject. Two steps, applied to the question before retrieval:

1. Chat abbreviations: a fixed list of unambiguous ones (brp, yg, mhs, maks, gmn, ...). Short forms
   that are also real terms in the corpus (TA, IP, AK, SY) are left alone.
2. Typos: a word the corpus never uses is replaced by the most frequent corpus word within a small
   edit distance ("smster" -> "semester", "beasiwa" -> "beasiswa"). Names and numbers are left alone,
   and so is a word with no clear best candidate.

The original question is kept for display; only retrieval, generation and verification see the
normalized one.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Unambiguous chat abbreviations and informal spellings -> the word used in regulations.
ABBREVIATIONS: dict[str, str] = {
    "brp": "berapa", "brapa": "berapa", "berapakah": "berapa",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "untk": "untuk", "u/": "untuk",
    "dri": "dari", "pd": "pada", "krn": "karena", "karna": "karena", "tdk": "tidak",
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak", "enggak": "tidak", "ngga": "tidak",
    "blm": "belum", "sdh": "sudah", "udah": "sudah", "udh": "sudah", "dah": "sudah", "jg": "juga",
    "bs": "bisa", "bsa": "bisa", "hrs": "harus", "kalo": "kalau", "klo": "kalau", "kl": "kalau",
    "gmn": "bagaimana", "gimana": "bagaimana", "bgmn": "bagaimana", "gmna": "bagaimana",
    "kpn": "kapan", "dmn": "dimana", "dmna": "dimana", "knp": "kenapa", "napa": "kenapa",
    "aja": "saja", "aj": "saja", "sm": "sama", "trs": "terus", "lg": "lagi", "tp": "tetapi",
    "tpi": "tetapi", "sy": "saya", "gw": "saya", "gue": "saya", "aku": "saya", "pake": "pakai",
    "pakek": "pakai", "telat": "terlambat", "ngajuin": "mengajukan", "ngurus": "mengurus",
    "dapet": "dapat", "dpt": "dapat", "bikin": "membuat", "gimanakah": "bagaimana",
    "maks": "maksimal", "max": "maksimal", "maksimum": "maksimal", "min": "minimal",
    "mhs": "mahasiswa", "mahasiwa": "mahasiswa", "dosbing": "dosen pembimbing",
    "dospem": "dosen pembimbing", "smt": "semester", "smstr": "semester", "sem": "semester",
    "thn": "tahun", "th": "tahun", "jml": "jumlah", "tgl": "tanggal", "bln": "bulan",
    "s1": "sarjana", "s2": "magister", "s3": "doktor", "d3": "diploma", "d4": "sarjana terapan",
    "kuliah2": "kuliah", "matkul": "mata kuliah", "makul": "mata kuliah", "mk": "mata kuliah",
    "nilai2": "nilai", "ipk-nya": "ipk", "cumlaud": "cumlaude", "cumlod": "cumlaude",
}

# Chat particles and forms of address. They are real words, not typos: "dong" must not become "doing".
CASUAL_WORDS: frozenset[str] = frozenset({
    "dong", "deh", "sih", "kok", "nih", "tuh", "yuk", "yah", "loh", "lho", "kah", "pun",
    "kak", "kakak", "mas", "mbak", "bang", "pak", "bu", "admin", "halo", "hai", "permisi",
    "makasih", "terima", "kasih", "tanya", "nanya", "mau", "soal", "ya",
})

# Underscores are part of a word so that document ids (UGM_PED_AKD_2023_038) stay whole.
_WORD_RE = re.compile(r"[A-Za-z0-9/_][A-Za-z0-9/_-]*")

# Corrected only when the word has this many letters, and only into frequent corpus words.
MIN_TYPO_LEN = 4
MIN_CANDIDATE_COUNT = 30


def _edit_distance(a: str, b: str, limit: int) -> int:
    """Damerau-Levenshtein (optimal string alignment) distance, or limit + 1 once it exceeds limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


def _is_subsequence(short: str, long: str) -> bool:
    it = iter(long)
    return all(ch in it for ch in short)


class QueryNormalizer:
    """Expands abbreviations and corrects typos against a corpus vocabulary."""

    def __init__(self, word_counts: dict[str, int], extra_known: Iterable[str] = ()) -> None:
        self.counts = word_counts
        self.known = set(word_counts) | set(extra_known) | set(ABBREVIATIONS) | CASUAL_WORDS
        self._by_first: dict[str, list[tuple[str, int]]] = {}
        for w, c in word_counts.items():
            if c >= MIN_CANDIDATE_COUNT and w.isalpha() and len(w) >= MIN_TYPO_LEN - 1:
                self._by_first.setdefault(w[0], []).append((w, c))
        self._cache: dict[str, str | None] = {}

    def correct(self, word: str) -> str | None:
        """The corpus word a typo most likely stands for, or None to leave the word as it is."""
        if word in self._cache:
            return self._cache[word]
        best: str | None = None
        if len(word) >= MIN_TYPO_LEN and word.isalpha() and word not in self.known:
            limit = 1 if len(word) <= 5 else 2
            scored: list[tuple[int, int, str]] = []
            for cand, count in self._by_first.get(word[0], ()):
                d = _edit_distance(word, cand, limit)
                if d > limit:
                    continue
                # Dropped vowels ("smster", "pmbimbing") are the commonest typo: prefer candidates that
                # only add letters.
                scored.append((d - (1 if _is_subsequence(word, cand) else 0), -count, cand))
            if scored:
                scored.sort()
                # Leave the word alone when two candidates are equally close and similarly common.
                if len(scored) == 1 or scored[0][0] < scored[1][0] or -scored[0][1] >= 3 * -scored[1][1]:
                    best = scored[0][2]
        self._cache[word] = best
        if len(self._cache) > 20000:
            self._cache.clear()
        return best

    def normalize(self, query: str) -> tuple[str, list[tuple[str, str]]]:
        """(normalized question, [(original word, replacement), ...])."""
        changes: list[tuple[str, str]] = []

        def _sub(m: re.Match[str]) -> str:
            raw = m.group(0)
            if "_" in raw:
                return raw
            low = raw.lower()
            repl = ABBREVIATIONS.get(low)
            if repl is None and not raw[:1].isupper():
                # Capitalised words are often names (Kampus Merdeka, Sardjito): never "correct" them.
                repl = self.correct(low)
            if repl is None or repl == low:
                return raw
            changes.append((raw, repl))
            return repl

        normalized = _WORD_RE.sub(_sub, query)
        return normalized, changes
