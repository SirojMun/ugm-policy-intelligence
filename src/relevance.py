"""Does a passage answer the question, or does it merely share words with it?

The claim verifier used to ask only "is this sentence in a retrieved document?". An extractive answer
copies sentences from retrieved documents, so every claim passed, including letterheads and passages
about electricity bills for a question about tuition. This module scores how well a single passage
covers the question's own subject:

* coverage: the share of the question's content terms found in the passage body, weighted by BM25 idf
  so that specific words (cumlaude, UKT) count far more than generic ones (program, akademik);
* proximity: matched terms scattered across a long passage ("maksimal 25%" ... "masa studi") count for
  less than terms that sit together;
* a handful of synonym groups so "cumlaude" finds "pujian" and "maksimal" finds "paling lama".

Only the passage body is scored. Document titles are left out on purpose: a title such as
"SK Keringanan UKT" made every line of that document, its letterhead included, look relevant.
"""

from __future__ import annotations

import math
import re

from src.query_normalization import CASUAL_WORDS
from src.retrieval import tokenize_id

# Words that frame a question rather than name its subject.
FRAMING_TERMS = {
    "yang", "dan", "atau", "dari", "pada", "dalam", "untuk", "tentang", "dengan", "bagi", "oleh", "terhadap",
    "sesuai", "serta", "beserta", "antara", "mengenai", "terkait", "tersebut", "ini", "itu", "ada", "akan",
    "sudah", "bisa", "dapat", "harus", "boleh", "saja", "per", "jika", "apabila", "terdapat", "di", "ke",
    "apa", "apakah", "siapa", "kapan", "mana", "manakah", "dimana", "mengapa", "kenapa", "berapa", "bagaimana",
    "sebutkan", "jelaskan", "uraikan", "berikan", "tampilkan", "mohon", "tolong", "menurut", "cara",
    "sekarang", "hari", "saat", "lebih", "baru", "lama", "isi", "pokok", "ugm", "universitas", "gadjah",
    "mada", "tahun", "nomor", "tanggal", "aturan", "resmi", "dokumen", "ketentuan", "pengaturan", "diatur",
    "mengatur", "the", "what", "how", "is", "of", "for", "are", "to", "a", "an", "in",
    # Words that steer a comparison or version question; the pipeline's QUESTION_FRAMING_TOKENS too.
    "uraikan", "substansi", "tercantum", "pokoknya", "versi", "menetapkan", "ditetapkan", "menimbang",
    "mengingat", "pasal", "ayat", "bab", "bagian", "lampiran", "lihat", "unduh", "gabungkan", "hubungan",
    "pertentangan", "sekaligus", "menerapkan", "lanjutan", "penutup", "mutakhir", "berlaku", "berlakunya",
    "keberlakuan", "keberlakuannya", "masih", "aktif", "efektif", "mulai", "sah", "diubah", "digantikan",
    "definisi", "pengertian", "arti", "maksud", "penjelasan", "rincian", "contoh", "telah", "oleh",
    "januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus", "september", "oktober",
    "november", "desember", "peraturan", "keputusan", "pedoman", "panduan", "buku", "surat", "edaran",
    # Conversational words left after expanding chat abbreviations (src/query_normalization.py).
    *("saya", "kami", "kita", "kalau", "bila", "jadi", "juga", "lagi", "terus", "sama", "tetapi", "karena",
      "tidak", "belum", "mau", "ingin", "perlu", "punya", "tiap", "setiap", "nya", "kak", "admin", "dong",
      "sih", "ya", "kah", "gitu", "begitu", "seperti", "biasanya", "umumnya", "kira"),
    # "Siapa yang berwenang dalam X" asks who decides X; the subject is X.
    "berwenang", "wewenang", "bertanggung", "jawab",
} | CASUAL_WORDS

# Words naming the kind of answer wanted ("syarat", "prosedur") rather than its subject. A list of
# requirements rarely says "syarat" in each line, so these weigh little and are never the term an
# answer must contain, unless the question has nothing else.
QUESTION_TYPE_TERMS = {
    "syarat", "persyaratan", "prosedur", "mekanisme", "tata", "alur", "tahapan", "tahap", "langkah",
    "proses", "kebijakan", "kriteria",
}
QUESTION_TYPE_MAX_WEIGHT = 0.5

# Synonym groups: a query term in a group is found when the passage contains any member.
# Members may be multi-word phrases; they are matched as whole words.
SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("maksimal", "maksimum", "maks", "paling lama", "paling banyak", "paling lambat", "selambat lambatnya", "batas"),
    ("minimal", "minimum", "paling sedikit", "sekurang kurangnya", "sekurangkurangnya"),
    ("cumlaude", "cum laude", "pujian"),
    ("ukt", "uang kuliah tunggal"),
    ("sks", "satuan kredit semester"),
    ("ipk", "indeks prestasi kumulatif"),
    ("dikonversi", "konversi", "diakui", "rekognisi", "disetarakan"),
    ("plagiarisme", "plagiat", "plagiasi"),
    ("drop", "putus studi", "dikeluarkan", "diberhentikan"),
    ("mengajukan", "diajukan", "pengajuan", "permohonan"),
    ("syarat", "persyaratan", "ketentuan"),
    # "pembagian UKT" in a question is "kelompok UKT" in the regulations.
    ("pembagian", "kelompok", "golongan", "penggolongan", "pengelompokan", "kategori"),
    ("terlambat", "keterlambatan", "melewati batas"),
    ("biaya", "tarif", "besaran"),
    ("praktik", "praktek"),
)

_SYNONYMS: dict[str, tuple[str, ...]] = {}
for _group in SYNONYM_GROUPS:
    for _member in _group:
        if " " not in _member:
            _SYNONYMS[_member] = _group

# Letterhead and correspondence lines: an address block, phone and fax numbers, a letter number.
# Two or more of these in one passage mean it is a letterhead, not a rule.
_LETTERHEAD_RE = re.compile(
    r"\btelp\b|\btelepon\b|\bfax\b|\bfaks\b|\blaman\s*:|\bwebsite\s*:|\bemail\s*:|\be-mail\s*:|@[a-z0-9-]+\.(?:ac|co|go)\.id"
    r"|\bnomor\s*:|\blamp(?:iran)?\.?\s*:|\bhal\s*:|\bperihal\s*:|\byth\b|\bkode pos\b"
    r"|\bdengan hormat\b|\bbersama ini kami\b|\bkami sampaikan\b|\btembusan\b|\bhormat kami\b",
    re.IGNORECASE,
)

_PREFIXES = ("meng", "meny", "mem", "men", "me", "peng", "peny", "pem", "pen", "pe", "ber", "be", "ter", "di", "ke", "se")
_SUFFIXES = ("nya", "kan", "an", "i")


def light_stem(token: str) -> str:
    """Strip one common Indonesian prefix and suffix; keep at least four letters."""
    t = token
    for p in _PREFIXES:
        if t.startswith(p) and len(t) - len(p) >= 4:
            t = t[len(p):]
            break
    for s in _SUFFIXES:
        if t.endswith(s) and len(t) - len(s) >= 4:
            t = t[: -len(s)]
            break
    return t


# Multi-word spellings folded into one query term before tokenizing.
_QUERY_FOLDS = ((re.compile(r"\bcum\s+laude\b", re.IGNORECASE), "cumlaude"),
                (re.compile(r"\bdrop\s*out\b", re.IGNORECASE), "drop"),
                # Synonym groups map "ukt" to the long form, but not the long form's words to "ukt".
                (re.compile(r"\buang\s+kuliah\s+tunggal\b", re.IGNORECASE), "ukt"),
                (re.compile(r"\bindeks\s+prestasi\s+kumulatif\b", re.IGNORECASE), "ipk"),
                (re.compile(r"\bsatuan\s+kredit\s+semester\b", re.IGNORECASE), "sks"))


def query_content_terms(query: str) -> list[str]:
    """The question's subject words, in order, without framing words, digits or repeats."""
    for pat, repl in _QUERY_FOLDS:
        query = pat.sub(repl, query)
    return list(
        dict.fromkeys(
            t for t in tokenize_id(query)
            if len(t) >= 2 and not t.isdigit() and t not in FRAMING_TERMS
            and not (t.endswith("nya") and t[:-3] in FRAMING_TERMS)
        )
    )


# Search-query additions for words people use that the regulations phrase differently. Kept short on
# purpose: expanding generic words (minimal, mengajukan) pulled in unrelated passages.
RETRIEVAL_EXPANSIONS: dict[str, str] = {
    "pembagian": "kelompok",
    "penggolongan": "kelompok",
    "golongan": "kelompok",
    "kategori": "kelompok",
    "drop": "putus studi",
    "plagiarisme": "plagiat",
    "plagiasi": "plagiat",
    "terlambat": "keterlambatan",
}


def retrieval_expansion(query: str) -> str:
    """Regulation wording to append to the search query ("kelompok" for "pembagian UKT")."""
    tokens = set(tokenize_id(query))
    extra = [RETRIEVAL_EXPANSIONS[t] for t in query_content_terms(query) if t in RETRIEVAL_EXPANSIONS]
    return " ".join(dict.fromkeys(e for e in extra if e not in tokens))


def mentions_term(term: str, tokens: set[str], stems: set[str], text_norm: str) -> bool:
    """Whether a text (as its token set, stem set and space-joined tokens) mentions term, its stem or a synonym."""
    if term in tokens:
        return True
    st = light_stem(term)
    if len(st) >= 4 and st in stems and st not in FRAMING_TERMS:
        return True
    for syn in _SYNONYMS.get(term, ()):
        if (" " in syn and re.search(r"\b" + re.escape(syn) + r"\b", text_norm)) or syn in tokens:
            return True
    return False


def is_letterhead(text: str) -> bool:
    return len(_LETTERHEAD_RE.findall(text)) >= 2


def _term_positions(term: str, tokens: list[str], stems: list[str], body_norm: str) -> list[int]:
    """Token positions where the passage mentions term, its stem, or a synonym."""
    hits = [i for i, tok in enumerate(tokens) if tok == term]
    st = light_stem(term)
    if len(st) >= 4:
        # A stem must not land on a function word: "pembagian" stems to "bagi", as in "bagi mahasiswa".
        hits += [i for i, s in enumerate(stems) if s == st and i not in hits and tokens[i] not in FRAMING_TERMS]
    for syn in _SYNONYMS.get(term, ()):
        if syn == term:
            continue
        if " " in syn:
            for m in re.finditer(r"\b" + re.escape(syn) + r"\b", body_norm):
                hits.append(len(body_norm[: m.start()].split()))
        else:
            hits += [i for i, tok in enumerate(tokens) if tok == syn]
    return sorted(set(hits))


def query_relevance(
    query: str,
    passage: str,
    idf: dict[str, float] | None = None,
    context_title: str = "",
    require_specific: bool = True,
) -> float:
    """Score in [0, 1]: how well passage covers the question's subject (see module docstring).

    context_title is the title of the document the passage comes from. Query terms found in it are
    taken as already addressed: a question that names a regulation ("... Peraturan Rektor tentang
    Nomor Registrasi ...") is about that document, and the passage only has to answer the rest.
    When every term is in the title the passage is on topic by definition.

    With require_specific, the most specific remaining term must appear in the passage; without it
    the score is capped at 0.3 ("ibu kota Australia" is not answered by a passage on "ibu kota").
    Score a whole answer with it; a single claim may answer one part of a multi-part question.

    Terms the corpus never contains (typos, out-of-scope names) get no weight from idf: they cannot
    be matched anyway, and the subject-term check upstream already reports them. Without idf every
    term weighs the same.
    """
    terms = query_content_terms(query)
    if not terms:
        return 0.0
    if context_title:
        title_toks = tokenize_id(context_title)
        title_tokset = set(title_toks)
        title_stems = {light_stem(t) for t in title_toks}
        rest = [t for t in terms if t not in title_tokset and light_stem(t) not in title_stems]
        if not rest:
            return 1.0
        terms = rest
    def _w(tok: str) -> float:
        # BM25Okapi idf turns negative for words in over half the documents (small corpora);
        # a word the corpus contains still deserves some weight.
        return min(max(idf[tok], 0.25), 8.0) if idf and tok in idf else 0.0

    if idf:
        weights = {t: _w(t) for t in terms}
        # A synonym may be the corpus's word for it ("cumlaude" vs "pujian"): weigh by the best member.
        for t in terms:
            for syn in _SYNONYMS.get(t, ()):
                if " " not in syn:
                    weights[t] = max(weights[t], _w(syn))
    else:
        weights = {t: 1.0 for t in terms}
    subject_terms = [t for t in terms if t not in QUESTION_TYPE_TERMS]
    if subject_terms:
        for t in terms:
            if t in QUESTION_TYPE_TERMS:
                weights[t] = min(weights[t], QUESTION_TYPE_MAX_WEIGHT)
    else:
        subject_terms = terms
    total = sum(weights.values())
    if total <= 0:
        weights = {t: 1.0 for t in terms}
        total = float(len(terms))

    body_norm = " ".join(tokenize_id(passage))
    tokens = body_norm.split()
    stems = [light_stem(t) for t in tokens]

    matched_w = 0.0
    anchor_positions: list[int] = []
    most_specific = max(subject_terms, key=lambda t: weights[t])
    specific_found = False
    for t in terms:
        pos = _term_positions(t, tokens, stems, body_norm)
        if pos:
            specific_found = specific_found or t == most_specific
            matched_w += weights[t]
            anchor_positions.append(pos[0] if len(anchor_positions) == 0 else min(pos, key=lambda p: abs(p - anchor_positions[0])))
    coverage = matched_w / total

    proximity = 1.0
    if len(anchor_positions) >= 2:
        span = max(anchor_positions) - min(anchor_positions) + 1
        allowed = 4 * len(anchor_positions) + 8
        if span > allowed:
            proximity = math.sqrt(allowed / span)
    score = coverage * (0.6 + 0.4 * proximity)
    if require_specific and not specific_found:
        score = min(score, 0.3)
    return round(score, 4)
