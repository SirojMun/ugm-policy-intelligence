"""Which source should answer: the university's own rules, the faculty named, the study level asked.

Most of the corpus is faculty and study-programme guides (544 "Pedoman Akademik" documents from 20
faculty sites) next to a few hundred university-wide regulations. Ranked on wording alone, a
faculty guide often answers a university question ("masa studi doktor paling lama 8 semester" from
one faculty's S3 guide, where the Peraturan Rektor sets 6 years), and a rule for one study level
answers a question about another.

source_prior() returns a small additive score for a passage:

* scope: university regulations (Peraturan/Keputusan Rektor, MWA, Senat Akademik) and the
  Directorate of Academic Affairs first, university directorates and schools next, faculty sites
  last; when the question names a faculty, that faculty's documents come first instead;
* level: when the question names a study level (sarjana, magister, doktor, ...), a passage about
  that level gains and a passage only about other levels loses. Without a level asked, a passage
  only about a level other than sarjana loses a little: an assumption (most people asking are
  undergraduates), so the penalty is small;
* special cases: a passage about a special track ("program percepatan", "fast track", "kelas
  internasional", ...) the question does not mention loses a little; the general rule answers.

A regulation published on a faculty site counts as scope 2, not 1: it is sometimes the faculty's
own circular implementing a university rule ("Surat Edaran ... bagi Mahasiswa Fakultas Teknik").

The values are small next to relevance (0..1.5): they reorder sources that answer equally well,
they do not let an off-topic regulation beat an on-topic guide.
"""

from __future__ import annotations

import re
from typing import Any

REGULATION_TYPES = {
    "Peraturan Rektor", "Keputusan Rektor", "Peraturan MWA", "Keputusan MWA",
    "Peraturan Senat Akademik", "Keputusan Senat Akademik",
}
UNIVERSITY_SOURCES = {
    "hukor_peraturan_rektor", "hukor_peraturan_mwa", "hukor_keputusan_rektor", "hukor_sk_yearly",
    "hukor_detail_pages", "mwa_regulations", "mwa_wp_media", "senat_akademik_pages",
    "senat_akademik_wp_media", "akademik_pages", "akademik_wp_media", "p2l_regulasi",
}
UNIVERSITY_UNIT_SOURCES = {
    "pasca_wp_media", "ditmawa_wp_media", "penelitian_wp_media", "pengabdian_wp_media",
    "arsip_wp_media", "dkia_wp_media", "ppid_pages", "ppid_wp_media",
}

# Faculty and school sites, with the names a question may use for them.
UNIT_ALIASES: dict[str, str] = {
    "biologi_wp_media": r"biologi",
    "fkkmk_wp_media": r"fkkmk|kedokteran(?!\s+(?:gigi|hewan))|keperawatan|kesehatan masyarakat",
    "fkg_wp_media": r"fkg|kedokteran gigi|ppdgs",
    "fkh_wp_media": r"fkh|kedokteran hewan",
    "ft_wp_media": r"fakultas teknik|\bft\b",
    "deb_sv_wp_media": r"\bdeb\b|ekonomika dan bisnis sekolah vokasi",
    "sv_wp_media": r"sekolah vokasi|\bsv\b|vokasi",
    "law_wp_media": r"fakultas hukum|\bfh\b",
    "fib_wp_media": r"ilmu budaya|\bfib\b",
    "feb_wp_media": r"\bfeb\b|fakultas ekonomika dan bisnis",
    "geo_wp_media": r"geografi",
    "farmasi_wp_media": r"farmasi",
    "psikologi_wp_media": r"psikologi",
    "fisipol_wp_media": r"fisipol|ilmu sosial dan ilmu politik",
    "fapet_wp_media": r"peternakan|fapet",
    "fkt_wp_media": r"kehutanan",
    "pasca_wp_media": r"sekolah pascasarjana|\bsps\b",
}
_UNIT_RES = [(src, re.compile(rf"(?:{pat})", re.IGNORECASE)) for src, pat in UNIT_ALIASES.items()]
# A faculty may publish under more than one source name (FISIPOL's MBKM page).
_SOURCE_FAMILY = {"fisipol_mbkm_page": "fisipol_wp_media"}

LEVEL_PATTERNS: dict[str, str] = {
    "sarjana_terapan": r"\bsarjana terapan\b|\bd-?4\b",
    "sarjana": r"\bsarjana\b(?!\s+terapan)|\bs-?1\b|\bundergraduate\b",
    "diploma": r"\bdiploma\b|\bd-?3\b",
    "magister": r"\bmagister\b|\bs-?2\b|\bmaster\b",
    "doktor": r"\bdoktor\b|\bs-?3\b|\bdoctoral\b",
    "spesialis": r"\bspesialis\b|\bppds\b|\bppdgs\b|\bsp-?1\b",
    "profesi": r"\bprogram profesi\b|\bpendidikan profesi\b",
}
_LEVEL_RES = {lvl: re.compile(pat, re.IGNORECASE) for lvl, pat in LEVEL_PATTERNS.items()}

# Special tracks a general question is not about.
SPECIAL_CASE_RE = re.compile(
    r"\bpercepatan\b|\bfast[ -]?track\b|\bberprestasi\b|\binternasional\b|\bkelas khusus\b|\bgelar ganda\b"
    r"|\bdouble degree\b|\bjoint degree\b|\balih jenjang\b|\bpindahan\b|\bkerja sama\b"
    r"|\bmbkm\b|\bmerdeka belajar\b|\bkampus merdeka\b",
    re.IGNORECASE,
)

SCOPE_BONUS = {1: 0.15, 2: 0.05, 3: 0.0}
NAMED_UNIT_BONUS = 0.3
OTHER_UNIT_PENALTY = -0.15
LEVEL_MATCH_BONUS = 0.15
OTHER_LEVEL_PENALTY = -0.35
DEFAULT_LEVEL_PENALTY = -0.1
SPECIAL_CASE_PENALTY = -0.2


def _levels(text: str) -> set[str]:
    return {lvl for lvl, rx in _LEVEL_RES.items() if rx.search(text)}


def query_levels(query: str) -> set[str]:
    return _levels(query)


def passage_levels(text: str) -> set[str]:
    return _levels(text)


def query_unit(query: str) -> str | None:
    """The faculty or school site a question names, if any."""
    for src, rx in _UNIT_RES:
        if rx.search(query):
            return src
    return None


def source_scope(doc: dict[str, Any]) -> int:
    """1 university rule, 2 university directorate, school, or regulation on a faculty site, 3 faculty."""
    source = doc.get("source_name")
    if source in UNIVERSITY_SOURCES:
        return 1
    if doc.get("doc_type") in REGULATION_TYPES:
        return 1 if not source else 2
    if source in UNIVERSITY_UNIT_SOURCES:
        return 2
    return 3


def source_prior(query: str, doc: dict[str, Any] | None, passage: str) -> float:
    """Additive score for passage from doc as an answer to query (see module docstring)."""
    doc = doc or {}
    score = 0.0
    scope = source_scope(doc)
    unit = query_unit(query)
    source = _SOURCE_FAMILY.get(doc.get("source_name", ""), doc.get("source_name", ""))
    if unit:
        if source == unit:
            score += NAMED_UNIT_BONUS
        elif scope == 3:
            score += OTHER_UNIT_PENALTY
        else:
            score += SCOPE_BONUS[2]
    else:
        score += SCOPE_BONUS[scope]

    asked = query_levels(query)
    stated = passage_levels(f"{doc.get('title', '')} {passage}")
    if asked:
        if stated & asked:
            score += LEVEL_MATCH_BONUS
        elif stated:
            score += OTHER_LEVEL_PENALTY
    elif stated and "sarjana" not in stated:
        score += DEFAULT_LEVEL_PENALTY

    special = {m.group(0).lower() for m in SPECIAL_CASE_RE.finditer(passage)}
    ql = query.lower()
    asks_mbkm = bool(re.search(r"\bmbkm\b|merdeka|\bmagang\b|\bkonversi\b", ql))
    if special and not any(w in ql for w in special) and not (asks_mbkm and special & {"mbkm", "merdeka belajar", "kampus merdeka"}):
        score += SPECIAL_CASE_PENALTY
    return round(score, 4)
