"""Informal questions rewritten in the corpus's words, without touching names or document ids."""

from src.agents_pipeline import _missing_specific_query_terms
from src.query_normalization import QueryNormalizer
from src.relevance import retrieval_expansion
from src.retrieval import ScoredChunk
from src.schemas import ChunkRecord

COUNTS = {
    "berapa": 55, "sks": 5187, "maksimal": 3179, "semester": 6980, "per": 11592, "mahasiswa": 24385,
    "beasiswa": 909, "pembayaran": 2000, "yudisium": 400, "seminar": 900, "sembilan": 40, "cuti": 846,
    "kuliah": 8979, "ukt": 1488, "kelompok": 3000, "pakan": 40, "pakai": 45,
}
N = QueryNormalizer(COUNTS)


def test_abbreviations_and_typos():
    assert N.normalize("brp sks maks per smster")[0] == "berapa sks maksimal per semester"
    assert N.normalize("beasiwa utk mhs")[0] == "beasiswa untuk mahasiswa"
    assert N.normalize("syarat yudisum")[0] == "syarat yudisium"
    assert N.normalize("kalo telat bayar gimana")[0] == "kalau terlambat bayar bagaimana"


def test_known_words_names_and_ids_are_left_alone():
    q = "Apa isi UGM_PED_AKD_2023_038_V4 tentang Instagram Kampus Merdeka cuti kuliah"
    assert N.normalize(q) == (q, [])


def test_ambiguous_typo_is_left_alone():
    # "pakaa" is one edit from both "pakan" and "pakai", which are about as frequent.
    assert N.normalize("harga pakaa")[1] == []


def test_changes_are_reported():
    _, changes = N.normalize("brp sks")
    assert changes == [("brp", "berapa")]


def test_retrieval_expansion_uses_regulation_wording():
    assert retrieval_expansion("pembagian ukt di ugm") == "kelompok"
    assert retrieval_expansion("berapa sks maksimal per semester") == ""


def _hit(text):
    chunk = ChunkRecord(
        chunk_id="D__c_0001", doc_id="D", title="SK Rektor", doc_type="Keputusan Rektor", year=2024,
        valid_time="2024-01-01", status="Unknown", version="original", section_path="SK Rektor",
        text=text, strategy="hierarchical", word_count=len(text.split()), char_count=len(text),
    )
    return ScoredChunk(chunk=chunk, score=1.0, source_retriever="bm25")


def test_subject_check_accepts_synonyms():
    hits = [_hit("Penetapan kelompok UKT bagi mahasiswa baru dilakukan berdasarkan kemampuan ekonomi.")]
    idf = {"pembagian": 7.0, "ukt": 6.5}
    assert _missing_specific_query_terms("pembagian ukt di ugm", hits, idf) == []
    assert _missing_specific_query_terms("borobudur ukt", hits, {"borobudur": 9.0, "ukt": 6.5}) == ["borobudur"]


def test_casual_particles_are_not_typo_corrected():
    n = QueryNormalizer({**COUNTS, "doing": 40, "sini": 300})
    assert n.normalize("kak mau tanya soal cuti dong")[1] == []
    assert n.normalize("syarat beasiswa apa sih")[1] == []


def test_subject_check_ignores_casual_and_framing_forms():
    hits = [_hit("Cuti akademik diajukan mahasiswa kepada Dekan. Aturan cuti berlaku untuk semua program.")]
    idf = {"cuti": 5.0, "akademik": 1.5, "kak": 9.0, "dong": 9.0, "aturannya": 9.0, "berwenang": 6.0}
    for q in (
        "kak mau tanya soal cuti akademik dong",
        "cuti akademik itu bagaimana aturannya?",  # "gmn" is expanded by the normalizer first
        "Siapa yang berwenang dalam cuti akademik?",
    ):
        assert _missing_specific_query_terms(q, hits, idf) == [], q


def test_setting_phrases_must_be_supported_by_one_passage():
    from src.agents_pipeline import _unsupported_setting_phrases

    hits = [
        _hit("Persyaratan cuti akademik bagi mahasiswa asing program sarjana diajukan kepada Dekan Universitas Gadjah Mada."),
        _hit("Ijazah diterbitkan setelah yudisium. Kerja sama dengan perusahaan mitra diatur dalam perjanjian."),
    ]
    # A setting the regulations do not cover
    assert _unsupported_setting_phrases("Apa ketentuan cuti akademik di Universitas Negeri Yogyakarta?", hits) == ["Universitas Negeri Yogyakarta"]
    assert _unsupported_setting_phrases("Bagaimana aturan ijazah menurut hukum Amerika Serikat?", hits) == ["hukum Amerika Serikat"]
    assert _unsupported_setting_phrases("Bagaimana aturan beasiswa di perusahaan startup?", hits) == ["perusahaan startup"]
    # Settings the regulations do cover, or no setting at all
    assert _unsupported_setting_phrases("Apa syarat cuti akademik bagi mahasiswa asing?", hits) == []
    assert _unsupported_setting_phrases("Apa syarat cuti akademik di UGM?", hits) == []
    assert _unsupported_setting_phrases("Apa syarat cuti akademik di Universitas Gadjah Mada?", hits) == []
    assert _unsupported_setting_phrases("Apa syarat cuti akademik?", hits) == []


def test_setting_check_skips_titles_and_ugm_sources_and_uses_specific_topic_words():
    from src.agents_pipeline import _unsupported_setting_phrases

    hits = [
        _hit("Peserta magang di DJPb Kementerian Keuangan wajib mengikuti orientasi mahasiswa."),
        _hit("Pengakuan hasil magang dikonversi menjadi SKS oleh program studi."),
    ]
    idf = {"magang": 4.0, "pengakuan": 4.5, "hasil": 1.0, "mahasiswa": 1.0, "djpb": 9.0, "kementerian": 3.0, "keuangan": 3.0}
    # The partner appears with a specific topic word ("magang") even though "pengakuan" is elsewhere
    assert _unsupported_setting_phrases("Bagaimana pengakuan hasil magang mahasiswa di DJPb Kementerian Keuangan?", hits, idf) == []
    # Generic topic words alone do not tie a setting to the topic
    assert _unsupported_setting_phrases("Bagaimana pengakuan hasil mahasiswa menurut hukum Amerika Serikat?", hits, idf) == ["hukum Amerika Serikat"]
    # UGM documents and units, and a capitalised "Bagi" inside a title, are not foreign settings
    assert _unsupported_setting_phrases("Berapa SKS magang menurut Panduan Magang DEB SV UGM?", hits, idf) == []
    assert _unsupported_setting_phrases("Sebutkan ketentuan Panduan Hibah Pendidikan Bagi Pembangunan Berkelanjutan 2022", hits, idf) == []
