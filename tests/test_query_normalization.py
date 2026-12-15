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
