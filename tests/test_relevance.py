"""Relevance checks in the claim verifier: a quoted passage must answer the question, not just exist."""

from src.agents_pipeline import _verify_claims
from src.relevance import is_letterhead, light_stem, query_relevance
from src.retrieval import ScoredChunk
from src.schemas import ChunkRecord

IDF = {
    "ukt": 4.1, "pembagian": 4.2, "masa": 2.8, "studi": 1.3, "maksimal": 2.5, "sarjana": 2.9,
    "resep": 5.9, "nasi": 9.9, "goreng": 8.3, "ibu": 4.9, "kota": 3.2, "australia": 6.3,
    "cumlaude": 6.2, "pujian": 6.2, "ipk": 4.3, "bagi": 0.5, "mahasiswa": 1.0, "listrik": 5.0,
}


def _hit(text: str, title: str = "Panduan Akademik", doc_id: str = "UGM_PED_AKD_2023_011") -> ScoredChunk:
    chunk = ChunkRecord(
        chunk_id=f"{doc_id}::c{abs(hash(text)) % 1000}", doc_id=doc_id, strategy="hierarchical", title=title,
        doc_type="Pedoman Akademik", valid_time="2023-01-01", word_count=len(text.split()),
        char_count=len(text), text=text,
    )
    return ScoredChunk(chunk=chunk, score=1.0, source_retriever="test")


def test_letterhead_is_detected():
    kop = "SEKOLAH VOKASI Sekip Unit 1 Telp.: (0274) 541020 | Fax.: (0274) 541020 | Email : sv@ugm.ac.id Nomor : 12/SV"
    assert is_letterhead(kop)
    assert not is_letterhead("Masa studi program sarjana paling lama 7 (tujuh) tahun.")


def test_on_topic_passage_scores_high_and_off_topic_low():
    q = "Berapa lama masa studi maksimal program sarjana?"
    assert query_relevance(q, "Masa studi program sarjana paling lama 7 (tujuh) tahun akademik.", IDF) >= 0.5
    assert query_relevance(q, "Biaya pemakaian listrik di fakultas ditanggung oleh fakultas.", IDF) < 0.2


def test_synonyms_match():
    assert query_relevance("IPK minimal untuk cumlaude?", "lulus dengan pujian apabila IPK lebih dari 3,50", IDF) >= 0.5


def test_most_specific_term_is_required():
    # "ibu kota" is present, "australia" is not: the passage does not answer the question.
    passage = "Satuan biaya transportasi darat dari ibu kota provinsi ke kabupaten."
    assert query_relevance("Apa ibu kota Australia?", passage, IDF) <= 0.3


def test_question_naming_the_document_is_on_topic():
    title = "Peraturan Rektor tentang Pengadaan Barang dan Jasa"
    q = "Apa isi Peraturan Rektor tentang Pengadaan Barang dan Jasa?"
    assert query_relevance(q, "Penyedia wajib memenuhi persyaratan kualifikasi.", IDF, context_title=title) == 1.0


def test_stem_does_not_match_function_word():
    assert light_stem("pembagian") == "bagi"
    # "pembagian" must not be found in the preposition "bagi".
    passage = "Keputusan Rektor tentang keringanan pembayaran UKT bagi mahasiswa."
    assert query_relevance("pembagian ukt", passage, IDF, context_title="SK Keringanan UKT") <= 0.3


def test_negative_idf_on_small_corpora_still_weighs_terms():
    tiny_idf = {"fasilitas": -0.03, "dosen": -0.03}
    assert query_relevance("fasilitas dosen", "Dosen memperoleh fasilitas ruangan.", tiny_idf) >= 0.5


def test_verifier_rejects_letterhead_and_off_topic_claims_but_keeps_relevant_ones():
    kop = "Telp.: (0274) 541020 | Fax.: (0274) 541020 | Email : sv@ugm.ac.id Nomor : 12/SV Keringanan UKT"
    listrik = "Biaya pemakaian listrik di fakultas ditanggung oleh fakultas yang bersangkutan."
    good = "Masa studi program sarjana paling lama 7 (tujuh) tahun akademik."
    hits = [_hit(kop, "SK Keringanan UKT", "UGM_A"), _hit(listrik, "Peraturan Listrik", "UGM_B"), _hit(good)]
    q = "Berapa lama masa studi maksimal program sarjana?"
    claims, citations = _verify_claims([kop, listrik, good], hits, query_context=q, check_relevance=True, idf=IDF)
    assert [c.verdict for c in claims] == ["unknown", "unknown", "supported"]
    assert claims[0].reason == "letterhead_not_substantive"
    assert claims[1].reason.startswith("off_topic_for_query")
    assert [c.doc_id for c in citations] == ["UGM_PED_AKD_2023_011"]


def test_verifier_without_relevance_check_is_unchanged():
    listrik = "Biaya pemakaian listrik di fakultas ditanggung oleh fakultas yang bersangkutan."
    claims, _ = _verify_claims([listrik], [_hit(listrik)], query_context="masa studi sarjana")
    assert claims[0].verdict == "supported"


def test_relevance_ignores_casual_words_question_types_and_doc_type_suffixes():
    from src.relevance import query_relevance

    idf = {"tanya": 5.8, "soal": 5.4, "cuti": 4.8, "akademik": 1.0, "syarat": 3.1, "ukt": 5.0, "uang": 3.8,
           "kuliah": 2.0, "tunggal": 4.0, "berwenang": 4.2, "disertasi": 3.3, "ujian": 2.9, "layanan": 2.9,
           "hibah": 3.1, "ttg": 5.0, "kerja": 1.2, "praktik": 3.9, "praktek": 3.9, "ipk": 4.5,
           "indeks": 4.3, "prestasi": 3.7, "kumulatif": 4.5, "aturan": 2.0, "ibu": 4.9, "kota": 3.2,
           "australia": 6.3, "bali": 6.0, "tempat": 2.0, "wisata": 5.0}
    cuti = "Mahasiswa dapat mengajukan cuti akademik paling lama 2 semester dengan izin Dekan."
    # Chat words are not the subject
    assert query_relevance("kak mau tanya soal cuti akademik dong", cuti, idf) >= 0.5
    assert query_relevance("cuti akademik itu bagaimana aturannya?", cuti, idf) >= 0.5
    # "syarat" / "berwenang" name the kind of answer wanted, not its subject
    ukt = "Penetapan UKT dilakukan berdasarkan kemampuan ekonomi orang tua mahasiswa."
    assert query_relevance("Apa syarat Uang Kuliah Tunggal?", ukt, idf) >= 0.5
    assert query_relevance("Siapa yang berwenang dalam ujian disertasi?", "Ujian disertasi dipimpin oleh Dekan.", idf) >= 0.5
    # Regulation wording: abbreviations and spelling variants
    assert query_relevance("Apa ketentuan indeks prestasi kumulatif?", "IPK dihitung dari seluruh mata kuliah.", idf) >= 0.5
    assert query_relevance("Apa syarat kerja praktik?", "Kerja praktek dapat diambil setelah 100 SKS.", idf) >= 0.5
    # A document-type suffix is covered by the document's own type
    assert query_relevance(
        "Sebutkan ketentuan pokok Panduan Hibah TTG 2019 yang tercantum pada Panduan Hibah TTG 2019 (Pedoman Layanan Nomor 854/2019).",
        "Proposal diunggah paling lambat 30 April.", idf, context_title="Panduan Hibah TTG 2019 Pedoman Layanan",
    ) == 1.0
    # Real subjects still have to be there
    assert query_relevance("Apa ibu kota Australia?", "Kerja sama dengan universitas di Australia diatur rektor.", idf) < 0.5
    assert query_relevance("Apa saja tempat wisata di Bali?", "Kuliah lapangan wisata alam dilaksanakan di kampus.", idf) < 0.5
