"""The short answer: the one verified sentence that answers the question's type."""

from src.answer_synthesis import direct_answer, question_type

IDF = {"masa": 2.8, "studi": 1.3, "program": 0.5, "sarjana": 2.9, "maksimal": 2.5, "ipk": 4.5, "lulus": 3.4,
       "minimal": 2.2, "cuti": 4.8, "akademik": 1.0, "drop": 6.0, "putus": 6.3, "dekan": 2.0, "ujian": 2.9,
       "disertasi": 3.3, "plagiarisme": 5.0, "sanksi": 3.5, "berwenang": 4.2}

MASA_STUDI = (
    "studi selama 2 (dua) semester. I. Evaluasi masa studi di semester 12 (duabelas) Pada akhir semester 12 "
    "(duabelas), apabila mahasiswa belum menyelesaikan studi, maka Fakultas akan menerbitkan SP 3. J. Masa studi "
    "Masa studi berdasarkan kurikulum Program Sarjana adalah 8 (delapan) semester tetapi dapat ditempuh dalam waktu "
    "kurang dari 8 (delapan) semester, dan maksimal dapat ditempuh selama 14 (empat belas) semester dengan syarat "
    "dan ketentuan yang diatur oleh Fakultas. [UGM_PED_AKD_2023_011_V6, Panduan Akademik Sarjana, berlaku 2023-09-14, status Unknown]"
)
LULUS = (
    "Program Fast Track adalah program dengan skema 3+1 dengan ketentuan: a. memiliki IPK sama dengan atau di atas "
    "3,51 dan telah menempuh 4 (empat) Semester. [UGM_PED_AKD_2022_018_V4, Pasal 7, berlaku 2022-01-20, status Unknown]",
    "Syarat Kelulusan Program Sarjana Mahasiswa dinyatakan lulus Program Sarjana apabila memenuhi persyaratan berikut: "
    "a. telah menyelesaikan sekurang-kurangnya sejumlah 144 SKS yang diwajibkan; b. IPK minimal 2,00; c. nilai mata "
    "kuliah wajib minimal C. [UGM_PED_AKD_2022_018_V4, Pasal 30, berlaku 2022-01-20, status Unknown]",
)


def test_question_types():
    assert question_type("Berapa batas maksimal masa studi program sarjana?") == "quantity"
    assert question_type("Berapa lama cuti akademik?") == "quantity"
    assert question_type("Kapan mahasiswa dinyatakan drop out?") == "condition"
    assert question_type("Siapa yang berwenang dalam ujian disertasi?") == "actor"
    assert question_type("Apa syarat mengajukan cuti akademik?") == "list"
    assert question_type("Apa sanksi plagiarisme?") == "general"


def test_quantity_question_gets_the_sentence_with_the_number():
    ans = direct_answer("Berapa batas maksimal masa studi program sarjana?", [MASA_STUDI], IDF)
    assert ans is not None
    assert "14 (empat belas) semester" in ans.text
    assert not ans.text.startswith("studi selama")  # no leading fragment
    assert len(ans.text) <= 300
    assert ans.doc_id == "UGM_PED_AKD_2023_011_V6"


def test_quantity_prefers_the_item_answering_the_question_over_a_side_rule():
    ans = direct_answer("Berapa IPK minimal untuk lulus sarjana?", list(LULUS), IDF)
    assert ans is not None and "2,00" in ans.text and "3,51" not in ans.text
    assert ans.location == "Pasal 30"


def test_condition_and_actor_questions():
    drop = "(6) Mahasiswa yang tidak dapat menyelesaikan studi dalam waktu maksimal 14 (empat belas) semester otomatis akan dinyatakan putus studi (drop out). [UGM_PED_AKD_2022_018_V4, Pasal 19, berlaku 2022-01-20, status Unknown]"
    ans = direct_answer("Kapan mahasiswa dinyatakan drop out?", [drop], IDF)
    assert ans is not None and "14 (empat belas) semester" in ans.text and not ans.text.startswith("(6)")
    actor = "Ujian disertasi dipimpin oleh Dekan atau Wakil Dekan bidang akademik. Ujian dilaksanakan secara terbuka. [UGM_X_2020_001, Pasal 9, berlaku 2020-01-01, status Unknown]"
    ans = direct_answer("Siapa yang berwenang dalam ujian disertasi?", [actor], IDF)
    assert ans is not None and "Dekan" in ans.text and "terbuka" not in ans.text


def test_splitting_keeps_numbers_and_stems_intact():
    mbkm = "Ketentuan Umum Magang Skema MBKM: 1. Magang Skema MBKM ini ditujukan untuk memenuhi pelaksanaan MBKM dengan konversi sebesar 20 SKS yang tercatat di semester 7. Mata Kuliah yang dijadikan konversi adalah yang terkait dengan aset. 2. Magang dilakukan selama 900 jam kerja sebagai konversi 20 SKS. [UGM_A_2025_001, SOP Magang, berlaku 2025-05-06, status Unknown]"
    ans = direct_answer("Berapa SKS yang bisa dikonversi dari magang MBKM?", [mbkm], {"sks": 2.7, "magang": 4.0, "mbkm": 3.5, "konversi": 5.0})
    assert ans is not None and "semester 7" in ans.text  # "7." is not an item marker here
    ans = direct_answer("Berapa jam kerja magang yang setara 20 SKS?", [mbkm], {"jam": 3.2, "kerja": 1.2, "magang": 4.0, "sks": 2.7, "setara": 3.0})
    assert ans is not None and "900 jam" in ans.text

    predikat = "(4) Predikat kelulusan sebagaimana dimaksud pada ayat (1) ditentukan sebagai berikut: a. cumlaude apabila IPK lebih dari 3,50; b. sangat memuaskan apabila IPK 3,01 sampai 3,50. [UGM_PR_2022_007, Pasal 20, berlaku 2022-01-01, status Unknown]"
    ans = direct_answer("Berapa IPK untuk predikat cumlaude program sarjana?", [predikat], {"ipk": 4.5, "predikat": 5.1, "cumlaude": 6.0, "sarjana": 2.9})
    assert ans is not None and ans.text.startswith("Predikat kelulusan") and "3,50" in ans.text and "3,01" not in ans.text

    masa = "(1) Masa studi Mahasiswa sesuai Kurikulum terprogram pada masing-masing Program Studi paling lama: a. 7 (tujuh) tahun bagi program sarjana; b. 4 (empat) tahun bagi program magister; dan c. 6 (enam) tahun bagi program doktor. [UGM_PR_2024_023, Pasal 13, berlaku 2024-08-01, status Diubah]"
    ans = direct_answer("Berapa lama masa studi program magister?", [masa], {"masa": 2.8, "studi": 1.3, "magister": 3.1, "program": 0.5})
    assert ans is not None and "4 (empat) tahun bagi program magister" in ans.text and "doktor" not in ans.text

    heading = "J. Masa studi Masa studi berdasarkan kurikulum Program Sarjana maksimal dapat ditempuh selama 14 (empat belas) semester. [UGM_B_2023_011, Panduan, berlaku 2023-09-14, status Unknown]"
    ans = direct_answer("Berapa batas maksimal masa studi program sarjana?", [heading], IDF)
    assert ans is not None and ans.text.startswith("Masa studi berdasarkan")

    fragment = "satu semester atau lebih dengan izin pejabat yang berwenang. 2. Lama cuti akademik kumulatif yang diperbolehkan adalah maksimal 2 (dua) semester. 3. Dua tahun pertama mahasiswa tidak diperbolehkan cuti akademik. [UGM_C_2021_014, Panduan, berlaku 2021-01-27, status Unknown]"
    ans = direct_answer("Berapa lama maksimal cuti akademik?", [fragment], IDF)
    assert ans is not None and ans.text.startswith("Lama cuti akademik") and "Dua tahun pertama" not in ans.text


def test_no_short_answer_when_nothing_fits():
    unrelated = "Kartu Hasil Studi berisi catatan nilai mata kuliah. [UGM_X_2020_002, Pasal 1, berlaku 2020-01-01, status Unknown]"
    assert direct_answer("Berapa lama maksimal cuti akademik?", [unrelated], IDF) is None
    assert direct_answer("Berapa lama maksimal cuti akademik?", [], IDF) is None


def _chunk(doc_id, text, score=1.0, title="Panduan Akademik"):
    from src.retrieval import ScoredChunk
    from src.schemas import ChunkRecord

    return ScoredChunk(
        chunk=ChunkRecord(chunk_id=f"{doc_id}__c1", doc_id=doc_id, strategy="hierarchical", title=title,
                          doc_type="Pedoman Akademik", section_path=title, word_count=len(text.split()),
                          char_count=len(text), text=text),
        score=score, source_retriever="test",
    )


def test_extractive_bullets_are_clean_unique_and_relevant():
    from src.llm_backend import ExtractivePolicyBackend

    chunks = [
        _chunk("UGM_A_2022_018_V5", "Cuti Akademik (1) Cuti Akademik adalah keadaan Mahasiswa tidak terdaftar, maksimal 2 (dua) Semester berturut-turut dengan izin tertulis dari Dekan. (2) Izin Cuti Akademik diberikan oleh Dekan berdasarkan rekomendasi dari Prodi."),
        _chunk("UGM_A_2022_018_V4", "Cuti Akademik (1) Cuti Akademik adalah keadaan Mahasiswa tidak terdaftar, maksimal 2 (dua) Semester berturut-turut dengan izin tertulis dari Dekan."),
        _chunk("UGM_B_2021_014", "semester atau lebih dengan izin pejabat yang berwenang. Lama cuti akademik kumulatif yang diperbolehkan adalah maksimal 8 semester."),
        _chunk("UGM_C_2025_047", "C. PRESENSI KULIAH Ketidakhadiran mahasiswa maksimal 25 persen dari total perkuliahan per mata kuliah sebagai syarat mengikuti ujian akhir."),
    ]
    backend = ExtractivePolicyBackend()
    backend.term_idf = {"cuti": 4.8, "maksimal": 2.5, "akademik": 1.0}  # the pipeline always passes corpus idf
    out = backend.generate(system_prompt="", query="Berapa lama maksimal cuti akademik?", context_chunks=chunks)
    bullets = [ln for ln in out["answer"].splitlines() if ln.startswith("•")]
    # A bullet cut at a chunk boundary is marked as a continuation, never shown as if it were whole
    assert not any(b.startswith("• semester atau lebih") for b in bullets), bullets
    assert all(b[2:3].isupper() or b[2:3] in "(…0123456789" for b in bullets), bullets
    # The two near-identical clauses from V4 and V5 appear once
    assert sum("Cuti Akademik adalah keadaan Mahasiswa tidak terdaftar" in b for b in bullets) == 1, bullets
    # The attendance rule shares only "maksimal" with the question and is left out
    assert not any("PRESENSI" in b or "Ketidakhadiran" in b for b in bullets), bullets
    assert len(out["claims"]) == len(out["claim_lines"]) == len(bullets)


def test_nested_list_stem_is_only_the_clause_introducing_the_list():
    nested = ("a. Mahasiswa yang tidak dapat memenuhi ketentuan sebagaimana dimaksud pada huruf a tidak diperkenankan melanjutkan studi dan dinyatakan drop-out; "
              "b. Evaluasi kemajuan belajar tahap akhir: 1. Mahasiswa pada akhir semester 8 diterbitkan surat peringatan pertama; "
              "2. Mahasiswa pada akhir semester 10 diterbitkan surat peringatan kedua dan diberi waktu 2 (dua) semester. "
              "[UGM_PR_2026_031, Pasal 26, berlaku 2026-01-01, status Unknown]")
    drop = "(6) Mahasiswa yang tidak dapat menyelesaikan studi dalam waktu maksimal 14 (empat belas) semester otomatis akan dinyatakan putus studi (drop out). [UGM_PED_AKD_2022_018_V4, Pasal 19, berlaku 2022-01-20, status Unknown]"
    ans = direct_answer("Kapan mahasiswa dinyatakan drop out?", [nested, drop], IDF, prior=lambda d, t: 0.15 if d.startswith("UGM_PR") else 0.0)
    assert ans is not None and "14 (empat belas) semester" in ans.text, ans


def test_quantity_answer_is_about_the_asked_subject_not_a_neighbouring_one():
    idf = {"sks": 2.7, "maksimal": 2.5, "semester": 2.2, "konversi": 5.0, "mbkm": 3.5, "beban": 3.0, "pujian": 6.2,
           "predikat": 5.1, "masa": 2.8, "studi": 1.3, "doktor": 3.3, "program": 0.5}
    mbkm = "(5) Mahasiswa dapat melakukan konversi SKS program MBKM sampai dengan paling banyak sejumlah 20 (dua puluh) SKS per Semester. [UGM_A_2022_018_V4, Pasal 35, berlaku 2022-01-20, status Unknown]"
    beban = "(4) Perhitungan masa studi memperhatikan ketentuan beban sks maksimum 24 (dua puluh empat) sks per semester. [UGM_PR_2024_023, Pasal 13, berlaku 2024-08-01, status Unknown]"
    ans = direct_answer("Berapa SKS maksimal yang boleh diambil per semester?", [mbkm, beban], idf)
    assert ans is not None and "24 (dua puluh empat)" in ans.text, ans

    pujian = "(3) Predikat kelulusan dengan pujian diberikan kepada lulusan dengan masa studi: a. program sarjana paling lama 8 semester; b. program doktor paling lama 10 (sepuluh) semester. [UGM_PR_2024_023, Pasal 50, berlaku 2024-08-01, status Unknown]"
    masa = "(1) Masa studi paling lama: a. 7 (tujuh) tahun bagi program sarjana; b. 6 (enam) tahun bagi program doktor. [UGM_PR_2024_023, Pasal 13, berlaku 2024-08-01, status Unknown]"
    ans = direct_answer("Berapa lama masa studi maksimal program doktor?", [pujian, masa], idf)
    assert ans is not None and "6 (enam) tahun" in ans.text, ans


def test_legal_basis_lists_are_not_short_answers():
    idf = {"sanksi": 3.5, "mahasiswa": 1.0, "plagiarisme": 5.0, "plagiat": 5.0}
    basis = "Sanksi bagi Mahasiswa yang melakukan tindakan plagiat diatur, namun tidak terbatas pada: a. Undang-Undang No. 20 Tahun 2003 tentang Sistem Pendidikan Nasional; b. Peraturan Menteri Pendidikan Nasional Nomor 17 Tahun 2010. [UGM_A_2022_018_V6, Pasal 55, berlaku 2022-01-20, status Unknown]"
    rule = "Bagi mahasiswa yang melakukan plagiat tesis, sanksi yang dikenakan adalah pembatalan tesis dan mahasiswa harus mengganti tesis dengan judul baru. [UGM_B_2020_001, Pasal 9, berlaku 2020-01-01, status Unknown]"
    ans = direct_answer("Apa sanksi bagi mahasiswa yang melakukan plagiarisme?", [basis, rule], idf)
    assert ans is not None and "pembatalan" in ans.text, ans


def test_answer_header_names_the_short_answers_source():
    from src.agents_pipeline import _lead_with_source
    from src.schemas import Citation

    answer = ("Berdasarkan Panduan Akademik S3 (UGM_F_2022_018_V6, berlaku 2022-01-20, status Unknown):\n"
              "• Masa studi Program Doktor paling lama 8 semester. (UGM_F_2022_018_V6, Pasal 56)\n"
              "• Masa studi paling lama 6 (enam) tahun bagi program doktor. (UGM_PR_2024_023, Pasal 13)\n"
              "Catatan keberlakuan: UGM_PR_2024_023 telah diubah.")
    doc = {"title": "Peraturan Rektor Nomor 23 Tahun 2024 Tentang Pendidikan", "valid_time": "2024-08-01", "status": "Diubah"}
    cites = [Citation(doc_id="UGM_PR_2024_023", chunk_id="c", valid_time="2024-08-01", status="Diubah")]
    out = _lead_with_source(answer, "UGM_PR_2024_023", doc, cites).split("\n")
    assert out[0] == "Berdasarkan Peraturan Rektor Nomor 23 Tahun 2024 Tentang Pendidikan (UGM_PR_2024_023, berlaku 2024-08-01, status Diubah):"
    assert "(UGM_PR_2024_023, Pasal 13)" in out[1] and "(UGM_F_2022_018_V6, Pasal 56)" in out[2]
    assert out[3].startswith("Catatan keberlakuan")

    placeholder = _lead_with_source(answer, "UGM_PR_2024_023", {"title": "[unduh]", "doc_type": "Pedoman Akademik"}, cites)
    assert placeholder.startswith("Berdasarkan Pedoman Akademik (UGM_PR_2024_023,")


def test_numbers_named_in_the_question_pin_the_answer():
    idf = {"jam": 3.2, "kerja": 1.2, "magang": 4.0, "setara": 3.0, "sks": 2.7}
    d3 = "Jam kerja magang bagi mahasiswa magang adalah minimal 320 jam kerja atau setara dengan 40 hari kerja. [UGM_A_2021_098, Bab III, berlaku 2021-01-01, status Unknown]"
    mbkm = "Magang Skema MBKM ini dilakukan selama 900 jam kerja sebagai konversi 20 SKS. [UGM_B_2025_098, SOP Magang, berlaku 2025-05-06, status Unknown]"
    ans = direct_answer("Berapa jam kerja magang yang setara 20 SKS?", [d3, mbkm], idf)
    assert ans is not None and "900 jam" in ans.text, ans
