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


def test_no_short_answer_when_nothing_fits():
    unrelated = "Kartu Hasil Studi berisi catatan nilai mata kuliah. [UGM_X_2020_002, Pasal 1, berlaku 2020-01-01, status Unknown]"
    assert direct_answer("Berapa lama maksimal cuti akademik?", [unrelated], IDF) is None
    assert direct_answer("Berapa lama maksimal cuti akademik?", [], IDF) is None
