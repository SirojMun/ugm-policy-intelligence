"""University-wide rules over faculty guides, and the question's study level over other levels."""

from src.source_priority import passage_levels, query_levels, query_unit, source_prior

PR = {"doc_type": "Peraturan Rektor", "source_name": "hukor_peraturan_rektor", "title": "Peraturan Rektor Nomor 23 Tahun 2024 tentang Pendidikan"}
PASCA = {"doc_type": "Pedoman Akademik", "source_name": "pasca_wp_media", "title": "Panduan Akademik S2 2017"}
BIOLOGI = {"doc_type": "Pedoman Akademik", "source_name": "biologi_wp_media", "title": "Panduan Akademik Sarjana rev 2023"}
FISIPOL = {"doc_type": "Pedoman Akademik", "source_name": "fisipol_wp_media", "title": "Panduan Akademik S3"}
# A "Peraturan Rektor" on a faculty site may be the faculty's own circular implementing it
PR_ON_FT = {"doc_type": "Peraturan Rektor", "source_name": "ft_wp_media", "title": "Surat Edaran tentang Implementasi Peraturan Rektor 2 tahun 2023 bagi Mahasiswa Fakultas Teknik"}


def test_levels():
    assert query_levels("Berapa lama masa studi program magister?") == {"magister"}
    assert query_levels("syarat lulus S2") == {"magister"}
    assert query_levels("masa studi sarjana terapan") == {"sarjana_terapan"}
    assert query_levels("Berapa lama cuti akademik?") == set()
    assert passage_levels("paling lama: a. 7 tahun bagi program sarjana; b. 4 tahun bagi program magister") == {"sarjana", "magister"}
    assert passage_levels("Masa studi Program Doktor paling lama 8 semester") == {"doktor"}


def test_units():
    assert query_unit("Apa syarat cuti di Fakultas Biologi?") == "biologi_wp_media"
    assert query_unit("Berapa SKS magang di FISIPOL?") == "fisipol_wp_media"
    assert query_unit("Berapa lama cuti akademik?") is None


def test_university_rules_outrank_faculty_guides():
    q = "Berapa lama masa studi maksimal?"
    text = "Masa studi paling lama 14 semester."
    assert source_prior(q, PR, text) > source_prior(q, BIOLOGI, text)
    assert source_prior(q, PR, text) > source_prior(q, PASCA, text)
    # No level asked: an undergraduate guide answers before an S2 guide (the default-level assumption)
    assert source_prior(q, BIOLOGI, text) > source_prior(q, PASCA, text)
    # Asked about S2: the graduate school's guide answers before the faculty's undergraduate guide
    assert source_prior("Berapa lama masa studi maksimal S2?", PASCA, text) > source_prior("Berapa lama masa studi maksimal S2?", BIOLOGI, text)
    assert source_prior(q, PR, text) > source_prior(q, PR_ON_FT, text) > source_prior(q, BIOLOGI, text)


def test_named_faculty_wins_and_other_faculties_lose():
    q = "Berapa lama masa studi maksimal di Fakultas Biologi?"
    text = "Masa studi paling lama 14 semester."
    assert source_prior(q, BIOLOGI, text) > source_prior(q, PR, text) > source_prior(q, FISIPOL, text)


def test_study_level_matches():
    # A neutral title, so only the passage says which level it is about ("Panduan Akademik S3" would
    # make every passage of that guide a doktor passage, as it should)
    guide = {"doc_type": "Pedoman Akademik", "source_name": "fisipol_wp_media", "title": "Buku Panduan FISIPOL"}
    q = "Berapa lama masa studi maksimal program doktor?"
    doktor = "Masa studi Program Doktor paling lama 8 semester."
    magister = "Masa studi Program Magister paling lama 4 tahun."
    general = "Masa studi diatur dalam kurikulum program studi."
    assert source_prior(q, guide, doktor) > source_prior(q, guide, general) > source_prior(q, guide, magister)
    assert source_prior(q, FISIPOL, general) == source_prior(q, guide, doktor)
    # A list covering several levels, the asked one included, is on level
    both = "paling lama: a. 7 tahun bagi program sarjana; b. 6 tahun bagi program doktor"
    assert source_prior(q, PR, both) > source_prior(q, PR, magister)
    # No level asked: a passage only about magister ranks a little below a general one
    assert source_prior("Berapa lama masa studi?", guide, magister) < source_prior("Berapa lama masa studi?", guide, general)


def test_general_rules_over_special_cases_and_undergraduate_by_default():
    q = "Berapa lama masa studi program doktor?"
    general = "Masa studi paling lama 6 (enam) tahun bagi program doktor."
    special = "Masa studi mahasiswa program percepatan pembelajaran program doktor paling lama 10 semester."
    assert source_prior(q, PR, general) > source_prior(q, PR, special)
    # Asked about the special case: no penalty
    q2 = "Berapa lama masa studi program percepatan doktor?"
    assert source_prior(q2, PR, special) == source_prior(q2, PR, general)
    # No level asked: a passage only about doktor ranks below one about sarjana or no level
    neutral = {"doc_type": "Pedoman Akademik", "source_name": "fisipol_wp_media", "title": "Buku Panduan FISIPOL"}
    q3 = "Kapan mahasiswa dinyatakan drop out?"
    doktor = "Evaluasi kemajuan belajar Mahasiswa Program Doktor dilakukan setiap semester."
    sarjana = "Mahasiswa program sarjana yang tidak lulus dalam 14 semester dinyatakan drop out."
    assert source_prior(q3, neutral, sarjana) > source_prior(q3, neutral, doktor)
    assert source_prior(q3, neutral, "Mahasiswa yang tidak lulus dalam 14 semester dinyatakan drop out.") > source_prior(q3, neutral, doktor)


def test_mbkm_is_a_special_track_unless_asked():
    mbkm = "Mahasiswa dapat melakukan konversi SKS program MBKM sampai dengan paling banyak 20 SKS per semester."
    load = "Jumlah SKS maksimal yang dapat diambil per semester adalah 24 SKS."
    assert source_prior("Berapa SKS maksimal per semester?", BIOLOGI, load) > source_prior("Berapa SKS maksimal per semester?", BIOLOGI, mbkm)
    assert source_prior("Berapa SKS konversi magang MBKM?", BIOLOGI, mbkm) == source_prior("Berapa SKS konversi magang MBKM?", BIOLOGI, load)
