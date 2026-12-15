"""Letterhead removal before indexing: contact blocks go, the letter's subject and content stay."""

from src.chunking import chunk_corpus
from src.text_cleaning import (
    Vocabulary,
    clean_for_index,
    fix_glued_spaces,
    fix_ocr_exclamation_i,
    rejoin_letter_spacing,
    remove_letterheads,
    remove_symbol_garbage,
)

SV_COVER_LETTER = (
    "# SK Keringanan UKT\n\nSEKOLAH VOKASI Sekip Unit 1, Catur Tunggal, Depok, Sleman, Yogyakarta, Indonesia. "
    "Telp.: (0274) 541020,582598 | Fax.: (0274) 541020 | Laman: sv.ugm.ac.id, Email : sv@ugm.ac.id "
    "Nomor : 123/UN1/SV/AKM/2022 Lamp. : Keputusan Rektor Hal : Keringanan Pembayaran UKT Desember 2022 "
    "Yth. Ketua Departemen Sekolah Vokasi Dengan hormat, Bersama ini kami sampaikan copy surat keputusan "
    "dari Rektor UGM nomor: 1212/UN1.P/KPT/HUKOR/2022 tentang Keringanan Pembayaran Uang Kuliah Tunggal."
)


def test_contact_block_and_letter_number_are_removed():
    cleaned, n = remove_letterheads(SV_COVER_LETTER)
    assert n == 1
    for gone in ("541020", "sv@ugm.ac.id", "Laman", "123/UN1/SV/AKM/2022"):
        assert gone not in cleaned, gone


def test_subject_addressee_and_content_are_kept():
    cleaned, _ = remove_letterheads(SV_COVER_LETTER)
    for kept in (
        "Hal : Keringanan Pembayaran UKT",
        "Yth. Ketua Departemen",
        "kami sampaikan copy surat keputusan",
        # a lowercase "nomor:" inside a sentence is a reference, not a letter field
        "nomor: 1212/UN1.P/KPT/HUKOR/2022",
    ):
        assert kept in cleaned, kept


def test_contact_info_in_a_guide_is_kept():
    guide = (
        "# Panduan Penelitian\n\nProposal dikirim paling lambat 30 Juni. Narahubung: Direktorat Penelitian "
        "UGM, Telp: 0274-552432, Email: dit.lit@ugm.ac.id. Proposal yang terlambat tidak diproses."
    )
    assert remove_letterheads(guide) == (guide, 0)


def test_email_in_a_requirement_is_kept():
    text = (
        "# Pengumuman Yudisium\n\nFAKULTAS ILMU BUDAYA Jl. Sosio Humaniora, Bulaksumur Telp. +62274 513096 "
        "Faks. +62274 550451 E-mail: fib@ugm.ac.id  PENGUMUMAN PENDAFTARAN YUDISIUM SARJANA  1. Mendaftarkan diri "
        "dengan mengirim transkrip nilai ke email akademik.fib@ugm.ac.id dengan ketentuan nilai minimal C."
    )
    cleaned, n = remove_letterheads(text)
    assert n == 1
    assert "513096" not in cleaned
    assert "akademik.fib@ugm.ac.id" in cleaned
    assert "PENGUMUMAN PENDAFTARAN YUDISIUM SARJANA" in cleaned


def test_blank_form_fields_are_kept():
    form = "# Formulir\n\nNomor : ....  7. Email  8. Nomor Telepon/HP  9. Alamat  Lampiran : ...."
    assert remove_letterheads(form) == (form, 0)


def test_regulation_on_official_letters_is_left_alone():
    naskah = (
        "# Tata Naskah Dinas\n\nPasal 5 Kepala naskah dinas memuat alamat lengkap. Contoh bentuk kepala naskah "
        "dinas: UNIVERSITAS GADJAH MADA Bulaksumur, Telepon (0274) 562011, Laman: ugm.ac.id, Pos-el: setr@ugm.ac.id "
        "Nomor : 1/UN1/2024. Naskah dinas ditandatangani pejabat berwenang."
    )
    assert remove_letterheads(naskah) == (naskah, 0)


def test_chunk_corpus_indexes_cleaned_text_without_changing_the_document():
    doc = {"doc_id": "UGM_T_1", "title": "SK Keringanan UKT", "text": SV_COVER_LETTER, "year": 2022}
    chunks = chunk_corpus([doc], "hierarchical")
    assert all("541020" not in c.text for c in chunks)
    assert "541020" in doc["text"]
    raw = chunk_corpus([doc], "hierarchical", clean_text=False)
    assert any("541020" in c.text for c in raw)


VOCAB = Vocabulary(["sekolah pascasarjana monitoring proses pembelajaran oleh dosen hukum maupun dimaksud " * 5])


def test_letter_spaced_text_is_rejoined_into_words():
    fixed, n = rejoin_letter_spacing("Mata kuliah M o n i t o r i n g p r o s e s p e m b e l a j a r a n wajib.", VOCAB)
    assert n == 1
    assert "Monitoring proses pembelajaran" in fixed
    # capitalisation is kept and a joined compound does not win over two known words
    assert rejoin_letter_spacing("S e k o l a h P a s c a s a r j a n a", VOCAB)[0] == "Sekolah Pascasarjana"


def test_letter_runs_that_are_not_words_are_left_alone():
    for text in ("Kolom A B C D E F", "v v v v v v v"):
        assert rejoin_letter_spacing(text, VOCAB) == (text, 0)


def test_glued_separators_become_spaces_only_where_used_throughout():
    glued = " ".join(["Buku$ Panduan$ Akademik$ Jumlah!SKS!"] * 120)
    fixed = fix_glued_spaces(glued)
    assert "$" not in fixed and "!" not in fixed and "Jumlah SKS" in fixed
    normal = "Biaya US$ 100 untuk R&D, sangat penting!"
    assert fix_glued_spaces(normal) == normal


def test_ocr_exclamation_read_for_capital_i():
    assert fix_ocr_exclamation_i("PERATURAN MENTER! KEUANGAN dan TN!.") == "PERATURAN MENTERI KEUANGAN dan TNI."
    assert fix_ocr_exclamation_i("Selamat datang!") == "Selamat datang!"


def test_symbol_garbage_is_removed_but_formulas_stay():
    garbage = "Daftar 3(1*868/$1 3(1<(/(.6,$1 3(181-8.$1 3(1(7$3$1 3(/$.6$1$$1 3(0$17$8$1 selesai."
    cleaned, n = remove_symbol_garbage(garbage)
    assert n == 1 and cleaned.split() == ["Daftar", "selesai."]
    formula = "df/dt = (f(t+1) - f(t-1)) / 2*dt untuk semua t"
    assert remove_symbol_garbage(formula) == (formula, 0)


def test_clean_for_index_reports_each_fix():
    _, stats = clean_for_index(SV_COVER_LETTER, VOCAB)
    assert stats["letterheads"] == 1
