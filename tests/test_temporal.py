"""Status as of a date, derived from repeal and amendment clauses between regulations."""

from src.temporal import TemporalIndex


def _doc(doc_id, title, valid_time, text="", doc_type="Peraturan Rektor", status="Unknown", **kw):
    return {"doc_id": doc_id, "title": title, "valid_time": valid_time, "text": text, "doc_type": doc_type,
            "status": status, **kw}


DOCS = {
    d["doc_id"]: d
    for d in (
        _doc("PR_2020_8", "Peraturan Rektor Nomor 8 Tahun 2020 tentang Pengadaan Barang/Jasa", "2020-03-01"),
        _doc(
            "PR_2022_12", "Peraturan Rektor Nomor 12 Tahun 2022 tentang Pengadaan Barang/Jasa", "2022-06-27",
            text="### Pasal 90\nPada saat Peraturan Rektor ini mulai berlaku, Peraturan Rektor Universitas Gadjah Mada "
                 "Nomor 8 Tahun 2020 tentang Pengadaan Barang/Jasa dicabut dan dinyatakan tidak berlaku.",
        ),
        _doc("PR_2024_12", "Peraturan Rektor Nomor 12 Tahun 2024 tentang Perubahan atas Peraturan Rektor Nomor 12 "
                           "Tahun 2022 tentang Pengadaan Barang/Jasa", "2024-03-06"),
        # A guide quoting the repeal must not count as repealing anything.
        _doc("GUIDE_1", "Panduan Pengadaan", "2023-01-01", doc_type="Pedoman Layanan",
             text="Peraturan Rektor Nomor 12 Tahun 2022 dicabut dan dinyatakan tidak berlaku menurut panduan ini."),
        _doc("PR_2027_1", "Peraturan Rektor Nomor 1 Tahun 2027 tentang Kalender", "2027-01-01"),
        _doc("OLD_META", "Pedoman Lama", "2019-01-01", doc_type="Pedoman Akademik", status="Dicabut"),
    )
}
T = TemporalIndex(DOCS)


def test_repeal_applies_from_the_repealing_regulation_date():
    assert T.status_as_of("PR_2020_8", "2021-01-01").status == "Unknown"
    st = T.status_as_of("PR_2020_8", "2023-01-01")
    assert (st.status, st.by_doc_id, st.since) == ("Dicabut", "PR_2022_12", "2022-06-27")


def test_amendment_keeps_the_regulation_in_force_as_amended():
    assert T.status_as_of("PR_2022_12", "2023-12-31").status == "Unknown"
    st = T.status_as_of("PR_2022_12", "2025-01-01")
    assert (st.status, st.by_doc_id) == ("Diubah", "PR_2024_12")


def test_an_amending_regulation_is_not_keyed_as_the_one_it_amends():
    assert "PR_2024_12" not in T.keys[("peraturan rektor", 12, 2022)]


def test_a_guide_quoting_a_repeal_does_not_repeal():
    assert all(e.by_doc_id != "GUIDE_1" for evs in T.events.values() for e in evs)


def test_not_yet_in_force():
    assert T.status_as_of("PR_2027_1", "2026-12-14").status == "Belum berlaku"
    assert T.status_as_of("PR_2027_1", "2027-02-01").status == "Unknown"


def test_inapplicable_documents_by_date():
    today = T.inapplicable_doc_ids("2026-12-14")
    assert {"PR_2020_8", "PR_2027_1", "OLD_META"} <= today
    assert "PR_2022_12" not in today  # amended, still in force
    # Conflict questions keep repealed versions but never documents not yet in force.
    keep_repealed = T.inapplicable_doc_ids("2026-12-14", include_repealed=False)
    assert "PR_2020_8" not in keep_repealed and "PR_2027_1" in keep_repealed
    # Before the repeal took effect the 2020 regulation applied and the 2022 one did not exist yet.
    past = T.inapplicable_doc_ids("2021-01-01")
    assert "PR_2020_8" not in past and "PR_2022_12" in past


def _sample_runner():
    from src.agents_pipeline import PolicyExperimentRunner
    from src.chunking import chunk_corpus
    from src.retrieval import PolicyRetrievalIndex
    from tests.test_research_pipeline import _sample_docs

    docs = _sample_docs()
    return PolicyExperimentRunner(
        docs_by_id={d["doc_id"]: d for d in docs},
        fixed_index=PolicyRetrievalIndex(chunk_corpus(docs, "fixed")),
        heading_index=PolicyRetrievalIndex(chunk_corpus(docs, "heading_aware")),
        hierarchical_index=PolicyRetrievalIndex(chunk_corpus(docs, "hierarchical")),
    )


def test_pipeline_names_the_repealing_regulation_when_a_repealed_one_is_asked_about():
    runner = _sample_runner()
    resp = runner.run("B6", "Apa fasilitas dosen tetap menurut Peraturan Rektor Nomor 1 Tahun 2026?", as_of_date="2026-11-25")
    assert resp.verdict == "supported", resp.abstain_reason
    assert "UGM_PR_2026_001" in {c.doc_id for c in resp.citations}
    assert "telah dicabut oleh" in resp.answer and "UGM_PR_2026_007" in resp.answer
    assert "berstatus Dicabut dan dinyatakan tidak berlaku" not in resp.answer


def test_pipeline_leaves_out_regulations_not_yet_in_force():
    runner = _sample_runner()
    resp = runner.run("B6", "Apa fasilitas dosen tetap?", as_of_date="2026-02-01")
    # Peraturan Rektor 7/2026 takes effect on 2026-05-29: it cannot be the answer on 1 February.
    assert "UGM_PR_2026_007" not in {c.doc_id for c in resp.citations}


def test_response_valid_time_follows_primary_source_unless_versions_compete():
    from src.agents_pipeline import _response_valid_time
    from src.schemas import Citation

    cites = [
        Citation(doc_id="UGM_PED_AKD_2022_018_V5", chunk_id="a", valid_time="2022-01-20", status="Unknown"),
        Citation(doc_id="UGM_PED_AKD_2026_2025", chunk_id="b", valid_time="2026-05-05", status="Unknown"),
        Citation(doc_id="UGM_PR_2019_001", chunk_id="c", valid_time="2019-03-01", status="Dicabut"),
    ]
    answer = (
        "Berdasarkan Panduan Akademik S2 (UGM_PED_AKD_2022_018_V5, berlaku 2022-01-20):\n"
        "• Cuti akademik maksimal 2 semester.\n"
        "• Mahasiswa yang cuti ... (UGM_PED_AKD_2026_2025, Buku Panduan S1 KG)"
    )

    # The date shown with the answer is that of the source the answer is based on
    assert _response_valid_time(cites, answer) == "2022-01-20"
    # The doc named first in the answer wins even when it is not the first citation
    assert _response_valid_time(list(reversed(cites)), answer) == "2022-01-20"
    # When versions compete, the newest active regulation governs
    assert _response_valid_time(cites, answer, newest_governs=True) == "2026-05-05"
    # A repealed primary source falls back to the first active citation
    assert _response_valid_time(cites, "Berdasarkan UGM_PR_2019_001 ...") == "2022-01-20"
    # No citations, no date
    assert _response_valid_time([], answer) == ""
