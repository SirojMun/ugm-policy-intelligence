# Hasil evaluasi GPU Kaggle versi 2

Eksperimen dijalankan dari commit `25fe0c16bc00f46aed5bb4609ca61ad88173862c` dengan 936 dokumen, 110 pertanyaan locked test, serta seed 101, 202, dan 303. Konfigurasi B6 memakai B5 sebagai dasar, dipilih lewat ablation pada set dev. [Notebook Kaggle privat](https://www.kaggle.com/code/sirojmunir/ugm-policy-integration-5b68afb)

- [Laporan](analysis/final_report.md) dan [perbandingan B0–B6](analysis/comparison.csv) merangkum tiga seed.
- [Perbandingan per kelompok soal](analysis/comparison_by_slice.csv) memakai seed 101. [Manifest run](run_manifests.json) memuat metrik agregat per seed.
- [Ablation A1–A7](analysis/ablation.csv), [evaluasi Magang/MBKM](magang_mbkm_summary.json), dan [hasil red-team B2 dan B6](red_team_summary.json) mencatat hasil pengujian tambahan.
- [Manifest commit](evaluation_run.json), [snapshot data](snapshot_manifest.json), [versi dependensi](experiment_environment.json), dan [metrik QLoRA](qlora_training_metrics.json) mencatat konfigurasi run.

Skor correctness menggabungkan kecocokan putusan (40%), F1 leksikal jawaban (30%), dan cakupan dokumen rujukan (30%). Pada setiap seed, B6 menolak semua 25 soal tanpa bukti dan menahan putusan pada 81–83 dari 85 soal berlabel bisa dijawab. B6 lulus 20 dari 20 skenario red-team dan B2 lulus 12.

Evaluasi utama memakai label locked test. [Audit label](benchmark_label_audit_summary.json) menemukan perbedaan dengan adjudikasi pada 44 dari 110 soal.
