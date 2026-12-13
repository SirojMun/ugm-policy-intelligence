# Evaluasi Academic Policy Intelligence UGM

Rilis laporan 14 Desember 2026 merangkum hasil Kaggle dan sensitivitasnya terhadap rekonsiliasi benchmark.

- [Laporan PDF](laporan_ugm_policy.pdf) dan [grafik perbandingan](grafik_correctness.pdf)
- [B0–B6 agregat](hasil/perbandingan_b0_b6.csv), [hasil per slice](hasil/perbandingan_per_slice.csv), dan [hasil per seed](hasil/ringkasan_per_seed.csv)
- [Bootstrap berpasangan](hasil/paired_bootstrap.json), [kesepakatan anotator](lampiran/agreement.json), dan [verifikasi integritas benchmark](hasil/verification.json)
- [Ablation A1–A7 arsip](lampiran/ablation.csv), [metrik pelatihan QLoRA](lampiran/qlora_training_metrics.json), dan [tangkapan layar demo API lokal](lampiran/antarmuka_local.png)
- [Notebook untuk run Kaggle berikutnya](rerun_kaggle/rerun_kaggle_reviewed.ipynb), dengan input bundle privat dan adapter QLoRA dari run arsip

Pada 2.310 prediksi arsip yang dinilai ulang, B2 memperoleh correctness tertinggi sebesar 0,3610 dan B0 memperoleh akurasi putusan tertinggi sebesar 59,70%. Skor B5 dengan QLoRA sebesar 0,2800 dibanding B4 sebesar 0,3112, dengan interval bootstrap selisih yang mencakup nol.

Benchmark revisi bersifat provisional dengan adjudikasi berbantuan AI. Angka revisi berasal dari penilaian ulang prediksi arsip. Notebook sudah divalidasi secara struktural dan inferensi GPU pada snapshot revisi masih tertunda. [Output run Kaggle arsip](https://www.kaggle.com/code/sirojmunir/ugm-policy-qlora-evaluation-2026/output)

Publikasi ini memuat hasil agregat. Lembar anotasi, label per pertanyaan, dan bundle set test dikelola terpisah untuk menjaga independensi evaluasi.
