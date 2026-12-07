# 1PROPOSAL HILIRISASI PROTOTIPING 2019 ASA Rev

PROPOSAL

PROGRAM HILIRISASI (PROTOTIPING) HASIL PENELITIAN FAKULTAS TEKNIK UGM TAHUN 2019

SISTEM PENGENDALI AUTOMATED GUIDED VEHICLE (AGV) PUNOKAWAN

Nama tim pengusul:
1. Andi Sudiarso, S.T., M.T., M.Sc., Ph.D.
2. Fauzun, S.T., M.T., Ph.D.

DEPARTEMEN TEKNIK MESIN DAN INDUSTRI FAKULTAS TEKNIK UNIVERSITAS GADJAH MADA 2019

EXECUTIVE SUMMARY

Ada empat hal yang menentukan produktivitas suatu industri yaitu modal peralatan industri, modal manusia, sumber daya alam, dan pengetahuan teknologi. Modal peralatan industri dan pengetahuan teknologi membuat industri beralih dari teknologi konvensional atau manual dengan tenaga manusia menjadi teknologi modern yang terotomasi untuk mengurangi waktu produksi. Salah satu bagian penting untuk dilakukan otomasi terdapat pada sistem material handling karena membutuhkan hingga 87% dari keseluruhan waktu produksi. Sistem automated guided vehicle (AGV) sebagai alat penanganan material merupakan teknologi yang terotomasi yang sesuai untuk menggantikan sistem penanganan material manual.
Hilirisasi ini ditujukan untuk melakukan langkah awal komersialisasi AGV sebagai sistem penanganan material dengan menerapkannya langsung pada industri nyata. Penerapan AGV pada industri nyata mempertimbangkan detail operasional AGV sehingga menghasilkan sistem penanganan material yang lebih efisien. Sebagai langkah awal hilirisasi, rancang bangun ulang sistem kendali AGV perlu dilakukan agar lebih handal, lebih akurat, dan lebih aman sehingga dapat melakukan operasi penanganan material dengan lebih baik.
AGV Punokawan yang dibangun ini menggunakan roda mecanum yang memungkinkan pergerakan ke segala arah. Penggunaan roda mecanum dapat memberikan derajat kebebasan yang lebih banyak dalam segi manuver sehingga AGV dapat melakukan transportasi material dengan cepat meskipun ruangan yang tersedia sangat sempit. Pada operasinya, AGV mampu melakukan loadng dan unloading material serta melakukan transportasi secara otomatis. Perpindahan AGV dilakukan menggunakan line guidance, berupa paint strip. AGV akan bergerak otomatis mengikuti garis yang dibuat pada lantai produksi untuk mengantarkan material. Penggunaan garis sebagai penunjuk arah dan rute AGV memungkinkan pergantian jalur secara cepat. Pengujian yang telah dilakukan terkait dengan transportasi material, loading, unloading, dan detail operasi AGV. Hasil penerapan langsung AGV berupa waktu loading, waktu unloading, serta waktu transportasi dilakukan analisis untuk mendapatkan tingkat produktivitas. Peningkatan produktivitas perusahaan dan pengurangan biaya pekerja akibat diterapkannya AGV dijadikan acuan untuk menghitung peningkatan revenue perusahaan. Peningkatan revenue perusahaan yang merupakan benefit dari perusahaan kemudian dibandingkan dengan biaya pengadaan dan perawatan AGV yang merupakan cost. Rasio benefit dan cost akan digunakan untuk menentukan apakah penggunaan AGV mampu meningkatkan profit perusahaan secara signifikan.Dampak yang diharapkan adalah semakin produktifnya industri yang menerapkan AGV, sehingga mampu lebih berdaya saing di pasar global.

DAFTAR ISI

Halaman Judul Halaman Pengesahan Executive Summary Daftar Isi Bab 1. Pendahuluan
a. Deskripsi prorotipe/produk yang dihasilkan
b. Tujuan dan Sasaran
c. Manfaat Bab 2. Inovasi Teknologi Bab 3. Rencana Penggunaan Dana Kegiatan Bab 4. Susunan Tim Pelaksana Kegiatan
Lampiran

BAB 1. PENDAHULUAN

A. Deskripsi prorotipe/ produk yang dihasilkan Seiring dengan perkembangan dalam dunia manufaktur dan bisnis, kebutuhan untuk waktu pelayanan konsumen yang semakin cepat dalam memenuhi demand menjadikan material handling system atau sistem penanganan material menjadi salah satu infrastruktur yang penting pada suatu manufaktur. Untuk melancarkan proses produksi dalam rangka memenuhi permintaan konsumen, perusahaan manufaktur akan mempertimbangkan untuk berinvestasi pada perbaikan sistem penanganan material untuk menghasilkan penanganan material yang lancar dan reliable. Penanganan material pada suatu proses produksi memegang peranan besar dalam kelancaran produksi di lantai produksi. Berdasarkan Tompkins, et al (1996), material handling atau penanganan material membutuhkan hingga 25% dari seluruh karyawan, 55% dari luas pabrik, dan 87% dari keseluruhan waktu produksi. Penanganan material juga akan menghabiskan 15-70% dari total biaya produk yang dihasilkan. Dari keseluruhan waktu di pabrik, hanya 5% yang dihabiskan di mesin, 95% sisanya adalah aktivitas menunggu dan memindahkan benda kerja. Dari 5% waktu yang dihabiskan di mesin tersebut, hanya 30% yang digunakan untuk memproses di mesin, sedangkan 70% sisanya digunakan untuk loading dan positioning benda kerja. Hal ini membuat penanganan material merupakan hal yang penting untuk diperhatikan untuk terus diperbaiki dalam meningkatkan produktivitas.
Kebijakan perusahaan dalam menggunakan dedicated manual material handling pada proses transportasinya membuat biaya tenaga kerja yang dikeluarkan akan lebih besar daripada apabila tidak ada operator khusus. Apalagi dengan kondisi beban yang didorong oleh transporter, adanya keterlambatan kedatangan material, serta karakteristik waktu proses yang cukup berbeda, membuat perlu dilakukannya kajian lebih lanjut dalam sistem penanganan material.
Satu alternatif solusi yang dapat diambil adalah dengan menggunakan sistem penanganan material otomatis. Terdapat 5 macam peralatan penanganan material untuk transportasi (Groover, 2001), yaitu industrial trucks, Automated Guided Vehicle (AGV), monorail dan rail guided vehicles, conveyors, serta cranes. Dari kelima jenis peralatan tersebut, yang cocok untuk tipe produksi batch production adalah industrial trucks, AGV, dan rail guided vehicle, sedangkan conveyor lebih cocok untuk tipe produksi yang continuous, sementara crane biasanya digunakan untuk pemindahan benda kerja antar titik dengan pergerakan vertikal dan horizontal. Seiring dengan tujuan pengaplikasian sistem penanganan material otomatis adalah untuk menghilangkan beban kerja operator dengan mengganti transporter dengan alat otomatis, sehingga pengeluaran untuk biaya tenaga transporter akan digantikan dengan investasi alat penanganan material baru, maka peralatan yang paling sesuai adalah AGV. Industrial trucks tidak dipilih karena peralatan ini masih membutuhkan tenaga kerja manusia, sedangkan rail guided vehicle meskipun sudah otomatis namun memerlukan instalasi rel elektris pada lantai produksinya. Sistem penanganan material otomatis menggunakan AGV adalah sistem yang diajukan untuk mengganti sistem manual karena AGV dapat beroperasi secara otomatis tanpa pengemudi (driverless) dan sesuai untuk diaplikasikan di tipe produksi batch production karena benda kerja yang dipindahkan cukup banyak.
Rancang bangun AGV telah selesai dilakukan dan diujikan dua kali di industri tekstil yang ada di sekitar Yogyakarta disertai dengan perbaikan desain (re-design). Unjuk kerja yang sudah cukup handal membuat AGV ini siap untuk dikomersialkan di industri nyata.
Namun demikian, bagian sistem kendali masih membutuhkan perbaikan dan penyempurnaan dengan tidak mengubah struktur dan mekanik AGV.

B. Tujuan dan Sasaran Tujuan dari hilirisasi ini adalah
1. menyempurnakan sistem kendali AGV agar lebih handal, lebih akurat, dan lebih aman,
2. komersialisasi AGV untuk mendukung industri Nasional.
Sasaran dari komersialisasi AGV ini adalah industri Nasional yang membutuhkan perbaikan sistem penanganan material, menuju sistem penanganan material terotomatisasi untuk meningkatkan produktivitasnya.

C. Manfaat Dengan AGV Punokawan ini diharapkan dapat mendukung penanganan material yang lebih baik dan tertata serta meningkatkan efisiensi dan produktivitas industri Nasional. AGV ini mampu memindahkan dan menjadwalkan ketersediaan bahan baku proses produksi sesuai dengan yang dibutuhkan dengan jumlah yang tepat dan di saat yang tepat pula.

BAB 2. INOVASI TEKNOLOGI

AGV telah siap dikomersialkan (TRL 9) dan sudah diuji coba di industri tekstil (PT Primissima) sebanyak dua kali dengan perbaikan desain dan mekanik setelah uji coba pertama dan telah diuji-ulang dengan hasil yang cukup baik dan handal. Selanjutnya, AGV ini diharapkan dapat dilakukan perbaikan sistem kendali untuk penyempurnaan AGV agar lebih handal.
AGV yang dibangun ini menggunakan roda mecanum yang memungkinkan pergerakan ke segala arah. Penggunaan roda mecanum dapat memberikan derajat kebebasan yang lebih banyak dalam segi manuver sehingga AGV dapat melakukan transportasi material dengan cepat meskipun ruangan yang tersedia sangat sempit. Pada operasinya, AGV mampu melakukan loadng dan unloading material serta melakukan transportasi secara otomatis. Perpindahan AGV dilakukan menggunakan line guidance, berupa paint strip. AGV akan bergerak otomatis mengikuti garis yang dibuat pada lantai produksi untuk mengantarkan material. Penggunaan garis sebagai penunjuk arah dan rute AGV memungkinkan pergantian jalur secara cepat. Pengujian yang telah dilakukan terkait dengan transportasi material, loading, unloading, dan detail operasi AGV. Hasil penerapan langsung AGV berupa waktu loading, waktu unloading, serta waktu transportasi dilakukan analisis untuk mendapatkan tingkat produktivitas.
Peningkatan produktivitas perusahaan dan pengurangan biaya pekerja akibat diterapkannya AGV dijadikan acuan untuk menghitung peningkatan revenue perusahaan. Peningkatan revenue perusahaan yang merupakan benefit dari perusahaan kemudian dibandingkan dengan biaya pengadaan dan perawatan AGV yang merupakan cost. Rasio benefit dan cost akan digunakan untuk menentukan apakah penggunaan AGV mampu meningkatkan profit perusahaan secara signifikan.Dampak yang diharapkan adalah semakin produktifnya industri yang menerapkan AGV, sehingga mampu lebih berdaya saing di pasar global. Gambar 2.1 berikut ini adalah prototype 2 AGV Punokawan dan Tabel 2.1 adalah contoh perbandingan waktu transportasi manual dan AGV.

Tabel 2.1 Perbandingan Waktu Transportasi dan Berputar AGV Waktu Roving Cop 1 (Line Pendek) Cop 2 (Line Panjang) AGV (s) Manual (s) AGV (s) Manual (s) AGV (s) Manual (s) Transportasi 49,99 52,38 32,76 37,62 36,20 42,57 Berputar 4,13 5,53 3,99 4,43 3,37 4,23 Total 54,12 57,91 36,74 42,05 39,57 46,80

Gambar 2.1 Prototype 2 AGV Punokawan

Berikut adalah spesifikasi AGV Punokawan tersebut (Hafiz, 2014).
a. Material rangka : Baja karbon STKM 11A
b. Ukuran (p × l × t) : 153 cm × 83 cm × 150 cm
c. Roda

: 4 buah roda Meccanum (diameter 8 inch)
d. Massa

: 146 kg + 30 kg (berat baterai)
e. Payload maksimal : 100 kg
f. Motor Penggerak : 4 buah Brushed DC Motor (12 V)
g. Baterai

: 2 buah Deep Cycle Battery 6 V, 232 Ah
h. Sensor

: 8 buah photodiode (sensor cahaya) dan 2 buah SR04 (sensor jarak) Tabel 2.1 berikut adalah perbandingan sistem penanganan material manual dan AGV pada saat pengujian di PT Primissima.

Tabel 2.1 Perbandingan Sistem Penanganan Material Manual dengan AGV Perbandingan Manual AGV Waktu transportasi material Lebih lama karena terkadang transporter kelelahan Lebih cepat (5,45 detik) karena kecepatan AGV lebih stabil Waktu loading dan unloading material Lebih cepat (52,36 detik) karena lebih fleksibel dalam menaruh material Lebih lama karena putaran ballscrew pada proses lifting dan sliding AGV lambat. Apabila dipaksakan untuk dipercepat, ada kemungkinan driver tidak kuat (panas) dan bisa terbakar.

Tabel 2.1 Perbandingan Sistem Penanganan Material Manual dengan AGV (lanjutan) Perbandingan Manual AGV Kapasitas angkut material Lebih sedikit karena trolley yang digunakan tidak besar. Jika menggunakan trolley yang lebih besar, transporter semakin mudah lelah Lebih banyak karena AGV mampu mengangkut beban yang lebih berat namun dibatasi volume dari material yang diangkut Jumlah pengantaran Lebih banyak karena siklus pengantaran lebih cepat dan tidak melayani dua workstation sekaligus Lebih sedikit karena siklus pengantaran lebih lama dan melayani dua workstation sekaligus Jumlah transporter 4 orang (1 roving opener + 3 doffer) 2 AGV (1 AGV beroperasi + 1 AGV cadangan bila AGV lain tiba-tiba bermasalah atau sedang habis baterai) Jumlah produk akhir (cone) Jumlah bahan baku yang diperlukan (ball kapas)

Contoh Analisis Ekonomi Implementasi AGV NPV digunakan untuk melihat nilai aliran uang bersih setiap tahunnya pada implementasi AGV. Evaluasi ini ditinjau pada tahun ke-0 atau sekarang. Dalam NPV, interest rate yang digunakan dalam perhitungan adalah sebesar 9,75% berdasarkan 1,5 kali rata-rata bunga deposito bank.
Informasi mengenai rata-rata bunga deposito bank berasal dari Bank Indonesia pada 21 Juli 2016 yang nilainya adalah 6,5%. Nilai NPV implementasi AGV didapat positif sebesar Rp 256.548.050,94 sehingga investasi AGV untuk sistem penanganan material layak untuk dilakukan.
Evaluasi analisis ekonomi yang kedua yaitu berdasarkan nilai IRR. Pada perhitungan IRR didapatkan nilai sebesar 17%, sementara itu nilai minimum attractive rate of return (MARR) adalah sebesar 9,75%. Nilai IRR yang lebih besar daripada nilai MARR menunjukkan bahwa berdasarkan evaluasi analisis ekoomi menggunakan nilai IRR, implementasi AGV untuk sistem penanganan material juga layak untuk dilakukan.
Perhitungan PBP digunakan untuk mengetahui waktu pengembalian investasi sistem penanganan material dengan AGV. Besar investasi yang dilakukan untk implementasi sistem AGV adalah sebesar Rp 757.699.800,00 dan dari hasil perhitungan diperoleh waktu PBP adalah 4,64 tahun atau sekitar 4 tahun 8 bulan. Berdasarkan hasil tersebut, investasi AGV untuk sistem penanganan material layak untuk diterapkan karena waktu pengembalian investasi lebih cepat daripada umur proyek yang diasumsikan selama 10 tahun. Gambar 2.1 berikut adalah contoh analisis ekonomi implementasi AGV pada saat pengujian di PT Primissima.

Gambar 2.1 Grafik Cumulative Net Cash Flow

-757,699,800.00 -594,404,215.69 -431,108,631.39 -267,813,047.08 -104,517,462.78 58,778,121.53 222,073,705.84 385,369,290.14 548,664,874.45 711,960,458.75 875,256,043.06 -1E+09 -8E+08 -6E+08 -4E+08 -2E+08 200000000 400000000 600000000 800000000 1E+09 EOY Cummulative Net Cash Flow (Rp) BAB 3. RENCANA PENGGUNAAN DANA KEGIATAN

Rekapitulasi biaya yang diusulkan No Uraian Jumlah (Rp) Honorarium 2.200.000 Biaya Bahan 5.000.000 Biaya Alat Perjalanan

Lain-lain 300.000

Jumlah 7.500.000

1. Honorarium No Pelaksanaan kegiatan Jumlah minggu Jumlah Jam/Minggu Honor/Jam Biaya (Rp) Koord. Kegiatan/ Peneliti Utama 2,5 60.000 600.000 Peneliti 2 2,5 50.000 500.000 Administrasi - - 300.000 Pembantu Peneliti 2x8 25.000 800.000

Jumlah

2.200.000

2. Biaya Bahan No Bahan Volume Biaya Satuan (Rp) Biaya (Rp) Rancang bangun sistem kendali AGV 1 unit 5.000.000 5.000.000

Jumlah

5.000.000

3. Biaya Alat No Jenis Volume Biaya Satuan (Rp) Biaya (Rp)

Jumlah

4. Perjalanan No Tujuan Volume Biaya Satuan (Rp) Biaya (Rp)

Jumlah

5. Lain-lain No Uraian Kegiatan Volume Biaya Satuan (Rp) Biaya (Rp)
1. Proposal dan laporan 6 set 50.000 300.000

Jumlah

300.000

BAB 4. SUSUNAN TIM PELAKSANA KEGIATAN

Nama lengkap dan Gelar Posisi Dalam Kegiatan Program Studi Bidang Keahlian Deskripsi Tugas Andi Sudiarso, Ph.D.

Fauzun, Ph.D.

Ari Yulifa P.

Mahasiswa

Mahasiswa Pengusul (Peneliti) Utama

Peneliti 2

Staf administrasi

Mahasiswa

Mahasiswa T. Industri

T. Mesin

Akuntansi

Teknik Mesin

Teknik Mesin Teknik Produksi dan AI

Heat-Mass Transfer, Desain & Manufaktur

Akuntansi

Teknik Mesin

Teknik Mesin Bertanggung jawab secara keseluruhan pada penyempurnaan produk dan pengendalian mesin

Bertanggung jawab pada rancang bangun mekanik dan body AGV

Mengurusi administrasi dan keuangan

Membantu peneliti/ penyempurnaan produk

Membantu peneliti/ penyempurnaan produk

Lampiran
Melampirkan informasi dan dokumen-dokumen (hardfile dan softfile) yang dibutuhkan seperti :
• Biodata pengusul dan tim dengan format terlampir
• Foto produk yang diusulkan
• Fotokopi pendaftaran paten atau sertifikat paten granted (jika ada)
• Poster mengenai produk yang telah dihasilkan

BIODATA PENGUSUL 1 I. IDENTITAS DIRI A. Identitas
a. Nama Lengkap :
Andi Sudiarso, S.T., M.T., M.Sc., Ph.D.
b. Jenis Kelamin :
L / P
c. NIP :
197503031999031001
d. NIK :
-
e. Hp :
085643373860
f. E-mail :
a.sudiarso@ugm.ac.id
g. Jabatan Struktural :
Dosen
h. Jabatan Fungsional :
Lektor
i. Bidang Kepakaran :
j. Institusi Asal :
Departemen Teknik Mesin dan Industri Fakultas Teknik Universitas Gadjah Mada
k. Alamat Institusi :
Jl. Grafika 2 Yogyakarta 55281
l. Telpon/Faks Institusi :
0274-521673
m. Alamat Rumah :
Rejowinangun Kg I/496 Yogyakarta 55171
n. Telpon/Faks Rumah :
-

II. RIWAYAT PENDIDIKAN Program Sarjana Magister Doktoral Perguruan Tinggi Asal Universitas Gadjah Mada Universitas Gadjah Mada dan UMIST, UK University of Manchester, UK Konsentrasi Ilmu Teknik Elektro Teknik Elektro dan Teknik Manufaktur Teknik Manufaktur (Mesin) Tahun Lulus 1998 2002 dan 2001 2008 Judul Tugas Akhir ( Skripsi/ Tesis / Desertasi ) Estimasi parameter identifikasi sistem dengan jaringan syaraf tiruan Aplikasi logika kabur pada sistem manufaktur dan Modeling and simulation of production scheduling using PLC and SCADA systems In-process electrochemical discharge dressing of metal bonded diamond grinding wheels

III. PENGALAMAN PENELITIAN

No Judul Riset Tahun Riset Nilai Pendanaan Sumber Pendanaan Peran/Posisi Mitra Design and manufacture of electrochemical machining (ECM) machine (co-inv).
2017 Rp 97.141.000 National Strategic Research Grant (Hibah Penelitian Stranas), Ristekdikti, Previously Ipteks, Year 3 Anggota

Implementation of natural dyes and optimization of water treatment plant toward green batik industry 2017 Rp 82.500.000 Community Empowerment Grant (Hibah KKN PPM), Ristekdikti, Year 1, 2017 Ketua IKM Batik Lendah Productivity improvement for youths and farmers by giving welding training and producing mechanization of agricultural tools (co-inv).
2017 Rp 40.000.000 Science and Technology for Society Grant (Hibah Ipteks bagi Masyarakat), Ristekdikti, 2017 Anggota

Learning media of system simulation course based on e-learning and multimedia 2017 Rp 15.000.000 e-Learning Grant, PIKA UGM, 2017 Ketua

Manufacturing knowledge channel to improve the competitiveness of Indonesian industries 2017 Rp 15.000.000 Channel of Knowledge Grant, PIKA UGM, 2017 Ketua

Feasibility study of coconut based industry 2017 Rp 15.000.000 Department Grant, Mechanical and Industrial Dept., Ketua Kab.
Lingga, Kepri Universitas Gadjah Mada, 2017 Design and manufacture of electrochemical machining (ECM) machine (co-inv).
2016 Rp 200.000.000 Application of Science and Technology Grant (Hibah Penerapan Ipteks), Ristekdikti, Year 2 Anggota

Green batik industry, toward environmentally friendly batik industry 2016 Rp 25.000.000 Education for Sustainability Development Grant, LPPM UGM, 2016 Ketua

Engraving using ECM 2016 Rp 10.000.000 Department Grant, Mechanical and Industrial Dept., Universitas Gadjah Mada Ketua

Analysis and Development of Inventory Management System Based on Vendor Managed Inventory and Fuzzy Logic with Cloud Technology 2015 Rp 20.000.000 Faculty Research Grant, Universitas Gadjah Mada Ketua Pamella Swalayan Electronic System Design and Control System in Machining Centre 2015 Rp 15.000.000 Department Grant, Mechanical and Industrial Dept., Universitas Gadjah Mada Anggota

Desain and Manufaktur Electrical Chemical Machining Machine.
2015 Rp 150.000.000 Science and technology grants DIKTI Anggota

Design and development of 2014

Department Grant, Anggota

mechanics of machining centre to support SME (co-inv) Mechanical and Industrial Dept., Universitas Gadjah Mada Hybrid batteries/fuel cell and supercapacitor to support national electric car programme (coinv).
2013- 2016

Innovative Productive Research Grant, RISPRO LPDP DepKeu
- pending Anggota

Electropolishing of structural layers for multilayered microfilter (co-inv).
2013- 2015

Collaborative Research Program for Alumni Members, AUN/Seed-Net JICA Anggota Keio University Material handling of production system using intelligentAutomated Guided Vehicle (iAGV) 2013

Comprehensive Research Grant, Universitas Gadjah Mada Ketua PT Primissima Development of spectroscopybased chemical analysis tool (co-inv) 2013

Comprehensive Research Grant, Universitas Gadjah Mada Anggota

Automation of production processes to improve machine portability and integration of manufacture 2013

Post-Graduate Grant, Mechanical and Industrial Dept., Universitas Gadjah Mada

Feasibility study of (micro)- machining centre for SME (co-inv)

2013

Post-Graduate Grant, Mechanical and Industrial Dept., Universitas Gadjah Mada

IV PENGALAMAN PENULISAN ARTIKEL ILMIAH

No Article Title Name of Journal Tahun/Volume/ Nomor/Hal Development of mathematical model for operating room scheduling Journal of Engineering and Applied Sciences 2017, Vol. 12, Issue 21, pp.
5413-5417 Pendekatan Simulasi dan Mixed Integer Linear Programming untuk Memecahkan Masalah Tata Letak Pabrik Baru Journal of Engineering Forum (Jurnal Forum Teknik),

Operating Room Scheduling using Hybrid Clustering Priority Rule and Genetic Algorithm AIP Conference Proceedings, AIP Publishing 2017, No. 1902, pp. 020032 Analisa Komponen Kritis pada Desain Subsistem Sliding Automated Guided Vehicle (AGV) dengan Pembebanan Statis Proceeding of National Seminar on Energy and Technology (SINERGI 2017), Bekasi

Penjadwalan Proses Produksi Batik Tulis (Studi Kasus: Batik Farras Yogyakarta) Proceeding of 4th Annual Conference on Industrial and System Engineering (ACISE), Semarang

Perancangan dan Evaluasi Usabilitas Website e-Commerce Batik (Studi Kasus Batik Butimo, Kulon Progo, DIY), Seminar Nasional Teknik Industri (SeNTI) 2017, Yogyakarta

Penggunaan Model Regresi Linier untuk Menyatakan Hubungan Fungsional antara Massa Bahan Baku, Durasi Ekstrasi, dan Jumlah Pencelupan terhadap Tingkat Ketuaan Warna Kain Batik dengan Bahan Pewarna Alami Jalawe, Seminar Nasional Teknik Industri (SeNTI) 2017, Yogyakarta

Analisis Pemilihan Produk Batik Terbaik Menggunakan Analytical Hierarchy Process (AHP), Seminar Nasional Teknik Industri (SeNTI) 2017, Yogyakarta

Perancangan Canting Batik dan Mekanisme Penggantian Otomatis Canting Batik Tulis pada Mesin CNC Seminar Nasional Rekayasa dan Aplikasi Teknik Mesin di Industri (RATMI) XVI, Bandung

Study on Characteristics of Electrochemical Machining in Producing Multi-layered Microfilters AIP Conference Proceedings, AIP Publishing No. 1755, pp.
110003 Manufacturing of Mini-Channel by Electrical Chemical Machining Processes Applied Mechanics and Materials, Trans Tech Publications No. 842, pp. 111- Analisis Pendekatan Alokasi Distribusi Sistem Dorong, pada Corporate Chain Store Lokal Seminar Nasional Teknik Industri (SeNTI) 2016, Yogyakarta

Back Propagation Neural Network Approach for Electricity Usage Meter Numeral Recognition International Journal of Mining, Metallurgy, and Mechanical Engineering (IJMMME) 2014, Vol. 2, Issue 2, pp. 90-92 Integrated Fuzzy Quality Function Deployment (I-FQFD) to Improve Service Quality International Journal of Mining, Metallurgy, and Mechanical Engineering (IJMMME) 2013, Vol. 1, Issue 4, pp. 241-244 An Automation of Electricity Usage Reading on Postpaid kWh Meter using Kohonen-Type Artificial Neural Network International Journal of Mining, Metallurgy, and Mechanical Engineering (IJMMME) 2013, Vol. 1, Issue 4, pp. 238-240 Overcut on Electrochemical Machining of Brass, Stainless Steel, and Aluminium using Brass Electrodes International Journal of Mining, Metallurgy, and Mechanical Engineering (IJMMME) 2013, Vol. 1, Issue 1, pp. 10-13 Material Removal Rate on Electrochemical Machining of Brass, Stainless Steel, and Aluminium using Brass Electrodes International Journal of Mining, Metallurgy, and Mechanical Engineering (IJMMME) 2013, Vol. 1, Issue 1, pp. 14-17 Overview of the Methods for Solving Medical Trainee Scheduling Jurnal Mesin dan Industri 2013, Vol. 9, No.
1, pp. 1-8

BIODATA PENGUSUL 2 I. IDENTITAS DIRI 1.1 Nama Lengkap (dengan gelar) Ir. Fauzun, ST., MT., Ph.D., IPM. (L/P) 1.2 Jabatan Fungsional Lektor 1.3 Jabatan Struktural Sekretaris Departemen 1.4 NIP 197111261998031002 1.5 NIDN 0026117101 1.6 Pangkat / Golongan Penata Tk 1 / III-D 1.7 Tempat dan Tanggal Lahir Pekalongan, 26 November 1971 1.8 Alamat Rumah PR. Ngingas Gg. I No. 6 Klaten, Jateng 1.9 Nomor Telepon/Faks 0274521673 / 0274521673 1.10 Nomor HP 081393363411 1.11 Alamat Kantor Departemen T Mesin & Industri FT-UGM Jl. Grafika no. 2 Bulaksumur Yogyakarta 1.12 Nomor Telepon/Faks 0274521673 / 0274521673 1.13 Alamat e-mail fauzun71@ugm.ac.id 1.14 Lulusan yg telah dihasilkan S-1= 42 orang ; S-2= 12 orang; S-3= 0 orang 1.15 Mata Kuliah yg diampu

1 Matematika Teknik I & II 2 Perpindahan Kalor dan Massa 3 Pesawat Pendingin dan Pemanas 4 Ketel Uap 5 Metode Analisis Teknik 6 Energi Terbarukan 7 Radiasi Thermal

II. RIWAYAT PENDIDIKAN 2.1 Program:
S-1 S-2 S-3 Profesi Ir 2.2 Nama PT UGM ITB UM (Universiti Malaya) UGM 2.3 Bidang Ilmu Energi Konversi Energi Eng. Design & Manufaktur Teknik Mesin 2.4 Tahun Masuk 1991 1999 2005 2018 2.5. Tahun Lulus 1996 2002 2010 2018 2.6 Judul Skripsi/ Tesis/Disertasi Perancangan Instalasi Pencair Nitrogen Skala Laboratorium Kaji Numerik Simulasi Proses Pembakaran dan Kalsinasi di Dalam Kalsiner (Studi kasus:
Kalsiner PT Semen Tonasa) Design and Manufacture of Brazed Joint Laminated Mold with Conformal Cooling Chnanel Mold for Plastics Injection Molding.
(Rekognisi Pembelajara n Lampau) 2.7. Pembimbing/ Promotor Ir. Tjahjana Adi, MSME.
Dr. Ir. Prihadi Setyodarmanto, DEA.
Prof. Dr. Moh.
Hamdi Abd.
Shukor.
Kaprodi PSPPI FTUGM

III. PENGALAMAN PENELITIAN (bukan skripsi/tesis/disertasi dalam 5 tahun terakhir)
1. Penelitian Boiler Mini Tekanan Rendah Berbahan Bakar Biomass Sebagai Pembangkit Tenaga Listrik dan Pengering Hasil Pertanian/Perkebunan (2010-2013)
2. Rancang Bangun Pengering Hasil Pertanian/ Perkebunan Dengan Flue Gas Mini Power Plant P3TKEBT Dept. ESDM RI (2012)
3. Optimization of Re and Ac/Ap on the cooling process in a multi-cavity mold with conformal cooling channel by validated simulation (2013).
4. Penanganan Material Sistem Produksi Dengan iAGV, intelligent Automatic Guide Vehicle
(2013)
5. Desain dan Manufaktur Differensial Berpenggerak Rantai dan Sistem Drive Line pada Mobil Formula Bimasakti untuk Kompetisi the 11 Japan Student Formula SAE (2013).
6. Peningkatan Daya dan Torsi Mesin Mobil Bimasakti UGM Melalui Modifikasi Engine Air Intake untuk Kompetisi the 11 Japan Student Formula SAE (2013).
7. Pengaruh Dimensi Utama Venturi Air Restrictor Terhadap Torsi, Daya, dan Konsumsi Bahan Bakar Spesifik Mobil Formula Bimasakti UGM (2014)
8. Pengembangan Sistem Pemindah Daya dan Diferensial Mobil Formula Bimasakti UGM Untuk Peningkatan Kapasitas, Reduksi Berat, dan Reduksi Rugi-rugi Slip Menghadapi kompetisi The-13 Japan Student Formula SAE (2015)
9. Pengujian Cornering Performance Pada Mobil Formula Bimasakti UGM untuk Kompetisi The14th Japan Student Formula SAE (2016).
10. Analisa Numerik Penggunaan Undertray pada Mobil Bimasakti Generasi ke 6 Menggunakan Software ANSYS Fluent (2017).
11. Pengembangan Pemanas Air Tenaga Surya Melibatkan Phase Change Material untuk Optimalisasi Penggunaan Energi Terbarukan (2017).
12. Studi Numerik Pengaruh Wings, Diffuser, dan Drag Reduction System Terhadap Unjuk Kerja Mobil Formula Kelas Mahasiswa – UGM (2018)

IV. PENGALAMAN KERJASAMA (dalam 5 tahun terakhir)
1. Penelitian dan pengembangan Boiler Mini Tekanan Rendah Berbahan Bakar Biomass Sebagai Pembangkit Tenaga Listrik dan Pengering Hasil Pertanian/Perkebunan (sebagai tenaga ahli proyek penelitian PUSLITBANGTEK KETENAGALISTRIKAN DAN ENERGI BARU TERBARUKAN, tahun 2010-2013)
2. Upaya Menemukan Solusi Untuk Meningkatkan Efisiensi Pemakaian Energi Melalui Studi Energi dan Peningkatan Pemahaman Serta Kepedulian Para Karyawan PT. Medco E&P Indonesia (Sebagai Koordinator Proyek, Kerjasama antara LKFT-UGM dengan PT. Medco E&P Indonesia, Tahun 2011).
3. Konsultasi Brine Management PT. Geodipa Energi Unit Dieng (Sebagai Anggota Pelaksana, Kerjasama antara LKFT-UGM dengan PT. Geodipa Energi, Tahun 2012).
4. Simulasi Numerik Proses Pembakaran di dalam Boiler pada PLTU PT. PLN UP Kendari (Sebagai Koordinator Proyek, Kerjasama antara LKFT-UGM dengan PT. PLN UP Kendari, Tahun 2013).
5. Analisis Potensi Energi Kota Magelang (Sebagai Tim Ahli, Kerjasama antara LKFT-UGM dengan Pemkot Magelang, Tahun 2015).
6. Peningkatan kapasitas pembangkit listrik tenaga panas bumi di Indonesia (Sebagai Tim Ahli, Kerjasama UGM dgn Geocap Belanda, Tahun 2016).
7. Re-Powering Pembangkit Listrik Tenaga Uap PT. PLN UP Bukit Asam (Sebagai Tim Ahli, Kerjasama LKFT UGM dengan Pusenlis PLN, Tahun 2017)

V. PENGALAMAN PENGABDIAN KEPADA MASYARAKAT (dalam 5 tahun terakhir)
1. Sebagai koordinator PKM Jur. Teknik Mesin & Industri FT-UGM: Pemanfaatan dan Pengolahan Kotoran Sapi dalam Pembentukan Biogas Sebagai Sumber Energi Alternatif dan Pemberdayaan Sumber Daya Masyarakat dalam Membangun Kemandirian dan Produktifitas Masyarakat di Desa Selopamioro (Tahun I; 2011).
2. Sebagai koordinator PKM Jur. Teknik Mesin & Industri FT-UGM: Pemanfaatan dan Pengolahan Kotoran Sapi dalam Pembentukan Biogas Sebagai Sumber Energi Alternatif dan Pemberdayaan Sumber Daya Masyarakat dalam Membangun Kemandirian dan Produktifitas Masyarakat di Desa Selopamioro (Tahun II; 2012).
3. Sebagai koordinator PKM Jur. Teknik Mesin & Industri FT-UGM: Pengadaan Air Bersih Untuk Peningkatan Kesejahteraan Masyarakat di Desa Selopamioro, Kecamatan Imogiri, Kab.
Bantul, DI Yogyakarta (Tahun III; 2013).
4. Sebagai Koordinator PKM Dept. Teknik Mesin & Industri FT-UGM: Pengembangan Desa Wisata dan Pemberdayaan Masyarakat Desa Sriharjo, Kec. Imogiri, Kab. Bantul DIY Sebagai Strategi Peningkatan Kesejahteraan Masyarakat (Tahun I; 2014).
5. Sebagai Koordinator PKM Dept. Teknik Mesin & Industri FT-UGM: Pengembangan SDM dan Teknologi UKM Keripik di Desa Sriharjo Kec Imogiri Kab Bantul DIY untuk Peningkatan Daya Saing dan Nilai Produk (Tahun II; 2015).
6. Sebagai Koordinator PKM Dept. Teknik Mesin & Industri FT-UGM: Mengokohkan Rintisan Desa Wisata Sebagai Sumber Kegiatan Ekonomi Baru Dengan Pengembangan SDA dan Pemberdayaan Masyarakat Desa Sriharjo, Kec. Imogiri, Kab. Bantul (Tahun II; 2016).
7. Sebagai Koordinator PKM Dept. Teknik Mesin & Industri FT-UGM: Mekanisasi Pengolahan Hasil Pertanian Dan Perkebunan Masyarakat Girijati, Purwosari, Gunung Kidul Untuk Meningkatkan Nilai Tambah Dan Produktivitas (2017)
8. Sebagai Koordinator PKM Dept. Teknik Mesin dan Industri FT-UGM: Peningkatan Nilai Tambah dan Produktivitas Melalui Mekanisasi Pengolahan Hasil Pertanian dan Perkebunan di Desa Tepus, Kecamatan Tepus, Kabupaten Gunung Kidul DIY (2018)

VI. PENGALAMAN PENULISAN ARTIKEL ILMIAH di JURNAL (dalam 5 tahun terakhir)
1. Kaji Numerik Simulasi Proses Pembakaran dan Kalsinasi di dalam Kalsiner, JTMI FT-UGM / Jurnal Mesin & Industri, Vol. 1 No. 3, ISSN 1693-704X.
2. Preliminary Development of Aerodynamics for a Solar Car, JTMI FT-UGM / Jurnal Mesin & Industri, ISSN 1693-704X.
3. Effect of Base Metal Surface Roughness on BAg-8 Spreading Behaviour, International Journal of Technology, Voume 2, Issue 3 (SE), July 2011, ISSN 2086-9614.
4. Cost Estimation in Designing Cold Storage Powered Photovoltaic System (COSPV) For Two Tons of Fish in Indonesia, Jurnal Teknosain, Januari 2016, ISSN: 2087-3336.
5. Cooling Performance and Evaluation of Automotive Refrigeration System For Passenger Car di Journal AIP, ISSN: 0094-243x-E-ISSN: 1551-7616 (Int. Journal berbasis Int Conference).
6. Ricardo WAVE Simulation on the Effect of Exhaust Header Geometry to the Power and Torque of the UGM’s FSAE Engine, International Journal of Engineering and Technology (IJET), Vol 9 No 4 Aug-Sep 2017, ISSN (Print): 2319-8613, ISSN (Online): 0975-4024.
7. Numerical Analysis in the Effect of Undertray Application to Coefficient of Lift and Drag at Formula Student Racing Car Type, International Journal of Mechanical & Mechatronics Engineering IJMME-IJENS Vol:17 No:06, December 2017.

VII. PENGALAMAN PENULISAN ARTIKEL ILMIAH di SEMINAR/PROSIDING (dalam 5 tahun terakhir)
1. Studi Numerik dan Eksperimental Performance Pendinginan Produk Plastik di dalam Staggered Mold dengan Saluran Pendingin Spiral, Seminar Nasional Tahunan Teknik Mesin (SNTTM) ke 9, Palembang, Sumatera Selatan.
2. Caracterization of Cooling Load on Manufacturing Cost in Design of Cold Storage Using Solar Panel, Seminar Nasional Thermofluid III Tahun 2011, UGM, Yogyakarta.
3. Experimental Study: Combustion Process on A Boiler At Mini Power Plant with Biomass Fuel, Seminar Nasional Thermofluid III Tahun 2011, UGM, Yogyakarta.
4. Rancang Bangun Pengering Hasil Pertanian / Perkebunan dengan Flue Gas Mini Power Plant P3TKEBT Dept. ESDM RI, Seminar Hasil Penelitian Hibah Penelitian Prodi S2 Teknik Mesin JTMI FT-UGM 2011.
5. Desain dan Manufaktur Differensial Berpenggerak Rantai dan Sistem Drive Line pada Mobil Formula Bimasakti UGM untuk Kompetisi The-11 Japan Formula Student SAE, Annual Engineering Seminar 2014, 12 Februari 2014, UGM, Yogyakarta.
6. Peningkatan Daya dan Torsi Mobil Bimasakti UGM Melalui Modifikasi Engine Air Intake untuk Kompetisi The-11 Japan Formula Student SAE, Annual Engineering Seminar 2014, 12 Februari 2014, UGM, Yogyakarta.
7. Green Supply Chain Design with Multi-Objective Optimization, Fourth International Conference on Industrial Engineering and Operation Management (IEOM) 2014, 7-9 Januari 2014, Bali, Indonesia.
8. Analisa Komponen Kritis pada design automatic guide vehicle (AGV) subsystem lifting dengan pembebanan statis menggunakan software Abaqus 6.11, Prosiding Seminar Nasional Teknik Mesin 9, Universitas Kristen Petra Surabaya, 14 Agustus 2014, ISBN: 978- 979-25-4418-3.
9. Analisa tegangan pada design frame automatic guides vehicle (AGV) dengan pembebanan statis menggunakan software Abaqus 6.11, Prosiding Seminar Nasional Teknik Mesin 9, Universitas Kristen Petra Surabaya, 14 Agustus 2014, ISBN: 978-979-25-4418-3.
10. Tinjuan analitik konveksi paksa untuk aliran laminar berkembang penuh dalam saluran segiempat dengan syarat batas fluks panas seragam, Seminar Nasional Perkembangan Riset dan Teknologi di Bidang Industri ke-21, Tahun 2015, Yogyakarta.
11. Studi Eksperimental Efektivitas Alat Penukar Kalor Shell Helical Coil Tube dengan Memanfaatkan Panas Gas Buang Mesin Diesel Sebagai Pemanas Solar, "SCIENCE AND ENGINEERING NATIONAL SEMINAR 1 SENSI" Fakultas Teknik Universitas PGRI Semarang, 8 Agustus 2015, pp. 48-54. ISBN : 978-602-0960-12-8.
12. Analisa Komponen Kritis Subsystem Sliding Automatic Guided Vehicles (AGV) dengan Pembebanan Statis, Seminar Nasional Energi & Teknologi (SINERGI) 2017" Fakultas Teknin UNISMA Bekasi, 9 Mei 2017, pp. 390-398. e-ISSN 2580-0493, p-ISSN 2527-3108.
13. Effect of Drop Frequency on Effectiveness of Multiple Droplets Cooling in Natural Convection Regime, SNTTM 2017, Novotel Suites and Hotel Surabaya, Indonesia, 5-6 Oktober 2017, pp. 74-78. ISBN : 978-602-51214-0-1
14. Studi Experimental Efektivitas Alat Penukar Kalor Shell Helical Coil Tube Dengan Memanfaatkan Panas Gas Buang Mesin Diesel Sebagai Pemanas Solar, Science and Engineering National Seminar, ISBN 978-602-0960-12-8, 8 Agustus 2015, Fakultas Teknik Universitas PGRI Semarang.
