# PROPOSAL HILIRISASI PROTOTIPING 2019 Rachmad Jayadi

PROPOSAL

PROGRAM HILIRISASI (PROTOTIPING) HASIL PENELITIAN FAKULTAS TEKNIK UGM TAHUN 2019

MODEL HIDROLOGI-HIDRAULIKA PEMANDU OPERASI WADUK WONOGIRI UNTUK PENGENDALIAN BANJIR Nama tim pengusul:
1. Rachmad Jayadi, M.Eng., Ph.D.
2. Istiarto, M.Eng., Ph.D.
3. Yendri Maryesi N
4. Afif Rachmadi

DEPARTEMEN TEKNIK SIPIL DAN LINGKUNGAN FAKULTAS TEKNIK UNIVERSITAS GADJAH MADA 2019

ii

Executive Summary Waduk Wonogiri merupakan salah satu infrastruktur utama yang difungsikan untuk pengendalian banjir wilayah Sungai Bengawan Solo, utamanya di daerah rawan banjir di bagian hulu DAS Bengawan Solo.
Kinerja operasi waduk untuk tujuan pengendalian banjir sangat dipengaruhi oleh kemampuan pengaturan debit outflow yang tidak menimbulkan potensi genangan di hilir serta menghindarkan terjadinya overtopping tubuh bendungan. Outflow melalui bukaan pintu spillway yang harus ditetapkan oleh penanggungjawab operasi waduk dengan memperhitungkan faktor uncertainty spasial dan temporal debit inflow dari sistem sungai di hulu tampungan waduk. Untuk itu diperlukan perangkat lunak model hidrologi yang mampu digunakan untuk memperkirakan fluktuasi debit inflow waduk dalam bentuk forecasted inflow hydrographs akibat hujan besar di daerah tangkapan air hulu waduk.
Ketersediaan data hujan dan muka air sungai di DTA Waduk Wonogiri yang dihasilkan dari sistem pemantauan hidrologi real time milik Perum Jasa Tirta I sangat perlu dan bermanfaat untuk diberdayakan sebagai input model hidrologi untuk menghasilkan forecasted inflow hydrograph yang akurat. Output model model hidrologi ini akan menjadi input model hidraulika penelusuran banjir di waduk (reservoir routing) untuk simulasi pengaturan debit release waduk dalam bentuk outflow hydrograph yang menghasilkan kinerja pengendalian banjir maksimal.
Model hidrologi-hidraulika yang sesuai dengan kondisi Waduk Wonogiri terkini belum dikembangkan.
Pemanfaatan hasil monitoring hidrologi real time sebagai input model untuk menerapkan kedua komponen model tersebut secara simultan merupakan inovasi yang diunggulkan pada kegiatan pengembangan hasil penelitian ini. Pada akhir kegiatan diharapkan kedua komponen model tersebut sudah dapat digabungkan agar digunakan secara lebih cepat untuk membantu pengelola Waduk Wongiri dalam menentukan keputusan optimal untuk pengendalian banjir di Wilayah Sungai Bengawan Solo Hulu. Selain itu hasil pengembangan model yang terverifikasi akurasinya dapat digunakan untuk melakukan pemutakhiran pedoman operasi waduk (reservoir operating rule) untuk tujuan pengendalian banjir sesuai dengan kondisi waduk terkini setelah dibangunnya spillway baru dan closure dike. Dengan kata lain akan meningkatkan kesiapterapan teknologi hasil penelitian pengembangan model ini dari level 7 ke 8.
Apabila kinerja pengendalian banjir dapat ditingkatkan dengan dukungan model hidrologi-hidraulika ini, maka akan memberikan dampak positif pada aspek lingkungan dengan berkurangnya potensi kerusakan wilayah terdampak banjir, terutama permukiman serta pada aspek ekonomi dimana risiko kerugian banjir dapat ditekan, terutama pada sektor lahan usaha dan lahan budidaya tanam yang saat ini masih sering terjadi gagal panen akibat banjir. Secara umum diharapkan kehidupan sosial warga masyarakat di daerah rawan banjir dapat meningkat dengan peningkatan kapasitas pengendalian banjir melalui operasi optimal pintu spillway Waduk Wonogiri, termasuk juga meningkatnya kapasitas sistem peringatan dini banjir.
iii

Daftar Isi

Halaman Pengesahan ………………………………………………………………………………………………… i Executive Summary …………………………………………………………………………………………………… ii Daftar Isi ……………………………………………………………………………………………………………………. iii Bab I. Pendahuluan ……………………………………………………………………………………………………. 1
a. Deskripsi prorotipe/produk yang dihasilkan ………………………………………………. 1
b. Tujuan dan Sasaran ……………………………………………………………………………………. 3
c. Manfaat ……………………………………………………………………………………………………… 3 Bab 2. Inovasi Teknologi ……………………………………………………………………………………………… 4
a. Deskripsi Produk …………………………………………………………………………………………. 4
b. Keunggulan ………………………………………………………………………………………………….. 4
c. Dampak Sosial Ekonomi …………………………………………………………………………….…. 4
d. Tingkat Kesiapterapan Teknologi …………………………………………………………………… 5 Bab 3. Rencana Penggunaan Dana Kegiatan ………………………………………………………………… 6 Bab 4. Susunan Tim Pelaksana Kegiatan ………………………………………………………………………. 7
Lampiran ……………………………………………………………………………………………………………………… 8

Bab 1. Pendahuluan
a. Deskripsi prorotipe/produk yang dihasilkan Prototipe/produk yang akan dihasilkan pada kegiatan hilirisasi hasil penelitian ini adalah sebuah paket perangkat lunak yang bersifat purpose oriented, dimana keberlakuannya khusus untuk digunakan di Waduk Wonogiri yang berada di bagian hulu dari Wilayah Sungai Bengawan Solo.
Perangkat lunak ini diharapkan dapat diterapkan untuk membantu pengelola Waduk Wonogiri, yaitu Perum Jasa Tirta I terkait dengan fungsi waduk sebagai bagian dari sistem infrastruktur pengendali banjir di wilayah rawan banjir akibat luapan Sungai Bengawan Solo di bagian hulu, meliputi daerah Kabupaten Wonogiri, Sukoharjo, Klaten, Sragen, Karanganyar dan Kota Surakarta.
Secara teknis, operasi waduk untuk tujuan pengendalian banjir adalah dengan melakukan operasi bukaan pintu bangunan pelimpah (spillway) pada saat terjadi pengisian tampungan air waduk yang besar dari aliran beberapa anak Sungai Bengawan Solo (inflow) di daerah tangkapan air bagian atas area genangan Waduk Wonogiri. Pedoman teknis rinci terkait dengan operasi pembukaan pintu spillway tersebut (reservoir operating rule) perlu dilakukan pemutakhiran, karena saat ini telah dibangun spillway baru yang digunakan juga untuk tujuan penggelontoran sedimen, dan sedang dibangun dam penyekat (closure dike) di area tampungan air waduk untuk melokalisir aliran angkutan sedimen. Gambar 1 menyajikan ilustrasi kondisi Waduk Wonogiri setelah pembangunan spillway baru dan closure dike (Perum Jasa Tirta, 2016).

Gambar 1. Ilustrasi kondisi Waduk Wonogiri terkini

Prinsip dasar operasi waduk untuk pengendalian banjir adalah meredam/menampung sementara aliran inflow besar pada periode banjir di zona tampungan pengendali banjir (flood control storage) sampai pada elevasi muka air tertentu, kemudian melepas ke hilir (release) melalui spillway dengan debit outflow yang diatur/dikendalikan sedemikian sehingga debit outflow maksimum tidak menyebabkan luapan aliran sungai di hilir (daerah rawan banjir), serta tidak menyebabkan

terjadinya overtopping dam/bendungan yang berisiko terjadinya kerusakan bahkan jebolnya dam.
Untuk itu harus dilakukan perkiraan hidrograf banjir inflow yang akan mengisi tampungan waduk berdasarkan data hasil pemantauan real time hujan yang terukur pada jaringan pos penakar hujan (AWLR) dan karakteristik hidrologi di beberapa DAS di daerah tangkapan air Waduk Wonogiri.
Selanjutnya berdasarkan data kondisi awal muka air waduk, kondisi aliran sungai di hilir waduk dan hasil hitungan hidrograf banjir infow dapat dilakukan hitungan simulasi pengaturan debit outflow waduk melalui bukaan pintu spillway agar dihasilkan kinerja operasi waduk optimal dengan indikator kinerja utama sebagai berikut:
1. pertimbangan untuk daerah hilir waduk, yaitu tingkat peredaman banjir (dumping efficiency) yang maksimal,
2. pertimbangan hulu (keamanan bendungan), yaitu muka air waduk masih dalam batas-batas elevasi yang aman terhadap risiko terjadinya over topping.
Dengan demikian diperlukan perangkat lunak untuk perhitungan secara cepat dalam menerapkan model hidrologi hujan-aliran untuk perkiraan hidrograf banjir inflow dan model hidraulika penelusuran banjir di waduk untuk melakukan simulasi pengaturan outflow waduk dengan menggunakan data karakteristik tampungan waduk terkini (setelah ada spillway baru dan closure dike), karakteristik hidraulik kedua bangunan spillway termasuk pintu spillway. Hidrograf banjir inflow dihitung untuk yang masuk ke tampungan utama (main reservoir/MR) dan yang masuk ke tampungan sedimen (sediment storage reservoir/SSR). Demikian pula untuk hidrograf outflow dihitung yang keluar dari spillway lama dan spillway baru.
Bagan komponen model hidrologi-hidraulika untuk memandu operasi Waduk Wonogiri pada periode banjir dapat dilihat pada Gambar 2.

Gambar 2. Bagan komponen dan penggunaan model hidrologi-hidraulika

b. Tujuan dan Sasaran Tujuan dari kegiatan hilirisasi hasil penelitian ini adalah penyempurnaan hasil pengembangan paket perangkat lunak model hidrologi-hidraulika dan uji coba penerapan untuk membantu pengelola dan penanggungjawab operasi Waduk Wonogiri untuk tujuan pengendalian banjir di wilayah Sungai Bengawan Solo Hulu.
Adapun sasaran dari luaran kegiatan adalah terwujudnya kemanfaatan hasil riset dan pengembangan para peneliti FT UGM oleh pengguna dalam hal ini Perum Jasa Tirta I serta masyarakat.
c. Manfaat Manfaat hasil kegiatan ini secara umum adalah penerapan hasil pengembangan model hidrologihidraulika sebagai bagian dari sistem pendukung pengambilan keputusan bagi pengelola Waduk Wonogiri untuk meningkatkan kinerja pengendalian banjir di wilayah Sungai Bengawan Solo.
Secara lebih spesifik, hasil pengembangan model hidrologi-hidraulika ini dapat digunakan untuk melakukan pemutakhiran pedoman operasi waduk (reservoir operating rule) pada pengendalian banjir, meningkatkan kapasitas sistem peringatan dini banjir dan sebagai alat bantu analisis untuk asesmen pengembangan sumberdaya air di wilayah Sungai Bengawan Solo Hulu.

Bab 2. Inovasi Teknologi Inovasi teknologi telah dan akan dilakukan pada kegiatan pengembangan hasil penelitian ini adalah sebagai berikut.
a. Deskripsi Produk Paket perangkat lunak model hidrologi-hidraulika yang dapat digunakan untuk memberikan informasi, data dan masukan penting bagi pengelola Waduk Wonogiri untuk pertimbangan pemnetapan keputusan operasional pengendalian banjir yang optimal, sesuai dengan perkembangan kondisi fisik bendungan dan tampungan terkini.
b. Keunggulan
1. Penerapan perangkat lunak model hidrologi-hidraulika ini mendayagunakan hasil pemantauan hidrologi dan hidraulika yang dilakukan oleh pengguna, yaitu Perum Jasa Tirta I sebagai input data untuk running model.
2. Elemen perhitungan dari komponen model, terutama hidrograf satuan untuk proses alih-ragam hujan menjadi aliran disusun berdasarkan hasil penelitian pada sub sistem wilayah terapan menggunakan metode yang sedang berkembang, yaitu teori geomorphological unit hydrograph (GIUH) untuk memperbaharui elemen perhitungan sebelumnya yang masih menggunakan rumus-rumus empirik termasuk hidrograf satuan sintetik (HSS).
3. Penurunan rumus-rumus hidraulika pada komponen model penelusuran banjir di waduk (reservoir routing) telah memperhitungkan perubahan kondisi fisik dam, tampungan dan spillway terkini.
4. Perangkat lunak dapat digunakan secara mudah, sangat interaktif, dilengkapi dengan tampilan tabulasi dan grafik hasil hitungan dan informasi status keamanan bendungan (lihat lampiran foto/tampilan perangkat lunak).
c. Dampak Sosial Ekonomi
1. Luaran perangkat lunak model hidrologi-hidraulika dapat digunakan oleh pengelola Waduk Wonogiri sebagai bahan komunikasi dan sosialisasi kepada masyarakat bahwa prosedur penetapan keputusan operasional Waduk Wonogiri pengendalian banjir tidak seserhana dan harus mempertimbangkan risiko terjadinya dampak banjir di wilayah rawan banjir, terutama pemukiwan warga di sekitar tepi alur Sungai Bengawan Solo serta pertimbangan keamanan dam untuk mencegah over topping yang berisiko mengakibatkan bencana yang jauh lebih besar.
2. Dengan cara ini diharapkan kepedulian masyarakat terhadap upaya yang telah dilakukan pengelola waduk, terutama terkait penyebaran informasi peringatan dini, status kerawanan

banjir, area yang rawan banjir (warga perlu melakukan evakuasi) dapat lebih meningkat, sehingga dampak negatif akibat banjir dapat dikurangi. Dengan semakin meningkatnya akurasi keputusan operasional Waduk Wonogiri, maka dampak negatif secara ekonomi seperti kerugian akibat banjir di lahan pertanian, lahan usaha dapat diminimalkan.
d. Tingkat Kesiapterapan Teknologi Saat ini Tingkat Kesiapterapan Teknologi (Technology Readiness Level) atau TKT produk penelitian berada pada level 7, dimana prototipe model telah dibuat menggunakan informasi dan data pada lingkungan sebenarnya, yaitu sistem DAS Bengawan Solo Hulu dan Waduk Wonogiri dengan kelengkapan bangunan air yang ada (dam, spillway dan pintu air, dam sekat). Penyempurnaan model dengan validasi hasil penerapannya berdasarkan data hidrologi-hidraulika dan data operasional waduk akan meningkatkan status TKT menjadi 8.

Bab 3. Rencana Penggunaan Dana Kegiatan Rencana Penggunaan Dana Kegiatan

No Deskripsi Persentase (%) Jumlah (Rupiah) Biaya Alat 17,33 % 1.300.000,- Biaya Perjalanan 34,00 % 2.550.000,- Biaya Bahan 13,33 % 1.000.000,- Biaya Lain - lain 35,34 % 2.650.000,-

Total 100,00 % 7.500.000,-

Rincian Biaya Alat No Deskripsi Volume Satuan Biaya Total Sewa AWLR Unit-bulan 1.000.000,- 1.000.000,- Sewa laser distance meter Unit-hari 100.000,- 300.000,-

Total 1.300.000,-

Rincian Biaya Perjalanan No Deskripsi Volume Satuan Biaya Total Sewa kendaraan roda 4 Unit-hari 750.000,- 2.250.000,- Sewa motor + bahan bakar Unit-hari 150,000 300.000,-

Total 2.550.000,-

Rincian Biaya Bahan No Deskripsi Volume Satuan Biaya Total ATK Lump sum 250.000,- 250.000,- External HDD 500 GB Unit 750.000,- 750.000,-

Total 1.000.000,-

Rincian Biaya Lain-lain No Deskripsi Volume Satuan Biaya Total Pendaftaran Seminar Nasional Orang 500.000,- 1.000.000,- Honorarium teknisi AWLR Orang-hari 150.000,- 450.000,- Konsumsi perjalanan lapangan & diskusi ke Perum Jasa Tirta I Orang-hari 30.000,- 300.000,- Biaya kursus Visual Studio Orang-paket 450.000,- 900.000,-

Total 2.650.000,-

Bab 4. Susunan Tim Pelaksana Kegiatan

Nama Prodi Bidang Keahlian

Rachmad Jayadi, M.Eng., Ph.D. S1 Teknik Sipil Model Hidrologi (Ketua Tim)

Istiarto, M.Eng., Ph.D.
S1 Teknik Sipil Model Hidraulika (Anggota Tim)

Yendri Maryesi N.
S1 Teknik Sipil Asisten Hidrologi (Anggota Tim,

Mhs. Tugas Akhir)

Afif Rachmadi S1 Teknik Sipil Asisten Hidraulika (Anggota Tim,

Mhs. Tugas Akhir)

Lampiran
BIODATA PENGUSUL PROGRAM HILIRISASI (PROTOTIPING) HASIL PENELITIAN FAKULTAS TEKNIK UGM TAHUN 2019 I. IDENTITAS DIRI 1.1 Nama Lengkap (dengan gelar) Rachmad Jayadi, M.Eng., Ph.D. L/P 1.2 Jabatan Fungsional Lektor Kepala 1.3 NIP/NIDN 196212241990031001/0024126207 1.4 Tempat dan Tanggal Lahir Surakarta, 24 Desember 1962 1.5 Alamat Rumah Malangrejo No. 447, RT 04 RW 34 Wedomartani, Ngemplak, Sleman, Yogyakarta 55584 1.6 Nomor Telepon/Faks 0274-889564 1.7 Nomor HP 0817467680 1.8 Alamat Kantor Depertemen Teknik Sipil dan Lingkungan FT UGM Jl. Grafika 2, Yogyakarta 55281 1.9 Nomor Telepon/Faks 0274-565675/0274-565676 1.10 Alamat e-mail rjayadi@ugm.ac.id

II. PENGALAMAN PENELITIAN (bukan skripsi, tesis, maupun disertasi)

No Tahun Judul Penelitian Posisi (Ketua/Anggota) Nominal dan Sumber Dana 2012 Pengembangan Model Hidrologi-Hidraulika Untuk Mendukung Mitigasi Bencana Banjir Wilayah Sungai Bengawan Solo Hulu (Hibah Stranas tahun ke-1) Ketua Rp. 85.000.000,- Ditjen Pendidikan Tinggi, Kemedikbud 2013 Pengembangan Model Hidrologi-Hidraulika Untuk Mendukung Mitigasi Bencana Banjir Wilayah Sungai Bengawan Solo Hulu (Hibah Stranas tahun ke-2) Ketua Rp. 100.000.000,- Ditjen Pendidikan Tinggi, Kemedikbud 2014 Kajian Karakteristik Banjir Sungai Bengawan Solo Ketua Rp. 10.000.000,- Departemen Teknik Sipil dan Lingkungan FT UGM 2017 Penurunan Hidrograf Satuan DAS Tak Terukur Metode Geomorphological Instantaneous Unit Hydrograph di Daerah Tangkapan Air Waduk Wonogiri Ketua Upaya mandiri 2016 Pengembangan Model Optimasi Stokastik Untuk Peningkatan Layanan Air Waduk Wonogiri Ketua Rp. 10.000.000,-

Departemen Teknik Sipil dan Lingkungan FT UGM 2014 Community-based Integrated and Sustainable Disaster Risk Management at Mt. Merapi Area (Hibah KLN tahun ke-1) Anggota Rp. 165.000.000,- Ditjen Pendidikan Tinggi, Kemedikbud 2015 Kajian Karakteristik Spasial Hujan Ekstrim di Wilayah Lereng Selatan Gunung Merapi Ketua Rp. 10.000.000,- Departemen Teknik Sipil dan Lingkungan FT UGM 2015 Community-based Integrated and Sustainable Disaster Risk Management at Mt. Merapi Area (Hibah KLN tahun ke-2) Anggota Rp. 165.000.000,- Ditjen Pendidikan Tinggi, Kemedikbud 2018 Kajian Karakteristik Hujan Durasi Pendek Wilayah Lereng Gunung Merapi Berbasis Data Hujan Radar (Hibah PDUPT tahun ke-1) Ketua Rp. 65.000.000,- Ditjen Penguatan Riset dan Pengembangan, Kemenristek Dikti

III. PENGALAMAN PENULISAN ARTIKEL ILMIAH DALAM JURNAL (tidak termasuk makalah seminar/proceedings, artikel di surat kabar)

No Tahun Judul Artikel Nama Jurnal Volume/ Nomor 2019 Improving Spatial Rainfall Estimates at Mt. Merapi Area Using Radar-Rain Gauge Conditional Merging (3rd author) Journal of Disaster Research Vol. 14 No. 1/ pp. 69-79 2018 Unit Hydrograph Modeling using Geomorphological Instantaneous Unit Hydrograph (GIUH) Method (2nd author) Journal of the Civil Engineering Forum Vo. 4 No.3 (September 2018) 2018 Impact of Sedimentation Counter Measure on the Performance of Flood Control: A Case Study of Wonogiri Reservoir (1st author) International Journal of Applied Mechanics and Materials Vol. 881/ pp. 78-85 2018 Heavy Rainfall Characteristics at South-West of Mt.
International Journal of GEOMATE Vol. 14, Issue, 45, pp. 184-191

Merapi-Yogyakarta and Central Java Provinces, Indonesia (3rd author) 2017 Mini Polders as Alternative Flood Management in The Lower Bengawan Solo River, Indonesia (3rd author) Journal of Irrigation and Drainage, Published online in Wiley Online Library https://doi.org/10.1002/ird.2198.
/2017 2016 Prediction of Bedog and Gajahwong River Discharges Using Arima Model as a Basis to Determine Planting Pattern (3rd author) Journal AGRITECH Vol. 36 No. 4

V. PENGALAMAN MENULIS BUKU

No.
Tahun Judul Buku Jumlah Halaman Penerbit - - - - -

IV. PEROLEHAN HKI

No.
Tahun Judul/Tema HKI Status Aplikasi HKI - - - -

Semua data yang saya isikan dan tercantum dalam biodata ini adalah benar dan dapat dipertanggungjawabkan secara hukum. Apabila di kemudian hari ternyata dijumpai ketidak-sesuaian dengan kenyataan, saya sanggup menerima risikonya.

Demikian biodata ini saya buat dengan sebenarnya untuk memenuhi salah satu persyaratan dalam pengajuan PROGRAM HILIRISASI (PROTOTIPING) HASIL PENELITIAN FAKULTAS TEKNIK UGM TAHUN 2019.

Yogyakarta, 12 April 2019 Pengusul,

(Rachmad Jayadi, M.Eng., Ph.D.)

Lampiran
BIODATA PENGUSUL PROGRAM HILIRISASI (PROTOTIPING) HASIL PENELITIAN FAKULTAS TEKNIK UGM TAHUN 2019 I. IDENTITAS DIRI 1.1 Nama Lengkap (dengan gelar) Istiarto, M.Eng., Ph.D. L/P 1.2 Jabatan Fungsional Lektor Kepala 1.3 NIP/NIDN 196202111988031000/0011026206 1.4 Tempat dan Tanggal Lahir Yogyakarta, 11 Februari 1962 1.5 Alamat Rumah Lempongsari NG I/123 Sariharjo Ngaglik Sleman Yogyakarta 55581 1.6 Nomor Telepon/Faks 0274-881720 1.7 Nomor HP 08122734650 1.8 Alamat Kantor Departemen Teknik Sipil dan Lingkungan, Fakultas Teknik UGM, Jl. Grafika 2, Yogyakarta 55281 1.9 Nomor Telepon/Faks 0274-545675/0274-545676 1.10 Alamat e-mail istiarto@ugm.ac.id

II. PENGALAMAN PENELITIAN (bukan skripsi, tesis, maupun disertasi)

No Tahun Judul Penelitian Posisi (Ketua/Anggota) Nominal dan Sumber Dana 2012 Pengembangan Model Hidrologi-Hidraulika Untuk Mendukung Mitigasi Bencana Banjir Wilayah Sungai Bengawan Solo Hulu (Hibah Stranas tahun ke-1) Anggota Rp.
85.000.000,- Ditjen Pendidikan Tinggi, Kemedikbud 2013 Pengembangan Model Hidrologi-Hidraulika Untuk Mendukung Mitigasi Bencana Banjir Wilayah Sungai Bengawan Solo Hulu (Hibah Stranas tahun ke-2) Anggota Rp.
100.000.000,- Ditjen Pendidikan Tinggi, Kemedikbud

III. PENGALAMAN PENULISAN ARTIKEL ILMIAH DALAM JURNAL (tidak termasuk makalah seminar/proceedings, artikel di surat kabar)

No Tahun Judul Artikel Nama Jurnal Volume/ Nomor 2017 Kuswandi, Radianta Triatmadja, Istiarto, 2017, Simulation of scouring around a vertical cylinder due to tsunami, Science of Tsunami Hazards 36(2):59-69 (3rd author)

2018 Impact of Sedimentation Counter Measure on the Performance of Flood Control: A International Journal of Applied Vol. 881/ pp. 78-85

Case Study of Wonogiri Reservoir (2nd author) Mechanics and Materials

V. PENGALAMAN MENULIS BUKU

No.
Tahun Judul Buku Jumlah Halaman Penerbit - - - - -

IV. PEROLEHAN HKI

No.
Tahun Judul/Tema HKI Status Aplikasi HKI - - - -

Semua data yang saya isikan dan tercantum dalam biodata ini adalah benar dan dapat dipertanggungjawabkan secara hukum. Apabila di kemudian hari ternyata dijumpai ketidak-sesuaian dengan kenyataan, saya sanggup menerima risikonya.

Demikian biodata ini saya buat dengan sebenarnya untuk memenuhi salah satu persyaratan dalam pengajuan PROGRAM HILIRISASI (PROTOTIPING) HASIL PENELITIAN FAKULTAS TEKNIK UGM TAHUN 2019.

Yogyakarta 12 April 2019 Pengusul,

(Istiarto, M.Eng., Ph.D.)

Lampiran
Tampilan produk yang diusulkan

Tampilan awal perangkat lunak model Hidrologi-Hidraulika

Tampilan peta dan menu input data

Contoh tampilan tabel dan grafik hasil hitungan hidrograf inflow

Contoh tampilan input data untuk operasi pintu spillway

Lampiran
Poster produk yang dihasilkan
