# Penilaian Kelayakan yang Adil dan Dataset Pelengkap — Tesis S4 (`YOLO26-seg + VG-SA-Gate`)

*Disusun 7 Desember 2026. Penilaian ini memakai artefak pra-penelitian yang sudah ada di [`02_HASIL_PENELITIAN_FINAL`](../02_HASIL_PENELITIAN_FINAL/); tidak ada pelatihan maupun inferensi ulang. Analisis statistik tambahan dihitung dari skor per foto yang sudah tersimpan.*

## 1. Keputusan

**Layak dilanjutkan dengan syarat.** Pra-penelitian membuktikan bahwa *pipeline* berjalan dan bahwa gerbang tidak merusak kinerja RGB, tetapi **hipotesis inti (H1: RGB-D + gerbang lebih baik dari RGB-only pada bayangan dan basah) belum terbukti dan juga belum terbantah**. Penyebab utamanya adalah data, bukan arsitektur: PothRGBD hampir tidak memuat kondisi sasaran, dan kondisi yang menjadi motivasi gerbang (zero-depth pada lubang tergenang) hampir tidak muncul. Tidak ada dataset publik RGB-D berlabel mask untuk lubang basah/tergenang, sehingga **pengambilan data primer D435i adalah syarat utama, sekaligus kontribusi tesis**.

## 2. Prinsip penilaian

1. **"Belum terbukti" dibedakan dari "terbantah".** Hasil nol pada data yang tidak memuat kondisi sasaran tidak menyangkal hipotesis.
2. **Semua metrik dilaporkan**, termasuk yang tidak menguntungkan model usulan.
3. **Perbandingan berpasangan per foto** dengan CI 95% bootstrap, jumlah menang/kalah, dan arah selisih per sesi akuisisi (sesi = jeda >10 menit; split uji memiliki 6 sesi).
4. **Keterbatasan diakui:** satu seed pelatihan; foto berurutan tidak independen sehingga CI per foto bersifat optimis (ketidakpastian sebenarnya lebih besar); tidak ada koreksi perbandingan berganda kecuali disebut.

## 3. Bukti dari pra-penelitian

### 3.1 Pilot 30 epoch: M4 vs M0 (RGB-only) vs M1 (*early fusion*)

Sumber: [`metrics/penilaian_adil/statistik_berpasangan.json`](../02_HASIL_PENELITIAN_FINAL/metrics/penilaian_adil/statistik_berpasangan.json). Selisih dalam poin persentase (pp); CI 95% bootstrap per foto (10.000 iterasi).

| Perbandingan | Subset | n | ΔIoU [CI 95%] | ΔRecall piksel [CI 95%] | Sesi naik/turun (recall) |
|---|---|---:|---|---|:---:|
| M4 − M0 | Seluruh test | 147 | +0,25 [−1,08; +1,60] | +0,48 [−0,81; +2,04] | **6/0** |
| M4 − M0 | Kering-terang | 73 | +1,26 [−1,06; +3,58] | +1,67 [−0,48; +4,64] | 4/1 |
| M4 − M0 | Basah | 20 | −0,20 [−3,95; +2,63] | −1,83 [−6,31; +1,18] | 1/1 |
| M4 − M0 | Tidak pasti | 50 | −1,18 [−2,58; +0,06] | −0,33 [−1,52; +0,69] | 3/2 |
| M4 − M1 | Seluruh test | 147 | +0,85 [−0,45; +2,17] | +1,47 [−0,00; +3,34] | **6/0** |
| M4 − M1 | Kering-terang | 73 | +1,62 [−0,69; +3,99] | **+2,99 [+0,44; +6,51]** | 5/0 |
| M4 − M1 | Basah | 20 | +0,24 [−3,21; +3,15] | −0,19 [−3,87; +2,90] | 1/1 |
| M1 − M0 | Seluruh test | 147 | −0,60 [−2,16; +0,91] | −0,99 [−2,88; +0,86] | 2/4 |

Bayangan tajam (n = 3, satu sesi) dan kombinasi (n = 1) **tidak dapat dianalisis secara statistik**.

**Yang mendukung penelitian:**
- **Gerbang tidak merusak RGB.** Selisih M4 − M0 berpusat di sekitar nol pada semua subset; rata-rata recall naik pada keenam sesi. Desain residual gerbang bekerja sesuai tujuan.
- **Gerbang lebih baik daripada fusi naif.** M4 mengungguli *early fusion* (M1) pada recall secara konsisten di 6/6 sesi. Pada kering-terang, CI recall M4 − M1 tidak memuat nol (p = 0,025, belum dikoreksi; tidak signifikan setelah koreksi Bonferroni untuk 12 perbandingan). Ini dukungan awal untuk H2.
- **Replikasi Davoh et al. (2026):** fusi naif (M1) cenderung di bawah RGB-only, sesuai rujukan pemicu.
- Keuntungan M4 terbesar justru pada **kering-terang** (+1,26 pp IoU), yaitu saat depth valid. Arah ini konsisten dengan ide *validity gating*, walaupun belum signifikan.

**Yang belum mendukung:**
- **H1 belum terbukti:** semua CI M4 − M0 memuat nol. Pada margin non-inferioritas −1 pp, recall seluruh test lolos, tetapi IoU belum (batas bawah −1,08 pp).
- **Mekanisme *validity mask* belum teruji:** korelasi Spearman antara fraksi zero-depth dan ΔIoU M4 − M0 hanya ρ = −0,04 (frame) dan ρ = +0,06 (di dalam lubang). Median piksel depth tidak valid di dalam lubang adalah 0%; hanya 21/147 foto memiliki ≥5% depth tidak valid di area lubang. Gerbang hampir tidak pernah diuji pada kondisi yang menjadi alasan keberadaannya.

### 3.2 Model utama 100 epoch: M4_v2 vs M0_v2

Skor per foto model v2 tidak tersimpan, jadi hanya agregat yang dapat dinilai ([`m4_v2_tuning_e100.json`](../02_HASIL_PENELITIAN_FINAL/metrics/m4_v2_tuning_e100.json)):

| Metrik | M0_v2 | M4_v2 | Selisih |
|---|---:|---:|---:|
| Mask mAP50-95 | 65,46 | 65,78 | +0,32 |
| Box mAP50-95 | 62,68 | 64,69 | **+2,01** |
| Mask mAP50 | 96,41 | 94,85 | −1,57 |
| Pixel IoU | 82,78 | 82,69 | −0,09 |
| Pixel recall | 92,68 | 92,69 | +0,01 |
| FPS (RTX 2060 SUPER) | 32,5 | 26,5 | −6,0 |

Wilcoxon satu sisi: p = 0,149 (IoU), p = 0,657 (recall). Pada uji korupsi depth 30–90%, IoU M4_v2 tetap 82,82%, sedangkan M4 lama turun 1,63 pp. **Ini bermakna ganda:** positif karena model aman saat depth rusak, tetapi juga menunjukkan kontribusi depth pada data bersih kecil dan belum terukur positif.

### 3.3 Daya uji

Simpangan baku selisih IoU berpasangan sekitar 8 pp. Dengan asumsi foto independen, α = 0,05 dan daya 80%:

| Subset | n sekarang | Efek terkecil yang dapat dideteksi | n untuk Δ = 2 pp | n untuk Δ = 3 pp |
|---|---:|---:|---:|---:|
| Seluruh test | 147 | 1,9 pp | 135 | 60 |
| Basah | 20 | **4,8 pp** | 118 | 53 |
| Kering-terang | 73 | 3,3 pp | 204 | 91 |

Konsekuensinya: (1) dengan 20 foto basah, hanya efek ≥4,8 pp yang dapat terdeteksi, sehingga hasil nol saat ini **tidak informatif**; (2) perbedaan antarvarian ablasi (1–2 pp, satu seed) berada dalam derau, sehingga **H3 belum dapat disimpulkan**; (3) karena foto berurutan tidak independen, jumlah nyata yang dibutuhkan lebih besar dari tabel.

## 4. Kartu penilaian

Skala 1 (lemah) sampai 5 (kuat).

| Aspek | Skor | Alasan |
|---|:---:|---|
| Relevansi dan celah penelitian | 4 | Celah nyata dan terverifikasi (Davoh et al. 2026; belum ada SA-Gate berpanduan validitas pada YOLO26-seg). Kebaruan bersifat adaptasi, bukan modul baru. |
| Landasan pustaka | 4 | 18 DOI terdaftar. Perlu koreksi sitasi Pothole-600 (bagian 7); rujukan pemicu adalah *preprint*. |
| Implementasi dan reproduksibilitas | 5 | Kode, checkpoint, audit pasangan, hash, 10 varian ablasi, dan evaluasi per kondisi sudah tersedia. |
| Bukti awal H1 (vs RGB-only) | 2 | Tidak merugikan, tetapi belum ada keuntungan yang dapat dibedakan dari derau. |
| Bukti awal H2 (vs fusi lain) | 3 | Recall lebih tinggi dari *early fusion* di 6/6 sesi; *cross-attention* belum diuji. |
| Bukti awal H3 (ablasi) | 2 | Satu seed; selisih di bawah efek terkecil yang dapat dideteksi. |
| Bukti awal H4 (efisiensi) | 4 | +0,62 M parameter, 26,5 FPS terukur; GFLOPs, Jetson, dan *cross-attention* belum diukur. |
| Kecukupan data untuk kondisi sasaran | 1 | Bayangan 3, basah 20 (2 sesi), kombinasi 1, negatif 0; tidak ada pengganti publik RGB-D (bagian 5). |
| Keadilan protokol pembanding | 3 | Split dan label identik, tetapi jadwal latih M0_v2 ≠ M4_v2, dan test dipakai selama tuning e80–e80d. |

**Kesimpulan:** kekuatan terbesar ada pada rekayasa dan kejujuran audit; kelemahan terbesar ada pada data kondisi sasaran. Keduanya dapat diperbaiki dalam masa tesis bila data primer dikumpulkan.

## 5. Dataset yang kurang dan kandidat pengisinya

### 5.1 Peta celah

| Kode | Celah | Kebutuhan | Ada di publik? |
|---|---|---|---|
| G1 | RGB-D/stereo pothole berlabel mask selain PothRGBD | Uji eksternal modalitas depth | **Sebagian** (stereo disparitas, bukan depth metrik uint16) |
| G2 | Lubang basah/tergenang | Uji H1 kondisi basah | **RGB + bbox saja**; tidak ada RGB-D/stereo berlabel mask |
| G3 | Bayangan tajam dan *hard negative* tanpa lubang | Uji H1 bayangan + false positive | **Tidak ada** label bayangan eksplisit; hanya frame negatif umum |
| G4 | Label kondisi permukaan (kering/basah) dan frame negatif | Kontrol dan analisis kondisi | Ada, tetapi tingkat citra/patch tanpa label lubang |
| G5 | RGB pothole skala besar dan data Indonesia | Pra-latih dan generalisasi | Ada dan cukup |

### 5.2 Kandidat prioritas

Semua tautan dan lisensi diperiksa pada 7 Desember 2026 melalui halaman resmi, API Mendeley/Zenodo, atau Crossref.

| # | Dataset | Celah | Modalitas dan label | Ukuran | Lisensi | Peran dalam tesis |
|---|---|---|---|---|---|---|
| 1 | [Pothole-600](https://sites.google.com/view/pothole-600/dataset) (Fan et al., ECCV-W 2020, [doi](https://doi.org/10.1007/978-3-030-66823-5_17)) | G1 | ZED stereo; RGB + disparitas tertransformasi; mask piksel | 600 (240/180/180) | Tidak dinyatakan | Uji eksternal fusi RGB-disparitas; sudah direncanakan di proposal tetapi belum diunduh |
| 2 | [Stereo pothole datasets](https://github.com/ruirangerfan/stereo_pothole_datasets) (Fan et al., IEEE TIP 2020, [doi](https://doi.org/10.1109/TIP.2019.2933750)) | G1 | Stereo RGB, disparitas `.mat`, *point cloud*, mask | 67 frame | MIT | Uji kualitatif/kecil dengan geometri nyata |
| 3 | [Water-filled and dry potholes](https://data.mendeley.com/datasets/tp95cdvgm8) (Dib et al., Data in Brief 2023, [doi](https://doi.org/10.1016/j.dib.2023.109206)) | G2 | RGB ponsel; bbox VOC/YOLO | 713 citra, ±1.152 lubang | CC BY 4.0 | Satu-satunya set lubang tergenang; uji RGB basah (mask dapat dibuat dengan bantuan SAM lalu diverifikasi) |
| 4 | [HRP4K](https://zenodo.org/records/17522874) (Zenodo 2025) | G3, G4 | RGB 4K; bbox | 6.003 citra, **2.000 negatif** | CC BY 4.0 | Ukur false positive per frame negatif; periksa manual frame berbayang |
| 5 | [PDD2026](https://data.mendeley.com/datasets/fgtjn9kjkd) (Mulyanto et al., Lampung) | G5, G3 | RGB; poligon YOLO-seg 5 kelas (termasuk *Patching*) | 6.332 citra | CC BY-NC 3.0 | Data Indonesia siap pakai; kelas *Patching* = pengecoh alami. Data diambil dengan RealSense D455, tetapi depth tidak dirilis — **layak diminta ke penulis** |
| 6 | [Pothole Mix / SHREC 2022](https://data.mendeley.com/datasets/kfth5g2xk3) ([doi](https://doi.org/10.1016/j.cag.2022.07.018)) | G1 sebagian, G5 | 4.340 pasang RGB-mask + 797 klip RGB-D OAK-D | 3,56 GB | CC BY-NC 3.0 (sub-dataset berlisensi sendiri) | Pra-latih RGB. Mask klip RGB-D dibuat dari disparitas (sirkular untuk cabang depth) dan video mp4 bersifat *lossy* |
| 7 | [Cracks and Potholes in Road Images](https://data.mendeley.com/datasets/t576ydh9v8) (Passos et al.) | G5 | RGB; mask lubang, retak, lajur | 2.235 citra | CC BY 4.0 | Uji generalisasi RGB lintas negara |
| 8 | [UDTIRI](https://www.kaggle.com/datasets/jiahangli617/udtiri) (IEEE T-ITS 2024, [doi](https://doi.org/10.1109/TITS.2024.3351209)) | G5 | RGB; mask instance COCO | 1.000 citra | Belum terverifikasi | Variasi iluminasi; label test via server |
| 9 | [Pothole Videos](https://data.mendeley.com/datasets/5bwfg4v4cd) (Ihsan et al., Kalimantan Selatan) | G5 | Klip RGB tampak atas; mask | 619 klip × 48 frame | CC BY 4.0 | Domain Indonesia; ambil subsampel karena frame berkorelasi |
| 10 | [IROSCD](https://data.mendeley.com/datasets/ftcrvjz92c) (Indonesia, 2026) | G4 | RGB; label citra Normal/Damaged/Bumpy/Wet | ±2.600 | CC BY 4.0 | Frame jalan basah dan normal Indonesia sebagai negatif/kontrol |
| 11 | [RoadSaW](https://viscoda.com/index.php/en/downloads-en/roadsaw-dataset) (Cordes et al., CVPRW 2022) | G4 | Patch tampak atas; kebasahan terukur sensor MARWIS | 12 kategori | CC BY-NC-SA 4.0 | Rujukan objektif tingkat kebasahan |
| 12 | [MWPD](https://data.mendeley.com/datasets/d4n32gbmk4) | G2, G3 | RGB; bbox hujan/senja/malam | 3.090 (±731 sumber unik) | Konflik (CC BY 4.0 vs "Private") | Hanya setelah deduplikasi; duplikasi augmentasi berisiko bocor |

### 5.3 Tidak disarankan

| Dataset | Alasan |
|---|---|
| PotholeDepth RGB-D (Zenodo 15773442) | Depth "stereo atau sintetis" tanpa makalah dan tanpa mask; asal-usul tidak jelas |
| Puddle-1000 | Tautan unduhan mati; objeknya genangan, bukan lubang |
| RSRD | Depth metrik, tetapi tanpa mask lubang pada citra dan hanya hari cerah |
| Pothole440 | "Depth" berupa peta cekungan pemindai 3D 8-bit, bukan depth kamera |
| RDD2022 | Hanya bbox dan **tidak memiliki subset Indonesia** |
| DrivingStereo (subset hujan) | Nilai nol berasal dari sparsitas LiDAR, bukan efek air pada sensor stereo aktif |

## 6. Celah yang tidak dapat diisi data publik → spesifikasi data primer D435i

Tidak ditemukan dataset publik RGB-D berlabel mask untuk lubang **basah/tergenang**, **bayangan tajam**, atau **bayangan tanpa lubang**. Spesifikasi minimum yang diturunkan dari bagian 3.3:

| Strata | Minimum foto berlabel | Catatan |
|---|---:|---|
| Kering-terang (kontrol) | ≥120 | Kontrol non-inferioritas |
| Bayangan tajam | ≥120 | Bayangan objek luar melintasi lubang |
| Basah/genangan | ≥120 | Termasuk lubang berisi air (target zero-depth) |
| Bayangan + basah | ≥60 | Strata eksploratif |
| Negatif: bayangan/noda/tambalan/manhole tanpa lubang | ≥140 | Presisi ±5 pp untuk tingkat false positive ±10% |

- Ambil dari **≥30 lubang berbeda** pada beberapa ruas dan sesi; 120 frame dari 5 lubang tidak setara 120 sampel independen.
- Simpan **depth mentah uint16 (mm)** yang sudah di-*align* ke stream warna (`rs.align`), intrinsik dan ekstrinsik kamera, status *IR emitter*, waktu, cuaca, dan ID ruas. Jalankan `verify_alignment_rgbd.py` pada studi pilot **sebelum** pelabelan: depth mentah PothRGBD terbukti tidak sejajar (bagian 6a).
- Gunakan selisih terhadap bidang jalan, bukan depth absolut. Pada PothRGBD, pengurangan bidang dan registrasi jauh lebih berpengaruh daripada resolusi 16-bit vs 1 mm/level (bagian 6a).
- Label kondisi oleh **dua penilai** yang tidak melihat prediksi; laporkan Cohen's κ.
- Ukur fraksi zero-depth di dalam lubang basah pada **studi pilot** sebelum pengambilan penuh. Bila zero-depth jarang, fokus gerbang perlu digeser ke penekanan false positive bayangan.

## 6a. Perbaikan input depth (sudah dilakukan)

Dilaksanakan 7 Desember 2026 pada 977 frame PothRGBD. **Belum ada model yang dilatih ulang**; angka di bawah mengukur kualitas input, bukan kinerja segmentasi.

### Yang diubah

1. **Registrasi depth → RGB.** Model affine (translasi + skala + geser) diestimasi **tanpa label** dari split train (684 frame) dengan korelasi gradien RGB vs gradien depth pada 16 petak, lalu diterapkan ke depth mentah uint16 (*nearest-neighbour*) sebelum encoding. Parameter: [`registration_affine.json`](../02_HASIL_PENELITIAN_FINAL/metrics/alignment_rgbd/sebelum_registrasi/registration_affine.json).
2. **Encoding baru `plane_residual_u8`.** Bidang jalan dipasang per frame secara robust (IRLS Tukey pada 1/Z, tanpa label). Kanal ke-4 = Z − Z<sub>bidang</sub>, rentang −64…+190 mm, **1 mm/level**, 0 = tidak valid ([`depth_plane.py`](../02_HASIL_PENELITIAN_FINAL/src/depth_plane.py)). Dataset: `pothrgbd_rgbd_plane/` (split, ID, dan label identik).
3. **Model.** `DualBranchYOLO26Seg(depth_encoding=...)` memetakan kode baru ke skala lama dalam milimeter, sehingga ambang validitas, residual, dan gradien tetap bermakna fisik. Checkpoint lama otomatis `abs_u8`; IoU-nya identik dengan hasil tersimpan pada uji.
4. **Pelatihan/evaluasi.** `pothrgbd_rgbd_plane` menjadi **default** di `run_tuning_m4v2.py` dan `run_ablation_s4.py` (run dan metrik berakhiran `_plane`; `--depth-encoding abs_u8` untuk data lama). Evaluasi memilih dataset sesuai encoding yang tersimpan di tiap checkpoint.

Penyimpanan 16-bit tidak dipilih karena loader, augmentasi, dan normalisasi Ultralytics mengasumsikan uint8 (/255). Selisih bidang jalan 1 mm/level sudah di bawah derau D415 (σ jalan median 9,2 mm) dan tetap kompatibel tanpa mengubah Ultralytics.

### Kesejajaran RGB-depth

| Ukuran | Sebelum registrasi | Sesudah registrasi |
|---|---:|---:|
| Pergeseran global, metode scene (dx, dy) | (−11,9; +12,1) px | **(−0,1; −0,1) px** |
| Galat antarpetak RMS / maksimum | 17,2 / 23,3 px | **1,3 / 2,1 px** |
| Split test (tidak dipakai mengestimasi registrasi) | (−13,8; +12,8) px | (−1,6; +0,4) px |
| Metode area lubang (berbasis anotasi, pembanding) | (−11,5; +7,8) px | (−1,9; −3,2) px |
| Korelasi gradien pada pergeseran nol | 0,071 | 0,131 |

Pergeseran berubah halus di seluruh citra: dx dari 0…−5 px di petak kiri hingga −17…−18 px di petak kanan, dy dari +16…+20 px di atas hingga +5…+6 px di bawah. Pola ini konsisten di train/val/test dan kedua tanggal, serta sesuai dengan depth D415 yang **tidak di-*align*** ke kamera warna (beda FOV + paralaks). Visual: [sebelum](../02_HASIL_PENELITIAN_FINAL/metrics/alignment_rgbd/sebelum_registrasi/overlay_test.jpg) dan [sesudah](../02_HASIL_PENELITIAN_FINAL/metrics/alignment_rgbd/sesudah_registrasi/overlay_test.jpg) (hijau = poligon lubang, magenta = selisih depth >15 mm).

### Kualitas sinyal depth

AUC = peluang piksel di dalam lubang lebih dalam daripada piksel cincin jalan di sekitarnya (0,5 = tidak terpisah; 1,0 = sempurna). Median per frame dari [`plane_meta.json`](../../04_data/pothrgbd_rgbd_plane/plane_meta.json):

| Input | Semua (977) | Test (147) |
|---|---:|---:|
| Depth absolut uint8 lama (input M1–M4_v2) | 0,594 | 0,617 |
| Selisih bidang jalan, belum diregistrasi | 0,892 | 0,894 |
| Selisih bidang + registrasi, dikuantisasi 11 mm | 0,904 | — |
| **Selisih bidang + registrasi, 1 mm (input baru)** | **0,927** | **0,923** |

- **Pengurangan bidang jalan** memberi lonjakan terbesar (+0,28); depth absolut hampir tidak memisahkan lubang dari jalan karena kemiringan perspektif mendominasi.
- **Registrasi** menambah +0,030 dan memperbaiki 81,6% frame (82,3% pada test). Karena registrasi diestimasi tanpa label, kenaikan AUC berbasis label ini adalah konfirmasi independen.
- **Resolusi 1 mm vs 11 mm** hanya menambah +0,012; median kedalaman lubang 21,6 mm (hanya ~2 level pada encoding lama).
- Pemasangan bidang tidak pernah gagal; median 92,8% piksel mengikuti bidang. Nilai terpotong di luar −64…+190 mm dapat diabaikan (persentil 95: 2,1% di bawah, 0% di atas).
- **Foto basah tetap memiliki cekungan depth:** pada test, median selisih di dalam lubang 28,5 mm (basah) vs 17,0 mm (kering-terang), 98,3% piksel valid, AUC 0,88 vs 0,94. Satu contoh lubang berisi air (`20250305_111602`) tidak menunjukkan cekungan.

### Implikasi untuk penilaian

Semua model RGB-D pra-penelitian menerima depth yang meleset hingga ~2–3 sel fitur P3 dan dalam bentuk absolut yang hampir tidak memisahkan lubang. M4_v2 sudah menghitung residual lokal di `DepthEncoderV2`, tetapi tetap terkena salah registrasi. Ini **memperkuat kesimpulan bahwa H1 belum diuji secara adil**, bukan terbantah. Langkah berikutnya adalah melatih ulang M4_v2 dan ablasi RGB-D (termasuk M1) dengan input baru melalui README langkah 8–9, lalu menambah kontrol "depth konstan".

**Keterbatasan:**
- Affine hanya pendekatan karena paralaks sebenarnya bergantung jarak; sisa galat 1,3 px RMS (<¼ sel P3).
- Korelasi gradien lemah per frame dan hanya andal secara agregat, sehingga tidak ada koreksi per frame.
- Metode area berbasis anotasi masih menunjukkan sisa 2–3 px. Presisinya terbatas karena lubang berbentuk mangkuk landai dan poligon mencakup bibir lubang.

## 7. Protokol evaluasi yang adil ke depan

1. **Kunci set uji data primer sebelum tuning.** Semua pemilihan *hyperparameter* hanya berdasarkan validasi.
2. **Jadwal latih identik** untuk semua model (augmentasi bayangan, *freeze*, *learning rate*, epoch).
3. **Tambah kontrol "M4 dengan depth konstan"** agar efek kapasitas arsitektur terpisah dari informasi depth.
4. **≥3 seed**; laporkan rata-rata ± simpangan baku dan uji berpasangan dengan bootstrap per lubang/ruas (≥10 klaster); koreksi Holm untuk perbandingan berganda.
5. **Tetapkan metrik primer per hipotesis sebelum eksperimen:** H1 → IoU dan recall piksel pada basah dan bayangan; false positive per frame negatif untuk bayangan; non-inferioritas −1 pp pada kering-terang.
6. **Uji degradasi wajar:** jalankan M4 dengan seluruh depth tidak valid (M = 0) pada dataset RGB eksternal (no. 3, 4, 7); hasilnya harus setara M0.
7. **Uji eksternal** pada Pothole-600 setelah konversi disparitas, dengan catatan pergeseran domain ZED → RealSense.
8. Laporkan **semua** metrik (mask mAP50 dan mAP50-95, IoU, Dice, recall, BF1, FP/frame), bukan hanya yang menguntungkan.

## 8. Koreksi rujukan

- **Pothole-600** adalah Fan, Wang, Bocus & Liu, *We Learn Better Road Pothole Detection: From Attention Aggregation to Adversarial Domain Adaptation*, ECCV 2020 Workshops, LNCS, doi [10.1007/978-3-030-66823-5_17](https://doi.org/10.1007/978-3-030-66823-5_17). Proposal saat ini menyebutnya "IEEE TIP 2021".
- Fan et al., IEEE TIP 2021 (doi 10.1109/TIP.2021.3112316) tetap sah sebagai rujukan GAL, tetapi menggunakan dataset stereo dari Fan et al., IEEE TIP 2020 (doi [10.1109/TIP.2019.2933750](https://doi.org/10.1109/TIP.2019.2933750)), bukan Pothole-600.

## 9. Reproduksi

```bash
python 02_HASIL_PENELITIAN_FINAL/src/analisis_penilaian_adil.py
```

Skrip membaca `metrics/m4_target/per_image.csv` dan `pairs.csv`, lalu menulis `metrics/penilaian_adil/statistik_berpasangan.json`. Hanya membutuhkan NumPy.

Perbaikan input depth (bagian 6a) direproduksi dengan langkah 6–8 di [README](../README.md); membutuhkan NumPy dan OpenCV, sedangkan pelatihan membutuhkan PyTorch dan Ultralytics 8.4.215.
