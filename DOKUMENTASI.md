# Dokumentasi FundusCrop

FundusCrop menyiapkan **data latih** dari ekspor gambar mata rumah sakit:
- **CFP (colour fundus photo):** crop persegi berpusat di bidang fundus;
- **OCT:** potongan B-scan (makula dan papil) yang bersih dari peta, teks, dan tombol viewer, grayscale seperti dataset OCTID.

Semua proses berjalan **lokal di komputer ini** dengan aturan pengolahan citra (OpenCV), tanpa model AI dan tanpa koneksi ke layanan luar.

Daftar isi:
1. [Posisi dalam alur proyek](#1-posisi-dalam-alur-proyek)
2. [Cara menjalankan](#2-cara-menjalankan)
3. [Struktur output](#3-struktur-output)
4. [Cara kerja CFP](#4-cara-kerja-cfp)
5. [Cara kerja OCT](#5-cara-kerja-oct)
6. [Rekonsiliasi](#6-rekonsiliasi)
7. [Privasi dan tata kelola data](#7-privasi-dan-tata-kelola-data)
8. [Struktur kode dan perawatan](#8-struktur-kode-dan-perawatan)
9. [Batasan yang diketahui](#9-batasan-yang-diketahui)
10. [Kenapa aturan OpenCV, bukan model](#10-kenapa-aturan-opencv-bukan-model)

---

## 1. Posisi dalam alur proyek

```
Ekspor RS (jpg + JSON DICOM)          ← diunduh dari Google Drive organisasi
        │
        ▼
FundusCrop (lokal, OpenCV)            ← dokumen ini
   crop CFP  /  crop B-scan OCT
   → crop\  +  perlu_dicek\  +  rekonsiliasi.html
        │
        ▼  review perlu_dicek\ (manusia)
        │
RETFound fine-tuned (APTOS untuk CFP, OCTID untuk OCT)
   → label kelas per crop + skor keyakinan
        │
        ▼  (disarankan) pseudonimisasi nama file, tabel padanan disimpan lokal
        │
Google Drive  →  pelatihan DINOv2
   data latih: label RETFound (skor tinggi)
   data test : sampel yang diverifikasi dokter (AnnotaMed)
```

FundusCrop hanya mengurus langkah crop dan pencatatannya. Klasifikasi dan pelatihan ada di luar proyek ini.

---

## 2. Cara menjalankan

**Instalasi dan langkah menjalankan ada di [README.md](README.md)** (panduan untuk pengguna: cukup mengisi path data CFP dan OCT). Ringkasnya, dari folder `FundusCrop` di PowerShell:

```powershell
$CFP = "<folder data CFP>"
$OCT = "<folder data OCT>"
.venv\Scripts\python -m funduscrop.autocrop  --input $CFP --out output\semua\cfp
.venv\Scripts\python -m funduscrop.oct       --input $OCT --out output\semua\oct
# setelah review perlu_dicek\:
.venv\Scripts\python -m funduscrop.reconcile --input $CFP --out output\semua\cfp
.venv\Scripts\python -m funduscrop.reconcile --input $OCT --out output\semua\oct
```

**Di PyCharm** bisa juga dibuat run config: *Module name* `funduscrop.autocrop` / `funduscrop.oct` / `funduscrop.reconcile`, *Parameters* `--input "<folder data>" --out output\semua\cfp`, *Working directory* folder `FundusCrop`, interpreter `.venv\Scripts\python.exe`. Run config tersimpan di `.idea\` yang tidak ikut ke GitHub, jadi setiap komputer membuatnya sendiri.

**Langkah rutin**
1. Uji dulu dengan `--limit 20 --fresh` ke `output\uji\...`. Kalau hasilnya baik, jalankan untuk semua data.
2. Buka `rekonsiliasi.html` di folder output: lihat gambar yang **tidak tercrop** dan alasannya.
3. Review `perlu_dicek\`:
   - pindahkan yang benar ke `crop\`;
   - kalau nama file memakai `_x_` (mata tidak diketahui), ganti menjadi `_od_` atau `_os_`;
   - hapus yang salah.
4. Jalankan `funduscrop.reconcile` supaya `rekonsiliasi.html` mengikuti hasil review.
5. Data latih = isi folder `crop\`.

**Perilaku saat dijalankan ulang**
- Run yang terhenti di tengah jalan dilanjutkan dari folder yang belum selesai (dicatat di `_program\progress.jsonl`).
- **OCT:** kalau program diperbarui (penamaan atau cara pembersihan berubah), hasil versi lama otomatis dihapus dan diproses ulang. Ini diatur oleh konstanta `VERSION` di `oct.py`.
- **CFP:** untuk mengulang dari awal, tambahkan `--fresh` di Parameters.

**Opsi tambahan** (tulis di Parameters):

| Opsi | CFP | OCT | Arti |
|---|---|---|---|
| `--size 518` | ✓ | ✓ | ubah ukuran hasil menjadi persegi 518×518 (ukuran input DINOv2). OCT diberi bingkai hitam dulu supaya tidak gepeng |
| `--format jpg` | ✓ | ✓ | simpan sebagai JPG (default PNG, tanpa kompresi rugi) |
| `--limit N` | ✓ | ✓ | hanya N folder pertama (uji coba cepat) |
| `--workers N` | ✓ | ✓ | jumlah proses paralel (default: jumlah core − 1) |
| `--fresh` | ✓ | ✓ | hapus hasil sebelumnya dan mulai dari awal |
| `--margin 0.02` | ✓ | | ruang tambahan di sekitar lingkaran, sebagai fraksi radius |
| `--no-mask` | ✓ | | jangan hitamkan area di luar lingkaran |
| `--accept-count-mismatch` | ✓ | | jumlah mata berbeda dari JSON tetap masuk `crop\` kalau tidak ada masalah lain |

Menjalankan tanpa PyCharm:
```bat
.venv\Scripts\python -m funduscrop.autocrop  --input "<folder CFP>" --out output\semua\cfp
.venv\Scripts\python -m funduscrop.oct       --input "<folder OCT>" --out output\semua\oct
.venv\Scripts\python -m funduscrop.reconcile --input "<folder yang sama>" --out output\semua\oct
```

---

## 3. Struktur output

Setiap folder output (CFP maupun OCT) isinya sama:

```
output\semua\oct\
    crop\                 hasil yang baik → data latih
    perlu_dicek\          hasil yang perlu dilihat manusia dulu
    rekonsiliasi.html     gambar sumber yang tidak terambil, dan alasannya
    _program\             catatan program (jangan diubah)
        manifest.csv          satu baris per hasil crop: asal, OD/OS dan aturannya, koordinat, flag
        progress.jsonl        kemajuan run (untuk melanjutkan run yang terhenti)
        summary.json          ringkasan jumlah
        tidak_terpotong.csv   (CFP) / bukan_target.csv (OCT): gambar yang tidak menghasilkan crop
        rekonsiliasi.json     status setiap file sumber (untuk program)
```

Nama folder diatur di satu tempat: `funduscrop/outputs.py`.

**Penamaan file hasil**

| Data | Nama file di `crop\` |
|---|---|
| CFP, satu mata | `<folder>_od.png` / `<folder>_os.png` |
| CFP, satu folder berisi beberapa gambar | `<folder>_1_od.png`, `<folder>_2_os.png`, … |
| OCT makula | `<folder>_od_bscan_h.png` (horizontal), `<folder>_od_bscan_v.png` (vertikal) |
| OCT papil (DISC MAP) | `<folder>_od_disc_bscan_h.png`, `_od_disc_bscan_v.png`, `_od_disc_circle.png` |
| OCT dari layout yang belum dikenal | `<folder>_x_bscan_h.png`, atau `_bscan.png` kalau arahnya tidak jelas |
| Mata tidak diketahui | `_x_` menggantikan `_od_`/`_os_` |

`<folder>` adalah nama folder pemeriksaan di data sumber (UID DICOM).

---

## 4. Cara kerja CFP

Kode: `autocrop.py` (alur) → `propose.py` (satu gambar) → `detect.py` (deteksi) → `crop.py` (potong).

### 4.1 Membaca data
- `dataset.py` mencari semua `.jpg/.jpeg/.png` dan mengelompokkannya per folder.
- Dari file JSON pendamping **hanya dibaca tag `0008103E` (SeriesDescription)**, misalnya `OD`, `OS`, atau `FF ODS`. Dari situ diketahui jumlah mata yang diharapkan: OD/OS = 1, ODS = 2.

### 4.2 Mendeteksi bidang fundus (`detect.py`)
Foto fundus adalah bidang **kemerahan dan bulat**. Langkah deteksinya:
1. **Perkecil gambar** ke sekitar 1024 px supaya cepat. Hasil akhir dikembalikan ke koordinat gambar asli.
2. **Buat masker jaringan kemerahan:** piksel yang merahnya jauh lebih tinggi dari biru. Kertas putih, latar hitam, dan teks abu-abu otomatis tidak ikut.
3. **Ambil gumpalan besar.** Dua bidang yang bersentuhan (format ODS lebar) dipisah di kolom yang kosong.
4. **Cocokkan lingkaran** dengan cara yang tahan terhadap tepi gambar dan garis potong lurus dari kamera, jadi bidang yang terpotong atas-bawah tetap ditemukan pusat dan jari-jarinya.
5. **Uji apakah benar fundus:**
   - cakupan lingkaran ≥ 80% (`MIN_COVERAGE`) dan yang tumpah keluar ≤ 15% (`MAX_SPILL`);
   - tepi lingkaran terlihat (`MIN_ARC_SUPPORT`);
   - isinya didominasi merah (`MIN_RED_DOMINANCE`), sehingga iris atau foto red-free ditolak.
6. **Foto gelap:** kalau tidak ada yang lolos, diulang dengan ambang kecerahan relatif, lalu diberi flag `dark_image`.
7. **Tebak OD/OS dari diskus optik:** titik paling terang di kanan foto berarti OD, di kiri berarti OS.

Semua ambang ada di bagian atas `detect.py`.

### 4.3 Menentukan OD/OS dan tujuan file (`autocrop.py`)
- **2 bidang dalam satu gambar:** kiri = `_od`, kanan = `_os`. Ini mengikuti tata letak cetakan ODS, apa pun isi JSON.
- **1 bidang:** OD/OS dari JSON. Kalau tidak ada, dari tebakan diskus optik.
- **Lebih dari 2 bidang:** diberi nomor `_1`, `_2`, dan masuk `perlu_dicek`.
- Ada flag apa pun → `perlu_dicek\`. Tidak ada flag → `crop\`. Tidak ada bidang fundus → tidak di-crop (masuk rekonsiliasi).

| Flag CFP | Arti |
|---|---|
| `count_mismatch` | jumlah bidang berbeda dari OD/OS/ODS di JSON (misalnya JSON bilang OD, tapi gambar berisi 2 foto; keduanya tetap di-crop) |
| `low_confidence` | lingkaran ditemukan tapi kurang bulat |
| `possible_non_fundus` | banyak area putih (sklera/kertas) atau warna kulit |
| `dark_image` | foto sangat gelap |
| `eye_unknown` | OD/OS tidak bisa ditentukan |

### 4.4 Memotong (`crop.py`)
- Persegi berpusat di lingkaran, dengan sisi = diameter + 2%.
- Bagian yang keluar dari batas foto diisi hitam, supaya bidang tetap di tengah.
- Area di luar lingkaran dihitamkan (radius × 0,985), sehingga teks cetakan dan garis putih kertas hilang.

---

## 5. Cara kerja OCT

Kode: `oct.py`. Data OCT di proyek ini berasal dari **Nidek RS-3000 Advance**. Mesinnya terlihat dari logo "RS-3000 Advance – OCT RetinaScan" dan nomor versi software di laporan; tag Manufacturer di JSON kosong.

### 5.1 Jenis gambar yang dikenali

| Jenis | Ciri | Yang diambil |
|---|---|---|
| Laporan cetak **MACULA MAP X-Y** | halaman putih, pita judul biru, ada B-scan vertikal di kanan peta | `_bscan_h` (panel kiri-bawah) dan `_bscan_v` (panel kanan peta, setelah garis pemisah) |
| Laporan cetak **DISC MAP** (satu mata atau *Both*) | halaman putih, pita judul biru, tanpa B-scan di kanan peta makula | per mata: `_disc_bscan_h`, `_disc_bscan_v`, `_disc_circle` |
| **Tangkapan layar viewer**, tab Macula | UI abu-abu gelap rata | `_bscan_h` (panel bersegitiga cyan) dan `_bscan_v` (panel bersegitiga magenta) |
| Halaman putih **mesin atau layout lain** | tanpa pita judul Nidek | blok abu-abu memanjang berpita retina; selalu masuk `perlu_dicek` |
| ACA LINE, CORNEA LINE (segmen anterior) | – | tidak diambil |

**Istilah:**
- **B-scan** adalah potongan melintang retina sepanjang garis lurus. `_h` mendatar, `_v` tegak.
- **Circle scan** adalah scan melingkar di sekeliling papil yang ditampilkan "dibuka" lurus. Bentuknya mirip B-scan, tapi isinya berbeda; dipakai untuk menilai lapisan serabut saraf (glaukoma).
- Dataset **OCTID** berisi B-scan **makula** horizontal yang melewati fovea, jadi padanannya adalah `_bscan_h`.

### 5.2 Mencari panel
- **Laporan MACULA MAP:**
  - posisi panel tetap (dalam fraksi halaman: `H_PANEL`, `V_PANEL`), lalu tepinya dicari tepat di batas peta berwarna dan margin putih;
  - tepi kiri panel vertikal adalah kolom tepat setelah garis pemisah terang.
- **Laporan DISC MAP:** blok gelap abu-abu dibedakan dari rasio lebar:tinggi-nya:
  - circle scan: 3–5;
  - B-scan horizontal: sekitar 2;
  - B-scan vertikal: sekitar 0,5.
  Pada halaman *Both*, panel di kiri = OD dan di kanan = OS.
- **Tangkapan layar:**
  - patokannya **segitiga penanda**: cyan di pojok kanan-bawah B-scan horizontal, magenta di B-scan vertikal;
  - dari segitiga itu, tepi panel dicari ke luar sampai bertemu latar UI yang rata atau garis bingkai;
  - bingkai hijau tidak bisa dijadikan patokan, karena ia mengikuti panel yang sedang dipilih di viewer (bisa di peta, bisa di B-scan). Cara lama lewat bingkai hijau tetap dipakai sebagai cadangan.
- **Layout lain:** blok abu-abu memanjang berpita retina. Arah scan dibaca dari panah hijau di foto IR (mendatar = `_h`, tegak = `_v`).

### 5.3 Membersihkan panel
- **Crop mengikuti batas panel** di file asli; tidak ada baris yang dipotong.
- **B-scan vertikal diputar 90° searah jarum jam**, supaya vitreous di atas dan retina mendatar.
- **Label dihapus.** Yang dihapus hanya goresan huruf yang tipis (teks "HD (5/5) Regular Retinal Intensity +5"), jadi retina yang masuk ke pojok label tidak ikut terhapus.
- **Tanda berwarna** (segitiga, teks berwarna, ikon) di-inpaint dari sekelilingnya, lalu diberi derau bintik seperti aslinya.
- **Garis kursor oranye** di panel papil hanya dihapus selebar garisnya.
- **Tombol viewer** di tangkapan layar hanya dianggap ada kalau ada garis lurus **dan** ikon berwarna, karena retina yang curam (miopia tinggi) bisa terlihat seperti garis lurus:
  - "Intensity / Full Size" diisi derau seperti vitreous;
  - "Cross / Positive" menutupi retina di tepi kiri, jadi kolom itu dipotong (dicatat di `cut_left`). Hanya kasus ini yang memotong isi panel.
- **Cek akhir:** harus ada pita retina terang (`MIN_RETINA_COLUMNS`). Kalau tidak, flag `no_retina_band`.

### 5.4 OD/OS: gambar jadi patokan, JSON hanya pendukung
- **Laporan cetak:** huruf `L`/`R` di bawah pita judul. Huruf dibedakan dari bentuknya ("R" punya lengkung di kanan-atas, "L" tidak), tanpa OCR, dan header pasien tidak dibaca.
- **DISC MAP *Both*:** kiri = OD, kanan = OS.
- **Tangkapan layar dan layout lain:** hurufnya hanya sekitar 7 px, terlalu kecil untuk dibaca dengan andal, jadi dipakai JSON. Kalau tidak ada JSON, `_x_` dan flag `eye_unknown`.
- Huruf di gambar berbeda dengan JSON → flag `eye_conflict`.

| Flag OCT (→ `perlu_dicek`) | Arti |
|---|---|
| `eye_unknown` | OD/OS tidak bisa ditentukan |
| `eye_conflict` | huruf L/R di gambar berbeda dengan JSON |
| `unknown_layout` | layout belum dikenal; arah scan dan hasil perlu dicek |
| `no_retina_band` | pita retina tidak terdeteksi |

---

## 6. Rekonsiliasi

Kode: `reconcile.py` (perbandingan) dan `report.py` (laporan HTML).

Rekonsiliasi membandingkan **setiap file di folder sumber** dengan hasil di folder output. Ia membaca kondisi file di disk, jadi pemindahan dan penghapusan saat review ikut terhitung. File yang namanya diganti dari `_x_` ke `_od_`/`_os_` tetap dikenali.

| Status | Arti | Di laporan |
|---|---|---|
| tercrop | semua crop-nya ada di `crop\` | angka saja |
| perlu dicek | masih ada crop di `perlu_dicek\` | daftar |
| **tidak tercrop** | diproses, tapi tidak ada yang bisa diambil | **dikelompokkan per alasan, dengan penjelasan** |
| belum diproses | run terhenti atau memakai `--limit` | daftar |
| dibuang saat review | crop dibuat, lalu dihapus saat review | daftar |
| format tidak dibaca | file selain jpg/png/json (misalnya `.dcm`) | daftar |
| folder hanya JSON | tidak ada gambar di folder itu | daftar |

**Dari mana alasannya?** Bukan dari AI yang melihat gambar. Setiap aturan deteksi yang gagal mengembalikan **kode alasan**. Kode itu dicatat di `_program\`, lalu diterjemahkan oleh `report.py` (`REASONS`):

| Kode | Penjelasan |
|---|---|
| `no_fundus_field` | tidak ada bidang fundus bulat: foto mata luar, terlalu gelap, atau bukan CFP |
| `unreadable` | file gambar rusak atau tidak bisa dibuka |
| `report_no_retina_bscan` | laporan Nidek tanpa B-scan retina, misalnya ACA LINE |
| `screen_not_macula_bscan` | tangkapan layar yang bukan tab Macula, misalnya kornea |
| `unknown_layout_no_bscan` | layout tidak dikenal dan tidak ada blok B-scan |
| `report_panel_*` | laporan MACULA MAP, tapi panel B-scan tidak sesuai (tidak ketemu, tepi, ukuran, atau warna) |

**Alasan adalah penjelasan aturan, bukan kebenaran mutlak.** Contoh: "misalnya ACA LINE" hanya contoh; program hanya tahu tidak ada B-scan retina. Daftar "tidak tercrop" tetap perlu dilihat sekilas. Kalau ada yang janggal, itu tanda aturan perlu diperbaiki.

`rekonsiliasi.html` memuat kartu jumlah, pengecekan bahwa total klop dengan jumlah gambar sumber, tautan untuk membuka gambar asli dan foldernya, serta kotak pencarian.

---

## 7. Privasi dan tata kelola data

**Yang dilakukan program**
- Semua pemrosesan lokal; tidak ada gambar atau metadata yang dikirim ke luar.
- Dari JSON hanya dibaca SeriesDescription. Nama, No. RM, tanggal lahir, institusi, dan dokter tidak pernah dibaca.
- Header laporan OCT (berisi nama/ID) tidak pernah ikut di-crop. Crop CFP menghitamkan area di luar lingkaran.
- File hasil ditulis ulang oleh OpenCV, jadi tidak membawa metadata EXIF.

**Yang tetap perlu dijaga**
- **Nama file hasil berisi UID DICOM**, yang bisa ditautkan ke pasien lewat PACS. Hasil crop adalah data **pseudonim**, bukan anonim.
- Semua isi `output\` (termasuk `rekonsiliasi.html` dan `_program\`) berisi nama file data pasien. Jangan dibagikan ke luar.
- Sebelum diunggah ke Google Drive atau dipakai pihak lain, disarankan:
  - ganti nama file dengan kode per pasien, dan simpan tabel padanan **hanya lokal**;
  - jaga supaya satu pasien tidak terpecah ke data latih dan data test;
  - jangan ikut mengunggah `_program\` dan `rekonsiliasi.html`.
- Teks yang tercetak **di dalam** area gambar bisa ikut ter-crop. Ini salah satu alasan untuk tetap mengecek sampel hasil.

**Repository (GitHub)**
- Yang masuk repo hanya kode (`funduscrop\`, `tests\`), dokumentasi, `requirements.txt`, dan `.gitignore`. Gunakan repo **private**.
- `.gitignore` mengecualikan `output\`, `.venv\`, `.idea\`, dan, sebagai jaring pengaman, semua file gambar, `.json`, `.dcm`, `.csv`, dan `.html`. Tes membuat gambar sintetisnya sendiri saat berjalan, jadi repo tidak butuh file gambar.
- Selalu cek `git status` sebelum commit. Detail langkahnya ada di README bagian 6.

**Aturan saat mengembangkan dengan asisten AI**
- Data pasien harus dianonimisasi **sebelum** dilihat AI: seluruh header dan baris info (nama, ID, tanggal) dihitamkan.
- Pengembangan dan tes memakai **gambar sintetis** (`tests/synth.py`, `tests/synth_oct.py`).
- Skrip pada data asli hanya mencetak angka agregat, tanpa UID atau nama file.

**Kenapa tidak memakai AI di browser untuk cropping?** Dengan cara itu setiap gambar, termasuk header berisi identitas, dikirim ke server AI. Di proyek ini AI hanya dipakai untuk **membuat program**; program itulah yang memproses gambar secara lokal. Hasilnya cepat untuk ribuan gambar, konsisten, dan bisa diaudit.

---

## 8. Struktur kode dan perawatan

```
FundusCrop\
    funduscrop\
        autocrop.py    alur CFP: per folder, paralel, penamaan _od/_os, menulis hasil
        propose.py     CFP satu gambar: deteksi + flag
        detect.py      deteksi lingkaran fundus; semua ambang CFP di atas file
        crop.py        potong persegi + hitamkan luar lingkaran
        oct.py         alur OCT lengkap; ambang dan posisi panel di atas file
        reconcile.py   bandingkan folder sumber vs hasil
        report.py      laporan rekonsiliasi.html + penjelasan alasan (REASONS)
        outputs.py     nama folder output (crop, perlu_dicek, _program)
        dataset.py     daftar gambar, tag SeriesDescription, pengaman path
    tests\             tes otomatis dengan gambar sintetis
    DOKUMENTASI.md     dokumen ini
    README.md          panduan pengguna: instalasi, menjalankan, GitHub
    requirements.txt   paket Python (butuh Python 3.12; numpy 1.26.4 belum ada untuk 3.13+)
```

**Tes**
```bat
.venv\Scripts\python -m pytest -q
```
Jalankan setiap kali kode diubah. Semua tes memakai gambar sintetis, tidak ada data pasien di repo.

**Panduan perubahan umum**

| Ingin… | Ubah di… | Catatan |
|---|---|---|
| melonggarkan atau mengetatkan deteksi CFP | konstanta di atas `detect.py` | uji dulu di run 1 (folder uji) |
| menyesuaikan pembersihan OCT | konstanta di atas `oct.py` | naikkan `VERSION` supaya hasil lama diproses ulang |
| mendukung layout OCT baru | `oct.py`: fungsi `find_*_panels` baru, panggil dari `find_panels` | tambahkan contoh sintetis di `tests/synth_oct.py` dan tesnya |
| menambah flag atau alasan baru | kode yang mengembalikan alasan, **dan** `REASONS` di `report.py` | tes `test_every_reason_code_has_an_explanation` gagal kalau penjelasannya lupa |
| mengganti nama folder output | `outputs.py` | |
| mengganti penamaan file OCT | `SCAN_NAMES` di `oct.py` | naikkan `VERSION` |

**Cara memperbaiki gambar yang gagal di data asli** (tanpa melihat data pasien):
1. Temukan file-nya di `rekonsiliasi.html`.
2. Kalau perlu dilihat, buat salinan yang header dan baris infonya sudah dihitamkan.
3. Tiru kasusnya di gambar sintetis dan tulis tesnya.
4. Perbaiki aturan sampai tes lulus, lalu jalankan ulang run uji.

---

## 9. Batasan yang diketahui

- **Layout OCT spesifik Nidek RS-3000 Advance** (software 2.22). Mesin lain masuk jalur "layout lain" dan selalu perlu dicek. Kalau banyak, sebaiknya dibuat aturan khusus.
- **OD/OS di tangkapan layar** bergantung pada JSON. Tanpa JSON, hasilnya `_x_`.
- **Tebakan OD/OS CFP dari diskus optik** bisa salah pada foto yang tidak berpusat di makula. Cek angka `layout_vs_disc_guess` di `_program\summary.json`.
- **ACA LINE dan CORNEA LINE** (segmen anterior) tidak diambil.
- **Circle scan** bukan B-scan garis. Pisahkan atau abaikan untuk dataset bergaya OCTID.
- **B-scan dari tangkapan layar beresolusi lebih rendah** (sekitar 430×215) dibanding dari laporan cetak (sekitar 1062×530).
- Aturan OpenCV **rapuh terhadap variasi baru**. Setiap variasi baru (mesin, tata letak, kondisi mata ekstrem) mungkin perlu penyesuaian kode.

---

## 10. Kenapa aturan OpenCV, bukan model

Gambar di proyek ini adalah **tata letak buatan mesin** yang polanya tetap, dan foto fundus selalu berupa lingkaran kemerahan. Untuk masalah seperti ini, aturan:
- tidak butuh data latih berlabel;
- sangat cepat di CPU laptop;
- bisa menjelaskan setiap kegagalan (kode alasan);
- selalu memberi hasil sama untuk input yang sama;
- tidak perlu mengunduh model atau mengirim data ke mana pun.

Model baru layak dipertimbangkan kalau:
- data lengkap ternyata berisi banyak mesin atau layout berbeda, sehingga aturan terus perlu ditambal. Gambar yang gagal di rekonsiliasi bisa jadi bahan latih detektor panel;
- dibutuhkan pemilahan jenis gambar yang lebih tahan variasi. Embedding DINOv2 ditambah kNN/linear probe adalah pilihan murah;
- dibutuhkan pengaman tambahan untuk mendeteksi crop yang "aneh" (outlier embedding).

Ukuran keberhasilannya: kalau di data lengkap porsi **tidak tercrop + perlu dicek** di bawah sekitar 2–3%, aturan sudah cukup. Tetap lakukan cek sampel acak 1–2% dari `crop\` untuk mengukur error yang lolos.
