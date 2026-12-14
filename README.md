# FundusCrop

Program lokal untuk menyiapkan data latih dari ekspor gambar mata:

- **CFP**: setiap foto fundus dipotong menjadi persegi. Kalau satu gambar berisi dua foto (OD dan OS), hasilnya dua file.
- **OCT (Nidek RS-3000)**: B-scan horizontal (`_bscan_h`) dan vertikal (`_bscan_v`) diambil dari laporan atau tangkapan layar, lalu dibersihkan menjadi grayscale.

Semua proses berjalan **di komputer sendiri**. Tidak ada gambar yang dikirim ke internet, dan tidak ada model AI yang dipakai.

Yang perlu disiapkan hanya **dua path**: folder data CFP dan folder data OCT.

---

## Daftar isi

1. [Persiapan (sekali saja)](#1-persiapan-sekali-saja)
2. [Menjalankan](#2-menjalankan)
3. [Membaca hasil](#3-membaca-hasil)
4. [Review dan rekonsiliasi ulang](#4-review-dan-rekonsiliasi-ulang)
5. [Kalau ada masalah](#5-kalau-ada-masalah)
6. [Berbagi lewat GitHub: apa yang boleh dan tidak](#6-berbagi-lewat-github-apa-yang-boleh-dan-tidak)

Penjelasan teknis (cara kerja deteksi, aturan OD/OS, opsi lengkap, panduan mengubah kode) ada di **[DOKUMENTASI.md](DOKUMENTASI.md)**.

---

## 1. Persiapan (sekali saja)

### 1.1 Pasang Python 3.12

> **Harus Python 3.12.** Python 3.13 atau yang lebih baru akan gagal saat instalasi paket, karena `numpy 1.26.4` tidak tersedia untuk versi itu.

1. Unduh **Python 3.12** (Windows installer 64-bit) dari https://www.python.org/downloads/windows/.
2. Saat instalasi, centang **"Add python.exe to PATH"**.
3. Buka **PowerShell**, lalu cek:
   ```powershell
   py -3.12 --version
   ```
   Hasilnya harus `Python 3.12.x`.

### 1.2 Siapkan folder program

1. Salin atau unduh folder `FundusCrop` ke komputer, misalnya ke `C:\FundusCrop`.
   - **Jangan salin folder `.venv`** dari komputer lain, karena isinya terikat ke komputer asalnya. Kalau terlanjur tersalin, hapus saja.
2. Buka PowerShell **di dalam folder `FundusCrop`**:
   ```powershell
   cd C:\FundusCrop
   ```
3. Buat lingkungan Python khusus program ini, lalu pasang paketnya:
   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
4. (Opsional) Pastikan program sehat:
   ```powershell
   .venv\Scripts\python -m pytest -q
   ```
   Hasil yang diharapkan: `43 passed`. Tes ini hanya memakai gambar sintetis.

> Kalau muncul error *"running scripts is disabled on this system"*, perintah di atas tetap bisa dipakai apa adanya, karena tidak ada yang memakai `Activate.ps1`.

---

## 2. Menjalankan

Semua perintah dijalankan di PowerShell, **dari dalam folder `FundusCrop`**.

### 2.1 Isi dua path data

Ganti isi tanda kutip dengan lokasi data. Path yang mengandung spasi tetap aman selama berada di dalam tanda kutip.

```powershell
$CFP = "D:\Data\CFP"        # folder data CFP
$OCT = "D:\Data\OCT"        # folder data OCT
```

Struktur data yang diharapkan: satu folder per pemeriksaan, berisi gambar `.jpg`/`.png` dan (kalau ada) file `.json` pendampingnya.

```
<folder data>\
    <folder pemeriksaan 1>\
        xxxx.jpg
        xxxx.json
    <folder pemeriksaan 2>\
        ...
```

> Variabel `$CFP` dan `$OCT` hilang kalau PowerShell ditutup. Kalau membuka jendela baru, isi lagi kedua baris di atas.

### 2.2 Uji coba dulu (20 folder pertama)

```powershell
.venv\Scripts\python -m funduscrop.autocrop --input $CFP --out output\uji\cfp --limit 20 --fresh
.venv\Scripts\python -m funduscrop.oct      --input $OCT --out output\uji\oct --limit 20 --fresh
```

Buka `output\uji\cfp\crop` dan `output\uji\oct\crop`, lalu lihat sekilas apakah potongannya benar.

### 2.3 Jalankan semua data

```powershell
.venv\Scripts\python -m funduscrop.autocrop --input $CFP --out output\semua\cfp
.venv\Scripts\python -m funduscrop.oct      --input $OCT --out output\semua\oct
```

- Kemajuan dicetak setiap 100 folder, misalnya `300/4010 folders  95s`.
- **Kalau terhenti** (komputer mati, jendela tertutup), jalankan perintah yang sama lagi. Program melanjutkan dari folder yang belum selesai.
- Untuk mengulang dari nol, tambahkan `--fresh` di akhir perintah. **Hasil lama di folder output itu akan dihapus.**
- Di akhir run, program mencetak ringkasan dan lokasi `rekonsiliasi.html`.

---

## 3. Membaca hasil

Setiap folder output (`output\semua\cfp` dan `output\semua\oct`) isinya sama:

| Isi | Arti | Yang perlu dilakukan |
|---|---|---|
| `crop\` | hasil yang lolos semua pemeriksaan | **ini data latihnya** |
| `perlu_dicek\` | hasil yang meragukan | dilihat dulu (bagian 4) |
| `rekonsiliasi.html` | daftar gambar yang **tidak** menghasilkan crop, beserta alasannya | buka di browser |
| `_program\` | catatan internal program | **jangan diubah atau dihapus** |

**Nama file hasil**

| Data | Contoh nama file |
|---|---|
| CFP satu mata | `<folder>_od.png`, `<folder>_os.png` |
| CFP, satu folder berisi beberapa gambar | `<folder>_1_od.png`, `<folder>_2_os.png` |
| OCT makula | `<folder>_od_bscan_h.png` (horizontal), `<folder>_od_bscan_v.png` (vertikal) |
| OCT papil (DISC MAP) | `<folder>_od_disc_bscan_h.png`, `_disc_bscan_v.png`, `_disc_circle.png` |
| Mata tidak diketahui | `_x_` menggantikan `_od_`/`_os_` |

`<folder>` adalah nama folder pemeriksaan di data sumber.

**Wajar kalau ada yang tidak tercrop.** Contohnya foto mata luar, laporan ACA LINE atau kornea (segmen anterior), dan file rusak. Alasannya tertulis di `rekonsiliasi.html`.

---

## 4. Review dan rekonsiliasi ulang

1. Buka `perlu_dicek\` (CFP dan OCT):
   - hasil yang **benar** → pindahkan ke `crop\`;
   - nama berisi `_x_` dan matanya diketahui → ganti `_x_` menjadi `_od_` atau `_os_`;
   - hasil yang **salah** → hapus.
2. Perbarui laporan supaya mengikuti hasil review:
   ```powershell
   .venv\Scripts\python -m funduscrop.reconcile --input $CFP --out output\semua\cfp
   .venv\Scripts\python -m funduscrop.reconcile --input $OCT --out output\semua\oct
   ```
3. Data latih final = isi folder `crop\`.

---

## 5. Kalau ada masalah

| Gejala | Penyebab / solusi |
|---|---|
| `py` tidak dikenali | Python belum terpasang, atau "Add to PATH" tidak dicentang. Ulangi langkah 1.1. |
| `pip install` gagal di `numpy` | Python yang dipakai bukan 3.12. Hapus folder `.venv`, ulangi langkah 1.2 dengan `py -3.12`. |
| `No module named funduscrop` | PowerShell tidak berada di folder `FundusCrop`. Jalankan `cd C:\FundusCrop` dulu. |
| `Input folder not found` | Path di `$CFP`/`$OCT` salah, atau variabelnya belum diisi di jendela ini. |
| Muncul `RuntimeWarning: Mean of empty slice` | Tidak berbahaya; hasil tidak terpengaruh. Abaikan. |
| Run berhenti dengan error (traceback) | Salin pesan error-nya (tanpa nama file atau folder pasien) dan kirim ke pengembang. Data yang sudah selesai tidak hilang. |
| Komputer terasa berat | Tambahkan `--workers 2` untuk mengurangi proses paralel. |

---

## 6. Berbagi lewat GitHub: apa yang boleh dan tidak

**Gunakan repository _private_.** Jangan pernah mengunggah data pasien atau hasil crop ke GitHub.

### Boleh diunggah

| File / folder | Isi |
|---|---|
| `funduscrop\` | kode program |
| `tests\` | tes otomatis; gambarnya dibuat sintetis saat tes berjalan |
| `README.md`, `DOKUMENTASI.md` | dokumentasi |
| `requirements.txt` | daftar paket Python |
| `.gitignore` | daftar file yang otomatis tidak ikut diunggah |

### Jangan diunggah (sudah otomatis dikecualikan oleh `.gitignore`)

| File / folder | Alasan |
|---|---|
| `output\` | hasil crop, `rekonsiliasi.html`, dan `_program\` berisi gambar pasien dan nama file berisi UID DICOM |
| folder data CFP/OCT | data pasien. Simpan di luar folder `FundusCrop` |
| `.venv\` | lingkungan Python, terikat ke satu komputer; besar dan tidak berguna di komputer lain |
| `.idea\` | pengaturan PyCharm pribadi, berisi path folder di komputer pemilik |
| `__pycache__\`, `.pytest_cache\` | file sementara |
| file gambar, `.json`, `.dcm`, `.csv`, `.html` | mencegah data pasien tidak sengaja ikut |

### Langkah mengunggah

Di PowerShell, dari folder `FundusCrop`:

```powershell
git init
git add .
git status
```

Peringatan `LF will be replaced by CRLF` saat `git add` itu normal dan boleh diabaikan.

**Periksa daftar di `git status` sebelum commit.** Yang boleh muncul hanya file dari tabel "Boleh diunggah". Kalau ada gambar, `.json`, `.csv`, `output\`, atau nama folder pasien, **berhenti** dan jangan commit.

Kalau sudah bersih:

```powershell
git commit -m "FundusCrop: crop CFP dan B-scan OCT"
git branch -M main
git remote add origin https://github.com/<organisasi>/<nama-repo>.git
git push -u origin main
```

Orang yang mengunduh dari GitHub mulai dari [langkah 1](#1-persiapan-sekali-saja); `.venv` dibuat ulang di komputernya sendiri.
