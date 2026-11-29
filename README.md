# AMIA

AMIA menyediakan katalog edukasi kesehatan, eksplorasi statistik kematian yang dilaporkan di Indonesia, dan pencarian teks dalam PDF per halaman.

## Jalankan dari direktori proyek

Gunakan Python 3.11.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m streamlit run main.py
```

Di Linux, gunakan `.venv/bin/python`. Statistik dan PDF contoh tersedia tanpa akun API.

## Konfigurasi opsional

Salin `.env.example` ke `.env` untuk pengembangan. Pada hosting, simpan nilai privat melalui environment atau Streamlit Secrets. Environment mengungguli Secrets.

- Untuk dokumen pribadi, jalankan aplikasi di komputer sendiri dan aktifkan `AMIA_ENABLE_PDF_UPLOAD=true`. Unggahan pada instalasi yang dihosting mencapai server aplikasi.
- Untuk demo Groq, atur `AMIA_ENABLE_AI=true`, `GROQ_API_KEY`, dan `AMIA_MODEL` dengan model yang tersedia pada paket gratis akun. Demo mengirim materi katalog dan menyimpan hasil hanya di sesi.
- `AMIA_DAILY_REQUESTS` membatasi reservasi API per hari UTC dalam satu proses. Jalankan satu proses untuk demo bersama dan andalkan batas resmi akun penyedia saat proses dimulai ulang.
- Bila terjadi gangguan atau pencabutan kunci, nonaktifkan demo melalui konfigurasi dan mulai ulang proses. Katalog dan statistik tetap tersedia.

## Data

CSV bawaan mencakup laporan tahun 2000–2022. Tabel mencantumkan nama laporan, halaman, dan tautan ketika tersedia. Cakupan penyebab bervariasi antar tahun. Jumlah yang dilaporkan tidak menyediakan penyebut untuk menghitung risiko individu.

Rencana implementasi dan kriteria rilis tersedia di [rencana.md](rencana.md).

## Pengujian

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```
