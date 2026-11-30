# AMIA

AMIA adalah chatbot portofolio Streamlit dengan pencarian sumber medis melalui agen LangChain, kutipan PDF dengan FAISS, dan eksplorasi statistik. Profil bawaan menggunakan angka dan dokumen sintetis.

## Publikasikan demo

1. Buat paket sumber dengan `python scripts/export_portfolio.py amia-portfolio.zip`. Ekstrak ke repositori deployment baru. Paket memilih file sumber secara eksplisit dan mengecualikan CSV historis, riwayat Git, serta konfigurasi privat.
2. Di Streamlit Community Cloud, pilih repositori tersebut, cabang deployment, `main.py`, dan Python 3.11. Profil bawaan `portfolio` langsung aktif. [Panduan deployment Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
3. Setelah deployment, coba peringkat 2022, tanya nilai Hb pada PDF contoh, dan uji satu pertanyaan web berujukan. Gunakan URL hasil verifikasi di portofolio.

## Jalankan dari direktori proyek

Gunakan Python 3.11.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m streamlit run main.py
```

Di Linux, gunakan `.venv/bin/python`. Statistik dan PDF contoh tersedia tanpa akun API.

## Konfigurasi opsional

Salin `.env.example` ke `.env` untuk pengembangan. Set `AMIA_PROFILE=local` untuk memakai CSV lokal. Simpan nilai privat melalui environment atau Streamlit Secrets. Environment mengungguli Secrets.

- Untuk dokumen pribadi, jalankan aplikasi di komputer sendiri dan aktifkan `AMIA_ENABLE_PDF_UPLOAD=true`. Unggahan pada instalasi yang dihosting mencapai server aplikasi.
- Untuk chat web, atur `AMIA_ENABLE_AI=true`, `GROQ_API_KEY`, `AMIA_MODEL` yang mendukung tool calling, dan `TAVILY_API_KEY`. Fitur tersedia pada kedua profil. Gunakan pertanyaan umum. Layanan model menerima pertanyaan web dan konteks chat web yang relevan. Tavily menerima kueri yang disusun agen.
- Pilih **Dokumen saya** untuk mencoba FAISS tanpa API. Tanyakan “Berapa nilai hemoglobin?” pada PDF contoh untuk melihat kutipan halaman 2. Jika Anda menyetujui pratinjau ringkasan, Groq hanya menerima pertanyaan dan kutipan yang ditampilkan. Tavily tidak digunakan dalam konteks dokumen.
- Konteks **Statistik** memakai Groq dan alat Pandas di atas data sintetis. Coba “Apa peringkat tertinggi pada 2022?”. Peringkat di layar statistik dapat dibuka tanpa Groq.
- Untuk mencoba embedding semantik lokal, pasang paket opsional `fastembed` dan isi `AMIA_EMBEDDING_MODEL` dengan model multibahasa yang tersedia pada instalasi itu. Model diunduh pada penggunaan pertama. Uji kompatibilitas, kualitas retrieval, dan penggunaan RAM sebelum mengaktifkannya pada hosting.
- `AMIA_DAILY_REQUESTS` membatasi reservasi API per hari UTC dalam satu proses. Jalankan satu proses untuk demo bersama dan andalkan batas resmi akun penyedia saat proses dimulai ulang.
- Bila terjadi gangguan atau pencabutan kunci, nonaktifkan demo melalui konfigurasi dan mulai ulang proses. Katalog dan statistik tetap tersedia.

## Data

CSV bawaan mencakup laporan tahun 2000–2022. Tabel mencantumkan nama laporan, halaman, dan tautan ketika tersedia. Cakupan penyebab bervariasi antar tahun. Jumlah yang dilaporkan tidak menyediakan penyebut untuk menghitung risiko individu.

Rencana implementasi dan kriteria rilis tersedia di [rencana.md](rencana.md).

## Pengujian

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```
