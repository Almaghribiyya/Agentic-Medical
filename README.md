# AMIA · Tanya kesehatan

AMIA adalah proyek portofolio Generative AI untuk tanya jawab kesehatan dalam bahasa Indonesia. Pengguna dapat membaca kutipan dan membuka halaman yang dirujuk oleh jawaban. Versi yang berfokus pada chat tersedia di cabang `refactor/amia-project-structure`. [Buka demo Streamlit](https://agentic-medical.streamlit.app/)

## Coba satu pertanyaan

1. Ketik “Apa manfaat mencuci tangan dengan sabun?” di kolom **Tanya kesehatan**.
2. Periksa pratinjau, hapus informasi pribadi, lalu pilih **Setujui dan kirim ke Groq**. Groq menerima pertanyaan yang disetujui dan Tavily menerima kueri pencarian.
3. Buka **Kutipan** di bawah jawaban untuk membaca bukti yang dipakai. Gunakan tautan sumber untuk melihat konteks lengkapnya. Riwayat percakapan dapat dihapus dari sesi.

AMIA ditujukan untuk edukasi kesehatan umum. Untuk keadaan darurat, hubungi layanan darurat setempat.

## Cara jawaban disusun

Streamlit menangani percakapan dan persetujuan. Agen LangChain menggunakan model Groq yang mendukung *tool calling* untuk memanggil alat pencarian Tavily. Pencarian dibatasi pada WHO, CDC, Kementerian Kesehatan RI, dan MedlinePlus. Aplikasi mengambil kutipan dari hasil pencarian dan memberi setiap sumber ID seperti `W1`.

Sebelum menampilkan jawaban, aplikasi mencocokkan ID sitasi dalam teks dengan sumber yang dikumpulkan pada giliran tersebut. Jika bukti kurang atau sitasi gagal divalidasi, pengguna mendapat pesan bahwa jawaban belum dapat didukung sumber. Pemeriksaan ID ini hanya memastikan sitasi menunjuk ke hasil pencarian. Pengguna tetap perlu membaca kutipannya untuk menilai apakah sumber mendukung klaim.

## Jalankan versi chat secara lokal

Gunakan Python 3.11. Dari direktori repositori, jalankan di PowerShell:

```powershell
git switch refactor/amia-project-structure
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Isi konfigurasi berikut di `.env` lokal atau di **Secrets** pada Streamlit Community Cloud. Simpan kunci API di luar Git.

| Pengaturan | Nilai |
| --- | --- |
| `AMIA_ENABLE_AI` | `true` untuk mengaktifkan layanan |
| `GROQ_API_KEY` | Kunci dari akun Groq |
| `AMIA_MODEL` | ID model Groq yang mendukung pemanggilan alat dan tersedia bagi akun Anda |
| `TAVILY_API_KEY` | Kunci dari akun Tavily |
| `AMIA_DAILY_REQUESTS` | Batas permintaan per proses per hari UTC, bawaan 25 |

```powershell
.venv/Scripts/python -m streamlit run main.py
```

Di Linux atau macOS, gunakan `.venv/bin/python`. Setiap sesi dibatasi lima giliran per hari UTC. Penghitung proses direset saat aplikasi dimulai ulang.

## Pengujian dan deployment

Jalankan tes dengan `.venv/Scripts/python -m unittest discover -s tests -v`. Untuk deployment langsung dari repositori, pilih cabang versi chat, berkas masuk `main.py`, dan Python 3.11. Jika menggunakan repositori deployment terpisah, buat arsip dengan `python scripts/export_portfolio.py amia-portfolio.zip` dan ekstrak isinya ke repositori tujuan.

Setelah mengatur Secrets, buka demo dalam sesi baru. Kirim pertanyaan contoh, buka kutipan, dan ikuti tautan sumber untuk memeriksa alur lengkap hingga penyedia eksternal.
