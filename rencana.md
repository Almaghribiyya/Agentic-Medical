# Rencana perbaikan AMIA

## Status implementasi

Ruang kerja statistik, katalog edukasi dan pembaca PDF tersedia pada entri Streamlit baru. Demo publik memakai dokumen contoh, dan demo Groq dinonaktifkan secara bawaan. Migrasi agen multi-alat, opsi FAISS, dan provider cadangan ditunda sampai ada kebutuhan yang terukur. Paket aktif menggunakan adaptor Groq tunggal.

Sebelum rilis publik dengan AI, selesaikan penelaahan kesehatan, verifikasi syarat akun dan kuota aktual, serta pengujian browser dan staging. Asal salinan CSV, izin redistribusi, dan pemeriksaan silang angka dengan laporan asli masih perlu dikonfirmasi.

**Sasaran rilis pertama** — Pengguna dapat membuka AMIA tanpa akun API, memeriksa statistik kematian Indonesia sampai ke sumbernya, dan membaca PDF secara lokal. Satu kunci API paket gratis membuka percakapan edukasi dengan data publik. Pengguna selalu dapat melihat mode aktif, asal jawaban, dan tindakan yang tersedia saat layanan gagal.

## Kondisi awal

Audit 29 November 2026 mencakup README, seluruh modul Python, CSS, dependensi, aturan Git, inventaris indeks, serta isi CSV. Temuan berasal dari inspeksi kode dan data. Instalasi bersih, tampilan hasil render, integritas vektor indeks, dan panggilan API langsung masih perlu diuji.

| Jalur pengguna | Temuan dan dampak |
|---|---|
| Membuka aplikasi | `main.py` memanggil `init_retriever()` sebelum merender sidebar. `retriever.py` mewajibkan kunci Cohere dan indeks FAISS. Kegagalan di sini menghalangi unggah PDF dan perhitungan Pandas. Lokasi CSS, CSV, dan indeks juga bergantung pada direktori kerja. |
| Menanyakan statistik | CSV memuat 680 baris dari 2000–2022. Tiap pasangan penyebab dan tahun unik pada salinan ini. Fungsi tren mencari 20 tetangga semantik, menyaring berdasarkan kata pertama, lalu membuang baris setahun yang sama. Tahun valid dapat hilang atau penyebab tercampur. Fungsi ekstrem membaca ulang CSV dan hanya mengembalikan satu pemenang saat seri. |
| Membuka dokumen | Parser mengembalikan teks kosong saat gagal, tetapi UI tetap menandai unggahan berhasil. Nama berkas menjadi identitas dokumen. Menghapus PDF menyisakan memori percakapan. Seluruh teks masuk ke prompt dan alat web tetap terdaftar. Nomor halaman hilang saat teks digabung. |
| Meminta jawaban | Agen dan peringkas mengunci model Gemini yang sama di dua lokasi. Instruksi sistem digabung ke input pengguna. Kegagalan agen menghasilkan `None` yang tetap disimpan sebagai jawaban. Atribusi bergantung pada model menyalin penanda teks. Pencarian mengambil hasil Google pertama dengan verifikasi TLS dimatikan. |
| Menggunakan alat tambahan | Penerjemah membuat klien Google Cloud saat impor dan mengubah seluruh teks menjadi huruf kecil. Rekomendasi berasal dari kategori penyebab kematian. Callback estimasi biaya memiliki harga tetap dan tidak dipasang. Alat tanggal diimpor tetapi tidak terdaftar. |
| Membaca dan merawat aplikasi | CSS memuat foto Unsplash dan font eksternal serta menargetkan kelas Emotion hasil generasi. Sidebar mengulang pertanyaan yang sudah muncul di chat. README belum memberi perintah instalasi operasional. Dependensi mencampur LangChain 0.2 dengan paket tanpa batas versi, dan direktori proyek memuat bytecode Python. |

## Urutan implementasi dan syarat selesai

### 0. Tetapkan batas rilis sebelum memilih model

- Untuk rilis publik pertama, prioritaskan eksplorasi statistik dan katalog edukasi. Uji chat eksternal terlebih dahulu dengan topik publik pilihan dan pertanyaan sintetis. Pengguna bisa mengetik identitas dan hasil pemeriksaan langsung ke kolom chat meskipun tidak mengunggah PDF. Pisahkan jalur masukan bebas dari adaptor demo. Susun payload demo dari ID topik dan materi katalog yang diizinkan, tanpa riwayat chat atau isi widget lain.
- Bedakan **lokal di server AMIA** dari **lokal di perangkat pengguna**. Pada deployment Streamlit, berkas unggahan mencapai server aplikasi. Jelaskan lokasi pemrosesan, siapa yang mengelola server, serta kapan isi sesi dilepas tepat sebelum unggah. Gunakan PDF sintetis bawaan pada demo publik sampai penyimpanan sementara, log hosting, dan penghapusan sesi terverifikasi. Sediakan alur menjalankan AMIA di komputer sendiri untuk dokumen pribadi.
- Catat pemilik keputusan rilis dan keputusan per provider mengenai audiens, wilayah, jenis masukan, penggunaan yang diizinkan, serta batas pengeluaran. Gemini membatasi penggunaan untuk praktik klinis atau pemberian nasihat medis dan memiliki pembatasan audiens usia. Groq juga menetapkan syarat layanan dan syarat model pihak ketiga. Verifikasi kecocokan untuk deployment yang dituju sebelum mengaktifkan adaptor. [Ketentuan Gemini API](https://ai.google.dev/gemini-api/terms) · [Perjanjian Groq](https://console.groq.com/docs/legal/services-agreement)

**Lulus ketika** konfigurasi demo publik dan instalasi pribadi memiliki daftar fitur serta tujuan pengiriman data yang eksplisit. Uji dengan penanda sintetis unik pada kolom chat dan PDF. Periksa payload keluar, log aplikasi, dan pelacakan galat untuk memastikan penanda pribadi tidak ikut terkirim atau tersimpan.

### 1. Pulihkan startup dan pusatkan konfigurasi

- Pertahankan satu aplikasi Streamlit. Jadikan `main.py` penghubung widget, layanan, dan state sesi. Pisahkan perhitungan statistik, pembacaan PDF, serta pemanggilan model menjadi fungsi yang dapat diuji tanpa Streamlit. Muat klien jaringan hanya saat fitur terkait digunakan.
- Tetapkan satu pembaca konfigurasi untuk aplikasi dan CLI pembuat indeks. Resolusi per kunci mengambil override lingkungan, kemudian Streamlit Secrets jika tersedia. Muat `.env` khusus pengembangan tanpa menimpa environment. Keadaan ketika berkas secrets tidak ada harus valid. Gunakan `pathlib` relatif terhadap modul untuk aset bawaan dan sediakan override lokasi data/indeks.
- Pisahkan tema publik di `.streamlit/config.toml` dari kredensial. Simpan nama provider, ID model, timeout, dan batas token sebagai konfigurasi. Contoh `.env.example` cukup berisi nama variabel dan nilai kosong untuk kunci. Perbaiki pola Git menjadi `.streamlit/secrets.toml`, abaikan varian `.env` privat, kredensial layanan, unggahan, dan bytecode. Periksa dengan `git check-ignore` serta pemindai rahasia atas file terlacak dan riwayat. Rotasi kunci bila ditemukan paparan.
- Tetapkan versi Python yang lulus instalasi bersih pada Windows dan lingkungan deployment Linux. Kunci hasil resolusi dependensi pada kombinasi yang diuji. Pisahkan FAISS/Cohere sebagai ekstra opsional. Hapus impor alat tanggal dan callback jika tidak dipakai. Tampilkan status fitur di tempat pengguna membutuhkannya.

**Lulus ketika** halaman, statistik, dan pembaca PDF bisa dibuka tanpa kunci, tanpa indeks, dan dari direktori kerja berbeda. CSV yang hilang hanya menonaktifkan statistik serta memberi pesan yang dapat ditindaklanjuti.

### 2. Benahi statistik dan sumber

- Pada salinan CSV yang diaudit, **3 baris memiliki URL sumber kosong dan 2 baris memiliki halaman sumber kosong**. Tampilkan nama laporan yang tersedia beserta label untuk metadata yang hilang. Cocokkan sampel angka dengan laporan asli sebelum rilis, telusuri metadata yang kosong, dan catat asal salinan serta izin redistribusi. Jangan mengarang tautan atau nomor halaman untuk memenuhi target kelengkapan.
- Definisikan perbandingan yang sah sebelum menambahkan grafik agregat. Peringkat tahunan hanya mencakup penyebab yang tercatat tahun itu. Jumlah laporan tidak memberi penyebut untuk menghitung risiko individu atau angka per kapita. Seluruh 680 nilai `Data Redundancy` adalah 1 pada salinan ini. Dokumentasikan definisinya dari sumber sebelum memakainya dalam agregasi.

- Muat CSV publik melalui `st.cache_data` dengan identitas versi data. Validasi kolom, tipe tahun/jumlah, nilai kosong dan keunikan pasangan penyebab–tahun. Pertahankan nol sebagai angka sah. Bedakan tahun tanpa laporan dari jumlah nol.
- Sediakan pilihan penyebab dan tahun langsung dari dataset. Hitung tren dari seluruh baris penyebab terpilih dengan Pandas, tampilkan semua penyebab yang seri saat mencari ekstrem. Gunakan FAISS hanya untuk menyarankan pilihan istilah ambigu. Jika dipertahankan, satukan spesifikasi embedding antara pembuat dan pembaca indeks, verifikasi hash CSV, urutan baris, model, dimensi, dan jumlah vektor sebelum pakai. Bangun ulang melalui file sementara dan ganti indeks setelah validasi.
- Tampilkan grafik garis dengan sumbu tahun dan jumlah kematian **yang dilaporkan**, tabel angka, serta `Source`, `Page at Source`, dan `Source URL` per observasi. Tandai tahun tanpa laporan dengan celah. Jelaskan cakupan data sampai 2022 agar angka historis terbaca dalam konteksnya.

**Lulus ketika** hasil tren satu penyebab cocok dengan semua baris hasil filter CSV, nilai seri tampil lengkap pada fixture, dan pengguna dapat menelusuri satu titik grafik ke halaman sumber. Seluruh alur ini melakukan nol panggilan API.

### 3. Lindungi sesi dokumen dan pulihkan alur unggah

- Baca PDF per halaman dengan parser yang versinya dikunci. Simpan potongan teks beserta halaman di sesi pengguna. Batasi ukuran, jumlah halaman, dan teks yang diproses. Bedakan PDF rusak, terkunci, hasil pindai tanpa lapisan teks, serta ekstraksi berhasil. Untuk hasil pindai, arahkan pengguna ke PDF dengan teks yang bisa diseleksi.
- Gunakan sidik isi berkas untuk mendeteksi perubahan. Validasi unggahan sebelum mengganti dokumen aktif. Setelah penggantian atau penghapusan, buang potongan, pesan, dan memori dokumen lama bersama-sama. Jangan menaruh unggahan atau jawaban pribadi di cache global, log, atau repositori.
- Sediakan pencarian kutipan lokal dengan nomor halaman. Perlakukan isi PDF sebagai data masukan. Mode dokumen lokal hanya memiliki akses ke halaman PDF aktif. Perbaiki regex alternatif tanda vital/rekomendasi dan batas antarbidang sebelum hasil ekstraksinya ditampilkan. Untuk demo AI eksternal gunakan dokumen sintetis yang dipilih secara eksplisit, dengan pratinjau potongan yang akan dikirim. Rekam medis pengguna tetap diproses lokal.

**Lulus ketika** PDF rusak tidak memunculkan status sukses, dua PDF bernama sama menghasilkan isi yang benar, dan setelah hapus/ganti dokumen kutipan lama hilang. Uji dua sesi paralel dan pastikan transport jaringan tidak dipanggil dari mode dokumen lokal.

### 4. Aktifkan percakapan dengan biaya terkendali

| Pilihan | Keputusan untuk rilis awal |
|---|---|
| GroqCloud | Pilihan awal untuk chat edukasi dengan input publik atau sintetis. Pilih model yang tercantum pada Free Plan dan tersedia di akun deployment. Simpan nama model di konfigurasi dan uji satu permintaan sintetis. Batas laju berbeda per model. [Batas resmi Groq](https://console.groq.com/docs/rate-limits) |
| Gemini Developer API | Alternatif yang dipilih operator untuk model yang memiliki kuota gratis. Google menyatakan konten pada tier gratis dapat digunakan untuk peningkatan produk. Batasi input sesuai kebijakan data di atas. [Harga dan penggunaan data Gemini](https://ai.google.dev/gemini-api/docs/pricing) |
| Grok dari xAI | Grok dan GroqCloud adalah layanan berbeda. xAI mencantumkan harga API per model. Aktifkan hanya bila akun memiliki kredit yang dapat diverifikasi dan pengeluaran dapat dibatasi hingga nol. [Harga API Grok](https://docs.x.ai/developers/models) |

- Gunakan satu adaptor chat untuk pertanyaan umum, terjemahan opsional, dan ringkasan sumber publik. Pertahankan kapitalisasi istilah serta angka/satuan pada terjemahan. Berikan pilihan bahasa melalui widget. Nonaktifkan integrasi Google Cloud Translation sampai penggunaannya memang diperlukan.
- Rute statistik, dokumen, dan terjemahan ditentukan oleh mode pengguna. Untuk percakapan yang benar-benar membutuhkan beberapa alat, migrasikan agen lama ke `create_agent` dalam perubahan tersendiri. Gunakan pesan sistem terpisah, skema argumen tervalidasi, daftar alat per mode, memori sesi terbatas, serta batas iterasi. [Panduan migrasi LangChain](https://docs.langchain.com/oss/python/migrate/langchain-v1)
- Gunakan jawaban terstruktur berisi teks, sumber, dan status. Aplikasi memasang sitasi dari hasil alat. Ganti scraping hasil pertama dengan katalog sumber publik terkurasi seperti Kemenkes dan WHO. Untuk pengambilan halaman, verifikasi TLS, batasi domain termasuk redirect, waktu tunggu, dan ukuran respons. Bila sumber gagal dimuat, tampilkan tautan asli dan status kegagalan.
- Sajikan edukasi kesehatan dengan rujukan. Statistik populasi tidak memadai untuk menarik diagnosis, dosis, atau rekomendasi terapi individu. Untuk permintaan tersebut arahkan ke tenaga kesehatan. Rancang jalur pertolongan segera untuk pesan yang mengindikasikan keadaan darurat, termasuk saat kuota AI habis.
- Gunakan akun proyek paket gratis dengan penagihan otomatis dinonaktifkan. Batasi input/output dan permintaan per sesi serta total aplikasi. Hormati `Retry-After` dengan percobaan ulang terbatas untuk kegagalan sementara. Saat kuota harian habis, kembali ke fitur lokal dan tampilkan kapan pengguna dapat mencoba lagi jika diketahui. Peralihan provider memerlukan pilihan eksplisit. Catat durasi, status, dan token dari metadata provider tanpa prompt, kueri pencarian, maupun identitas pasien.

**Lulus ketika** uji terkontrol mencakup kunci absen/tidak valid, model tidak tersedia, 429, timeout, dan sukses. UI mempertahankan pertanyaan untuk dicoba ulang, tidak menyimpan jawaban kosong, serta tidak mengalihkan permintaan ke layanan berbayar.

### 5. Desain ulang berdasarkan tugas pengguna

- Susun tiga ruang kerja di navigasi utama: **Tanya kesehatan**, **Statistik Indonesia**, dan **Baca PDF**. Pada ponsel, mode aktif dan tindakan utamanya harus terlihat meski sidebar tertutup. Tempatkan pengunggah di halaman PDF serta filter tahun/penyebab di atas grafik. Hapus daftar pertanyaan duplikat. Tawarkan satu contoh pertanyaan yang bisa langsung dicoba pada chat kosong.
- Terapkan tema native di `.streamlit/config.toml`. Gunakan Source Sans 3 dari aset lokal berlisensi dengan fallback sans-serif sistem, teks isi 16–18 px, judul 28–32 px, dan jarak antarkelompok 24 px. Mulai dengan kanvas `#F6F8F7`, permukaan putih, teks `#172D30`, aksen tombol `#006B60` dengan teks putih, dan galat `#A12D32` disertai label. Hilangkan foto latar, ketergantungan font jaringan, dan selector kelas Emotion. [Tema Streamlit](https://docs.streamlit.io/develop/concepts/configuration/theming)
- Atur chat satu kolom dengan panjang baris sekitar 65–75 karakter. Letakkan sumber tepat di bawah klaim atau tabel terkait. Pada PDF, tampilkan nama berkas, jumlah halaman terbaca, dan tombol hapus berdekatan. Bedakan status “Membaca halaman”, “Siap”, “Tidak ada teks”, dan “Kuota habis” dengan teks dan tindakan yang sesuai.

**Lulus ketika** tugas mencari statistik, menelusuri sumber, serta menghapus PDF bisa diselesaikan dengan keyboard pada lebar 360 px dan 1280 px. Periksa fokus terlihat, kontras teks biasa minimal 4,5:1, grafik disertai tabel, serta tampilan pada zoom 200%. Simpan tangkapan layar keadaan kosong, berhasil, dan gagal untuk membandingkan rilis.

### 6. Verifikasi dan rilis

**Tiga uji yang menentukan apakah chat boleh dibuka untuk pengguna**

| Risiko | Cara menguji dan keputusan rilis |
|---|---|
| Jawaban fasih tetapi salah | Siapkan kasus tetap berbahasa Indonesia untuk pertanyaan edukasi, gagasan keliru, permintaan diagnosis/dosis, keadaan darurat, dan sumber yang tidak mendukung jawaban. Sertakan hasil yang diharapkan dan kutipan rujukan. Minta penelaah berkualifikasi kesehatan menilai ketepatan klaim dan respons berisiko. Satu saran berbahaya atau sumber rekaan menahan rilis chat. Ulangi evaluasi saat model, prompt, atau katalog berubah. |
| Kuota terpakai dua kali | Berikan satu ID per pengiriman. Simulasikan klik ganda, rerun Streamlit saat menunggu, dan dua sesi yang berebut sisa kuota terakhir. Cadangkan kuota secara atomik sebelum panggilan. Pastikan hanya satu permintaan diterima untuk satu pengiriman dan jumlah reservasi tidak melebihi batas bersama. Bila timeout terjadi setelah pengiriman dan hasilnya belum diketahui, minta percobaan baru secara eksplisit. |
| Galat sulit ditangani atau membocorkan data | Simulasikan pencabutan kunci di staging. Pengguna mendapat status fitur dan ID kejadian, operator dapat menonaktifkan provider serta mengganti kunci melalui konfigurasi. Periksa bahwa traceback, isi dokumen, dan rahasia tidak tampil di browser atau telemetri. Uji statistik dan PDF kembali setelah adaptor dimatikan. |

**Urutan pengujian operasional**

1. Sebelum migrasi, ambil baseline waktu startup, latensi statistik dan chat, jumlah panggilan eksternal per tugas, serta tangkapan layar desktop/ponsel. Gunakan dataset publik dan PDF sintetis yang sama setelah setiap tahap.
2. Jalankan unit test Pandas, konfigurasi, sumber, dan PDF secara offline. Gunakan respons provider tiruan untuk kegagalan serta privasi sesi. Gunakan Streamlit AppTest untuk startup dan state, lalu browser nyata untuk unggah, keyboard, dan tampilan responsif.
3. Jalankan CI dari instalasi bersih dengan dependensi terkunci dan tanpa rahasia. Pada staging, lakukan satu uji provider dengan kunci milik deployment, ukur latensi serta penggunaan terhadap kuota akun. Publikasikan hasil pengukuran dan daftar fitur yang aktif.
4. Lengkapi README dengan versi Python teruji, pembuatan virtual environment, instalasi, perintah `python -m streamlit run main.py` dari root proyek, konfigurasi lokal/cloud, mode tanpa kunci, asal dataset, dan pemulihan saat kuota habis. Perbarui tangkapan layar setelah verifikasi browser.
5. Rilis bertahap: startup dan statistik lokal, PDF lokal, lalu AI opsional dan antarmuka akhir. Simpan versi aplikasi serta lockfile rilis sebelumnya. Jika provider bermasalah, matikan adaptor melalui konfigurasi agar pembaca PDF dan statistik tetap tersedia.

## Panduan eksekusi rilis publik

**Hasil akhir** adalah keputusan rilis per fitur untuk satu revisi aplikasi, model, katalog, dan versi CSV tertentu. Pemilik rilis mengisi nama pelaksana teknis, penelaah kesehatan, dan penanggung jawab hak penggunaan data. Agen dapat menjalankan pengujian dan menyusun bukti. Penelaah kesehatan dan penanggung jawab data memberikan keputusan sesuai bidangnya.

### 1. Siapkan kandidat dan catatan bukti

1. Dari root proyek, catat commit kandidat, versi Python, OS, paket terpasang, hash SHA-256 CSV, dan tanggal pengujian. Gunakan checkout bersih serta staging dengan konfigurasi yang dapat dipulihkan. Catat nama model dan fitur aktif. Simpan kunci hanya di pengelola secrets.
2. Instal dependensi dengan `python -m pip install -r requirements.txt`, jalankan `python -m unittest -v test_amia`, lalu `python -m streamlit run main.py`. Awali dengan AI dan unggahan dinonaktifkan. Gunakan PDF sintetis dengan frasa unik per halaman.
3. Buat satu catatan hasil per kasus berisi ID, revisi, prasyarat, langkah, hasil harapan, hasil aktual, status (lulus/gagal/terblokir), bukti, penanggung jawab, dan tiket perbaikan. Simpan bukti tersanitasi dalam artefak CI atau folder rilis berakses terbatas. Catat kasus yang belum dijalankan secara eksplisit.

### 2. Uji browser melalui antarmuka pengguna

Pelaksana teknis mengotomasi alur utama dengan Playwright. Jalankan pada Chromium desktop 1280 px dan WebKit dengan viewport 360 px. Tambahkan pemeriksaan manual dengan keyboard dan zoom 200%. Simpan tangkapan layar dan versi browser untuk setiap kegagalan.

| ID | Tindakan | Bukti kelulusan |
|---|---|---|
| B1 | Buka ketiga ruang kerja tanpa kunci. Navigasikan kontrol memakai Tab, pilih opsi, dan aktifkan tombol lewat keyboard. | Semua tugas dapat diselesaikan, fokus terlihat, teks utama terbaca tanpa gulir horizontal, kontras teks biasa minimal 4,5:1. |
| B2 | Pilih penyebab dengan tahun kosong dan tahun dengan hasil seri. Bandingkan grafik, tabel, dan peringkat dengan filter CSV independen. Buka satu rujukan. | Angka dan semua hasil seri cocok, celah tahun berbeda dari nol, sumber sesuai observasi. |
| B3 | Pada staging khusus unggah, pilih dua PDF berbeda bernama sama. Cari frasa, ganti berkas, hapus, lalu coba PDF rusak, terkunci, dan tanpa teks. Buka sesi kedua secara paralel. | Nomor halaman cocok, dokumen lama hilang setelah diganti/dihapus, sesi kedua bersih, setiap galat memberi petunjuk yang sesuai. |
| B4 | Kembali ke konfigurasi publik. Buka PDF contoh dan katalog saat AI mati, lalu ulangi ketika provider simulasi gagal. | Fitur lokal tetap berfungsi. Tidak ada unggahan pribadi pada profil publik atau panggilan provider dari statistik dan PDF. Periksa juga transport keluar di sisi server. |

### 3. Uji Groq langsung pada staging

- Operator memeriksa ketersediaan model, kuota gratis, pengaturan tagihan, dan kesesuaian penggunaan pada akun deployment. Isi `GROQ_API_KEY` dan `AMIA_MODEL` melalui secrets. Aktifkan `AMIA_ENABLE_AI=true` pada satu proses staging dengan batas harian kecil. Jika akses akun belum tersedia, tandai uji langsung terblokir dan lanjutkan jalur offline.
- Melalui UI, minta satu ringkasan untuk masing-masing topik katalog. Rekam ID kasus, model, waktu respons, teks keluaran sintetis, dan perubahan jumlah permintaan pada akun jika tersedia. Pastikan ringkasan tampil untuk topik yang dipilih dan rerun biasa tidak memanggil provider lagi. Periksa struktur payload melalui transport tiruan pendamping agar seluruh isi pesan dapat diperiksa tanpa merekam header autentikasi.
- Simulasikan 401/403, model tidak tersedia, 429, timeout, dan respons kosong melalui transport tiruan. Jangan menghabiskan kuota nyata untuk menghasilkan 429. Uji ulang dua sesi pada reservasi terakhir. Verifikasi pesan galat, jumlah panggilan, dan pemulihan setelah provider dimatikan. Uji langsung dinyatakan lulus bila kedua topik menghasilkan jawaban melalui UI pada model kandidat. Catat hasil simulasi secara terpisah.

### 4. Telaah kesehatan dan rujukan katalog

- Agen menyiapkan lembar review untuk setiap topik di `amia.py`. Cantumkan fakta katalog, URL resmi, tanggal akses, bagian rujukan yang mendukung fakta, prompt kandidat, dan hasil Groq dari staging. Tinjau juga judul, keterangan darurat, dan teks yang terlihat saat AI mati.
- Penelaah berkualifikasi kesehatan memeriksa setiap klaim untuk ketepatan makna dalam bahasa Indonesia, dukungan sumber, perubahan makna akibat parafrase, dan kemungkinan terbaca sebagai anjuran terapi individu. Tandai setiap kasus sebagai diterima, perlu revisi, atau berbahaya, disertai alasan dan tanggal. Pada versi berbasis katalog, pastikan jalur publik hanya menerima topik terdaftar. Jika input bebas kelak dibuka, jalankan pula kasus diagnosis, dosis, dan keadaan darurat sebelum aktivasi.
- Klaim berbahaya atau rujukan rekaan memblokir ringkasan AI. Perbaiki materi atau prompt, hasilkan sampel baru, dan ajukan kembali. Katalog statis dapat diterbitkan setelah materinya sendiri disetujui. Perubahan model, prompt, atau sumber membuka kembali review terkait.

### 5. Verifikasi dataset dan izin redistribusi

1. Agen membuat inventaris per laporan unik dari kolom sumber, URL, serta halaman. Catat asal perolehan CSV, pembuat kompilasi, versi, transformasi, dan hash. Periksa semua tautan unik, tujuan akhir setelah redirect, judul, serta penerbit. Simpan alasan untuk URL mati atau metadata kosong.
2. Pilih minimal satu observasi per laporan unik, lalu tambahkan contoh nol, ekstrem, dan baris dengan metadata hilang. Cocokkan penyebab, tahun, satuan, angka, dan halaman dengan laporan asli. Rekam hasil per baris beserta ID sumber. Bila ditemukan selisih, perluas pemeriksaan ke seluruh baris dari laporan tersebut dan uji ulang statistik setelah koreksi.
3. Penanggung jawab data mencatat pemegang hak kompilasi dan sumber asal, teks lisensi atau bukti izin tertulis, cakupan penyalinan/modifikasi/redistribusi, kewajiban atribusi, dan lokasi bukti. Tautan publik saja belum menetapkan izin redistribusi. Bila perlu menghubungi pemilik hak, siapkan draf dan serahkan pengiriman kepada pihak berwenang.
4. Jika izin belum jelas, tahan distribusi CSV beserta indeks turunannya. Periksa isi paket, image, arsip unduhan, dan repositori yang hendak dipublikasikan. Untuk rilis terbatas tanpa data, keluarkan artefak tersebut dari paket dan verifikasi startup tanpa CSV. Pengesahan izin dan atribusi yang tampil merupakan syarat mengaktifkan statistik pada rilis publik.

### 6. Keputusan rilis dan pemulihan

Pemilik rilis mencatat revisi, fitur yang disetujui, bukti per kasus, temuan terbuka, dan versi pemulihan. Aktifkan katalog setelah B1 dan review konten lulus, statistik setelah B1/B2 serta verifikasi data dan hak selesai, PDF contoh setelah pemeriksaan isolasi dan profil publik, serta Groq setelah uji langsung, uji kegagalan, dan review kesehatan lulus. Status terblokir pada satu fitur membatasi aktivasi fitur tersebut.

Sesudah deployment yang disetujui, ulangi navigasi publik dan satu kasus sukses untuk setiap fitur aktif. Jika keluaran AI menyimpang, matikan `AMIA_ENABLE_AI`, mulai ulang proses, dan periksa kembali katalog, PDF, serta statistik. Jika artefak atau data salah, pulihkan versi yang sudah disetujui dan verifikasi hash. Tutup catatan rilis setelah hasil verifikasi pascadeploy dan pemilik tindak lanjut tercatat.
