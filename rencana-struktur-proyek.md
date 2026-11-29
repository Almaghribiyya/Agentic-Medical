# Rencana penataan struktur proyek AMIA

**Tujuan** — Siapkan satu root aplikasi yang jelas untuk developer, Streamlit, dan CI sebelum menjalankan panduan rilis di `rencana.md`. Kerjakan migrasi pada satu cabang dan pertahankan perintah `python -m streamlit run main.py` dari root repositori.

## Titik awal

Root Git adalah `AMIA/Agentic-Medical/`. Saat inventaris dilakukan, file lokal `.env` berada di direktori induk `AMIA/`, sedangkan `main.py` membaca `.env` dari root repositori. Inventaris tidak membaca isinya. Modul aktif `amia.py`, tes, konfigurasi Streamlit, dan workflow CI berada di working tree bersama perubahan yang belum di-commit. Git juga masih melacak bytecode Python, indeks FAISS, dan modul dari implementasi sebelumnya.

## Struktur yang dituju

```text
Agentic-Medical/
├── main.py                       # Entri Streamlit dan navigasi
├── amia/
│   ├── __init__.py
│   ├── config.py                 # Root, resolusi konfigurasi, lokasi data
│   ├── statistics.py              # Validasi dan pembacaan dataset
│   ├── documents.py               # Pembacaan PDF per halaman
│   ├── education.py               # Topik publik, fakta, rujukan
│   └── groq_demo.py               # Transport Groq dan kuota
├── tests/
│   └── test_amia.py
├── data/                         # CSV yang dipakai aplikasi
├── .github/workflows/test.yml
├── .streamlit/config.toml         # Tema dan konfigurasi publik
├── .env.example                  # Nama variabel dan nilai contoh aman
├── .gitignore
├── README.md
├── requirements.txt
├── rencana.md
└── rencana-struktur-proyek.md
```

Gunakan paket langsung di root agar perintah Streamlit dan impor pada tes bekerja dari checkout biasa. Pertahankan fungsi tampilan di `main.py` selama navigasi tiga ruang kerja masih mudah diikuti. `.env`, `.streamlit/secrets.toml`, environment Python, dan hasil pengujian bersifat lokal. Diagram menggambarkan target file proyek yang dibagikan.

## Langkah eksekusi

1. **Catat baseline dan lindungi pekerjaan yang sudah ada.** Dari root Git, jalankan `git status --short` dan `git ls-files`. Catat file terlacak, baru, dan dimodifikasi. Jalankan `python -m unittest -v test_amia` pada environment proyek. Rekam hasil enam tes dan verifikasi startup tanpa kunci. Pertahankan perubahan pengguna ketika membuat cabang. Hindari staging massal.
2. **Selaraskan konfigurasi lokal.** Pastikan pola `.env` dan `.streamlit/secrets.toml` berlaku dengan `git check-ignore -v .env .streamlit/secrets.toml`. Jika file induk memang untuk AMIA dan tujuan belum ada, salin secara lokal ke root repo tanpa mencetak isinya. Pertahankan file asal. Bila kedua lokasi memiliki konfigurasi, biarkan file tujuan tetap utuh dan laporkan konflik nama variabel tanpa nilai. Buat atau pulihkan `.env.example` dari nama variabel yang dibaca aplikasi, dengan kunci kosong dan fitur eksternal mati. Pastikan template dapat dilacak. Verifikasi pembacaan lokasi baru dengan konfigurasi sintetis dan pertahankan prioritas environment terhadap dotenv dan Streamlit Secrets.
3. **Migrasikan modul aktif dalam satu perubahan yang utuh.** Pindahkan `read_statistics`, `read_pdf`, `TOPICS`, serta `DemoQuota` dan `generate_demo` ke modul tujuan masing-masing. Pindahkan `ROOT`, `DATA`, dan resolusi pengaturan ke `amia/config.py`. Hitung root dengan `Path(__file__).resolve().parents[1]` setelah pemindahan. Pertahankan nama variabel konfigurasi, satuan kuota, pesan kesalahan, dan jalur CSV. Perbarui impor di aplikasi dan tes. Ganti target mock `amia.urlopen` menjadi `amia.groq_demo.urlopen`. Akhiri transisi dengan satu paket bernama `amia` agar modul lama `amia.py` tidak bersaing dengan direktori baru. Jaga `__init__.py` bebas dari inisialisasi jaringan atau pembacaan secrets.
4. **Pindahkan tes dan sinkronkan perintah.** Pindahkan tes ke `tests/test_amia.py`, lalu ubah workflow Windows/Linux dan README agar menggunakan `python -m unittest discover -s tests -p "test_*.py" -v`. Pastikan AppTest masih membuka `main.py` melalui root proyek. Periksa seluruh referensi dengan `rg -n 'from amia import|amia\.urlopen|unittest -v test_amia'` pada kode aktif, workflow, dan README.
5. **Tentukan nasib file lama berdasarkan pemakaiannya.** Telusuri referensi dari kode, README, dan CLI untuk `callback_handler.py`, `medical_document_processor.py`, `retriever.py`, `create_index.py`, `tools/`, `style.css`, dan `data/faiss_index.idx`. Catat untuk setiap kelompok apakah ada pengguna aktif, dependensi, serta lokasi datanya. Jika CLI FAISS masih digunakan, pindahkan bersama modul pendukung ke area opsional dan uji perintah terdokumentasinya. Jika sudah pensiun, ajukan daftar penghapusan untuk ditinjau sebelum menghapus. Pertahankan CSV aktif beserta pemetaan sumbernya. Hentikan pelacakan file `*.pyc` yang tercantum oleh Git dengan operasi indeks bertarget. Pastikan `.venv/`, `.venv-deps/`, dan `__pycache__/` diabaikan.
6. **Periksa hasil dari checkout bersih.** Gunakan salinan kandidat yang hanya berisi file calon commit, tanpa secrets dan tanpa paket dari checkout pengembangan. Instal `requirements.txt`, jalankan discovery tes, dan jalankan Streamlit dari root. Verifikasi katalog, tren dan peringkat statistik, serta pencarian halaman PDF contoh. Uji juga layanan pembaca data dari direktori kerja berbeda. Jalankan `git diff --check` dan tinjau daftar file kandidat untuk mencegah bytecode, kredensial, unggahan, atau dependensi lokal ikut terdistribusi.

## Audit dan penghapusan pada langkah 5

Jalankan setelah impor aplikasi dan tes sudah berpindah. Catat setiap kandidat dengan kolom **path atau simbol**, **alasan**, **pemakai yang diperiksa**, **salinan atau fungsi yang dipertahankan**, **tindakan**, dan **uji pembuktian**. Gunakan daftar ini sebagai batas perubahan saat mengeksekusi pembersihan.

| Kandidat | Bukti dan tindakan |
|---|---|
| File identik atau salinan lama | Inventaris file proyek dengan `git ls-files` dan `git ls-files --others --exclude-standard`. Untuk aset publik yang dicurigai identik, bandingkan ukuran lalu hash SHA-256. Pilih lokasi yang dipakai aplikasi atau sumber yang memiliki asal-usul jelas. Alihkan seluruh pemakai sebelum menghapus salinan. Dua file identik dapat tetap dibutuhkan pada path berbeda oleh alat deployment. |
| Logika yang tumpang tindih | Bandingkan pembaca PDF lama dengan `read_pdf`, serta alat statistik lama dengan analisis aktif di `main.py`. Periksa input, output, perilaku galat, dan pemakai CLI. Untuk perilaku yang masih diperlukan, pindahkan pemakainya ke implementasi terpilih dan tambahkan kasus regresi bila tes yang ada belum mencakupnya. Hapus fungsi, impor, dan modul yang kemudian kehilangan seluruh pemakai. |
| Fitur lama beserta asetnya | Evaluasi retriever, pembuat indeks, dan indeks FAISS sebagai satu kelompok. Evaluasi CSS lama terhadap tema Streamlit, termasuk pemuatan CSS lewat nama file. Periksa juga impor dinamis, path dalam konfigurasi, perintah di README, serta workflow CI. Jika ada pemakai eksternal yang belum terkonfirmasi, catat sebagai keputusan terbuka. |
| Dependensi, konfigurasi, dan dokumentasi | Setelah kode dibersihkan, petakan paket langsung di `requirements.txt` ke impor, perintah, atau integrasi yang masih digunakan. Hapus deklarasi yang terbukti usang dan cocokkan nama variabel konfigurasi dengan pembacaan aktual. Rapikan kedua sisi perubahan, termasuk template dan petunjuk instalasi. Untuk instruksi yang berulang, pertahankan satu petunjuk operasional di README dan arahkan dokumen lain ke sana. |
| Artefak terbangkitkan dan folder kosong | Keluarkan bytecode terlacak dari indeks Git per path dan pastikan aturan ignore mencegahnya masuk kembali. Setelah pemindahan file, periksa isi tersembunyi dan file pengguna sebelum membersihkan folder sisa. Pertahankan penanda paket seperti `__init__.py` ketika masih diperlukan untuk impor. |

**Pelaksanaan dan pemulihan.** Batasi inventaris dan penghapusan pada root Git. Kecualikan rahasia, unggahan pribadi, dan environment lokal dari pemindaian isi serta deduplikasi. Gunakan path eksplisit untuk setiap penghapusan yang telah ditinjau. Periksa perubahan lokal terlebih dahulu, terutama pada file baru yang belum dapat dipulihkan dari Git. Kelompokkan penghapusan menurut fitur agar satu kelompok dapat dipulihkan jika pengujian gagal.

**Selesai ketika** setiap kandidat memiliki keputusan beserta bukti, semua referensi aktif ke path yang dihapus sudah dialihkan atau dihapus, dan jumlah tes yang ditemukan setidaknya sama dengan baseline kecuali ada penggantian yang terdokumentasi. Lakukan instalasi bersih dan pemeriksaan tiga ruang kerja pada langkah 6. Untuk CLI opsional yang dipertahankan, jalankan pula perintahnya dari lokasi baru.

## Kriteria serah terima

| Pemeriksaan | Bukti yang disimpan |
|---|---|
| Struktur dan impor | Pohon file kandidat, lokasi root yang terdeteksi, hasil pencarian referensi usang, keputusan untuk setiap komponen lama |
| Konfigurasi | Hasil pemeriksaan ignore, template kosong untuk rahasia, hasil tes konfigurasi sintetis, startup tanpa kunci |
| Perilaku aplikasi | Jumlah tes ditemukan dan lulus, hasil CI Windows/Linux saat tersedia, hasil pemeriksaan tiga ruang kerja |
| Kesiapan rilis | Commit kandidat, file yang sengaja dipertahankan, dan kendala tersisa pada catatan rilis |

Jika ada regresi, batalkan perubahan migrasi terkait pada cabang kerja tanpa menimpa konfigurasi lokal atau perubahan pengguna. Setelah pemeriksaan struktur lulus, gunakan commit kandidat itu sebagai titik awal panduan rilis publik di [rencana.md](rencana.md).
