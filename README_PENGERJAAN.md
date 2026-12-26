# Notebook EfficientNet-B0 — revisi terintegrasi

Tidak ada notebook tambahan atau fungsi Python eksternal. Jalankan urutan awal: 00, 01, 02, 03, 04_05, 06_07, 08, 09. Semua notebook lama tetap bernama sama; output lama dibersihkan. Fungsi split menyatu dengan 01, fungsi training dan perbandingan split menyatu dengan 04_05.

## Instalasi pada Windows
1. Backup folder NoteBook lama (mis. salin ke luar proyek atau ZIP). Jangan ubah Dataset, .venv, dan hasil lama.
2. Ekstrak ZIP di root proyek C:\VS Code\KapitaSelektaSainsKomputasi. Ganti isi NoteBook dengan versi baru. File app.py di ZIP bersifat opsional: backup app.py lama dahulu jika ingin menggantinya.
3. Pilih kernel .venv (Python 3.11). Tidak perlu menginstal ulang library jika lingkungan lama masih berfungsi.
4. Hasil versi ini disimpan di hasil_revisi. Jika sebelumnya sudah menjalankan paket revisi TERPISAH, backup/rename hasil_revisi lama ke nama lain terlebih dahulu; jangan menimpa run yang berbeda.
5. Pastikan PROJECT_DIR di pengaturan.ipynb sesuai path. Jika %run gagal, di sel pertama jalankan %cd "C:/VS Code/KapitaSelektaSainsKomputasi/NoteBook". UJI_CEPAT=False adalah mode penuh; True melakukan pemeriksaan alur dengan 20 gambar/kelas dan 1 epoch di hasil_revisi_uji_cepat (backup juga folder ini bila sudah dipakai paket lain). Restart kernel ketika mengubah pengaturan.

## Urutan
| Notebook | Fungsi |
|---|---|
| 00_persiapan | Cek dataset |
| 01_split_data | Audit gambar dan 3 stratified split terkunci |
| 02_eksplorasi_data | Distribusi 3 split dan audit/visualisasi data |
| 03_preprocessing_augmentasi | Preprocessing dan contoh flip/rotasi |
| 04_05_latih_model | A: training 3 baseline 10 epoch dan pilihan rasio; B: training 3 konfigurasi final maks. 20 epoch, patience 5 |
| 06_07_pilih_dan_uji | Pilih model dari validasi dan uji sekali pada test bersama |
| 08_analisis_dan_efisiensi | Kandidat kesalahan, parameter, latensi, FPS |
| 09_demo_dan_checklist | Demo dan pemeriksaan kelengkapan |

## Desain eksperimen
Satu label kelas per foto. Seluruh 7.349 anotasi resmi list.txt digunakan dalam rancangan split baru, bukan pembagian trainval/test resmi. Rasio 80/10/10: 5879/735/735; 70/20/10: 5144/1470/735; 70/15/15: 5144/1102/1103. Semua stratified seed 42–45, semua kelas ada. Train B dan C identik agar efek ukuran val dapat dibandingkan terkontrol; saat baseline 10 epoch, setiap kandidat memilih checkpoint berdasarkan full validation sendiri (accuracy tertinggi, seri: loss terendah); checkpoint tersebut dibandingkan pada 735 gambar validasi bersama. B dan C mungkin menghasilkan checkpoint atau skor yang sama. Validasi bersama tetap bagian dari data validasi, bukan test independen.

Test utama 735 gambar yang dikunci sejak awal dan tidak masuk train/val kandidat mana pun; test tambahan C (368 gambar) tidak dipakai untuk evaluasi akhir sebab masuk train/val pada kandidat lain. Jika C dipilih, laporkan pembagian 1103 nominal dan 735 evaluasi bersama secara transparan. Karena dataset telah dievaluasi pada studi terdahulu, revisi ini adalah eksperimen tambahan, bukan uji eksternal sepenuhnya baru. Jangan menyesuaikan model berdasarkan skor test. Audit menolak file rusak/hilang atau duplikat persis lintas partisi; near-duplicate belum diperiksa.

Semua baseline dalam tahap A memakai Adam 0,001, backbone beku, flip 0,5, 10 epoch tanpa early stopping. Tahap B memakai train/val split terpilih yang sama: baseline, exp1 tambah rotasi ±15°, exp2 buka features[6:] dengan LR backbone 0,0001. Semua dimulai dari bobot ImageNet, 224x224, batch 32. Early stopping memonitor val loss, patience 5; checkpoint dipilih oleh val accuracy (seri: loss terendah). Mode eval backbone saat training mempertahankan statistik BatchNorm seperti kode awal, termasuk saat partial fine-tuning. Parameternya tetap bisa diperbarui apabila requires_grad=True.

Run yang sudah selesai dibaca ulang jika konfigurasi cocok; run terputus diulang dari bobot awal. Jika hasil uji sudah dibuat, tidak diperbolehkan melatih run baru pada studi yang sama. Analisis penyebab kesalahan di notebook 08 harus diisi berdasarkan gambar baru yang benar-benar gagal.

## Demo
Setelah 06_07 pada mode penuh, gunakan app.py opsional dari paket ini (sejajar dengan folder NoteBook, Dataset, hasil).
Dari terminal PowerShell:
    .\.venv\Scripts\python.exe -m streamlit run app.py
Buka http://localhost:8501. App baru membaca hasil_revisi. Jangan gunakan app lama untuk menampilkan hasil model baru.

## Pengecekan
Sintaks semua sel kode diperiksa. Split diuji dengan 7.349 anotasi asli dan mode cepat; per kelas lengkap, partisi disjoint, test bersama tidak overlap. Audit CSV lama menunjukkan 7.349 gambar dapat dibuka, hash unik; kode tetap mengaudit file gambar aktual di laptop saat running. Training, early stopping pada PyTorch asli, dan website belum dijalankan karena gambar serta PyTorch tidak tersedia di lingkungan ini. Tidak ada angka performa baru yang dibuat-buat.
