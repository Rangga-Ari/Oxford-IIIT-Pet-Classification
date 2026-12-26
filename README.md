# Pet Breed Classification with EfficientNet-B0

Klasifikasi citra **37 ras kucing dan anjing** menggunakan Oxford-IIIT Pet Dataset dan pendekatan transfer learning EfficientNet-B0. Proyek mata kuliah Kapita Selekta Sains Komputasi ini mencakup eksplorasi data, perbandingan rasio pembagian dataset, eksperimen pelatihan, evaluasi akhir, analisis kesalahan, serta demo prediksi berbasis Streamlit.

## Hasil utama penelitian revisi

Model terpilih: **baseline EfficientNet-B0**, split **80-10-10**, checkpoint epoch **8**.

| Metrik | Hasil revisi |
|---|---:|
| Validation accuracy | 95,51% |
| Test accuracy | **93,20%** |
| Precision (macro) | 93,27% |
| Recall (macro) | 93,18% |
| F1-score (macro) | 93,09% |
| Top-3 accuracy | 98,91% |
| Test loss | 0,2127 |
| Prediksi benar / total test | 685 / 735 |
| Prediksi salah | 50 |

Model dan checkpoint dipilih berdasarkan validasi, bukan data test.

## Dataset dan pembagian data

Dataset: [Oxford-IIIT Pet Dataset — University of Oxford](https://www.robots.ox.ac.uk/~vgg/data/pets/).

- 7.349 gambar beranotasi, dengan 37 kelas: 12 ras kucing dan 25 ras anjing.
- Seluruh anotasi resmi digunakan dalam rancangan split revisi, bukan partisi trainval/test resmi.
- File tanpa anotasi tidak digunakan. Audit memeriksa gambar hilang, gambar rusak, serta duplikat file identik. Near-duplicate belum diperiksa.
- Pembagian dilakukan secara stratified agar proporsi kelas tetap terjaga, dengan seed yang ditetapkan dalam notebook.

| Rasio train-val-test | Train | Validation | Test nominal | Total |
|---|---:|---:|---:|---:|
| **80-10-10** | **5.879** | **735** | **735** | 7.349 |
| 70-20-10 | 5.144 | 1.470 | 735 | 7.349 |
| 70-15-15 | 5.144 | 1.102 | 1.103 | 7.349 |

Ketiga kandidat memakai 735 citra validasi bersama untuk perbandingan dan 735 citra test bersama yang tidak masuk train/validation kandidat mana pun. Train pada dua rasio 70% identik. Sebanyak 368 citra test tambahan pada rasio 70-15-15 tidak digunakan untuk evaluasi akhir karena termasuk train atau validation kandidat lain.

![Distribusi kelas split 80-10-10](hasil_revisi/eda/jumlah_per_kelas_split_80_10_10.png)

![Contoh citra per kelas](hasil_revisi/eda/contoh_per_kelas.png)

## Prapemrosesan dan augmentasi

- Konversi gambar ke RGB, resize 224 × 224 piksel, konversi tensor dan normalisasi mean/std ImageNet.
- Horizontal flip dengan probabilitas 0,5 pada seluruh konfigurasi train.
- Rotasi acak ±15° khusus eksperimen 1.
- Augmentasi on-the-fly menghasilkan variasi ketika sampel dibaca, bukan menambah jumlah file. Ground truth tetap sama.
- Validation dan test tidak diaugmentasi.
- EfficientNet-B0 menggunakan bobot awal ImageNet, dengan classifier baru berisi 37 keluaran.
- Optimizer Adam, cross-entropy loss, batch size 32. Learning rate classifier 0,001; learning rate backbone yang dibuka pada eksperimen 2 sebesar 0,0001.

![Contoh augmentasi](hasil_revisi/eda/contoh_augmentasi.png)

## Tahap A — Perbandingan rasio split

Masing-masing kandidat dilatih dengan konfigurasi baseline selama 10 epoch. Checkpoint dipilih menggunakan validation accuracy tertinggi pada validation masing-masing, dengan validation loss terendah sebagai pemecah seri. Checkpoint tersebut kemudian dibandingkan menggunakan validation bersama.

| Rasio | Epoch terbaik | Common val. accuracy | Common val. loss | Common val. F1 |
|---|---:|---:|---:|---:|
| **80-10-10** | 9 | **95,24%** | **0,1703** | **95,22%** |
| 70-20-10 | 7 | 95,10% | 0,1839 | 95,10% |
| 70-15-15 | 10 | 95,10% | 0,1738 | 95,09% |

Rasio 80-10-10 dipilih berdasarkan hasil validation bersama. Keunggulannya hanya satu prediksi benar (700 dibandingkan 699 dari 735), sehingga tidak membuktikan bahwa rasio tersebut selalu lebih baik.

![Perbandingan rasio split](hasil_revisi/perbandingan_split/perbandingan_val.png)

Data lengkap: [split_results.csv](hasil_revisi/perbandingan_split/split_results.csv).

## Tahap B — Eksperimen model final

Semua konfigurasi dilatih pada split 80-10-10 terpilih, dengan maksimal 20 epoch dan early stopping berdasarkan validation loss (patience 5). Checkpoint terbaik dipilih berdasarkan validation accuracy tertinggi, dengan validation loss terendah sebagai pemecah seri. Setiap eksperimen dimulai dari konfigurasi bobot awal ImageNet dengan classifier baru.

| Pengaturan | Baseline | Exp. 1 — Rotasi | Exp. 2 — Unfreeze |
|---|---|---|---|
| Backbone | Beku | Beku | features[6:] dibuka |
| Augmentasi train | Flip | Flip + rotasi | Flip |
| LR classifier | 0,001 | 0,001 | 0,001 |
| LR backbone | Tidak dilatih | Tidak dilatih | 0,0001 |
| Parameter dilatih | 47.397 | 47.397 | 3.203.137 |

| Model | Epoch terbaik / dijalankan | Train acc. pada epoch terbaik | Val. accuracy | Val. loss | Val. F1 |
|---|---:|---:|---:|---:|---:|
| **Baseline** | 8 / 18 | 98,61% | **95,51%** | **0,1729** | **95,52%** |
| Exp. 1 | 19 / 20 | 99,34% | 94,97% | 0,1741 | 94,98% |
| Exp. 2 | 4 / 9 | 98,23% | 94,15% | 0,2096 | 94,11% |

Baseline memiliki hasil validasi terbaik. Early stopping menghentikan baseline pada epoch 18 dan eksperimen 2 pada epoch 9, tetapi checkpoint yang digunakan tetap epoch terbaik menurut kriteria seleksi. Eksperimen 2 menunjukkan indikasi overfitting yang lebih kuat, terlihat dari kenaikan validation loss dan fluktuasi validation accuracy. Penambahan augmentasi atau parameter terlatih tidak otomatis meningkatkan performa.

![Perbandingan validation loss dan accuracy](hasil_revisi/training_final/perbandingan_val.png)

Data lengkap: [experiment_results.csv](hasil_revisi/training_final/experiment_results.csv).

## Evaluasi akhir dan analisis kesalahan

![Confusion matrix — proporsi per baris](hasil_revisi/test/confusion_matrix.png)

Confusion matrix mencatat 685 prediksi benar dan 50 prediksi salah. Beberapa pasangan yang tertukar:

| Ground truth | Prediksi | Jumlah |
|---|---|---:|
| Ragdoll | Birman | 5 |
| American Pit Bull Terrier | Staffordshire Bull Terrier | 3 |
| Staffordshire Bull Terrier | American Pit Bull Terrier | 3 |
| Russian Blue | Bombay | 2 |
| Russian Blue | British Shorthair | 2 |
| Bengal | Abyssinian | 2 |

Kemiripan visual antar-ras dapat menjadi dugaan penyebab kesalahan. Penyebab setiap kasus perlu diperiksa berdasarkan foto, bukan hanya tabel kesalahan. Kandidat ber-confidence tinggi bukan sampel acak seluruh kesalahan.

![Kandidat kasus gagal](hasil_revisi/analisis/kandidat_kasus_gagal.png)

- [Metrik data test](hasil_revisi/test/test_metrics.json)
- [Classification report](hasil_revisi/test/classification_report_per_kelas.csv)
- [Confusion matrix numerik](hasil_revisi/test/confusion_matrix.csv)
- [Ground truth](hasil_revisi/test/test_ground_truth.csv)
- [Prediksi data test](hasil_revisi/test/test_predictions.csv)
- [Kandidat analisis kasus gagal](hasil_revisi/analisis/kandidat_kasus_gagal.csv)
- [Efisiensi model: parameter, ukuran, latensi, FPS dan perangkat](hasil_revisi/test/efficiency.json)

Efisiensi bergantung pada perangkat dan konfigurasi pengukuran. Total parameter model adalah 4.054.945. Analisis manual kasus gagal revisi perlu dilengkapi berdasarkan kandidat terbaru.

## Perbandingan dengan penelitian awal

| Aspek | Penelitian awal | Penelitian revisi |
|---|---:|---:|
| Train | 3.128 | 5.879 |
| Validation | 552 | 735 |
| Test | 3.669 | 735 |
| Maksimal epoch pelatihan final | 10 | 20 |
| Early stopping | Tidak | Ya |
| Model terpilih | Baseline | Baseline |
| Test accuracy | 91,80% | 93,20% |
| Macro F1 | 91,67% | 93,09% |

Selisih accuracy sebesar 1,40 poin persentase bersifat deskriptif karena data test berbeda. Revisi merupakan eksperimen tambahan dengan dataset yang sama, bukan pengujian eksternal sepenuhnya baru. Hasil lama dipertahankan pada folder [hasil/](hasil/); hasil terbaru berada di [hasil_revisi/](hasil_revisi/).

## Struktur dan urutan notebook

```text
Oxford-IIIT-Pet-Classification/
├── NoteBook/
│   ├── pengaturan.ipynb
│   ├── 00_persiapan.ipynb
│   ├── 01_split_data.ipynb
│   ├── 02_eksplorasi_data.ipynb
│   ├── 03_preprocessing_augmentasi.ipynb
│   ├── 04_05_latih_model.ipynb
│   ├── 06_07_pilih_dan_uji.ipynb
│   ├── 08_analisis_dan_efisiensi.ipynb
│   ├── 09_demo_dan_checklist.ipynb
│   └── requirements.txt
├── hasil/
├── hasil_revisi/
│   ├── split_80_10_10/
│   ├── split_70_20_10/
│   ├── split_70_15_15/
│   ├── perbandingan_split/
│   ├── eda/
│   ├── training_final/
│   ├── model_terbaik/
│   ├── test/
│   └── analisis/
├── app.py
├── .gitignore
├── README_PENGERJAAN.md
└── README.md
```

| Notebook | Fungsi |
|---|---|
| 00 | Pemeriksaan dataset dan lingkungan |
| 01 | Audit dan split stratified |
| 02 | Eksplorasi data |
| 03 | Prapemrosesan dan augmentasi |
| 04_05 | Perbandingan split dan pelatihan final |
| 06_07 | Seleksi model dan evaluasi test |
| 08 | Analisis kesalahan dan efisiensi |
| 09 | Demo dan checklist |

## Cara menjalankan pada Windows (VS Code)

Clone repository jika memiliki akses, lalu masuk ke folder utama.

```powershell
git clone https://github.com/Rangga-Ari/Oxford-IIIT-Pet-Classification.git
cd Oxford-IIIT-Pet-Classification
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\NoteBook\requirements.txt ipykernel streamlit
```

Unduh dataset resmi dan ekstrak ke folder lokal:

```text
Dataset/
├── images/
└── annotations/
    ├── list.txt
    ├── trainval.txt
    └── test.txt
```

Pilih kernel Python dari .venv di VS Code. Sesuaikan PROJECT_DIR pada pengaturan.ipynb dengan lokasi proyek. Jalankan notebook 00 hingga 09 secara berurutan.

UJI_CEPAT = True menggunakan mode kecil satu epoch; False untuk eksperimen penuh. Restart kernel setiap kali mengubah pengaturan.

**Reproduksi:** gunakan folder output baru yang terpisah dari hasil penelitian yang sudah selesai. Jangan mencampurkan checkpoint, konfigurasi, CSV atau penanda test dari run berbeda. Untuk menjalankan eksperimen penuh dari awal, jangan gunakan folder hasil_revisi yang sudah berisi penanda evaluasi test. Lihat [panduan pengerjaan](README_PENGERJAAN.md).

## Bobot model dan demo Streamlit

Bobot model tidak disimpan di GitHub. Letakkan checkpoint baseline final epoch 8 di:

```text
hasil_revisi/model_terbaik/best_model.pth
```

**Tautan bobot model terbaru:** belum dicantumkan; pemilik repository perlu menambahkan tautan Google Drive yang dapat diakses untuk checkpoint revisi.

Setelah checkpoint dan file pendukung tersedia, demo dapat dijalankan tanpa training ulang:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Buka http://localhost:8501. Unggah foto dan lihat prediksi utama, skor prediksi serta lima kelas teratas. Dataset lengkap tidak diperlukan untuk inferensi demo apabila checkpoint, class mapping, selection dan file hasil pendukung tersedia.

Model bersifat closed-set: hanya mengenal 37 ras. Foto hewan lain, benda, atau ras yang tidak dikenal masih dapat memperoleh prediksi salah, bahkan dengan confidence tinggi. Confidence softmax bukan ukuran accuracy keseluruhan. Demo localhost bukan website publik.

## Kesimpulan dan keterbatasan

Pada konfigurasi yang diuji, baseline dengan split 80-10-10 mencapai hasil validasi terbaik dan test accuracy 93,20%. Partial fine-tuning menambah jumlah parameter terlatih tetapi tidak memberikan peningkatan pada eksperimen ini. Keterbatasan meliputi satu rancangan pembagian data, kemungkinan near-duplicate yang belum diperiksa, kesalahan pada ras serupa, dan model closed-set. Penelitian berikutnya dapat mengevaluasi beberapa seed, data eksternal, augmentasi alternatif, serta deteksi input di luar kelas.

## Referensi

- Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012). *Cats and Dogs*. CVPR. [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).
- Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML. [Paper](https://arxiv.org/abs/1905.11946).
- [PyTorch](https://pytorch.org/) dan [Streamlit](https://streamlit.io/).
