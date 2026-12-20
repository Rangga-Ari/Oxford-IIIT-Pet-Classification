# Pet Breed Classification with EfficientNet-B0

Klasifikasi citra **37 ras kucing dan anjing** menggunakan dataset Oxford-IIIT Pet dan transfer learning EfficientNet-B0. Proyek ini merupakan penelitian untuk mata kuliah Kapita Selekta Sains Komputasi, mulai dari eksplorasi data, eksperimen model, hingga evaluasi dan implementasi demo prediksi.

## Hasil utama

| Metrik data uji (baseline terpilih) | Hasil |
|---|---:|
| Accuracy | **91,80%** |
| Precision (macro) | 91,90% |
| Recall (macro) | 91,74% |
| F1-score (macro) | 91,67% |
| Top-3 accuracy | 98,99% |
| Prediksi benar / seluruh data uji | 3.368 / 3.669 |
| Validation accuracy (epoch terbaik) | 94,20% |

Model dipilih hanya menggunakan data validasi. Data uji digunakan untuk evaluasi akhir, bukan untuk menentukan model atau ambang prediksi.

## Dataset

Dataset: [Oxford-IIIT Pet Dataset — Visual Geometry Group, University of Oxford](https://www.robots.ox.ac.uk/~vgg/data/pets/).

- 37 kelas ras: 12 ras kucing dan 25 ras anjing.
- 7.349 gambar beranotasi digunakan.
- Data trainval resmi dibagi secara stratified menjadi train (85%) dan validation (15%) dengan seed 42. Test menggunakan partisi resmi yang terpisah.
- Tidak ditemukan gambar hilang, gambar tidak dapat dibuka, atau duplikat file identik dalam audit. Near-duplicate belum diperiksa.
- Tiga gambar RGBA dikonversi menjadi RGB; 41 gambar JPG tanpa anotasi tidak digunakan.

| Split | Jumlah | Fungsi |
|---|---:|---|
| Train | 3.128 | Melatih model |
| Validation | 552 | Memilih model dan checkpoint terbaik |
| Test | 3.669 | Evaluasi akhir |
| **Total** | **7.349** | |

![Distribusi gambar per kelas](hasil/eda/jumlah_per_kelas.png)

## Metode

1. Validasi anotasi dan pembagian data yang dapat direproduksi.
2. Eksplorasi distribusi kelas, kualitas, serta ukuran citra.
3. Konversi RGB, resize 224 × 224 piksel, dan normalisasi ImageNet.
4. Augmentasi horizontal flip hanya untuk train; rotasi tambahan diuji pada eksperimen pertama. Validation dan test tidak diaugmentasi.
5. Transfer learning EfficientNet-B0 dengan bobot awal ImageNet serta classifier baru berisi 37 keluaran.
6. Pelatihan 10 epoch, batch size 32, optimizer Adam, dan cross-entropy loss. Setiap eksperimen dibandingkan terhadap baseline dengan seed dan split yang sama.
7. Seleksi checkpoint berdasarkan validation accuracy tertinggi, dengan validation loss terendah sebagai pemecah seri.
8. Evaluasi akhir menggunakan accuracy, precision, recall, F1-score, confusion matrix, top-3 accuracy, analisis kesalahan, dan efisiensi inferensi.

## Eksperimen dan pemilihan model

| Run | Perubahan terhadap baseline | Parameter dilatih | Epoch terbaik | Val. accuracy | Val. F1 (macro) | Val. loss |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | Backbone dibekukan; classifier dilatih | 47.397 | 9 | **94,20%** | **94,29%** | **0,1998** |
| Eksperimen 1 | Rotasi acak tambahan ±15° | 47.397 | 9 | 94,02% | 94,09% | 0,2167 |
| Eksperimen 2 | Partial fine-tuning blok features[6:] | 3.203.137 | 9 | 92,93% | 93,02% | 0,2682 |

Learning rate classifier sebesar 0,001 untuk seluruh skenario; blok backbone yang dibuka pada eksperimen 2 dilatih dengan learning rate 0,0001.

![Perbandingan validation loss dan validation accuracy](hasil/training/perbandingan_val.png)

Baseline dipilih karena memberikan validation accuracy tertinggi dan validation loss terendah pada checkpoint terbaik. Selisih baseline dan eksperimen 1 hanya satu prediksi benar pada 552 citra validasi, sehingga tidak cukup untuk menyimpulkan pengaruh rotasi secara umum. Eksperimen 2 mencapai training accuracy 100% pada epoch terbaik, tetapi validation accuracy lebih rendah dan validation loss berfluktuasi, mengindikasikan overfitting. Kesimpulan terbatas pada satu seed dan konfigurasi yang diuji.

Data lengkap: [experiment_results.csv](hasil/training/experiment_results.csv).

## Evaluasi akhir

![Confusion matrix pada data uji, dinormalisasi per baris](hasil/test/confusion_matrix.png)

Confusion matrix menunjukkan mayoritas prediksi benar. Kesalahan sering terjadi pada ras dengan karakteristik visual serupa.

| Ground truth | Prediksi | Jumlah kesalahan |
|---|---|---:|
| American Pit Bull Terrier | Staffordshire Bull Terrier | 20 |
| Birman | Ragdoll | 16 |
| American Pit Bull Terrier | American Bulldog | 16 |
| Egyptian Mau | Bengal | 15 |
| Ragdoll | Birman | 12 |
| British Shorthair | Russian Blue | 11 |

- [Metrik keseluruhan](hasil/test/test_metrics.json)
- [Precision, recall, F1-score, dan support per kelas](hasil/test/classification_report_per_kelas.csv)
- [Confusion matrix dalam angka](hasil/test/confusion_matrix.csv)
- [Prediksi data uji](hasil/test/test_predictions.csv)
- [Ground truth data uji](hasil/test/test_ground_truth.csv)
- [Kandidat kasus gagal](hasil/analisis/kandidat_kasus_gagal.csv)

Analisis kasus gagal dilakukan dengan memeriksa foto, label asli, prediksi, dan confidence. Dugaan penyebab seperti kemiripan ras, pose, pencahayaan, dan latar belakang harus didukung bukti visual; kandidat yang disediakan dipilih berdasarkan confidence tinggi dan bukan sampel acak semua kesalahan.

### Efisiensi model

| Metrik | Hasil |
|---|---:|
| Parameter total | 4.054.945 |
| Ukuran checkpoint | 16,49 MB |
| Latensi inferensi model | 18,35 ms/gambar |
| FPS model | 54,50 |
| Latensi termasuk pembacaan dan preprocessing | 20,38 ms/gambar |
| FPS termasuk pembacaan dan preprocessing | 49,08 |
| Perangkat | Intel Core i7-13620H, CPU, 10 thread PyTorch |
| Batch inferensi | 1 |

Angka efisiensi bergantung pada perangkat dan pengaturan pengukuran, sehingga bukan jaminan performa pada perangkat lain. Lihat [efficiency.json](hasil/test/efficiency.json).

## Struktur proyek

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
│   ├── split/
│   ├── eda/
│   ├── training/
│   ├── model_terbaik/
│   ├── test/
│   └── analisis/
├── .gitignore
└── README.md
```

Dataset, virtual environment, dan file bobot model (.pth) tidak disimpan dalam repository. Siapkan secara lokal.

## Cara menjalankan pada Windows (VS Code)

### 1. Siapkan proyek dan environment

Clone repository (jika memiliki akses), lalu buka folder utamanya di VS Code. Jalankan di PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\NoteBook\requirements.txt ipykernel
```

Install extension Python dan Jupyter di VS Code, kemudian pilih kernel .venv pada notebook.

### 2. Siapkan dataset

Unduh citra dan anotasi dari situs resmi Oxford-IIIT Pet Dataset. Ekstrak menjadi:

```text
Dataset/
├── images/
└── annotations/
    ├── list.txt
    ├── trainval.txt
    └── test.txt
```

### 3. Konfigurasi dan jalankan notebook

Buka `NoteBook/pengaturan.ipynb`. Sesuaikan `PROJECT_DIR` dengan lokasi folder utama pada komputer yang digunakan, misalnya:

```python
PROJECT_DIR = Path(r"C:\lokasi\Oxford-IIIT-Pet-Classification")
IMAGES_DIR = PROJECT_DIR / "Dataset" / "images"
ANN_DIR = PROJECT_DIR / "Dataset" / "annotations"
```

Pakai `UJI_CEPAT = True` untuk uji kecil (satu epoch) dan `False` untuk eksperimen penuh. Setelah menyimpan konfigurasi, restart kernel notebook dan jalankan dari tahap 00 secara berurutan.

**Reproduksi hasil:** folder `hasil/` di repository berisi hasil penelitian yang sudah selesai, termasuk penanda pengujian test. Untuk eksperimen penuh baru, gunakan direktori output terpisah (misalnya `hasil_reproduksi/`) dengan menyesuaikan `HASIL_DIR` dalam konfigurasi agar tidak mencampurkan checkpoint, CSV, dan penanda evaluasi lama. Jangan memakai test untuk menyetel model.

## Bobot model terpilih

Checkpoint baseline epoch 9 memiliki ukuran sekitar 16,49 MB dan disimpan terpisah dari GitHub. Tempatkan salinan checkpoint penelitian di:

```text
hasil/model_terbaik/best_model.pth
```

Tautan unduhan Google Drive akan ditambahkan setelah bobot diunggah pemilik repository.

## Demo web (pengembangan Streamlit)

Demo notebook tersedia pada `09_demo_dan_checklist.ipynb`. Versi website dirancang untuk mengunggah foto baru, menampilkan prediksi ras, dan lima kelas teratas tanpa training ulang.

Setelah file `app.py` ditambahkan di folder utama dan checkpoint terbaik tersedia pada lokasi di atas, jalankan:

```powershell
.\.venv\Scripts\python.exe -m pip install streamlit
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Buka alamat lokal yang muncul pada terminal (umumnya http://localhost:8501).

> Model bersifat closed-set: prediksi selalu berada dalam 37 ras yang dikenal. Foto benda, hewan lain, atau ras di luar dataset dapat tetap memperoleh skor tinggi. Confidence softmax bukan jaminan kebenaran, dan website lokal belum berarti telah dipublikasikan ke internet.

## Referensi

- Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012). *Cats and Dogs*. CVPR. [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).
- Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML. [Paper](https://arxiv.org/abs/1905.11946).
- [PyTorch](https://pytorch.org/) dan [Streamlit](https://streamlit.io/).
