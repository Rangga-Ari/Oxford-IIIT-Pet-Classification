"""Web demo EfficientNet-B0 untuk klasifikasi 37 ras kucing dan anjing.

Simpan app.py di folder utama proyek; hasil dibaca dari hasil_revisi.
Jalankan: python -m streamlit run app.py
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from torch import nn
from torchvision import models, transforms

# Sama dengan konfigurasi notebook penelitian.
PROJECT_DIR = Path(__file__).resolve().parent
HASIL = PROJECT_DIR / "hasil_revisi"
MODEL_PATH = HASIL / "model_terbaik" / "best_model.pth"
SELECTION = HASIL / "perbandingan_split" / "selection_split.json"
try:
    split = json.loads(SELECTION.read_text())["split"]
except (OSError, ValueError, KeyError):
    split = "belum_terpilih"
CLASS_PATH = HASIL / split / "split" / "class_mapping.csv"
METRICS_PATH = HASIL / "test" / "test_metrics.json"
JUMLAH_KELAS = 37
UKURAN_GAMBAR = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
DEVICE = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((UKURAN_GAMBAR, UKURAN_GAMBAR)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


@st.cache_resource(show_spinner=False)
def load_classifier(model_path: str, class_path: str, model_mtime: int, class_mtime: int):
    """Muat model dan urutan label sekali, lalu gunakan ulang saat prediksi."""
    with open(class_path, encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["label"]))
    if [int(row["label"]) for row in rows] != list(range(JUMLAH_KELAS)):
        raise ValueError("class_mapping.csv harus memuat label 0 sampai 36 tepat satu kali.")

    # Tidak mengunduh ImageNet lagi; semua bobot berasal dari checkpoint penelitian.
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, JUMLAH_KELAS)
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(DEVICE).eval()
    return model, rows, checkpoint.get("epoch")


def predict_top5(model, image, rows):
    """Resize, normalisasi, inferensi, lalu ambil lima probabilitas tertinggi."""
    x = transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probabilities = torch.softmax(model(x), dim=1)[0].cpu()
        values, indices = probabilities.topk(5)
    return [
        {
            "nama": rows[int(idx)]["class_name"].replace("_", " ").title(),
            "spesies": rows[int(idx)].get("species_name", ""),
            "skor": float(value),
        }
        for value, idx in zip(values, indices)
    ]


def read_metrics():
    try:
        with METRICS_PATH.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


st.set_page_config(
    page_title="Pet Breed Classifier",
    page_icon="🐾",
    layout="wide",
)

st.title("Pet Breed Classifier")
st.write("Identifikasi ras kucing atau anjing dari foto menggunakan EfficientNet-B0.")

with st.sidebar:
    st.header("Tentang model")
    st.write("Split:", split)
    st.write("Oxford-IIIT Pet · 12 ras kucing dan 25 ras anjing")
    st.caption("Input 224 × 224 piksel • Inferensi CPU")
    metrics = read_metrics()
    if metrics.get("model"):
        st.write("Model terpilih:", str(metrics["model"]))
    if isinstance(metrics.get("accuracy"), (float, int)):
        st.metric("Akurasi data uji", f"{metrics['accuracy']:.2%}")
    if isinstance(metrics.get("f1_macro"), (float, int)):
        st.metric("Macro F1-score", f"{metrics['f1_macro']:.2%}")
    st.divider()
    st.caption("Aplikasi ini menggunakan bobot hasil penelitian; tidak melakukan training ulang.")

missing = [path for path in (MODEL_PATH, CLASS_PATH) if not path.is_file()]
if missing:
    st.error("File model atau label belum ditemukan.")
    for path in missing:
        st.code(str(path), language=None)
    st.info("Selesaikan notebook 06_07 pada mode penuh. Simpan app.py di folder utama proyek.")
    st.stop()

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Foto hewan")
    uploaded = st.file_uploader(
        "Pilih satu foto",
        type=["jpg", "jpeg", "png", "webp"],
        help="Gunakan foto kucing atau anjing yang jelas. Maksimum 20 MB.",
    )
    image = None
    if uploaded is not None:
        if uploaded.size > 20 * 1024 * 1024:
            st.error("Ukuran file melebihi 20 MB. Pilih foto yang lebih kecil.")
        else:
            try:
                with Image.open(io.BytesIO(uploaded.getvalue())) as source:
                    if source.width * source.height > 30_000_000:
                        raise ValueError("Resolusi foto terlalu besar. Perkecil foto terlebih dahulu.")
                    image = source.convert("RGB")
                st.image(image, caption=f"{image.width} × {image.height} piksel", width="stretch")
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
                st.error(f"Foto tidak dapat dibuka: {exc}")

with right:
    st.subheader("Hasil klasifikasi")
    if image is None:
        st.info("Unggah foto untuk menampilkan lima prediksi ras teratas.")
    else:
        try:
            with st.spinner("Menganalisis foto..."):
                model, classes, epoch = load_classifier(
                    str(MODEL_PATH),
                    str(CLASS_PATH),
                    MODEL_PATH.stat().st_mtime_ns,
                    CLASS_PATH.stat().st_mtime_ns,
                )
                results = predict_top5(model, image, classes)

            best = results[0]
            species_name = {"cat": "Kucing", "dog": "Anjing"}.get(best["spesies"], "")
            st.success(f"Prediksi utama: **{best['nama']}**")
            if species_name:
                st.caption(f"Spesies berdasarkan kelas prediksi: {species_name}")
            st.metric("Skor prediksi teratas", f"{best['skor']:.2%}")

            st.subheader("Top-5 prediksi")
            for i, result in enumerate(results, start=1):
                st.progress(
                    min(1.0, max(0.0, result["skor"])),
                    text=f"{i}. {result['nama']} · {result['skor']:.2%}",
                )
            if epoch is not None:
                st.caption(f"Checkpoint: epoch {epoch}")
        except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
            st.error("Model tidak dapat digunakan. Periksa checkpoint dan class mapping.")
            st.code(str(exc), language=None)

st.divider()
st.caption(
    "Batasan: model hanya mengenali 37 ras yang dipelajari. Foto hewan lain atau benda "
    "tetap dapat diprediksi sebagai salah satu ras tersebut. Skor softmax bukan jaminan "
    "prediksi benar, terutama untuk foto di luar dataset."
)
