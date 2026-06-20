import sys
import os

# 1. PENCEGAHAN MODULE NOT FOUND: Paksa Python melihat Root Folder Proyek
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from retrieval.knowledge_engine import KnowledgeEngine
from explainability.gradcam import GradCAM

# Urutan indeks mutlak sesuai hasil kalkulasi bobot neural network model v1.keras kamu
CLASSES_15 = [
    'Cymbopogon Nardus (Serai)',
    'Daun Kari',                  # Indeks 1 (Ini yang ditebak oleh modelmu!)
    'Daun Jambu Biji',            # Indeks 2
    'Daun Kemangi',
    'Daun Kunyit',
    'Daun Mint',
    'Daun Pepaya',
    'Daun Sirih',
    'Daun Sirsak',
    'Ficus Septica (Awar-Awar)',
    'Lidah Buaya',
    'Physalis Angulata (Ceplukan)',
    'Teh Hijau',
    'begonia',
    'ciplukan'
]
db = KnowledgeEngine()

# ==============================================================================
# 3. INTERFACE UTAMA STREAMLIT (UI/UX)
# ==============================================================================
st.set_page_config(page_title="SIFLORA", layout="wide")

st.title("🌿 SIFLORA")
st.write("Sistem Identifikasi Flora dan Analisis Fitokimia Berbasis Deep Learning")

st.sidebar.header("⚙️ Status Kecerdasan Buatan")
MODEL_PATH = "exports/siflora_classifier_v1.keras"

@st.cache_resource
def load_my_model():
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)
    return None

model = load_my_model()

if model is not None:
    st.sidebar.success(f"🟢 Model Aktif: {MODEL_PATH} ({len(CLASSES_15)} Kelas Terkunci)")
else:
    st.sidebar.error("🔴 Model .keras tidak ditemukan di folder exports/")

st.sidebar.header("📸 Kontrol Masukan Citra")
input_method = st.sidebar.radio("Metode Input:", ("Unggah Berkas Gambar", "Gunakan Kamera Aktif"))

img_file = None
if input_method == "Unggah Berkas Gambar":
    img_file = st.sidebar.file_uploader("Pilih foto daun herbal...", type=["jpg", "jpeg", "png"])
else:
    img_file = st.sidebar.camera_input("Ambil snapshot daun")
# ==============================================================================
# 4. PROSES PREDIKSI & VISUALISASI
# ==============================================================================
if img_file is not None and model is not None:
    image = Image.open(img_file)
    img_array = np.array(image)

    img_resized = cv2.resize(img_array, (224, 224))
    img_tensor = np.expand_dims(img_resized, axis=0)

    # Layout dua kolom tanpa tab
    col1, col2 = st.columns(2)

    # =========================
    # KOLOM KIRI
    # =========================
    with col1:
        st.subheader("Sampel Citra Masukan")
        st.image(
            image,
            caption="Citra Lapangan",
            use_container_width=True
        )

    # =========================
    # KOLOM KANAN
    # =========================
    with col2:
        st.subheader("Hasil Analisis Botani & Fitokimia")

        predictions = model.predict(img_tensor, verbose=0)
        class_idx = np.argmax(predictions[0])
        confidence = predictions[0][class_idx] * 100

        predicted_label = CLASSES_15[class_idx]

        if confidence > 50:

            plant_info = db.get_plant_metadata(predicted_label)

            if plant_info:

                nama_indo = plant_info.get(
                    "indonesian_name",
                    plant_info.get("nama_indonesia", predicted_label)
                )

                nama_latin = plant_info.get(
                    "latin_name",
                    plant_info.get("nama_latin", "Varietas Herbal")
                )

                famili = plant_info.get(
                    "family",
                    plant_info.get("famili", "Unknown Family")
                )

                habitat = plant_info.get(
                    "habitat",
                    "Lingkungan Tropis"
                )

                senyawa = plant_info.get(
                    "phytochemicals",
                    plant_info.get("senyawa", "Senyawa Alami")
                )

                khasiat = plant_info.get(
                    "medicinal_use",
                    plant_info.get("khasiat", "Kesehatan")
                )

                iucn = plant_info.get(
                    "iucn_status",
                    "Least Concern"
                )

                st.success(
                    f"""
**Tanaman berhasil diidentifikasi sebagai {nama_indo}**
(*{nama_latin}*) dengan tingkat akurasi keyakinan sebesar
**{confidence:.2f}%**.

Tumbuhan ini merupakan bagian dari famili **{famili}**
yang berkembang baik di lingkungan **{habitat}**.

Berdasarkan analisis fitokimia, daunnya kaya akan
**{senyawa}** yang bermanfaat untuk **{khasiat}**.

Status konservasinya termasuk kategori **{iucn}**.
"""
                )

                c1, c2 = st.columns(2)

                with c1:
                    st.metric(
                        label="Suku Tanaman (Family)",
                        value=famili
                    )

                with c2:
                    st.metric(
                        label="Status Konservasi IUCN",
                        value=iucn
                    )

            else:
                st.warning(
                    f"⚠️ Deteksi: **{predicted_label}** "
                    f"({confidence:.2f}% Confidence)"
                )

                st.info(
                    "Metadata botani spesifik untuk varietas ini "
                    "belum tersedia pada database lokal."
                )

        else:
            st.error(
                "❌ Sistem gagal mengidentifikasi jenis daun herbal "
                "secara meyakinkan. Coba gunakan gambar yang lebih jelas "
                "dengan pencahayaan yang baik."
            )