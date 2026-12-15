# app.py - Deployment Streamlit: Prediksi Diagnosis Tumor Payudara (WDBC)
# Jalankan: streamlit run app.py   (file model_terbaik.pkl dan feature_info.json harus satu folder)
import json
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Prediksi Diagnosis Tumor Payudara",
    page_icon="🩺",
    layout="wide"
)

@st.cache_resource
def muat_model():
    model_path = BASE_DIR / "model_terbaik.pkl"
    info_path = BASE_DIR / "feature_info.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {model_path}"
        )

    if not info_path.exists():
        raise FileNotFoundError(
            f"File metadata tidak ditemukan: {info_path}"
        )

    model = joblib.load(model_path)

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    return model, info


model, info = muat_model()
fitur = info["fitur"]            # urutan & nama kolom SAMA PERSIS dengan saat pelatihan

st.title("🩺 Prediksi Diagnosis Tumor Payudara (WDBC)")
st.caption(f"Model: {info['model']} | {len(fitur)} fitur hasil seleksi korelasi | "
           "Dataset: Wisconsin Diagnostic Breast Cancer (UCI)")
st.warning("Aplikasi ini adalah proyek akademik untuk demonstrasi, BUKAN alat diagnosis medis. "
           "Hasil harus selalu dikonfirmasi oleh tenaga medis.")

# ---- pilihan pengisian awal (callback mengisi widget HANYA saat tombol ditekan)
def isi(sumber):
    for f in fitur:
        st.session_state[f"w_{f}"] = float(info[sumber][f])


for f in fitur:                                       # inisialisasi sekali (median data latih)
    st.session_state.setdefault(f"w_{f}", float(info["median"][f]))
c1, c2, c3 = st.columns(3)
c1.button("Isi contoh profil Benign", on_click=isi, args=("contoh_benign",))
c2.button("Isi contoh profil Malignant", on_click=isi, args=("contoh_malignant",))
c3.button("Reset ke median data", on_click=isi, args=("median",))

# ---- form input (dikelompokkan sesuai jenis ukuran)
kelompok = {"Rata-rata (mean)": "_mean", "Standard Error (se)": "_se", "Nilai Terburuk (worst)": "_worst"}
tabs = st.tabs(list(kelompok))
for tab, (judul, sufiks) in zip(tabs, kelompok.items()):
    with tab:
        cols = st.columns(3)
        daftar = [f for f in fitur if f.endswith(sufiks)]
        for i, f in enumerate(daftar):
            lo, hi = float(info["min"][f]), float(info["max"][f])
            cols[i % 3].number_input(f.replace("_", " "), min_value=0.0, max_value=hi * 2,
                                     step=(hi - lo) / 200, format="%.5f", key=f"w_{f}",
                                     help=f"Rentang data latih: {lo:.4g} - {hi:.4g}")

if st.button("Prediksi", type="primary"):
    data_baru = pd.DataFrame([[st.session_state[f"w_{f}"] for f in fitur]], columns=fitur)
    pred = int(model.predict(data_baru)[0])
    proba = float(model.predict_proba(data_baru)[0][1])
    luar = [f for f in fitur if not (info["min"][f] <= data_baru[f][0] <= info["max"][f])]
    if pred == 1:
        st.error(f"Prediksi: MALIGNANT (ganas) - probabilitas ganas {proba:.1%}")
    else:
        st.success(f"Prediksi: BENIGN (jinak) - probabilitas ganas {proba:.1%}")
    st.progress(min(max(proba, 0.0), 1.0))
    st.info("Rekomendasi: prediksi ganas -> rujuk untuk pemeriksaan lanjutan (biopsi/histopatologi). "
            "Prediksi jinak tetap perlu ditinjau klinisi, terutama bila probabilitas ganas mendekati 50%.")
    if luar:
        st.caption(f"Catatan: {len(luar)} nilai berada di luar rentang data latih "
                   f"({', '.join(luar[:4])}{'...' if len(luar) > 4 else ''}); prediksi kurang andal.")
