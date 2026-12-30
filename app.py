import streamlit as st
import pandas as pd
import joblib
import base64
import textwrap
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score,
)

FOLDER = Path(__file__).resolve().parent
from data_prep import FITUR, bagi_data, BATAS_TAHUN

# Konfigurasi Halaman Web
st.set_page_config(
    page_title="Prediksi Serangan Hama Pertanian",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(145deg, #c6e7cf 0%, #dcefd5 48%, #e9f4df 100%);
    color: #263e32;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #d3ebd4, #e5f1dc);
    border-right: 1px solid #bcd8be;
}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
h1, h2, h3 { color: #234d36 !important; }
[data-testid="stMainBlockContainer"], section.main .block-container {
    background: #fbfdf9;
    border: 1px solid #e4eee3;
    border-radius: 22px;
    box-shadow: 0 8px 28px rgba(45, 91, 56, 0.12);
    padding: 2rem 2.4rem;
    margin: 1.5rem auto 2rem;
    max-width: 1200px;
}
[data-testid="stSidebar"] [role="radiogroup"] {
    display: flex; flex-direction: column; align-items: stretch;
    gap: 10px; width: 100%;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    display: flex; align-items: center; box-sizing: border-box;
    width: 100%; min-height: 52px; padding: 12px 14px;
    border-radius: 12px; background: #f5fbf2;
    border: 1px solid #c5ddc3;
    box-shadow: 0 2px 6px rgba(45, 91, 56, 0.08);
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #e6f5e2; border-color: #8cbb92;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #d1ebd0; border: 1px solid #75ad80;
    box-shadow: 0 3px 8px rgba(45, 91, 56, 0.13);
    color: #245b37; font-weight: 600;
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
    width: 0; min-width: 0; opacity: 0; margin: 0; overflow: hidden;
}
.stButton > button {
    background-color: #388652; color: white; border-radius: 14px;
    border: none; font-weight: 600;
}
.stButton > button:hover { background-color: #296a3e; color: white; }
[data-testid="stMetric"], [data-testid="stDataFrame"] {
    border-radius: 12px;
}
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"], section.main .block-container {
        padding: 1rem; margin: 0.5rem;
    }
}
div[data-testid="stPyplot"] {
    max-width: 680px;
    margin: 0 auto;
}
div[data-testid="stPyplot"] img {
    width: 100%;
    height: auto;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🌾 Padi Monitor")
    st.caption("Sistem deteksi dini wereng")
    st.divider()
    st.markdown("### Navigasi")
    menu = st.radio(
        "Navigasi utama",
        ["Prediksi Wereng", "Lihat Dataset", "Evaluasi Model"],
        format_func=lambda nama: {
            "Prediksi Wereng": "Prediksi Wereng",
            "Lihat Dataset": "Lihat Dataset",
            "Evaluasi Model": "Evaluasi Model",
        }[nama],
        label_visibility="collapsed",
    )
    

if menu == "Prediksi Wereng":
    # Banner padi landscape dengan judul di bagian bawah
    gambar_padi = FOLDER / "padi.jpeg"
    gambar_base64 = base64.b64encode(gambar_padi.read_bytes()).decode("utf-8")

    st.markdown(
        textwrap.dedent(f"""
        <style>
        .padi-banner {{
            position: relative;
            width: 100%;
            max-width: 100%;
            height: clamp(140px, 22vw, 210px);
            overflow: hidden;
            border-radius: 12px;
            background: url("data:image/jpeg;base64,{gambar_base64}") center / cover no-repeat;
            margin-bottom: 16px;
        }}
        .padi-banner-bottom {{
            position: absolute;
            bottom: 0;
            left: 0;
            right: 0;
            min-height: 44%;
            display: flex;
            align-items: flex-end;
            padding: clamp(14px, 3vw, 26px);
            box-sizing: border-box;
            background: linear-gradient(to bottom, rgba(15, 35, 12, 0.10), rgba(10, 25, 8, 0.72));
            backdrop-filter: blur(3px);
            -webkit-backdrop-filter: blur(3px);
        }}
        .padi-banner-title {{
            color: white;
            font-size: clamp(16px, 2.1vw, 24px);
            font-weight: 700;
            line-height: 1.18;
            text-shadow: 0 1px 3px rgba(0, 0, 0, 0.4);
        }}
       
                    [data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
                    display: none !important;
                    }}
                    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
                    background: #e3f0e3 !important;
                    border: 1px solid #4a7c59 !important;
                    font-weight: 700 !important;
                    }}
        </style>
        <div class="padi-banner">
            <div class="padi-banner-bottom">
                <div class="padi-banner-title">Sistem Deteksi Dini Risiko Serangan Hama Tanaman Padi</div>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )
    st.markdown("Aplikasi berbasis **Machine Learning (Random Forest)** untuk memprediksi "
                "keberadaan hama **Wereng Batang Cokelat (*Brown Planthopper*)** "
                "berdasarkan parameter kondisi lingkungan pertanian.")
    st.divider()
    st.image(str(FOLDER / "wereng.jpeg"), width=250)

# Memuat Model yang Sudah Dilatih
@st.cache_resource
def load_model():
    return joblib.load(FOLDER / "model_prediksi_wereng.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}. Pastikan file 'model_prediksi_wereng.pkl' berada di folder yang sama.")
    st.stop()


# Pengolahan data sama dengan train.py.
@st.cache_data
def evaluasi_model(waktu_csv, waktu_model, _model):
    _, uji = bagi_data(FOLDER / "RICE.csv")
    prediksi = _model.predict(uji[FITUR])
    return uji["target"].to_numpy(), prediksi

if menu == "Evaluasi Model":
    st.subheader("Evaluasi Random Forest")
    st.caption(f"Data uji dimulai setelah {BATAS_TAHUN}. Data latih hanya memakai target sampai tahun tersebut.")
    try:
        nama_fitur = list(model.feature_names_in_)
        importance = pd.Series(model.feature_importances_, index=nama_fitur).sort_values()
        st.markdown("### Feature Importance")
        fig, ax = plt.subplots(figsize=(8, 4.2))
        importance.plot.barh(ax=ax, color="#43a047", edgecolor="#2e7d32")
        for i, v in enumerate(importance):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
        ax.set_xlim(0, importance.max() * 1.18)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.set_xlabel("Importance")
        ax.set_ylabel("Variabel")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Nilai menunjukkan kepentingan relatif fitur dalam model. "
                   "Nilai ini tidak menunjukkan hubungan sebab-akibat.")

        aktual, prediksi = evaluasi_model(
            (FOLDER / "RICE.csv").stat().st_mtime_ns,
            (FOLDER / "model_prediksi_wereng.pkl").stat().st_mtime_ns,
            model,
        )
        st.markdown("### Confusion Matrix")
        matriks = confusion_matrix(aktual, prediksi, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(6, 4))
        ConfusionMatrixDisplay(
            confusion_matrix=matriks,
            display_labels=["Negatif", "Positif"],
        ).plot(ax=ax, cmap="Blues", colorbar=True)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Data aktual")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        tn, fp, fn, tp = matriks.ravel()
        st.caption(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")
        st.markdown("### Ringkasan Evaluasi")
        kolom = st.columns(3)
        kolom[0].metric("Accuracy", f"{accuracy_score(aktual, prediksi):.1%}")
        kolom[1].metric("Precision", f"{precision_score(aktual, prediksi, zero_division=0):.1%}")
        kolom[2].metric("Recall", f"{recall_score(aktual, prediksi, zero_division=0):.1%}")
        st.metric("F1-score", f"{f1_score(aktual, prediksi, zero_division=0):.1%}")
        st.caption("Positif berarti wereng terdeteksi pada pengamatan berikutnya. "
                   "Hasil ini berasal dari data India dan belum divalidasi di Indonesia.")
    except Exception as e:
        st.error(f"Evaluasi gagal ditampilkan: {e}")
    st.stop()

if menu == "Lihat Dataset":
    st.subheader("📋 Dataset Wereng Batang Cokelat")
    try:
        df = pd.read_csv(FOLDER / "RICE.csv")
        df_wereng = df[df["PEST NAME"] == "Brownplanthopper"].copy()
        latih, uji = bagi_data(FOLDER / "RICE.csv")
        ringkasan = st.columns(4)
        ringkasan[0].metric("Data wereng", f"{len(df_wereng):,}".replace(",", "."))
        ringkasan[1].metric("Data latih", f"{len(latih):,}".replace(",", "."))
        ringkasan[2].metric("Data uji", f"{len(uji):,}".replace(",", "."))
        ringkasan[3].metric("Fitur input", len(FITUR))
        st.caption("Sumber data India. Data latih dan uji dihitung setelah pengolahan target "
                   "dan pembagian berdasarkan tahun.")
        dikeluarkan = len(df_wereng) - len(latih) - len(uji)
        st.caption(f"{dikeluarkan} baris tidak digunakan untuk pelatihan atau pengujian "
                   "karena tidak memenuhi syarat pengolahan data.")
        st.markdown("### Tabel Data Wereng")
        tabel = df_wereng.reset_index(drop=True)
        tabel.index = tabel.index + 1
        tabel.index.name = "No."
        st.dataframe(tabel, use_container_width=True)
    except Exception as e:
        st.warning(f"Dataset tidak bisa ditampilkan: {e}")
    st.stop()

if menu == "Prediksi Wereng":
    st.subheader("Masukkan Data Kondisi Lingkungan")
    # Form Input Parameter Lingkungan

    col1, col2 = st.columns(2)

    with col1:
        suhu_max = st.number_input("Suhu Maksimal - MaxT (°C)", min_value=0.0, max_value=50.0, value=31.0, step=0.1)
        rh1 = st.number_input("Kelembapan Pagi - RH1 (%)", min_value=0.0, max_value=100.0, value=74.0, step=0.5)
        rf = st.number_input("Curah Hujan - RF (mm)", min_value=0.0, max_value=500.0, value=10.0, step=0.5)

    with col2:
        suhu_min = st.number_input("Suhu Minimal - MinT (°C)", min_value=0.0, max_value=50.0, value=28.0, step=0.1)
        rh2 = st.number_input("Kelembapan Sore - RH2 (%)", min_value=0.0, max_value=100.0, value=70.0, step=0.5)
        ws = st.number_input("Kecepatan Angin - WS (km/jam)", min_value=0.0, max_value=100.0, value=4.5, step=0.1)

    st.write("")

    # Tombol Eksekusi Prediksi
    if st.button("🔍 Prediksi Keberadaan Wereng", use_container_width=True, type="primary"):
        # Susun DataFrame sesuai persis dengan kolom saat training di Colab
        input_data = pd.DataFrame([{
            "MaxT": suhu_max,
            "MinT": suhu_min,
            "RH1(%)": rh1,
            "RH2(%)": rh2,
            "RF(mm)": rf,
            "WS(kmph)": ws
        }])

        # Melakukan Prediksi
        hasil_prediksi = model.predict(input_data)[0]
        skor = model.predict_proba(input_data)[0][1] * 100

        st.divider()
        st.subheader("📋 Hasil Prediksi")

        if hasil_prediksi == 1:
            st.warning("⚠️ **Model memperkirakan wereng batang cokelat ADA pada pengamatan berikutnya.**")
            st.info("💡 **Saran:** Periksa pangkal batang padi di lapangan. Tentukan tindakan "
                    "berdasarkan hasil pengamatan dan ambang kendali, bukan dari prediksi ini saja.")
        else:
            st.success("✅ **Model memperkirakan wereng batang cokelat TIDAK ADA pada pengamatan berikutnya.**")
            st.info("💡 **Saran:** Tetap lakukan pemantauan rutin karena prediksi bisa keliru.")

        st.metric(label="Skor model untuk kelas 'ada wereng'", value=f"{skor:.2f}%")
        st.caption("Skor belum dikalibrasi, jadi bukan peluang pasti. Model dilatih dengan data India "
                   "dan belum divalidasi untuk Indonesia.")
