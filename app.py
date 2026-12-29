import streamlit as st
import base64
import pandas as pd
import joblib

# Konfigurasi Halaman Web
st.set_page_config(
    page_title="Prediksi Serangan Hama Pertanian",
    page_icon="🌾",
    layout="centered"
)

st.markdown("""
<style>
.stApp { background-color: #eef6e0; }
h1, h2, h3 { color: #1b4d1f !important; }
.stButton > button {
    background-color: #2e7d32;
    color: white;
    border-radius: 20px;
    border: none;
    padding: 10px 28px;
    font-weight: bold;
}
.stButton > button:hover { background-color: #1b4d1f; color: white; }
div[role="radiogroup"] label {
    background-color: #dcedc0;
    padding: 8px 20px;
    border-radius: 20px;
    margin-right: 10px;
}
</style>
""", unsafe_allow_html=True)

def img64(nama):
    with open(nama, "rb") as f:
        return base64.b64encode(f.read()).decode()

padi = img64("padi.jpeg")
wereng = img64("wereng.jpeg")

st.markdown(f"""
<style>
.sampul {{
    height: 280px;
    border-radius: 0 0 24px 24px;
    background-image: url("data:image/jpeg;base64,{{padi}}");
    background-size: cover;
    background-position: center;
    -webkit-mask-image: linear-gradient(to bottom, black 55%, transparent 100%);
    mask-image: linear-gradient(to bottom, black 55%, transparent 100%);
}}
.kepala {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-top: -90px;
    padding: 0 10px;
    position: relative;
}}
.kepala h1 {{ font-size: 34px; line-height: 1.15; margin: 0; max-width: 70%; }}
.kepala p {{ color: #444; margin-top: 8px; max-width: 70%; }}
.profil {{
    width: 150px; height: 150px;
    border-radius: 50%;
    object-fit: cover;
    border: 6px solid #eef6e0;
    flex-shrink: 0;
}}
</style>
<div class="sampul"></div>
<div class="kepala">
  <div>
    <h1>🌾 Sistem Deteksi Dini Risiko Serangan Hama Tanaman Padi</h1>
    <p>Aplikasi berbasis Machine Learning (Random Forest) untuk memprediksi keberadaan hama Wereng Batang Cokelat (Brown Planthopper) berdasarkan parameter kondisi lingkungan pertanian.</p>
  </div>
  <img class="profil" src="data:image/jpeg;base64,{{wereng}}">
</div>
""", unsafe_allow_html=True)

# Memuat Model yang Sudah Dilatih
@st.cache_resource
def load_model():
    return joblib.load("model_prediksi_wereng.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}. Pastikan file 'model_prediksi_wereng.pkl' berada di folder yang sama.")
    st.stop()

menu = st.radio("", ["Prediksi Wereng", "Lihat Dataset"], horizontal=True)

if menu == "Lihat Dataset":
    st.subheader("📋 Dataset Wereng Batang Cokelat")
    try:
        df = pd.read_csv("RICE.csv")
        df_wereng = df[df["PEST NAME"] == "Brownplanthopper"]
        st.write("Total data wereng coklat:", len(df_wereng), "baris")
        st.dataframe(df_wereng.head(100))
    except Exception as e:
        st.warning(f"Dataset tidak bisa ditampilkan: {e}")
    st.stop()


# Form Input Parameter Lingkungan
st.subheader("📊 Masukkan Data Kondisi Lingkungan")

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

# Footer Identitas Mahasiswa
st.divider()
st.caption("Tugas Individual UAS Rekayasa Perangkat Lunak (RPL) | Safiatuddin")