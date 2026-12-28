import streamlit as st
import pandas as pd
import joblib

# Konfigurasi Halaman Web
st.set_page_config(
    page_title="Prediksi Serangan Hama Pertanian",
    page_icon="🌾",
    layout="centered"
)

# Judul dan Deskripsi Aplikasi
st.title("🌾 Sistem Deteksi Dini Risiko Serangan Hama Tanaman Padi")
st.markdown("""
Aplikasi berbasis **Machine Learning (Random Forest)** untuk memprediksi potensi serangan hama 
**Wereng Batang Cokelat (*Brown Planthopper*)** berdasarkan parameter kondisi lingkungan pertanian.
""")
st.divider()

# Memuat Model yang Sudah Dilatih
@st.cache_resource
def load_model():
    return joblib.load("model_prediksi_wereng.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}. Pastikan file 'model_prediksi_wereng.pkl' berada di folder yang sama.")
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
if st.button("🔍 Prediksi Potensi Serangan Hama", use_container_width=True, type="primary"):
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
    probabilitas = model.predict_proba(input_data)[0]
    potensi_persen = probabilitas[1] * 100

    st.divider()
    st.subheader("📋 Hasil Analisis Prediksi")

    if hasil_prediksi == 1:
        st.error(f"⚠️ **WASPADA! TERDETEKSI POTENSI SERANGAN HAMA WERENG (BROWN PLANTHOPPER)**")
        st.metric(label="Tingkat Probabilitas Serangan", value=f"{potensi_persen:.2f}%", delta="Risiko Tinggi", delta_color="inverse")
        st.info("💡 **Rekomendasi Tindakan:** Lakukan pemantauan intensif pada pangkal batang padi, atur pengairan berselang (intermittent), dan siapkan pengendalian hayati atau pestisida sesuai ambang kendali.")
    else:
        st.success(f"✅ **AMAN / TIDAK TERDETEKSI POTENSI SERANGAN HAMA WERENG**")
        st.metric(label="Tingkat Probabilitas Serangan", value=f"{potensi_persen:.2f}%", delta="Kondisi Aman", delta_color="normal")
        st.info("💡 **Rekomendasi Tindakan:** Kondisi lingkungan saat ini relatif aman dari ledakan populasi wereng. Tetap jaga kebersihan pematang sawah dan pemupukan berimbang.")

# Footer Identitas Mahasiswa
st.divider()
st.caption("Tugas Individual UAS Rekayasa Perangkat Lunak (RPL) | Safiatuddin")