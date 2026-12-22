
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

# 1. Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Volume Lalu Lintas",
    page_icon="🚗",
    layout="wide"
)

# 2. Judul aplikasi
st.title("🚗 Prediksi Volume Lalu Lintas")

st.write(
    "Prediksi volume kendaraan berdasarkan waktu "
    "dan kondisi cuaca menggunakan Machine Learning."
)

st.divider()

# 3. Memuat model dan informasi evaluasi
@st.cache_resource
def load_model():
    return joblib.load("Models/best_model.pkl")


@st.cache_data
def load_metrics():
    with open("Models/model_metrics.json", "r") as file:
        return json.load(file)


@st.cache_data
def load_weather_data():
    df = pd.read_csv(
        "Data/Metro_Interstate_Traffic_Volume.csv.gz",
        usecols=["weather_main", "holiday"]
    )

    weather_options = sorted(
        df["weather_main"].dropna().unique()
    )

    holiday_options = sorted(
        df["holiday"].dropna().unique()
    )

    return weather_options, holiday_options


try:
    model = load_model()
    metrics = load_metrics()
    weather_options, holiday_options = load_weather_data()

except Exception as e:
    st.error(f"Gagal memuat model atau dataset: {e}")
    st.stop()


# 4. Form input pengguna
st.subheader("Masukkan Kondisi Lalu Lintas")

col1, col2 = st.columns(2)

with col1:
    tanggal = st.date_input("Tanggal")

    waktu = st.time_input("Waktu")

    suhu = st.number_input(
        "Suhu (°C)",
        min_value=-50.0,
        max_value=60.0,
        value=25.0
    )

    cuaca = st.selectbox(
        "Kondisi Cuaca",
        weather_options
    )

with col2:
    hujan = st.number_input(
        "Curah Hujan (mm)",
        min_value=0.0,
        value=0.0
    )

    salju = st.number_input(
        "Curah Salju (mm)",
        min_value=0.0,
        value=0.0
    )

    awan = st.slider(
        "Persentase Awan (%)",
        min_value=0,
        max_value=100,
        value=40
    )

    pilihan_hari_libur = st.selectbox(
        "Hari Libur",
        ["Tidak ada hari libur"] + holiday_options
    )


# 5. Tombol prediksi
st.divider()

if st.button(
    "🔍 Prediksi Volume Lalu Lintas",
    type="primary"
):

    # Menggabungkan tanggal dan waktu
    date_time = pd.Timestamp.combine(
        tanggal,
        waktu
    )

    # Menyiapkan data hari libur
    holiday_value = (
        np.nan
        if pilihan_hari_libur == "Tidak ada hari libur"
        else pilihan_hari_libur
    )

    # Menyiapkan data input
    input_data = pd.DataFrame([{
        "hour": date_time.hour,
        "day": date_time.day,
        "month": date_time.month,
        "dayofweek": date_time.dayofweek,
        "temp": suhu + 273.15,
        "rain_1h": hujan,
        "snow_1h": salju,
        "clouds_all": awan,
        "weather_main": cuaca,
        "holiday": holiday_value
    }])

    # Melakukan prediksi
    prediction = model.predict(input_data)[0]

    # Membatasi hasil agar tidak negatif
    prediction = max(0, round(prediction))

    # Menampilkan hasil prediksi
    st.subheader("Hasil Prediksi")

    st.metric(
        label="Estimasi Volume Kendaraan",
        value=f"{prediction:,} kendaraan/jam"
    )

    st.success("Prediksi berhasil dilakukan!")


# 6. Informasi model Machine Learning
st.divider()

st.subheader("Informasi Model Machine Learning")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Algoritma",
        metrics["algorithm"]
    )

with col2:
    r2_value = f"{metrics['r2'] * 100:.2f}%"
    r2_value = r2_value.replace(".", ",")

    st.metric(
        "R²",
        r2_value
    )

with col3:
    rmse_value = f"{metrics['rmse']:,.2f}"
    rmse_value = (
        rmse_value
        .replace(",", "X")
        .replace(".", ",")
        .replace("X", ".")
    )

    st.metric(
        "RMSE",
        rmse_value
    )

st.caption(
    "Dataset: Metro Interstate Traffic Volume - "
    "UCI Machine Learning Repository"
)
