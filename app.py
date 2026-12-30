
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json


# ==================================================
# 1. KONFIGURASI HALAMAN
# ==================================================

st.set_page_config(
    page_title="Traffic Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM CSS - BLACK & GOLD THEME
# ==================================================

st.markdown("""
<style>

/* ================================================
   GLOBAL BACKGROUND
================================================ */

.stApp {
    background-color: #0B0B0D;
    color: #F5F5F5;
}

[data-testid="stMain"] {
    background-color: #0B0B0D;
}

/* Mengatur area konten */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}


/* ================================================
   SIDEBAR
================================================ */

[data-testid="stSidebar"] {
    background-color: #111113;
    border-right: 1px solid #493C1D;
}

[data-testid="stSidebar"] * {
    color: #F5F5F5;
}

[data-testid="stSidebar"] h1 {
    color: #D4AF37 !important;
    font-weight: 800;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #D4AF37 !important;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #A7A7A7 !important;
}

/* Radio navigasi */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #E5E5E5 !important;
}


/* ================================================
   JUDUL DAN SUBJUDUL
================================================ */

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #D4AF37 !important;
    margin-bottom: 5px;
}

.subtitle {
    color: #A7A7A7 !important;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #D4AF37 !important;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
}

/* Judul konten */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
    color: #D4AF37;
}

/* Teks umum */
[data-testid="stMain"] p,
[data-testid="stMain"] label {
    color: #E0E0E0;
}


/* ================================================
   METRIC CARDS
================================================ */

[data-testid="stMetric"] {
    background-color: #18181B;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #51431F;
    box-shadow: 0 4px 12px rgba(0,0,0,0.25);
}

[data-testid="stMetricLabel"] {
    color: #D4AF37 !important;
}

[data-testid="stMetricValue"] {
    color: #F5D98B !important;
}

[data-testid="stMetricDelta"] {
    color: #D4AF37 !important;
}


/* ================================================
   INPUT FORM
================================================ */

[data-testid="stMain"] input,
[data-testid="stMain"] textarea {
    background-color: #202024 !important;
    color: #FFFFFF !important;
    border: 1px solid #51431F !important;
    border-radius: 8px !important;
}

/* Selectbox */
[data-testid="stMain"] [data-baseweb="select"] > div {
    background-color: #202024 !important;
    border: 1px solid #51431F !important;
}

[data-testid="stMain"] [data-baseweb="select"] span {
    color: #F5F5F5 !important;
}

/* Dropdown menu */
[data-baseweb="popover"] {
    background-color: #202024 !important;
}

[data-baseweb="menu"] {
    background-color: #202024 !important;
}

[data-baseweb="menu"] * {
    color: #FFFFFF !important;
}

/* Date dan time input */
[data-testid="stDateInput"],
[data-testid="stTimeInput"] {
    color: #FFFFFF;
}

/* Slider */
[data-testid="stSlider"] {
    color: #D4AF37;
}

[data-testid="stSlider"] [role="slider"] {
    background-color: #D4AF37;
}


/* ================================================
   BUTTON
================================================ */

.stButton > button {
    background: linear-gradient(
        135deg,
        #D4AF37,
        #B58B25
    );

    color: #111111 !important;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 11px 20px;
    transition: 0.3s;
}

.stButton > button:hover {
    background: #F5D98B;
    color: #000000 !important;
    border: none;
    box-shadow: 0 0 15px rgba(212,175,55,0.25);
}

/* Tombol fokus */
.stButton > button:focus {
    border: 1px solid #F5D98B;
}


/* ================================================
   RESULT CARD
================================================ */

.result-card {
    background-color: #18181B;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #D4AF37;
    border-left: 5px solid #D4AF37;
    margin-top: 15px;
}


/* ================================================
   DATAFRAME DAN TABEL
================================================ */

[data-testid="stDataFrame"] {
    background-color: #18181B;
    border: 1px solid #51431F;
    border-radius: 10px;
}


/* ================================================
   ALERT DAN NOTIFIKASI
================================================ */

[data-testid="stAlert"] {
    border-radius: 10px;
}


/* ================================================
   DIVIDER
================================================ */

hr {
    border-color: #51431F !important;
}


/* ================================================
   FOOTER
================================================ */

.footer {
    text-align: center;
    color: #999999 !important;
    font-size: 12px;
    padding: 25px;
    border-top: 1px solid #39301B;
    margin-top: 30px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. MEMUAT MODEL DAN DATA
# ==================================================

@st.cache_resource
def load_model():

    return joblib.load(
        "Models/best_model.pkl"
    )


@st.cache_data
def load_metrics():

    with open(
        "Models/model_metrics.json",
        "r"
    ) as file:

        return json.load(file)


@st.cache_data
def load_comparison():

    return pd.read_csv(
        "Results/model_comparison.csv"
    )


@st.cache_data
def load_weather_data():

    df = pd.read_csv(
        "Data/Metro_Interstate_Traffic_Volume.csv.gz",
        usecols=[
            "weather_main",
            "holiday"
        ]
    )

    weather_options = sorted(
        df["weather_main"].dropna().unique().tolist()
    )

    holiday_options = sorted(
        df["holiday"].dropna().unique().tolist()
    )

    return weather_options, holiday_options


# Memuat seluruh kebutuhan aplikasi

try:

    model = load_model()

    metrics = load_metrics()

    result_df = load_comparison()

    weather_options, holiday_options = load_weather_data()

except Exception as e:

    st.error(
        f"Gagal memuat model atau dataset: {e}"
    )

    st.stop()


# ==================================================
# 4. SIDEBAR NAVIGASI
# ==================================================

with st.sidebar:

    st.markdown("# 🚦 TRAFFIC AI")

    st.caption(
        "TRAFFIC ANALYTICS SYSTEM"
    )

    st.divider()

    st.markdown("### MENU UTAMA")

    halaman = st.radio(
        "Pilih Halaman",
        [
            "🏠 Dashboard",
            "🤖 Model & Evaluasi",
            "ℹ️ Tentang Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### MODEL AKTIF")

    st.success(
        metrics["algorithm"]
    )

    st.caption(
        "Machine Learning Traffic Prediction"
    )

    st.divider()

    st.caption(
        "BLACK & GOLD EDITION"
    )


# ==================================================
# 5. HALAMAN DASHBOARD
# ==================================================

if halaman == "🏠 Dashboard":

    # HEADER

    st.markdown(
        '<div class="main-title">'
        'TRAFFIC PREDICTION DASHBOARD'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Prediksi volume kendaraan berdasarkan waktu '
        'dan kondisi cuaca menggunakan Machine Learning.'
        '</div>',
        unsafe_allow_html=True
    )


    # ----------------------------------------------
    # KPI CARDS
    # ----------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            label="MODEL TERBAIK",
            value=metrics["algorithm"]
        )

    with col2:

        st.metric(
            label="R² SCORE",
            value=f'{metrics["r2"] * 100:.2f}%'
        )

    with col3:

        st.metric(
            label="RMSE",
            value=f'{metrics["rmse"]:,.2f}'
        )


    st.divider()


    # ----------------------------------------------
    # FORM INPUT
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '🔍 INPUT KONDISI LALU LINTAS'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Masukkan informasi waktu dan kondisi cuaca "
        "untuk mendapatkan estimasi volume kendaraan."
    )


    col1, col2 = st.columns(2)


    with col1:

        tanggal = st.date_input(
            "📅 Tanggal Pengamatan"
        )

        waktu = st.time_input(
            "🕒 Waktu Pengamatan"
        )

        suhu = st.number_input(
            "🌡️ Suhu (°C)",
            min_value=-50.0,
            max_value=60.0,
            value=25.0,
            step=0.5
        )

        cuaca = st.selectbox(
            "🌤️ Kondisi Cuaca",
            weather_options
        )


    with col2:

        hujan = st.number_input(
            "🌧️ Curah Hujan (mm)",
            min_value=0.0,
            value=0.0,
            step=0.1
        )

        salju = st.number_input(
            "❄️ Curah Salju (mm)",
            min_value=0.0,
            value=0.0,
            step=0.1
        )

        awan = st.slider(
            "☁️ Persentase Awan (%)",
            min_value=0,
            max_value=100,
            value=40
        )

        pilihan_hari_libur = st.selectbox(
            "🎉 Hari Libur",
            ["Tidak ada hari libur"] + holiday_options
        )


    st.divider()


    # ----------------------------------------------
    # TOMBOL PREDIKSI
    # ----------------------------------------------

    if st.button(
        "🚀 PREDIKSI VOLUME KENDARAAN",
        type="primary",
        use_container_width=True
    ):

        # Menggabungkan tanggal dan waktu

        date_time = pd.Timestamp.combine(
            tanggal,
            waktu
        )


        # Menyiapkan nilai hari libur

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

            # Mengubah Celsius menjadi Kelvin
            "temp": suhu + 273.15,

            "rain_1h": hujan,

            "snow_1h": salju,

            "clouds_all": awan,

            "weather_main": cuaca,

            "holiday": holiday_value

        }])


        # Melakukan prediksi

        try:

            prediction = model.predict(
                input_data
            )[0]

            prediction = max(
                0,
                round(prediction)
            )


            # Menampilkan hasil prediksi

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            st.subheader(
                "📊 HASIL PREDIKSI"
            )

            st.metric(
                label="Estimasi Volume Kendaraan",
                value=f"{prediction:,} kendaraan/jam"
            )

            st.write(
                f"Tanggal pengamatan: "
                f"**{tanggal.strftime('%d-%m-%Y')}**"
            )

            st.write(
                f"Waktu pengamatan: "
                f"**{waktu.strftime('%H:%M')}**"
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

            st.success(
                "Prediksi berhasil dilakukan!"
            )

            st.caption(
                "Hasil merupakan estimasi berdasarkan model "
                "Machine Learning, bukan jumlah kendaraan aktual."
            )

        except Exception as e:

            st.error(
                f"Prediksi gagal dilakukan: {e}"
            )


    st.divider()


    # ----------------------------------------------
    # RINGKASAN MODEL
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '📌 RINGKASAN MODEL'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        f"Model yang digunakan untuk melakukan prediksi "
        f"adalah **{metrics['algorithm']}** dengan nilai "
        f"R² sebesar **{metrics['r2'] * 100:.2f}%**."
    )


# ==================================================
# 6. HALAMAN MODEL DAN EVALUASI
# ==================================================

elif halaman == "🤖 Model & Evaluasi":

    # HEADER

    st.markdown(
        '<div class="main-title">'
        'MODEL PERFORMANCE'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Perbandingan performa algoritma Machine Learning '
        'untuk prediksi volume lalu lintas.'
        '</div>',
        unsafe_allow_html=True
    )


    # ----------------------------------------------
    # MODEL TERBAIK
    # ----------------------------------------------

    st.success(
        f"🏆 Model terbaik berdasarkan RMSE terendah: "
        f"{metrics['algorithm']}"
    )


    # ----------------------------------------------
    # KPI EVALUASI
    # ----------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "MAE",
            f'{metrics["mae"]:,.2f}'
        )

    with col2:

        st.metric(
            "RMSE",
            f'{metrics["rmse"]:,.2f}'
        )

    with col3:

        st.metric(
            "R² SCORE",
            f'{metrics["r2"] * 100:.2f}%'
        )


    st.divider()


    # ----------------------------------------------
    # TABEL PERBANDINGAN
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '📋 PERBANDINGAN ALGORITMA'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Berikut merupakan hasil evaluasi "
        "Random Forest dan XGBoost."
    )

    st.dataframe(
        result_df.style.format({
            "MAE": "{:.2f}",
            "RMSE": "{:.2f}",
            "R2": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )


    st.divider()


    # ----------------------------------------------
    # GRAFIK MAE
    # ----------------------------------------------

    st.subheader(
        "📊 PERBANDINGAN MAE"
    )

    st.caption(
        "Semakin rendah nilai MAE, semakin kecil "
        "rata-rata kesalahan prediksi."
    )

    st.bar_chart(
        result_df.set_index("Model")["MAE"],
        color="#D4AF37"
    )


    # ----------------------------------------------
    # GRAFIK RMSE
    # ----------------------------------------------

    st.subheader(
        "📈 PERBANDINGAN RMSE"
    )

    st.caption(
        "RMSE yang lebih rendah menunjukkan "
        "kesalahan prediksi yang lebih kecil."
    )

    st.bar_chart(
        result_df.set_index("Model")["RMSE"],
        color="#F5D98B"
    )


    # ----------------------------------------------
    # GRAFIK R2
    # ----------------------------------------------

    st.subheader(
        "🎯 PERBANDINGAN R² SCORE"
    )

    st.caption(
        "Semakin mendekati 1, semakin baik "
        "kemampuan model menjelaskan variasi data."
    )

    st.bar_chart(
        result_df.set_index("Model")["R2"],
        color="#B58B25"
    )


    st.divider()


    # ----------------------------------------------
    # PENJELASAN ALGORITMA
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '🧠 ALGORITMA YANG DIGUNAKAN'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)


    with col1:

        st.markdown(
            "### 🌳 RANDOM FOREST"
        )

        st.write(
            "Random Forest merupakan algoritma ensemble "
            "yang menggabungkan banyak Decision Tree "
            "untuk menghasilkan prediksi."
        )

        st.markdown(
            "**Parameter utama:**"
        )

        st.code("""
n_estimators = 100
random_state = 42
n_jobs = -1
        """)


    with col2:

        st.markdown(
            "### ⚡ XGBOOST"
        )

        st.write(
            "XGBoost merupakan algoritma boosting "
            "yang membangun pohon keputusan secara "
            "bertahap untuk memperbaiki kesalahan "
            "prediksi sebelumnya."
        )

        st.markdown(
            "**Parameter utama:**"
        )

        st.code("""
n_estimators = 100
max_depth = 6
learning_rate = 0.1
random_state = 42
        """)


    st.divider()


    # ----------------------------------------------
    # KESIMPULAN EVALUASI
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '🏆 KESIMPULAN EVALUASI'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        f"Berdasarkan hasil evaluasi, algoritma "
        f"**{metrics['algorithm']}** dipilih sebagai "
        f"model terbaik karena menghasilkan nilai "
        f"RMSE paling rendah dibandingkan model lainnya."
    )


# ==================================================
# 7. HALAMAN TENTANG PROJECT
# ==================================================

elif halaman == "ℹ️ Tentang Project":

    # HEADER

    st.markdown(
        '<div class="main-title">'
        'ABOUT THIS PROJECT'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Informasi mengenai sistem prediksi volume lalu lintas.'
        '</div>',
        unsafe_allow_html=True
    )


    # ----------------------------------------------
    # DESKRIPSI PROJECT
    # ----------------------------------------------

    st.markdown(
        "## 🚦 TRAFFIC VOLUME PREDICTION"
    )

    st.write(
        """
        Project ini merupakan aplikasi prediksi volume lalu lintas
        menggunakan teknologi Machine Learning.

        Sistem memanfaatkan informasi waktu dan kondisi cuaca
        untuk memperkirakan jumlah kendaraan yang melintas.
        """
    )


    st.divider()


    # ----------------------------------------------
    # INFORMASI DATASET
    # ----------------------------------------------

    st.markdown(
        "## 📂 INFORMASI DATASET"
    )

    st.markdown(
        "**Metro Interstate Traffic Volume**"
    )

    st.write(
        "Dataset berisi informasi volume lalu lintas "
        "beserta kondisi cuaca dan waktu pengamatan."
    )


    st.divider()


    # ----------------------------------------------
    # TEKNOLOGI
    # ----------------------------------------------

    st.markdown(
        "## ⚙️ TEKNOLOGI YANG DIGUNAKAN"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        - Python
        - Pandas
        - NumPy
        - Scikit-learn
        """)

    with col2:

        st.markdown("""
        - XGBoost
        - Joblib
        - Matplotlib
        - Streamlit
        """)


    st.divider()


    # ----------------------------------------------
    # FITUR PREDIKSI
    # ----------------------------------------------

    st.markdown(
        "## 📌 FITUR PREDIKSI"
    )

    st.write("""
    1. Jam pengamatan.
    2. Tanggal pengamatan.
    3. Suhu udara.
    4. Curah hujan.
    5. Curah salju.
    6. Persentase awan.
    7. Kondisi cuaca.
    8. Informasi hari libur.
    """)


    st.divider()


    # ----------------------------------------------
    # TUJUAN PROJECT
    # ----------------------------------------------

    st.markdown(
        "## 🎯 TUJUAN PROJECT"
    )

    st.write(
        "Membangun sistem prediksi volume kendaraan "
        "yang dapat membantu memperkirakan kondisi "
        "lalu lintas berdasarkan data historis "
        "dan kondisi lingkungan."
    )


# ==================================================
# 8. FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    <b>TRAFFIC ANALYTICS</b>
    <br>
    Machine Learning Traffic Prediction System
    <br>
    Built with Python & Streamlit
    <br>
    BLACK & GOLD EDITION
</div>
""", unsafe_allow_html=True)
