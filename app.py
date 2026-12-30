
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os


# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Traffic Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM CSS - BLACK & GOLD
# =========================================================

st.markdown("""
<style>

/* GLOBAL */
.stApp {
    background-color: #0B0B0D;
    color: #F5F5F5;
}

[data-testid="stMain"] {
    background-color: #0B0B0D;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #111113;
    border-right: 1px solid #51431F;
}

[data-testid="stSidebar"] * {
    color: #F5F5F5;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #D4AF37 !important;
}

/* TITLE */
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #D4AF37;
    margin-bottom: 5px;
}

.subtitle {
    color: #AAAAAA;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #D4AF37;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
}

/* GENERAL TEXT */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
    color: #D4AF37;
}

[data-testid="stMain"] p,
[data-testid="stMain"] label {
    color: #E0E0E0;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background-color: #18181B;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #51431F;
}

[data-testid="stMetricLabel"] {
    color: #D4AF37 !important;
}

[data-testid="stMetricValue"] {
    color: #F5D98B !important;
}

/* INPUT */
[data-testid="stMain"] input,
[data-testid="stMain"] textarea {
    background-color: #202024 !important;
    color: #FFFFFF !important;
    border: 1px solid #51431F !important;
}

/* SELECTBOX */
[data-testid="stMain"] [data-baseweb="select"] > div {
    background-color: #202024 !important;
    border: 1px solid #51431F !important;
}

[data-testid="stMain"] [data-baseweb="select"] span {
    color: #FFFFFF !important;
}

/* BUTTON */
.stButton > button {
    background: linear-gradient(135deg, #D4AF37, #B58B25);
    color: #111111 !important;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    background: #F5D98B;
    color: #000000 !important;
}

/* RESULT CARD */
.result-card {
    background-color: #18181B;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #D4AF37;
    border-left: 5px solid #D4AF37;
    margin-top: 15px;
}

/* INFO CARD */
.info-card {
    background-color: #18181B;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #51431F;
    margin-bottom: 10px;
}

/* DIVIDER */
hr {
    border-color: #51431F !important;
}

/* DATAFRAME */
[data-testid="stDataFrame"] {
    border: 1px solid #51431F;
    border-radius: 10px;
}

/* FOOTER */
.footer {
    text-align: center;
    color: #999999;
    font-size: 12px;
    padding: 25px;
    border-top: 1px solid #39301B;
    margin-top: 30px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. PATH FILE
# =========================================================

MODEL_PATH = "Models/best_model.pkl"
METRICS_PATH = "Models/model_metrics.json"

DATASET_PATH = "Data/Metro_Interstate_Traffic_Volume.csv.gz"

COMPARISON_PATH = "Results/model_comparison.csv"

PREDICTION_GRAPH_PATH = "Results/prediksi_vs_aktual.png"


# =========================================================
# 4. MEMUAT MODEL DAN DATA
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r") as file:
        return json.load(file)


@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH)


@st.cache_data
def load_weather_data():

    df = pd.read_csv(
        DATASET_PATH,
        usecols=["weather_main", "holiday"]
    )

    weather_options = sorted(
        df["weather_main"].dropna().unique().tolist()
    )

    holiday_options = sorted(
        df["holiday"].dropna().unique().tolist()
    )

    return weather_options, holiday_options


# MEMUAT SELURUH KEBUTUHAN

try:

    model = load_model()

    metrics = load_metrics()

    result_df = load_comparison()

    weather_options, holiday_options = load_weather_data()

except Exception as e:

    st.error(f"Gagal memuat aplikasi: {e}")
    st.stop()


# =========================================================
# 5. SIDEBAR NAVIGASI
# =========================================================

with st.sidebar:

    st.markdown("# 🚦 TRAFFIC AI")

    st.caption("TRAFFIC ANALYTICS SYSTEM")

    st.divider()

    st.markdown("### NAVIGASI")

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

    st.success(metrics["algorithm"])

    st.caption("Machine Learning Traffic Prediction")

    st.divider()

    st.caption("BLACK & GOLD EDITION")


# =========================================================
# 6. HALAMAN DASHBOARD
# =========================================================

if halaman == "🏠 Dashboard":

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

    # KPI

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "MODEL TERBAIK",
            metrics["algorithm"]
        )

    with col2:
        st.metric(
            "R² SCORE",
            f'{metrics["r2"] * 100:.2f}%'
        )

    with col3:
        st.metric(
            "RMSE",
            f'{metrics["rmse"]:,.2f}'
        )

    st.divider()

    st.markdown(
        '<div class="section-title">'
        '🔍 INPUT KONDISI LALU LINTAS'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Masukkan informasi waktu dan cuaca "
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

    # PREDIKSI

    if st.button(
        "🚀 PREDIKSI VOLUME KENDARAAN",
        type="primary",
        use_container_width=True
    ):

        date_time = pd.Timestamp.combine(
            tanggal,
            waktu
        )

        holiday_value = (
            np.nan
            if pilihan_hari_libur == "Tidak ada hari libur"
            else pilihan_hari_libur
        )

        input_data = pd.DataFrame([{

            "hour": date_time.hour,
            "day": date_time.day,
            "month": date_time.month,
            "dayofweek": date_time.dayofweek,

            # Celsius ke Kelvin
            "temp": suhu + 273.15,

            "rain_1h": hujan,
            "snow_1h": salju,
            "clouds_all": awan,
            "weather_main": cuaca,
            "holiday": holiday_value

        }])

        try:

            prediction = model.predict(input_data)[0]

            prediction = max(0, round(prediction))

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            st.subheader("📊 HASIL PREDIKSI")

            st.metric(
                "Estimasi Volume Kendaraan",
                f"{prediction:,} kendaraan/jam"
            )

            st.write(
                f"Tanggal: **{tanggal.strftime('%d-%m-%Y')}**"
            )

            st.write(
                f"Waktu: **{waktu.strftime('%H:%M')}**"
            )

            st.markdown("</div>", unsafe_allow_html=True)

            st.success("Prediksi berhasil dilakukan!")

            st.caption(
                "Hasil merupakan estimasi berdasarkan model "
                "Machine Learning, bukan jumlah kendaraan aktual."
            )

        except Exception as e:

            st.error(f"Prediksi gagal: {e}")

    st.divider()

    st.markdown(
        '<div class="section-title">'
        '📌 RINGKASAN MODEL'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        f"Model yang digunakan adalah **{metrics['algorithm']}** "
        f"dengan nilai R² sebesar "
        f"**{metrics['r2'] * 100:.2f}%**."
    )


# =========================================================
# 7. HALAMAN MODEL DAN EVALUASI
# =========================================================

elif halaman == "🤖 Model & Evaluasi":

    # HEADER

    st.markdown(
        '<div class="main-title">'
        'MODEL PERFORMANCE & EVALUATION'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Analisis performa, perbandingan algoritma, '
        'dan evaluasi model Machine Learning.'
        '</div>',
        unsafe_allow_html=True
    )

    # -----------------------------------------------------
    # A. PERFORMANCE OVERVIEW
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '📊 PERFORMANCE OVERVIEW'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "MODEL TERBAIK",
            metrics["algorithm"]
        )

    with col2:

        st.metric(
            "MAE",
            f'{metrics["mae"]:,.2f}'
        )

    with col3:

        st.metric(
            "RMSE",
            f'{metrics["rmse"]:,.2f}'
        )

    with col4:

        st.metric(
            "R² SCORE",
            f'{metrics["r2"] * 100:.2f}%'
        )

    st.success(
        f"🏆 Model terbaik berdasarkan RMSE terendah: "
        f"{metrics['algorithm']}"
    )

    st.divider()

    # -----------------------------------------------------
    # B. MODEL COMPARISON
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '⚖️ MODEL COMPARISON'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Perbandingan performa antara Random Forest "
        "dan XGBoost berdasarkan data testing."
    )

    comparison_display = result_df.copy()

    comparison_display["Status"] = comparison_display[
        "Model"
    ].apply(
        lambda name: (
            "🏆 Model Terbaik"
            if name == metrics["algorithm"]
            else "Model Pembanding"
        )
    )

    st.dataframe(
        comparison_display.style.format({
            "MAE": "{:.2f}",
            "RMSE": "{:.2f}",
            "R2": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # -----------------------------------------------------
    # C. INTERACTIVE CHARTS
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '📈 INTERACTIVE MODEL VISUALIZATION'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Pilih metrik evaluasi untuk melihat "
        "perbandingan performa setiap algoritma."
    )

    pilihan_metrik = st.selectbox(
        "Pilih Metrik Evaluasi",
        ["MAE", "RMSE", "R2"],
        format_func=lambda x: {
            "MAE": "MAE - Mean Absolute Error",
            "RMSE": "RMSE - Root Mean Squared Error",
            "R2": "R² - Coefficient of Determination"
        }[x]
    )

    chart_data = result_df.set_index("Model")[
        [pilihan_metrik]
    ]

    st.bar_chart(
        chart_data,
        color="#D4AF37",
        height=350
    )

    if pilihan_metrik == "MAE":

        st.info(
            "MAE mengukur rata-rata selisih absolut "
            "antara nilai aktual dan hasil prediksi. "
            "Semakin rendah nilainya, semakin baik."
        )

    elif pilihan_metrik == "RMSE":

        st.info(
            "RMSE mengukur besarnya kesalahan prediksi "
            "dengan memberikan penalti lebih besar "
            "pada kesalahan yang besar. "
            "Semakin rendah nilainya, semakin baik."
        )

    else:

        st.info(
            "R² menunjukkan seberapa baik model "
            "menjelaskan variasi pada data target. "
            "Semakin mendekati 1, semakin baik."
        )

    st.divider()

    # -----------------------------------------------------
    # D. DETAIL METRIK EVALUASI
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '📚 UNDERSTANDING EVALUATION METRICS'
        '</div>',
        unsafe_allow_html=True
    )

    with st.expander("MAE - Mean Absolute Error"):

        st.write(
            "MAE merupakan rata-rata nilai absolut "
            "dari selisih antara nilai aktual dan "
            "nilai prediksi."
        )

        st.latex(
            r"MAE = \frac{1}{n}"
            r"\sum_{i=1}^{n}|y_i-\hat{y}_i|"
        )

        st.write(
            "MAE yang lebih kecil menunjukkan "
            "rata-rata kesalahan prediksi yang lebih kecil."
        )

    with st.expander("RMSE - Root Mean Squared Error"):

        st.write(
            "RMSE merupakan akar dari rata-rata "
            "kuadrat kesalahan prediksi."
        )

        st.latex(
            r"RMSE = \sqrt{\frac{1}{n}"
            r"\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}"
        )

        st.write(
            "RMSE lebih sensitif terhadap kesalahan "
            "prediksi yang memiliki nilai besar."
        )

    with st.expander("R² - Coefficient of Determination"):

        st.write(
            "R² mengukur kemampuan model dalam "
            "menjelaskan variasi nilai target."
        )

        st.latex(
            r"R^2 = 1 - "
            r"\frac{SS_{res}}{SS_{tot}}"
        )

        st.write(
            "Nilai R² yang mendekati 1 menunjukkan "
            "kemampuan penjelasan model yang lebih baik."
        )

    st.divider()

    # -----------------------------------------------------
    # E. FEATURE IMPORTANCE
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '🎯 FEATURE IMPORTANCE'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Feature Importance menunjukkan kontribusi relatif "
        "setiap fitur dalam proses prediksi berdasarkan "
        "model yang terpilih."
    )

    try:

        trained_algorithm = model.named_steps["model"]

        preprocessor = model.named_steps["preprocessor"]

        importances = trained_algorithm.feature_importances_

        feature_names = preprocessor.get_feature_names_out()

        importance_df = pd.DataFrame({

            "Feature": feature_names,

            "Importance": importances

        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(10)

        importance_df["Feature"] = (
            importance_df["Feature"]
            .str.replace("num__", "", regex=False)
            .str.replace("cat__", "", regex=False)
        )

        importance_df = importance_df.set_index("Feature")

        st.bar_chart(
            importance_df,
            color="#D4AF37",
            horizontal=True,
            height=400
        )

        st.caption(
            "Menampilkan 10 fitur dengan nilai importance tertinggi."
        )

    except Exception as e:

        st.warning(
            f"Feature Importance tidak tersedia: {e}"
        )

    st.divider()

    # -----------------------------------------------------
    # F. ACTUAL VS PREDICTION
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '🔍 ACTUAL VS PREDICTION'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Visualisasi perbandingan nilai volume kendaraan "
        "aktual dengan hasil prediksi model terbaik."
    )

    if os.path.exists(PREDICTION_GRAPH_PATH):

        st.image(
            PREDICTION_GRAPH_PATH,
            caption=(
                "Perbandingan volume lalu lintas aktual "
                "dan hasil prediksi model terbaik."
            ),
            use_container_width=True
        )

        st.caption(
            "Garis diagonal pada grafik menunjukkan "
            "posisi prediksi yang sama dengan nilai aktual."
        )

    else:

        st.warning(
            "Grafik prediksi_vs_aktual.png belum ditemukan "
            "di folder Results."
        )

    st.divider()

    # -----------------------------------------------------
    # G. ALGORITHM INFORMATION
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '🧠 ALGORITHM INFORMATION'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🌳 Random Forest")

        st.write(
            "Random Forest adalah algoritma ensemble "
            "yang menggabungkan banyak Decision Tree "
            "untuk menghasilkan prediksi."
        )

        st.markdown("**Parameter yang digunakan:**")

        st.code("""
n_estimators = 100
random_state = 42
n_jobs = -1
        """)

    with col2:

        st.markdown("### ⚡ XGBoost")

        st.write(
            "XGBoost adalah algoritma boosting yang "
            "membangun pohon keputusan secara bertahap "
            "untuk memperbaiki kesalahan prediksi."
        )

        st.markdown("**Parameter yang digunakan:**")

        st.code("""
n_estimators = 100
max_depth = 6
learning_rate = 0.1
random_state = 42
        """)

    st.divider()

    # -----------------------------------------------------
    # H. AUTOMATIC EVALUATION INSIGHTS
    # -----------------------------------------------------


    required_columns = ["Model", "MAE", "RMSE", "R2"]

    # Memeriksa ketersediaan data
    if result_df is not None and not result_df.empty:

        if all(col in result_df.columns for col in required_columns):

            # Mengubah metrik menjadi angka
            evaluation_df = result_df.copy()

            for col in ["MAE", "RMSE", "R2"]:
                evaluation_df[col] = pd.to_numeric(
                    evaluation_df[col],
                    errors="coerce"
                )

            evaluation_df = evaluation_df.dropna(
                subset=["MAE", "RMSE", "R2"]
            )

            if not evaluation_df.empty:

                # Mencari model terbaik berdasarkan RMSE
                best_row = evaluation_df.loc[
                    evaluation_df["RMSE"].idxmin()
                ]

                best_model = best_row["Model"]
                best_mae = float(best_row["MAE"])
                best_rmse = float(best_row["RMSE"])
                best_r2 = float(best_row["R2"])

                # Mencari model pembanding
                other_models = evaluation_df[
                    evaluation_df["Model"] != best_model
                ]

                # Ringkasan hasil evaluasi
                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.subheader("🏆 Kesimpulan Hasil Evaluasi")

                st.success(
                    f"{best_model} merupakan model terbaik "
                    "berdasarkan nilai RMSE terendah."
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "BEST MAE",
                        f"{best_mae:,.2f}"
                    )

                with col2:
                    st.metric(
                        "BEST RMSE",
                        f"{best_rmse:,.2f}"
                    )

                with col3:
                    st.metric(
                        "BEST R² SCORE",
                        f"{best_r2 * 100:.2f}%"
                    )

                st.markdown("</div>", unsafe_allow_html=True)

                st.markdown("### 📊 ANALISIS PERFORMA MODEL")

                # 1. MAE
                st.markdown("**1. Mean Absolute Error (MAE)**")

                st.write(
                    f"Model {best_model} memiliki MAE sebesar "
                    f"{best_mae:,.2f}. Artinya, rata-rata "
                    "selisih absolut antara hasil prediksi "
                    "dan nilai aktual sebesar angka tersebut."
                )

                # 2. RMSE
                st.markdown("**2. Root Mean Squared Error (RMSE)**")

                st.write(
                    f"Nilai RMSE sebesar {best_rmse:,.2f}. "
                    "Semakin rendah nilai RMSE, semakin kecil "
                    "kesalahan prediksi model."
                )

                # 3. R2
                st.markdown("**3. R-Squared (R²)**")

                if best_r2 >= 0.90:

                    st.write(
                        f"Nilai R² sebesar {best_r2 * 100:.2f}% "
                        "menunjukkan bahwa model mampu menjelaskan "
                        "sebagian besar variasi pada data target."
                    )

                elif best_r2 >= 0.70:

                    st.write(
                        f"Nilai R² sebesar {best_r2 * 100:.2f}% "
                        "menunjukkan kemampuan model yang cukup baik "
                        "dalam menjelaskan variasi data."
                    )

                else:

                    st.write(
                        f"Nilai R² sebesar {best_r2 * 100:.2f}% "
                        "menunjukkan bahwa masih terdapat ruang "
                        "untuk meningkatkan kemampuan model."
                    )

                # 4. Perbandingan model
                if not other_models.empty:

                    other_row = other_models.loc[
                        other_models["RMSE"].idxmin()
                    ]

                    other_model = other_row["Model"]
                    other_rmse = float(other_row["RMSE"])

                    rmse_difference = other_rmse - best_rmse

                    st.markdown("**4. Perbandingan Algoritma**")

                    st.write(
                        f"Dibandingkan dengan {other_model}, "
                        f"{best_model} memiliki nilai RMSE "
                        f"{abs(rmse_difference):,.2f} lebih rendah."
                    )

                    if other_rmse > 0 and rmse_difference > 0:

                        improvement = (
                            rmse_difference / other_rmse
                        ) * 100

                        st.info(
                            f"RMSE {best_model} lebih rendah sekitar "
                            f"{improvement:.2f}% dibandingkan "
                            f"{other_model}."
                        )

                st.divider()

                # Kesimpulan akhir
                st.markdown("### 💡 FINAL EVALUATION")

                st.markdown(
                    f"""
                    <div class="info-card">
                        Berdasarkan hasil evaluasi, <b>{best_model}</b>
                        menjadi algoritma terbaik di antara model
                        yang diuji berdasarkan nilai RMSE terendah.

                        Model memperoleh MAE sebesar
                        <b>{best_mae:,.2f}</b>, RMSE sebesar
                        <b>{best_rmse:,.2f}</b>, dan R² sebesar
                        <b>{best_r2 * 100:.2f}%</b>.

                        Dengan hasil tersebut, model dapat digunakan
                        untuk melakukan estimasi volume kendaraan
                        berdasarkan fitur waktu dan kondisi cuaca.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.warning(
                    "Data evaluasi tidak memiliki nilai metrik numerik yang valid."
                )

        else:

            st.error(
                "Kolom evaluasi tidak lengkap. "
                "Dibutuhkan Model, MAE, RMSE, dan R2."
            )

    else:

        st.warning(
            "Data perbandingan model tidak ditemukan atau kosong."
        )

    st.caption(
        "Evaluation Insights dibuat otomatis berdasarkan hasil "
        "evaluasi model yang sudah tersimpan. Tidak melakukan "
        "training ulang."
    )


# =========================================================
# 8. HALAMAN TENTANG PROJECT
# =========================================================

elif halaman == "ℹ️ Tentang Project":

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

    st.markdown("## 🚦 TRAFFIC VOLUME PREDICTION")

    st.write(
        """
        Project ini merupakan aplikasi prediksi volume lalu lintas
        menggunakan teknologi Machine Learning.

        Sistem memanfaatkan informasi waktu dan kondisi cuaca
        untuk memperkirakan jumlah kendaraan yang melintas.
        """
    )

    st.divider()

    st.markdown("## 📂 INFORMASI DATASET")

    st.markdown("**Metro Interstate Traffic Volume**")

    st.write(
        "Dataset berisi informasi volume lalu lintas "
        "beserta kondisi cuaca dan waktu pengamatan."
    )

    st.divider()

    st.markdown("## ⚙️ TEKNOLOGI YANG DIGUNAKAN")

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

    st.markdown("## 📌 FITUR PREDIKSI")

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

    st.markdown("## 🎯 TUJUAN PROJECT")

    st.write(
        "Membangun sistem prediksi volume kendaraan "
        "yang dapat membantu memperkirakan kondisi "
        "lalu lintas berdasarkan data historis "
        "dan kondisi lingkungan."
    )


# =========================================================
# 9. FOOTER
# =========================================================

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
