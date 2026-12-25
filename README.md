# TrafficPredict — Prediksi Volume Lalu Lintas

**Perbandingan Algoritma Random Forest dan XGBoost untuk Prediksi Volume Lalu Lintas Berdasarkan Waktu dan Kondisi Lingkungan.**

Proyek Ujian Akhir Praktikum Pembelajaran Mesin.

Kategori: Transportasi · Machine Learning · Data Tabular  
Aplikasi: TrafficPredict (Streamlit)  
Algoritma: Random Forest Regressor dan XGBoost Regressor

---

# A. Deskripsi Proyek

Volume lalu lintas merupakan salah satu aspek penting dalam pengelolaan transportasi. Kepadatan kendaraan dapat berubah berdasarkan waktu, kondisi cuaca, dan faktor lingkungan lainnya.

TrafficPredict merupakan proyek Machine Learning yang dikembangkan untuk memprediksi volume lalu lintas berdasarkan informasi waktu dan kondisi lingkungan menggunakan algoritma Random Forest dan XGBoost.

Model yang telah dilatih diimplementasikan ke dalam aplikasi web berbasis Streamlit sehingga pengguna dapat memasukkan kondisi tertentu dan memperoleh estimasi volume lalu lintas secara interaktif.

## Tujuan Proyek

1. Menganalisis hubungan antara waktu, kondisi lingkungan, dan volume lalu lintas.
2. Menerapkan algoritma Random Forest dan XGBoost untuk memprediksi volume lalu lintas.
3. Membandingkan performa kedua algoritma menggunakan metrik evaluasi.
4. Menentukan model dengan performa terbaik.
5. Mengembangkan dashboard interaktif untuk melakukan prediksi volume lalu lintas.

## Dataset

Dataset yang digunakan adalah **Metro Interstate Traffic Volume** dari UCI Machine Learning Repository.

| Informasi | Keterangan |
|---|---|
| Nama Dataset | Metro Interstate Traffic Volume |
| Topik | Transportasi dan lalu lintas |
| Jenis Data | Tabular |
| Sumber | UCI Machine Learning Repository |
| Format File | CSV.GZ |
| File | Metro_Interstate_Traffic_Volume.csv.gz |
| Target Prediksi | traffic_volume |
| Jenis Permasalahan | Regresi |

Sumber dataset: [UCI Machine Learning Repository – Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)

## Fitur Dataset

| Fitur | Keterangan |
|---|---|
| date_time | Tanggal dan waktu pengamatan |
| temp | Suhu udara dalam Kelvin |
| rain_1h | Curah hujan dalam satu jam |
| snow_1h | Jumlah salju dalam satu jam |
| clouds_all | Persentase tutupan awan |
| weather_main | Kondisi cuaca utama |
| holiday | Informasi hari libur |
| traffic_volume | Jumlah kendaraan yang tercatat |

Selain fitur asli, dilakukan pembuatan fitur waktu (Feature Engineering), yaitu:

- hour: Jam pengamatan.
- day: Hari dalam bulan.
- month: Bulan pengamatan.
- dayofweek: Hari dalam minggu.

## Fitur Aplikasi

- Dashboard prediksi volume lalu lintas menggunakan Streamlit.
- Input tanggal dan waktu pengamatan.
- Input suhu, curah hujan, salju, dan tutupan awan.
- Pilihan kondisi cuaca dan hari libur.
- Prediksi estimasi volume lalu lintas dalam satuan kendaraan per jam.
- Menggunakan model terbaik hasil perbandingan algoritma.

---

# B. Langkah-langkah Instalasi

## Teknologi dan Dependensi

Proyek dikembangkan menggunakan Python dengan beberapa library berikut:

| Teknologi | Fungsi |
|---|---|
| Python | Bahasa pemrograman |
| Pandas | Pengolahan dataset |
| NumPy | Operasi numerik |
| Scikit-learn | Preprocessing dan Random Forest |
| XGBoost | Algoritma XGBoost |
| Matplotlib | Visualisasi data |
| Seaborn | Visualisasi statistik |
| Joblib | Penyimpanan dan pemuatan model |
| Streamlit | Pembuatan dashboard interaktif |

## Struktur Proyek

```text
Prediksi_Lalu_Lintas/
│
├── Data/
│   └── Metro_Interstate_Traffic_Volume.csv.gz
│
├── Models/
│   └── best_model.pkl
│
├── main.py
├── app.py
├── requirements.txt
└── README.md
```

## Instalasi pada Windows

**1. Clone Repository**

```bash
git clone https://github.com/USERNAME/Prediksi_Lalu_Lintas.git
```

Masuk ke direktori proyek:

```bash
cd Prediksi_Lalu_Lintas
```

**2. Membuat Virtual Environment**

```bash
python -m venv .venv
```

Aktifkan virtual environment:

```powershell
.venv\Scripts\activate
```

**3. Install Dependensi**

```bash
python -m pip install -r requirements.txt
```

**4. Menjalankan Training Model**

```bash
python main.py
```

Program akan melakukan preprocessing, melatih model Random Forest dan XGBoost, membandingkan hasil evaluasi, kemudian menyimpan model terbaik ke folder `Models/`.

**5. Menjalankan Dashboard**

```bash
python -m streamlit run app.py
```

**6. Membuka Aplikasi**

Buka browser dan akses:

http://localhost:8501

## Training Ulang Model

Apabila ingin melakukan pelatihan ulang, pastikan dataset tersedia pada folder `Data/`.

Jalankan:

```bash
python main.py
```

Hasil model terbaik akan disimpan pada:

```text
Models/best_model.pkl
```

File tersebut kemudian digunakan oleh aplikasi Streamlit untuk melakukan prediksi.

---

# C. Deskripsi Model

Proyek ini menggunakan dua algoritma Machine Learning berbasis ensemble learning, yaitu Random Forest Regressor dan XGBoost Regressor.

## 1. Random Forest Regressor

Random Forest merupakan algoritma Machine Learning yang menggunakan beberapa Decision Tree untuk menghasilkan prediksi.

Setiap pohon menghasilkan prediksi masing-masing, kemudian hasilnya digabungkan untuk memperoleh nilai prediksi akhir.

Pada proyek ini, Random Forest digunakan untuk memprediksi jumlah kendaraan berdasarkan fitur waktu dan kondisi lingkungan.

## 2. XGBoost Regressor

XGBoost merupakan algoritma gradient boosting yang membangun model secara bertahap.

Setiap pohon berikutnya berusaha memperbaiki kesalahan prediksi dari pohon sebelumnya. Algoritma ini banyak digunakan untuk menangani data tabular dan mempelajari hubungan yang kompleks antarfitur.

Pada proyek ini, XGBoost digunakan sebagai pembanding Random Forest untuk memperoleh model dengan hasil prediksi terbaik.

## Alur Pemodelan

```mermaid
flowchart TD
    A[Dataset Metro Interstate Traffic Volume] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Pembagian Data Training dan Testing]
    D --> E[Random Forest Regressor]
    D --> F[XGBoost Regressor]
    E --> G[Evaluasi Model]
    F --> G
    G --> H[Perbandingan Hasil]
    H --> I[Pemilihan Model Terbaik]
    I --> J[Penyimpanan Model]
    J --> K[Dashboard Streamlit]
    K --> L[Hasil Prediksi Volume Lalu Lintas]
```

## Tahapan Pemodelan

1. **Data Preprocessing:** Membaca dataset, mengubah format tanggal, dan menangani missing value.
2. **Feature Engineering:** Membuat fitur tambahan berdasarkan tanggal dan waktu.
3. **Data Splitting:** Membagi data menjadi 80% data training dan 20% data testing berdasarkan urutan waktu.
4. **Model Training:** Melatih Random Forest dan XGBoost.
5. **Model Evaluation:** Mengevaluasi hasil prediksi menggunakan MAE, RMSE, dan R².
6. **Model Selection:** Memilih model dengan hasil evaluasi terbaik.
7. **Model Deployment:** Menggunakan model terbaik pada aplikasi Streamlit.

---

# D. Hasil dan Analisis

## Metrik Evaluasi

Evaluasi dilakukan menggunakan tiga metrik regresi:

- **MAE (Mean Absolute Error):** Mengukur rata-rata selisih absolut antara nilai aktual dan hasil prediksi.
- **RMSE (Root Mean Squared Error):** Mengukur tingkat kesalahan prediksi dengan memberikan penalti lebih besar pada kesalahan yang tinggi.
- **R² (Coefficient of Determination):** Mengukur kemampuan model dalam menjelaskan variasi nilai target.

## Hasil Perbandingan Model

Berdasarkan proses training dan testing yang telah dilakukan, diperoleh hasil sebagai berikut:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 275.65 | 486.42 | 0.9389 |
| XGBoost | 266.91 | 468.73 | 0.9433 |

## Analisis Hasil

**Random Forest**

Random Forest memperoleh nilai MAE sebesar 275.65 dan RMSE sebesar 486.42. Nilai R² sebesar 0.9389 menunjukkan bahwa model mampu menjelaskan sekitar 93.89% variasi volume lalu lintas pada data pengujian.

**XGBoost**

XGBoost memperoleh nilai MAE sebesar 266.91 dan RMSE sebesar 468.73. Nilai R² sebesar 0.9433 menunjukkan bahwa model mampu menjelaskan sekitar 94.33% variasi volume lalu lintas pada data pengujian.

## Pemilihan Model Terbaik

Berdasarkan hasil perbandingan, XGBoost dipilih sebagai model terbaik karena:

1. Memiliki nilai MAE lebih rendah dibandingkan Random Forest.
2. Memiliki nilai RMSE lebih rendah dibandingkan Random Forest.
3. Memiliki nilai R² lebih tinggi dibandingkan Random Forest.

Dengan demikian, model XGBoost digunakan sebagai model utama pada aplikasi prediksi volume lalu lintas.

## Kesimpulan

Berdasarkan eksperimen yang telah dilakukan, algoritma XGBoost menghasilkan performa lebih baik dibandingkan Random Forest pada dataset Metro Interstate Traffic Volume.

Model XGBoost memperoleh MAE sebesar 266.91, RMSE sebesar 468.73, dan R² sebesar 0.9433.

Model terbaik kemudian disimpan dalam format Pickle dan diintegrasikan ke dalam aplikasi Streamlit. Aplikasi tersebut memungkinkan pengguna melakukan estimasi volume lalu lintas berdasarkan waktu dan kondisi lingkungan yang dimasukkan.

## Keterbatasan

- Prediksi bergantung pada pola yang terdapat dalam dataset historis.
- Hasil prediksi merupakan estimasi, bukan jumlah kendaraan aktual.
- Model belum menggunakan informasi lalu lintas secara real-time.
- Faktor lain seperti kecelakaan, pembangunan jalan, dan kondisi operasional jalan belum dimasukkan sebagai fitur.

---

# E. Tautan Proyek dan Demo

| Informasi | Tautan / Status |
|---|---|
| Repository GitHub | [TrafficPredict – GitHub] (https://github.com/Jmbu12/UAP_043_Prediksi_Lalu_Lintas.git) |
| Dataset | [UCI Repository](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) |
| Demo Lokal | http://localhost:8501 |
| Aplikasi Online | Belum tersedia |

Demo lokal hanya dapat diakses melalui komputer yang sedang menjalankan aplikasi Streamlit.

---

**TrafficPredict**  
Proyek Ujian Akhir Praktikum Pembelajaran Mesin.

Dikembangkan sebagai implementasi Machine Learning untuk analisis dan prediksi volume lalu lintas berdasarkan waktu dan kondisi lingkungan.
