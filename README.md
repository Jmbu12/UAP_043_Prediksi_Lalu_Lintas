
# Prediksi Volume Lalu Lintas Berdasarkan Waktu dan Kondisi Lingkungan Menggunakan Random Forest dan XGBoost

## A. Deskripsi Proyek

Proyek ini dibuat untuk memprediksi volume lalu lintas berdasarkan waktu
dan kondisi lingkungan menggunakan metode *Machine Learning*. Algoritma
yang digunakan adalah **Random Forest Regressor** dan **XGBoost
Regressor**.

Data yang digunakan berasal dari dataset **Metro Interstate Traffic
Volume** dari UCI Machine Learning Repository. Dataset berisi informasi
volume lalu lintas serta beberapa faktor yang dapat memengaruhinya,
seperti waktu, suhu, curah hujan, salju, tutupan awan, kondisi cuaca,
dan hari libur.

Tujuan proyek ini adalah membandingkan performa kedua algoritma,
menentukan model dengan hasil prediksi terbaik, dan menyediakan aplikasi
sederhana untuk mencoba prediksi volume lalu lintas.

## B. Dataset

-   **Nama dataset:** Metro Interstate Traffic Volume
-   **Sumber:** UCI Machine Learning Repository
-   **Tautan:**
    https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
-   **File dataset:** `Data/Metro_Interstate_Traffic_Volume.csv.gz`
-   **Target prediksi:** `traffic_volume`

Fitur yang digunakan dalam pemodelan:

  Fitur            Keterangan
  ---------------- ----------------------------
  `hour`           Jam pengamatan
  `day`            Tanggal dalam bulan
  `month`          Bulan pengamatan
  `dayofweek`      Hari dalam minggu
  `temp`           Suhu
  `rain_1h`        Curah hujan dalam satu jam
  `snow_1h`        Salju dalam satu jam
  `clouds_all`     Persentase tutupan awan
  `weather_main`   Kondisi cuaca utama
  `holiday`        Informasi hari libur

## C. Langkah-Langkah Instalasi dan Menjalankan Proyek

### 1. Persiapan

Pastikan Python dan Visual Studio Code sudah terpasang. Unduh atau clone
repositori proyek, kemudian buka folder proyek di Visual Studio Code.

### 2. Struktur Folder

Pastikan susunan folder proyek seperti berikut:

``` text
Prediksi_Lalu_Lintas/
├── Data/
│   └── Metro_Interstate_Traffic_Volume.csv.gz
├── Models/
│   ├── best_model.pkl
│   └── model_metrics.json
├── Results/
│   ├── model_comparison.csv
│   ├── perbandingan_mae.png
│   ├── perbandingan_rmse.png
│   ├── perbandingan_r2.png
│   └── prediksi_vs_aktual.png
├── main.py
├── app.py
├── requirements.txt
└── README.md
```

Folder `Models` dan `Results` beserta isinya akan dibuat saat program
pelatihan dijalankan. Folder `Data` harus berisi file dataset.

### 3. Instalasi Library

Buka terminal pada folder proyek, kemudian jalankan:

``` bash
pip install -r requirements.txt
```

### 4. Melatih dan Membandingkan Model

Jalankan perintah berikut:

``` bash
python main.py
```

Program akan membaca dataset, melakukan preprocessing, membagi data
menjadi data training dan testing secara berurutan, melatih Random
Forest dan XGBoost, menghitung metrik evaluasi, memilih model dengan
nilai RMSE terendah, serta menyimpan model dan grafik hasil evaluasi.

### 5. Menjalankan Aplikasi Dashboard

Setelah model berhasil dibuat, jalankan aplikasi dengan perintah:

``` bash
python -m streamlit run app.py
```

Aplikasi akan terbuka melalui browser. Jika tidak terbuka otomatis,
akses:

``` text
http://localhost:8501
```

Pengguna dapat memasukkan informasi waktu dan kondisi lingkungan untuk
memperoleh perkiraan volume lalu lintas.

## D. Deskripsi Model

Dua algoritma regresi digunakan dalam proyek ini:

### 1. Random Forest Regressor

Random Forest merupakan algoritma *ensemble learning* yang menggabungkan
hasil dari banyak pohon keputusan untuk menghasilkan prediksi. Hasil
prediksi diperoleh dari gabungan prediksi pohon-pohon tersebut.

### 2. XGBoost Regressor

XGBoost merupakan algoritma *gradient boosting* yang membangun pohon
keputusan secara bertahap. Setiap tahap berusaha memperbaiki kesalahan
prediksi dari tahap sebelumnya.

Kedua model menggunakan fitur dan pembagian data training-testing yang
sama agar hasil evaluasinya dapat dibandingkan.

## E. Hasil dan Analisis

Evaluasi dilakukan menggunakan tiga metrik, yaitu MAE, RMSE, dan R².

  Model                    MAE         RMSE           R²
  --------------- ------------ ------------ ------------
  Random Forest         275.65       486.42       0.9389
  XGBoost           **266.91**   **468.73**   **0.9433**

Berdasarkan hasil pengujian, XGBoost memperoleh hasil yang lebih baik
dibandingkan Random Forest.

-   **MAE:** XGBoost memiliki nilai kesalahan rata-rata sebesar 266.91
    kendaraan, lebih rendah daripada Random Forest sebesar 275.65.
-   **RMSE:** XGBoost memperoleh nilai 468.73, lebih rendah daripada
    Random Forest sebesar 486.42. Nilai RMSE yang lebih rendah
    menunjukkan kesalahan prediksi yang lebih kecil.
-   **R²:** XGBoost memperoleh nilai 0.9433 atau sekitar 94.33%,
    sedangkan Random Forest memperoleh 0.9389 atau sekitar 93.89%. Nilai
    R² menunjukkan seberapa baik model menjelaskan variasi pada data
    target.

Dengan demikian, **XGBoost dipilih sebagai model terbaik** karena
menghasilkan MAE dan RMSE yang lebih rendah serta R² yang lebih tinggi
pada data pengujian.

## F. Dokumentasi Hasil dan Visualisasi

Grafik berikut merupakan hasil evaluasi model yang dihasilkan oleh
`main.py`.

### 1. Perbandingan MAE

![Perbandingan MAE](Results/perbandingan_mae.png)

Grafik menunjukkan bahwa nilai MAE XGBoost lebih rendah daripada Random
Forest.

### 2. Perbandingan RMSE

![Perbandingan RMSE](Results/perbandingan_rmse.png)

Grafik menunjukkan bahwa XGBoost memiliki nilai RMSE lebih rendah,
sehingga kesalahan prediksinya lebih kecil berdasarkan metrik ini.

### 3. Perbandingan R²

![Perbandingan R2](Results/perbandingan_r2.png)

Grafik menunjukkan perbandingan nilai R² kedua model. XGBoost memperoleh
nilai sedikit lebih tinggi daripada Random Forest.

### 4. Prediksi vs Aktual

![Prediksi vs Aktual](Results/prediksi_vs_aktual.png)

Grafik membandingkan nilai volume lalu lintas aktual dengan hasil
prediksi model terbaik, yaitu XGBoost. Garis putus-putus merah
menunjukkan posisi prediksi yang sama dengan nilai aktual. Titik yang
semakin dekat dengan garis tersebut menunjukkan prediksi yang semakin
mendekati nilai aktual.

## G. File Hasil

Beberapa file hasil yang dihasilkan program:

  -----------------------------------------------------------------------
  File                                Keterangan
  ----------------------------------- -----------------------------------
  `Models/best_model.pkl`             Model terbaik yang telah dilatih

  `Models/model_metrics.json`         Informasi metrik model terbaik

  `Results/model_comparison.csv`      Tabel perbandingan hasil kedua
                                      model

  `Results/perbandingan_mae.png`      Grafik perbandingan MAE

  `Results/perbandingan_rmse.png`     Grafik perbandingan RMSE

  `Results/perbandingan_r2.png`       Grafik perbandingan R²

  `Results/prediksi_vs_aktual.png`    Grafik prediksi dibandingkan nilai
                                      aktual
  -----------------------------------------------------------------------

## H. Teknologi yang Digunakan

-   Python
-   Pandas dan NumPy
-   Scikit-learn
-   XGBoost
-   Matplotlib
-   Joblib
-   Streamlit

## I. Tautan Proyek dan Demo

-   **Repository GitHub:** https://github.com/Jmbu12/UAP_043_Prediksi_Lalu_Lintas.git 
-   **Demo aplikasi:** Aplikasi dijalankan secara lokal menggunakan
    Streamlit melalui `http://localhost:8501`.

------------------------------------------------------------------------

**Catatan:** Hasil evaluasi di atas mengikuti hasil eksekusi proyek pada
dataset dan konfigurasi model yang digunakan. Hasil dapat berubah
apabila dataset atau pengaturan model diubah.
