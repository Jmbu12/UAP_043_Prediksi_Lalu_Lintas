
# 1. Import library
import pandas as pd
import numpy as np
import joblib
import os
import json

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Membaca dataset
df = pd.read_csv("Data/Metro_Interstate_Traffic_Volume.csv.gz")

print("Dataset berhasil dibaca!")
print(df.head())

# 3. Mengubah format tanggal
df["date_time"] = pd.to_datetime(df["date_time"])

# 4. Membuat fitur waktu
df["hour"] = df["date_time"].dt.hour
df["day"] = df["date_time"].dt.day
df["month"] = df["date_time"].dt.month
df["dayofweek"] = df["date_time"].dt.dayofweek

# 5. Memilih fitur dan target
features = [
    "hour", "day", "month", "dayofweek",
    "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "holiday"
]

target = "traffic_volume"

X = df[features]
y = df[target]

# 6. Membagi data training dan testing
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# 7. Preprocessing data
numeric_features = [
    "hour", "day", "month", "dayofweek",
    "temp", "rain_1h", "snow_1h", "clouds_all"
]

categorical_features = ["weather_main", "holiday"]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# 8. Membuat algoritma Machine Learning
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )
}

results = []
best_model = None
best_rmse = float("inf")
best_name = ""
best_metrics = {}

# 9. Training dan evaluasi model
for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    print(f"\nMelatih model {name}...")

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R2   : {r2:.4f}")

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    # Memilih model dengan RMSE terendah
    if rmse < best_rmse:
        best_rmse = rmse
        best_model = pipeline
        best_name = name

        best_metrics = {
            "algorithm": name,
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2)
        }

# 10. Membandingkan hasil model
result_df = pd.DataFrame(results)

print("\n=== HASIL PERBANDINGAN MODEL ===")
print(result_df.to_string(index=False))

# 11. Menyimpan model dan informasi evaluasi
os.makedirs("Models", exist_ok=True)

joblib.dump(best_model, "Models/best_model.pkl")

with open("Models/model_metrics.json", "w") as file:
    json.dump(best_metrics, file, indent=4)

print("\n=== MODEL TERBAIK ===")
print(f"Model terbaik : {best_name}")
print(f"MAE           : {best_metrics['mae']:.2f}")
print(f"RMSE          : {best_metrics['rmse']:.2f}")
print(f"R2            : {best_metrics['r2']:.4f}")

print("\nModel dan informasi evaluasi berhasil disimpan!")
