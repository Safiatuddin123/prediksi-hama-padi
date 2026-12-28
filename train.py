"""Latih ulang model wereng cokelat. Jalankan: python train.py (RICE.csv satu folder)."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

FITUR = ["MaxT", "MinT", "RH1(%)", "RH2(%)", "RF(mm)", "WS(kmph)"]
KELOMPOK = ["Location", "Collection Type"]
WAKTU = ["Observation Year", "Standard Week"]

# 1. Ambil HANYA baris wereng cokelat
data = pd.read_csv("RICE.csv")
data = data[data["PEST NAME"] == "Brownplanthopper"]

# 2. Urutkan, lalu ambil nilai hama pada pengamatan berikutnya di kelompok yang sama
data = data.sort_values(KELOMPOK + WAKTU).copy()
berikutnya = data.groupby(KELOMPOK)["Pest Value"].shift(-1)
data["target"] = (berikutnya > 0).astype(int)
data = data[berikutnya.notna()].dropna(subset=FITUR)  # baris terakhir tak punya target

# 3. Bagi berdasarkan waktu: latih s.d. 2009, uji setelahnya
latih = data[data["Observation Year"] <= 2009]
uji = data[data["Observation Year"] > 2009]

# 4. Latih model
model = RandomForestClassifier(
    n_estimators=400, max_features="sqrt", min_samples_leaf=2,
    class_weight="balanced", random_state=42,
)
model.fit(latih[FITUR], latih["target"])

# 5. Evaluasi dan simpan
prediksi = model.predict(uji[FITUR])
print("Data latih:", len(latih), "| Data uji:", len(uji))
print(confusion_matrix(uji["target"], prediksi))
print(classification_report(uji["target"], prediksi, digits=4))
for nama, nilai in zip(FITUR, model.feature_importances_):
    print(f"{nama}: {nilai:.4f}")
joblib.dump(model, "model_prediksi_wereng.pkl", compress=3)
