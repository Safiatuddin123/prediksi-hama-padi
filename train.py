"""Latih ulang model wereng: python train.py (RICE.csv satu folder)."""
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from data_prep import FITUR, bagi_data

FOLDER = Path(__file__).resolve().parent


def main():
    latih, uji = bagi_data(FOLDER / "RICE.csv")
    model = RandomForestClassifier(
        n_estimators=400, max_features="sqrt", min_samples_leaf=2,
        class_weight="balanced", random_state=42,
    )
    model.fit(latih[FITUR], latih["target"])
    prediksi = model.predict(uji[FITUR])
    print("Data latih:", len(latih), "| Data uji:", len(uji))
    print("Confusion matrix (baris aktual, kolom prediksi):")
    print(confusion_matrix(uji["target"], prediksi, labels=[0, 1]))
    print(classification_report(uji["target"], prediksi, labels=[0, 1],
                                target_names=["Negatif", "Positif"],
                                digits=4, zero_division=0))
    print("Feature importance:")
    for nama, nilai in zip(FITUR, model.feature_importances_):
        print(f"{nama}: {nilai:.4f}")
    joblib.dump(model, FOLDER / "model_prediksi_wereng.pkl", compress=3)


if __name__ == "__main__":
    main()