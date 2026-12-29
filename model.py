import joblib
from sklearn.tree import export_text

model = joblib.load("model_prediksi_wereng.pkl")

print(model)
print("Jumlah pohon:", model.n_estimators)
print("Kolom yang dipakai:", list(model.feature_names_in_))

print("\nKolom paling berpengaruh:")
for nama, nilai in sorted(zip(model.feature_names_in_, model.feature_importances_), key=lambda x: -x[1]):
    print(nama, round(nilai * 100, 2), "%")

print("\nIsi pohon pertama (3 tingkat aja):")
print(export_text(model.estimators_[0], feature_names=list(model.feature_names_in_), max_depth=3))