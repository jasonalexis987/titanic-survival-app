"""Melatih model Titanic. Jalankan sekali dari terminal: python train_model.py

Training sengaja dipisah dari app.py supaya aplikasi hanya memuat model jadi
dan tidak melatih ulang setiap kali pengguna mengklik sesuatu.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
TARGET = "Survived"

# 1. Muat data, pisahkan fitur (X) dan target (y)
df = pd.read_csv(BASE / "data" / "train.csv")
X = df[FEATURES]
y = df[TARGET]

# 2. Stratified split: proporsi selamat/tidak selamat sama di train dan test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Isi nilai kosong. Median dan modus dihitung dari data train SAJA
#    supaya informasi dari data test tidak bocor ke model (data leakage).
fill_values = {
    "Age": X_train["Age"].median(),
    "Embarked": X_train["Embarked"].mode()[0],
}
X_train = X_train.fillna(fill_values)
X_test = X_test.fillna(fill_values)

# 4. Ubah kolom teks jadi angka 0/1, lalu samakan kolom test dengan train
X_train = pd.get_dummies(X_train, columns=["Sex", "Embarked"], dtype=int)
X_test = pd.get_dummies(X_test, columns=["Sex", "Embarked"], dtype=int)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# 5. Latih model. max_depth membatasi kedalaman pohon untuk mengurangi overfitting
model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluasi pada data test yang belum pernah dilihat model
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)
baseline = (y_test == 0).mean()  # akurasi jika selalu menebak "tidak selamat"
cm = confusion_matrix(y_test, pred)

print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")
print(f"Train accuracy: {model.score(X_train, y_train):.3f}")
print(f"Test accuracy : {accuracy:.3f}  (baseline: {baseline:.3f})")
print("Confusion matrix (rows = actual, columns = predicted):")
print(pd.DataFrame(
    cm,
    index=["Actual: did not survive", "Actual: survived"],
    columns=["Pred: did not survive", "Pred: survived"],
))

# 7. Simpan model dan hasil evaluasi
(BASE / "models").mkdir(exist_ok=True)
joblib.dump(model, BASE / "models" / "titanic.joblib")
metrics = {
    "accuracy": float(accuracy),
    "baseline": float(baseline),
    "n_test": len(y_test),
    "confusion_matrix": cm.tolist(),
}
(BASE / "models" / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("Saved: models/titanic.joblib, models/metrics.json")
