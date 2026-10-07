import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["rms", "peak", "crest", "kurtosis", "skew", "fft_peak_hz", "fft_peak_amp"]

df = pd.read_csv(ROOT / "data/processed/features.csv")
X, y = df[FEATURES].values, df["label"].values        # numpy -> no feature-name warnings

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
scaler = StandardScaler().fit(Xtr)
rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(scaler.transform(Xtr), ytr)
print(classification_report(yte, rf.predict(scaler.transform(Xte))))

iso = IsolationForest(n_estimators=200, random_state=42).fit(scaler.transform(X[y == "healthy"]))
for lbl in sorted(set(y)):
    print(f"anomaly rate on {lbl}: {np.mean(iso.predict(scaler.transform(X[y == lbl])) == -1):.2%}")

joblib.dump(scaler, ROOT / "models/scaler.joblib")
joblib.dump(rf, ROOT / "models/rf_fault.joblib")
joblib.dump(iso, ROOT / "models/iso_forest.joblib")
json.dump(FEATURES, open(ROOT / "models/features.json", "w"))
print("artifacts saved")
