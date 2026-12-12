"""Train the fault classifier (Random Forest) and anomaly detector (Isolation Forest), and test them
honestly: on recordings the models never saw.

Evaluation: leave-one-load-out. CWRU has every class recorded at 4 motor loads (0-3 hp). Each fold
trains on 3 loads and tests on the 4th, so no recording (and no overlapping window) is in both train
and test. A random window split would let windows from the same recording leak into the test set
and report near-100% accuracy that does not hold on a new machine.

The final models are then trained on all data. Results go to models/metrics.json.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["rms", "peak", "crest", "kurtosis", "skew", "fft_peak_hz", "fft_peak_amp"]
CONTAMINATION = 0.03     # Isolation Forest flags about 3% of healthy training windows: sets the alarm threshold

df = pd.read_csv(ROOT / "data/processed/features.csv")
if "load_hp" not in df:
    raise SystemExit("features.csv is from the old extractor: run scripts/download_cwru.py and "
                     "scripts/extract_features.py first")
X, y, load = df[FEATURES].values, df["label"].values, df["load_hp"].values
labels = sorted(set(y))


def fit(Xtr, ytr):
    scaler = StandardScaler().fit(Xtr)
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1,
                                class_weight="balanced").fit(scaler.transform(Xtr), ytr)
    iso = IsolationForest(n_estimators=200, contamination=CONTAMINATION, random_state=42).fit(
        scaler.transform(Xtr[ytr == "healthy"]))
    return scaler, rf, iso


folds, all_true, all_pred = [], [], []
for hp in sorted(set(load)):
    tr, te = load != hp, load == hp
    if not (y[te] == "healthy").any() or len(set(y[te])) < len(labels):
        continue
    scaler, rf, iso = fit(X[tr], y[tr])
    pred = rf.predict(scaler.transform(X[te]))
    flagged = iso.predict(scaler.transform(X[te])) == -1
    healthy = y[te] == "healthy"
    folds.append({
        "test_load_hp": int(hp),
        "test_files": sorted(int(f) for f in set(df["file"][te])),
        "accuracy": round(accuracy_score(y[te], pred), 4),
        "macro_f1": round(f1_score(y[te], pred, average="macro"), 4),
        "anomaly_false_alarm_rate": round(float(flagged[healthy].mean()), 4),
        "anomaly_detection_rate": round(float(flagged[~healthy].mean()), 4),
    })
    all_true += list(y[te])
    all_pred += list(pred)
    f = folds[-1]
    print(f"test on {hp} hp (unseen recordings {f['test_files']}): accuracy {f['accuracy']:.1%}, "
          f"macro F1 {f['macro_f1']:.3f}, anomaly: {f['anomaly_detection_rate']:.1%} of faults caught, "
          f"{f['anomaly_false_alarm_rate']:.1%} false alarms on healthy")

if folds:
    mean = lambda k: round(float(np.mean([f[k] for f in folds])), 4)
    print("\n=== Leave-one-load-out (tested only on unseen recordings) ===")
    print(classification_report(all_true, all_pred, digits=3))
    print("confusion matrix (rows = true, cols = predicted):", labels)
    print(confusion_matrix(all_true, all_pred, labels=labels))
    summary = {k: mean(k) for k in ("accuracy", "macro_f1", "anomaly_detection_rate", "anomaly_false_alarm_rate")}
    print("mean over folds:", summary)
else:
    summary = {}
    print("Not enough loads for an honest test: download all files with scripts/download_cwru.py")

# Final models on everything
scaler, rf, iso = fit(X, y)
models = ROOT / "models"
models.mkdir(exist_ok=True)
joblib.dump(scaler, models / "scaler.joblib")
joblib.dump(rf, models / "rf_fault.joblib")
joblib.dump(iso, models / "iso_forest.joblib")
json.dump(FEATURES, open(models / "features.json", "w"))
json.dump({"evaluation": "leave-one-load-out on CWRU drive-end data, all signals at 12 kHz",
           "classes": labels, "windows": int(len(df)), "folds": folds, "mean": summary,
           "isolation_forest_contamination": CONTAMINATION},
          open(models / "metrics.json", "w"), indent=2)
print("artifacts saved to models/ (metrics in models/metrics.json)")
