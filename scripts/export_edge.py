"""Export the trained models for edge inference on the Arduino UNO Q (no scikit-learn on the board).

    python scripts/export_edge.py

Writes:
  models/edge_model.json    scaler + Random Forest + Isolation Forest as plain arrays
  models/edge_samples.json  raw CWRU vibration windows from the 3 hp load (int16), for the board to test on

The board's python/edge_ml.py downloads both from the backend once (GET /edge/model, /edge/samples),
keeps a copy, and runs the full pipeline on the board: raw signal -> features -> models.
Note: the exported models are the final ones trained on all loads, so these windows are a live demo of
on-device inference, not a new accuracy test (the honest test is in models/metrics.json).
"""
import base64
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.io import loadmat
from scipy.signal import decimate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_cwru import FILES  # noqa: E402

FS, SEG, PER_CLASS, LOAD = 12000, 2048, 6, 3


def tree_arrays(t, kind):
    d = {"left": t.children_left.tolist(), "right": t.children_right.tolist(), "feature": t.feature.tolist(),
         "threshold": [round(float(v), 6) for v in t.threshold]}
    if kind == "rf":
        v = t.value[:, 0, :].astype(float)
        v = v / np.maximum(v.sum(axis=1, keepdims=True), 1e-12)
        d["value"] = [[round(float(x), 5) for x in row] for row in v]
    else:
        d["n"] = t.n_node_samples.tolist()
    return d


def main():
    feats = json.load(open(ROOT / "models/features.json"))
    scaler = joblib.load(ROOT / "models/scaler.joblib")
    rf = joblib.load(ROOT / "models/rf_fault.joblib")
    iso = joblib.load(ROOT / "models/iso_forest.joblib")
    model = {
        "features": feats, "fs": FS, "seg": SEG,
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "rf": {"classes": [str(c) for c in rf.classes_], "trees": [tree_arrays(e.tree_, "rf") for e in rf.estimators_]},
        "iso": {"max_samples": int(iso.max_samples_), "offset": float(iso.offset_),
                "features": [list(map(int, f)) for f in iso.estimators_features_],
                "trees": [tree_arrays(e.tree_, "iso") for e in iso.estimators_]},
    }
    out = ROOT / "models/edge_model.json"
    json.dump(model, open(out, "w"), separators=(",", ":"))
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB, {len(rf.estimators_)} RF trees, {len(iso.estimators_)} IF trees)")

    samples, have = [], {}
    for fid, (label, size, load, fs) in FILES.items():
        if load != LOAD or have.get(label, 0) >= PER_CLASS:
            continue
        p = ROOT / "data/raw/cwru" / f"{fid}.mat"
        if not p.exists():
            continue
        mat = loadmat(p)
        key = [k for k in mat if k.endswith("DE_time")][0]
        sig = mat[key].ravel().astype(float)
        if fs != FS:
            sig = decimate(sig, fs // FS, ftype="fir", zero_phase=True)
        starts = np.linspace(0, len(sig) - SEG - 1, 3).astype(int)
        for s in starts:
            if have.get(label, 0) >= PER_CLASS:
                break
            w = sig[s:s + SEG]
            scale = float(np.max(np.abs(w))) / 32000 or 1e-9
            samples.append({"id": f"{fid}@{s}", "label": label, "size_mils": size, "load_hp": load, "scale": scale,
                            "int16": base64.b64encode(np.round(w / scale).astype("<i2").tobytes()).decode()})
            have[label] = have.get(label, 0) + 1
    out2 = ROOT / "models/edge_samples.json"
    json.dump({"fs": FS, "seg": SEG, "samples": samples}, open(out2, "w"), separators=(",", ":"))
    print(f"saved {out2} ({len(samples)} windows: {have})")


if __name__ == "__main__":
    main()
