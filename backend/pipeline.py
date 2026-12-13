import json, math
from pathlib import Path
import numpy as np, joblib
from backend.kg_engine import KG
from backend import db
from backend.explain import ForestExplainer

ROOT = Path(__file__).resolve().parents[1]
Z_WEIGHTS = {"rms": 3, "peak": 3, "crest": 4, "kurtosis": 5, "fft_peak_hz": 4, "current_a": 3, "temp_c": 1}
FLOORS = {"rms": 0.05, "peak": 0.05, "crest": 0.05, "kurtosis": 0.05, "fft_peak_hz": 0.05,
          "current_a": 0.05, "temp_c": 0.05, "rpm": 0.015}   # noise floor as fraction of baseline
CAP, Z_ANOMALY, FAULT_HEALTH = 8.0, 3.0, 60
LEARN_ABOVE, LEARN_RATE = 90, 0.002   # after warm-up: only near-perfect samples, 10x slower than warm-up

class HealthScorer:
    """0-100 score from z-scores vs a baseline learned only while healthy."""
    def __init__(self, warmup=30):
        self.warmup, self.n, self.mean, self.var = warmup, 0, {}, {}

    def _observe(self, k, x, rate=0.02):
        if k not in self.mean:
            self.mean[k], self.var[k] = x, 0.0
            return
        d = x - self.mean[k]
        self.var[k] = (1 - rate) * self.var[k] + rate * d * d
        self.mean[k] += rate * d

    def update(self, feats):
        if self.n < self.warmup:
            for k, v in feats.items():
                self._observe(k, v)
            self.n += 1
            return 100, []
        devs = []
        for k, v in feats.items():
            sd = max(math.sqrt(self.var[k]), FLOORS.get(k, 0.05) * abs(self.mean[k]))
            z = abs(v - self.mean[k]) / sd
            devs.append((k, z, Z_WEIGHTS.get(k, 1) * min(z, CAP)))
        score = max(0, min(100, round(100 - sum(p for *_, p in devs))))
        # Never learn from a sick machine, and after warm-up learn only very slowly: otherwise a fault
        # that grows over a minute gets absorbed into the "healthy" baseline and is never flagged.
        if score >= LEARN_ABOVE:
            for k, v in feats.items():
                self._observe(k, v, LEARN_RATE)
        return score, sorted(devs, key=lambda t: -t[1])

class Pipeline:
    def __init__(self):
        self.kg = KG()
        self.scorer = HealthScorer()
        self.last_status = "healthy"
        self.last_label = None
        self.feature_names = json.load(open(ROOT / "models/features.json"))
        self.scaler = joblib.load(ROOT / "models/scaler.joblib")
        self.rf = joblib.load(ROOT / "models/rf_fault.joblib")
        self.rf.n_jobs = 1      # one row per message: thread start-up cost more than the trees (about 3x faster)
        self.iso = joblib.load(ROOT / "models/iso_forest.joblib")
        self.explainer = ForestExplainer(self.rf, self.feature_names)

    def _ml(self, feats):
        row = [self.scaler.mean_[i] if feats.get(k) is None else feats[k]
               for i, k in enumerate(self.feature_names)]
        x = self.scaler.transform(np.array([row]))
        probs = self.rf.predict_proba(x)[0]
        i = int(np.argmax(probs))
        try:
            why = self.explainer.top(x[0], row, i)      # which features pushed the classifier to this answer
        except Exception:
            why = None
        return {"fault_type": str(self.rf.classes_[i]), "confidence": float(probs[i]),
                "anomaly_cwru": bool(self.iso.predict(x)[0] == -1), "explain": why}

    def _symptoms(self, msg, z):
        """Map z-scores -> KG symptom ids with confidence (0-1)."""
        s = {}
        def add(sid, conf):
            if conf > 0:
                s[sid] = round(min(conf, 1.0), 2)
        rpm_hz = max(msg.get("rpm") or 1, 1) / 60.0
        fpk = msg["features"].get("fft_peak_hz", 0.0)
        near = lambda a, b: abs(a - b) <= 0.05 * max(b, 1.0)
        if z.get("rms", 0) > 1.5: add("sym:rms_up", (z["rms"] - 1) / 5)
        if z.get("crest", 0) > 1.5: add("sym:crest_up", (z["crest"] - 1) / 5)
        if z.get("kurtosis", 0) > 1.5: add("sym:kurtosis_up", (z["kurtosis"] - 1) / 5)
        if near(fpk, rpm_hz) and z.get("rms", 0) > 1: add("sym:peak_1x", z.get("rms", 0) / 5)
        if near(fpk, 2 * rpm_hz) and z.get("rms", 0) > 1: add("sym:peak_2x", z.get("rms", 0) / 5)
        if fpk > 1.5 * rpm_hz and not near(fpk, 2 * rpm_hz) and z.get("kurtosis", 0) > 1:
            add("sym:peak_bearing_band", z.get("kurtosis", 0) / 5)
        if z.get("current_a", 0) > 1.5: add("sym:current_up", (z["current_a"] - 1) / 5)
        if z.get("temp_c", 0) > 1.5: add("sym:temp_up", (z["temp_c"] - 1) / 5)
        if z.get("rpm", 0) > 1.5: add("sym:rpm_down", (z["rpm"] - 1) / 5)
        return s

    def process(self, msg):
        feats = {**msg["features"], "current_a": msg.get("current_a"),
                 "temp_c": msg.get("temp_c"), "rpm": msg.get("rpm")}
        feats = {k: v for k, v in feats.items() if v is not None}
        health, top_dev = self.scorer.update(feats)
        ml = self._ml(msg["features"])
        z = {k: v for k, v, *_ in top_dev}
        anomalous = bool(top_dev) and top_dev[0][1] >= Z_ANOMALY

        symptoms = self._symptoms(msg, z) if anomalous else {}
        best = self.kg.best_fault(symptoms) if symptoms else None
        fault_id = None
        if best and best[1] >= 0.4:
            fault_id, fscore, matched, missing = best
        elif anomalous and ml["confidence"] >= 0.8 and self.kg.ml_map.get(ml["fault_type"]):
            fault_id, fscore, matched, missing = f"fault:{self.kg.ml_map[ml['fault_type']]}", 0.0, [], []

        if not anomalous and health >= 80:
            status = "healthy"
        elif fault_id and health < FAULT_HEALTH:
            status = "fault"
        else:
            status = "warning"

        diagnosis, kg_path, action = None, [], None
        if status != "healthy":
            if fault_id:
                diagnosis, kg_path = self.kg.explain(fault_id, top_dev, matched, missing)
            else:
                diagnosis, kg_path = self.kg.anomaly_note(top_dev), ["M1"] + [f"feat:{k}" for k, *_ in top_dev[:2]]
            if status == "fault":
                action = {"cmd": "derate", "level": 1 if health >= 40 else 2,
                          "reason": f"health {health}, {self.kg.fault_label(fault_id) if fault_id else 'anomaly'}"}

        out = dict(msg)
        out.update({
            "health": health, "status": status, "diagnosis": diagnosis,
            "kg_path": kg_path, "action_taken": action,
            "kg_labels": {nid: self.kg.g.nodes[nid]["label"] for nid in kg_path if nid in self.kg.g},
            "ml": {"rf_fault": ml["fault_type"], "rf_conf": round(ml["confidence"], 2), "explain": ml.get("explain"),
                   "symptoms": {self.kg.g.nodes[s]["label"]: c for s, c in symptoms.items()}},
        })
        label = (self.kg.fault_label(fault_id) if fault_id else "anomaly") if status == "fault" else None
        if status == "fault" and self.last_status != "fault":
            db.open_incident(msg["machine_id"], msg["ts"], label,
                             json.dumps({"top_dev": [[k, round(v, 2)] for k, v, *_ in top_dev[:5]]}))
        elif status == "fault" and label != self.last_label:
            db.relabel_open_incident(msg["machine_id"], label)
        if label:
            self.last_label = label
        if status == "healthy" and self.last_status in ("warning", "fault"):
            db.close_open_incident(msg["machine_id"], msg["ts"])
        self.last_status = status
        return out
