"""Edge AI on the UNO Q: vibration features + Random Forest + Isolation Forest in plain Python.

No numpy or scikit-learn needed, so it runs in App Lab's Python as is. The models come from the
laptop once (GET /edge/model and /edge/samples, made by scripts/export_edge.py) and are kept on the
board, so inference keeps working with no laptop and no internet.
"""
import base64
import cmath
import json
import math
import os
import struct
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "edge_model.json")
SAMPLES_FILE = os.path.join(HERE, "edge_samples.json")


# ---------------------------------------------------------------- features (same as extract_features.py)
def _fft(x):
    """Iterative radix-2 FFT of a real list whose length is a power of two."""
    n = len(x)
    a = [complex(v, 0.0) for v in x]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    size = 2
    while size <= n:
        w_step = cmath.exp(-2j * math.pi / size)
        half = size // 2
        for start in range(0, n, size):
            w = 1 + 0j
            for k in range(start, start + half):
                u, t = a[k], a[k + half] * w
                a[k], a[k + half] = u + t, u - t
                w *= w_step
        size *= 2
    return a


def features(x, fs, fmin=80.0):
    n = len(x)
    mean = sum(x) / n
    sq = sum(v * v for v in x)
    rms = math.sqrt(sq / n)
    peak = max(abs(v) for v in x)
    d = [v - mean for v in x]
    m2 = sum(v * v for v in d) / n
    m3 = sum(v * v * v for v in d) / n
    m4 = sum(v * v * v * v for v in d) / n
    kurt = m4 / (m2 * m2) if m2 > 0 else 0.0          # Pearson kurtosis (normal = 3), like scipy fisher=False
    skew = m3 / (m2 ** 1.5) if m2 > 0 else 0.0
    hann = [0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1)) for i in range(n)]   # same as numpy.hanning
    spec = _fft([x[i] * hann[i] for i in range(n)])
    best_i, best_a = None, -1.0
    for i in range(n // 2 + 1):
        f = i * fs / n
        if f >= fmin:
            a = abs(spec[i])
            if a > best_a:
                best_i, best_a = i, a
    return {"rms": rms, "peak": peak, "crest": peak / (rms + 1e-12), "kurtosis": kurt, "skew": skew,
            "fft_peak_hz": best_i * fs / n, "fft_peak_amp": best_a}


# ---------------------------------------------------------------- models
def _c(n):
    """Average path length of an unsuccessful search in a binary tree of n points (Isolation Forest)."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1.0) + 0.5772156649015329) - 2.0 * (n - 1.0) / n


class EdgeModel:
    def __init__(self, model):
        self.m = model
        self.features = model["features"]

    def scale(self, feats):
        s = self.m["scaler"]
        return [(feats[k] - s["mean"][i]) / s["scale"][i] for i, k in enumerate(self.features)]

    def predict(self, x):
        rf = self.m["rf"]
        probs = [0.0] * len(rf["classes"])
        for t in rf["trees"]:
            node = 0
            while t["left"][node] != -1:
                node = t["left"][node] if x[t["feature"][node]] <= t["threshold"][node] else t["right"][node]
            for k, v in enumerate(t["value"][node]):
                probs[k] += v
        n = len(rf["trees"])
        probs = [p / n for p in probs]
        i = max(range(len(probs)), key=lambda k: probs[k])
        return rf["classes"][i], probs[i], probs

    def anomaly(self, x):
        iso = self.m["iso"]
        depth_sum = 0.0
        for t, feats in zip(iso["trees"], iso["features"]):
            xs = [x[f] for f in feats]
            node, depth = 0, 0
            while t["left"][node] != -1:
                node = t["left"][node] if xs[t["feature"][node]] <= t["threshold"][node] else t["right"][node]
                depth += 1
            depth_sum += depth + _c(t["n"][node])
        avg = depth_sum / len(iso["trees"])
        score = -(2.0 ** (-avg / _c(iso["max_samples"])))     # same as IsolationForest.score_samples
        return score < iso["offset"], score


def decode_window(sample):
    raw = base64.b64decode(sample["int16"])
    vals = struct.unpack("<%dh" % (len(raw) // 2), raw)
    return [v * sample["scale"] for v in vals]


class EdgeRunner:
    """Loads the models (from disk, or from the backend the first time) and runs one window at a time."""

    def __init__(self, api=None):
        self.api, self.model, self.samples, self.i = api, None, [], 0
        self.done, self.correct = 0, 0

    def load(self):
        if self.model:
            return True
        for path, endpoint, attr in ((MODEL_FILE, "/edge/model", "model"), (SAMPLES_FILE, "/edge/samples", "samples")):
            data = None
            if os.path.exists(path):
                try:
                    data = json.load(open(path))
                except Exception:
                    data = None
            if data is None and self.api:
                try:
                    data = self.api("GET", endpoint, timeout=30)
                    json.dump(data, open(path, "w"))
                    print(f"[edge] downloaded {endpoint} and saved it on the board")
                except Exception as e:
                    print(f"[edge] cannot get {endpoint} yet: {e}")
                    return False
            if data is None:
                return False
            if attr == "model":
                self.model = EdgeModel(data)
            else:
                self.samples = data.get("samples", [])
        print(f"[edge] ready: {len(self.model.m['rf']['trees'])} RF trees, {len(self.model.m['iso']['trees'])} IF trees, "
              f"{len(self.samples)} test windows")
        return True

    def step(self):
        if not self.load() or not self.samples:
            return None
        s = self.samples[self.i % len(self.samples)]
        self.i += 1
        x_raw = decode_window(s)
        t0 = time.perf_counter()
        f = features(x_raw, self.model.m.get("fs", 12000))
        t1 = time.perf_counter()
        x = self.model.scale(f)
        label, conf, _ = self.model.predict(x)
        anomalous, score = self.model.anomaly(x)
        t2 = time.perf_counter()
        self.done += 1
        self.correct += int(label == s["label"])
        return {"sample": s["id"], "true_label": s["label"], "pred": label, "confidence": round(conf, 3),
                "anomaly": bool(anomalous), "anomaly_score": round(score, 4),
                "features_ms": round((t1 - t0) * 1000, 1), "model_ms": round((t2 - t1) * 1000, 1),
                "total_ms": round((t2 - t0) * 1000, 1), "correct": label == s["label"],
                "running_accuracy": round(self.correct / self.done, 3), "count": self.done,
                "features": {k: round(v, 5) for k, v in f.items()}}
