import os
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import loadmat
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parents[1]
FS = 48000          # 0 hp drive-end recordings; check CWRU site if numbers look off
WINDOW = 4096       # ~85 ms per window
MAX_WINDOWS = 400   # cap per file so classes stay balanced

FILES = {97: "healthy", 105: "ir_fault", 118: "ball_fault", 130: "or_fault",
         169: "ir_fault", 185: "ball_fault", 197: "or_fault",
         209: "ir_fault", 222: "ball_fault", 234: "or_fault"}

def fft_peak(x, fs, fmin=80.0):
    """Dominant frequency above fmin (skips DC and 60 Hz mains)."""
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    mask = freqs >= fmin
    i = int(np.argmax(spec[mask]))
    return float(freqs[mask][i]), float(spec[mask][i])

def window_features(x):
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    f_hz, f_amp = fft_peak(x, FS)
    return {"rms": rms, "peak": peak, "crest": peak / (rms + 1e-12),
            "kurtosis": float(kurtosis(x, fisher=False)),  # normal ≈ 3.0, matches contract
            "skew": float(skew(x)),
            "fft_peak_hz": f_hz, "fft_peak_amp": f_amp}

rows = []
for fid, label in FILES.items():
    mat = loadmat(ROOT / "data/raw/cwru" / f"{fid}.mat")
    key = [k for k in mat if k.endswith("DE_time")][0]      # drive-end accelerometer
    sig = mat[key].ravel()
    n = 0
    for start in range(0, len(sig) - WINDOW, WINDOW):
        if n >= MAX_WINDOWS: break
        f = window_features(sig[start:start + WINDOW])
        rows.append({"file": fid, "label": label, **f}); n += 1
    print(f"{fid}.mat [{label}]: {n} windows, {len(sig)} samples")

df = pd.DataFrame(rows)
out = ROOT / "data/processed/features.csv"
df.to_csv(out, index=False)
print("saved", out, len(df), "rows")

# sanity print — faulty windows should show high kurtosis/crest vs healthy
print(df.groupby("label")[["rms", "crest", "kurtosis", "fft_peak_hz"]].mean().round(3))
