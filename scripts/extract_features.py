"""Cut each CWRU recording into windows and compute the vibration features the twin uses.

All signals are brought to 12 kHz first: the normal baseline files were recorded at 48 kHz and the
fault files at 12 kHz. Without this, a model can tell "healthy" from "fault" by the sample rate alone
(and fft_peak_hz is wrong by 4x), which makes the accuracy look better than it is.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import decimate
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_cwru import FILES  # noqa: E402

FS = 12000          # every signal is resampled to this
WINDOW = 2048       # ~0.17 s per window
HOP = 1024          # 50% overlap; fine because train and test never share a recording
MAX_WINDOWS = 200   # cap per file so classes stay balanced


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


if __name__ == "__main__":
    rows, missing = [], []
    for fid, (label, size, load, fs) in FILES.items():
        path = ROOT / "data/raw/cwru" / f"{fid}.mat"
        if not path.exists():
            missing.append(fid)
            continue
        mat = loadmat(path)
        keys = [k for k in mat if k.endswith("DE_time")]       # drive-end accelerometer
        if not keys:
            print(f"{fid}.mat: no drive-end signal, skipped")
            continue
        sig = mat[keys[0]].ravel().astype(float)
        if fs != FS:
            sig = decimate(sig, fs // FS, ftype="fir", zero_phase=True)
        n = 0
        for start in range(0, len(sig) - WINDOW, HOP):
            if n >= MAX_WINDOWS:
                break
            rows.append({"file": fid, "label": label, "size_mils": size, "load_hp": load, "win": n,
                         **window_features(sig[start:start + WINDOW])})
            n += 1
        print(f"{fid}.mat [{label}, {size} mils, {load} hp, {fs // 1000} kHz]: {n} windows")
    if missing:
        print("missing files (run scripts/download_cwru.py):", missing)
    df = pd.DataFrame(rows)
    out = ROOT / "data/processed/features.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("saved", out, len(df), "rows")
    # sanity print: faulty windows should show high kurtosis/crest vs healthy
    print(df.groupby("label")[["rms", "crest", "kurtosis", "fft_peak_hz"]].mean().round(3))
