import argparse, random, time
import requests

URL = "http://localhost:8000/ingest"
BASE = {"rms": 0.42, "peak": 1.3, "crest": 3.1, "kurtosis": 3.4,
        "skew": 0.05, "fft_peak_hz": 47.5, "fft_peak_amp": 0.02}   # 47.5 Hz = 1x of 2850 rpm
# values are RELATIVE multipliers except "fft_to" = ABSOLUTE Hz target
FAULTS = {
    "imbalance": {"rms": 1.6, "peak": 1.6, "fft_peak_amp": 4.0, "kurtosis": 0.4, "crest": 1.05},
    "looseness": {"rms": 1.8, "peak": 2.0, "fft_peak_amp": 3.0, "kurtosis": 1.0, "crest": 1.2, "fft_to": 95.0},
    "bearing":   {"rms": 1.2, "peak": 1.5, "fft_peak_amp": 3.0, "kurtosis": 2.4, "crest": 1.4, "fft_to": 161.0},
    "overload":  {"rms": 1.1, "peak": 1.1, "fft_peak_amp": 1.3, "kurtosis": 0.2, "crest": 1.0},
}

def noisy(v, frac=0.03):
    return v * (1 + random.uniform(-frac, frac))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fault", choices=list(FAULTS), default="bearing")
    ap.add_argument("--after", type=float, default=15)
    ap.add_argument("--hz", type=float, default=10)
    ap.add_argument("--ramp", type=float, default=3,
                    help="seconds the fault takes to grow to full size (try 25 on stage so the warning shows first)")
    a = ap.parse_args()
    t0, faulting, told = time.time(), False, False
    while True:
        t = time.time() - t0
        if t > a.after and not faulting:
            faulting = True
            print(f">>> FAULT INJECTED: {a.fault}")
        f, cur, temp, rpm = dict(BASE), 0.81, 36.2, 2850.0
        if faulting:
            d, r = FAULTS[a.fault], min(1.0, (t - a.after) / max(a.ramp, 0.1))   # fault grows over --ramp seconds
            for k, v in d.items():
                if k == "fft_to":
                    # a new spectral line (2x, bearing band) grows until it overtakes 1x: the dominant
                    # peak jumps to it, it does not slide through the frequencies in between
                    f["fft_peak_hz"] = v if r >= 0.35 else BASE["fft_peak_hz"]
                else:
                    f[k] = BASE[k] * (1 + (v - 1) * r)
            if a.fault == "overload":
                cur += 0.5 * r; temp += 9 * r; rpm -= 150 * r
        f = {k: noisy(v) for k, v in f.items()}
        msg = {"machine_id": "M1", "ts": time.time(), "source": "fake", "rpm": noisy(rpm, 0.004),
               "features": f, "current_a": noisy(cur), "temp_c": noisy(temp, 0.004)}
        try:
            requests.post(URL, json=msg, timeout=2)
        except requests.ConnectionError:
            print("backend not reachable — start uvicorn first"); time.sleep(2); continue
        if not told:
            print("ingest ok — healthy phase"); told = True
        time.sleep(1.0 / a.hz)

if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: print("stopped")
