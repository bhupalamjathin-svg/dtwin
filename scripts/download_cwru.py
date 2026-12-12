"""Download the CWRU bearing files used for training: drive-end accelerometer, all 4 motor loads (0-3 hp).

Normal baseline: 97-100 (recorded at 48 kHz). Faults: 12 kHz drive-end files for inner race, ball and
outer race (6 o'clock) at 0.007", 0.014" and 0.021". Four loads give four independent recordings per
class, so the model can be tested on recordings it never saw (see train_models.py).
"""
import os

import requests

# file id -> (label, fault size in mils or 0, motor load hp, sample rate)
FILES = {}
for load, fid in enumerate(range(97, 101)):
    FILES[fid] = ("healthy", 0, load, 48000)
for size, first in ((7, {"ir_fault": 105, "ball_fault": 118, "or_fault": 130}),
                    (14, {"ir_fault": 169, "ball_fault": 185, "or_fault": 197}),
                    (21, {"ir_fault": 209, "ball_fault": 222, "or_fault": 234})):
    for label, start in first.items():
        for load in range(4):
            FILES[start + load] = (label, size, load, 12000)

BASE = "https://engineering.case.edu/sites/default/files"
OUT = os.path.join("data", "raw", "cwru")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for fid in FILES:
        dest = os.path.join(OUT, f"{fid}.mat")
        if os.path.exists(dest):
            print(f"{fid}.mat exists")
            continue
        url = f"{BASE}/{fid}.mat"
        print("downloading", url)
        r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        open(dest, "wb").write(r.content)
        print(f"  saved ({len(r.content)//1024} KB)")
    print("done:", len(FILES), "files")
