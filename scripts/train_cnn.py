"""Deep-learning comparison: a 1D-CNN that reads the RAW vibration signal (no hand-made features),
tested exactly like the Random Forest: leave-one-load-out on CWRU, so every test recording is unseen.

    pip install torch onnx       # on WSL with an NVIDIA GPU this picks the CUDA build
    python scripts/train_cnn.py  # about 2-5 minutes on an RTX 4070, much longer on CPU

Results: models/metrics_cnn.json (the dashboard shows them next to the Random Forest).
The final model trained on all loads is saved as models/cnn.pt (and models/cnn.onnx if onnx is installed).

Architecture: WDCNN-style (wide first-layer kernel, then small kernels), a standard baseline for
bearing fault diagnosis on raw signals.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import decimate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_cwru import FILES  # noqa: E402

try:
    import torch
    import torch.nn as nn
except ImportError:
    raise SystemExit("PyTorch is not installed: pip install torch")

FS, SEG = 12000, 2048
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--hop", type=int, default=512, help="step between training segments (overlap is fine: folds never share a recording)")
ap.add_argument("--max-per-file", type=int, default=400)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def load_segments():
    xs, ys, loads = [], [], []
    for fid, (label, size, load, fs) in FILES.items():
        p = ROOT / "data/raw/cwru" / f"{fid}.mat"
        if not p.exists():
            continue
        mat = loadmat(p)
        keys = [k for k in mat if k.endswith("DE_time")]
        if not keys:
            continue
        sig = mat[keys[0]].ravel().astype(np.float32)
        if fs != FS:
            sig = decimate(sig, fs // FS, ftype="fir", zero_phase=True).astype(np.float32)
        n = 0
        for s in range(0, len(sig) - SEG, args.hop):
            if n >= args.max_per_file:
                break
            xs.append(sig[s:s + SEG]); ys.append(label); loads.append(load); n += 1
    if not xs:
        raise SystemExit("No CWRU files found: run scripts/download_cwru.py first")
    return np.stack(xs), np.array(ys), np.array(loads)


class WDCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        def block(cin, cout, k, s=1, p=1):
            return [nn.Conv1d(cin, cout, k, s, p), nn.BatchNorm1d(cout), nn.ReLU(), nn.MaxPool1d(2)]
        self.features = nn.Sequential(*block(1, 16, 64, 8, 28), *block(16, 32, 3), *block(32, 64, 3),
                                      *block(64, 64, 3), *block(64, 64, 3), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64, 100), nn.ReLU(), nn.Dropout(0.3), nn.Linear(100, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def train(Xtr, ytr, n_classes, scale):
    model = WDCNN(n_classes).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    counts = np.bincount(ytr, minlength=n_classes)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(ytr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=dev))
    X = torch.tensor(Xtr / scale, dtype=torch.float32).unsqueeze(1)
    Y = torch.tensor(ytr, dtype=torch.long)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            idx = perm[i:i + 64]
            xb, yb = X[idx].to(dev), Y[idx].to(dev)
            # light augmentation: random gain and noise, so the model does not lean on exact amplitude
            xb = xb * (0.8 + 0.4 * torch.rand(len(xb), 1, 1, device=dev)) + 0.02 * torch.randn_like(xb)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def predict(model, X, scale):
    model.eval()
    out = []
    for i in range(0, len(X), 256):
        xb = torch.tensor(X[i:i + 256] / scale, dtype=torch.float32).unsqueeze(1).to(dev)
        out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)


def macro_f1(y, p, n):
    f = []
    for c in range(n):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


if __name__ == "__main__":
    t0 = time.time()
    X, y_txt, load = load_segments()
    classes = sorted(str(v) for v in set(y_txt))
    y = np.array([classes.index(v) for v in y_txt])
    print(f"{len(X)} raw segments of {SEG} samples ({SEG / FS * 1000:.0f} ms) · classes {classes} · device {dev}")
    folds, conf = [], np.zeros((len(classes), len(classes)), int)
    for hp in sorted(set(load)):
        tr, te = load != hp, load == hp
        if len(set(y[te])) < len(classes):
            continue
        scale = float(np.std(X[tr])) or 1.0
        model = train(X[tr], y[tr], len(classes), scale)
        p = predict(model, X[te], scale)
        for a, b in zip(y[te], p):
            conf[a, b] += 1
        folds.append({"test_load_hp": int(hp), "accuracy": round(float(np.mean(p == y[te])), 4),
                      "macro_f1": round(macro_f1(y[te], p, len(classes)), 4)})
        print(f"test on {hp} hp (unseen recordings): accuracy {folds[-1]['accuracy']:.1%}, macro F1 {folds[-1]['macro_f1']:.3f}")
    summary = {k: round(float(np.mean([f[k] for f in folds])), 4) for k in ("accuracy", "macro_f1")} if folds else {}
    print("mean over folds:", summary)
    print("confusion (rows true, cols predicted):", classes)
    print(conf)

    # final model on all data
    scale = float(np.std(X)) or 1.0
    model = train(X, y, len(classes), scale).cpu().eval()
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes, "scale": scale, "fs": FS, "seg": SEG}, ROOT / "models/cnn.pt")
    params = sum(p.numel() for p in model.parameters())
    try:
        torch.onnx.export(model, torch.zeros(1, 1, SEG), ROOT / "models/cnn.onnx", input_names=["signal"],
                          output_names=["logits"], dynamic_axes={"signal": {0: "batch"}}, dynamo=False)
        onnx_ok = True
    except Exception as e:
        print("ONNX export skipped:", str(e)[:120])
        onnx_ok = False
    json.dump({"model": "1D-CNN (WDCNN-style) on raw drive-end vibration, 12 kHz, 2048-sample segments",
               "evaluation": "leave-one-load-out (same folds as the Random Forest)", "classes": classes,
               "segments": int(len(X)), "parameters": int(params), "epochs": args.epochs, "device": dev,
               "folds": folds, "mean": summary, "confusion": conf.tolist(), "onnx": onnx_ok,
               "train_minutes": round((time.time() - t0) / 60, 1)},
              open(ROOT / "models/metrics_cnn.json", "w"), indent=2)
    print(f"saved models/cnn.pt{' and models/cnn.onnx' if onnx_ok else ''} ({params:,} parameters) and models/metrics_cnn.json "
          f"in {(time.time() - t0) / 60:.1f} min")
