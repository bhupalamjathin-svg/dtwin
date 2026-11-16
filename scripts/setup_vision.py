"""One-time setup for camera safety. Run from the dtwin folder:

    python scripts/setup_vision.py

It puts the detection models in dashboard/vendor/models/ so the dashboard works offline:

    hand_landmarker.task   Google MediaPipe hand model (downloaded)
    fire_smoke.onnx        YOLOv8n fire and smoke detector, trained on the D-Fire dataset
                           (rabahdev/fire-smoke-yolov8n on Hugging Face, AGPL-3.0), exported to ONNX at 640 px (use --size 320 on a slow laptop)
    fire_smoke.json        class names and input size for the dashboard

The fire model export needs ultralytics (one time only; the CPU build of torch is enough):

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install ultralytics

Add --force to download and export again.
"""
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboard" / "vendor" / "models"
HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
FIRE_URL = "https://huggingface.co/rabahdev/fire-smoke-yolov8n/resolve/main/best.pt"
IMGSZ = int(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 640
FORCE = "--force" in sys.argv


def download(url, dest):
    print(f"  downloading {url.split('/')[-1]} ...", end="", flush=True)
    with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    print(f" {dest.stat().st_size / 1e6:.1f} MB")


def hand_model():
    dest = OUT / "hand_landmarker.task"
    if dest.exists() and not FORCE:
        print("Hand model: already there")
        return True
    print("Hand model:")
    try:
        download(HAND_URL, dest)
        return True
    except Exception as e:
        print(f"\n  FAILED: {e}")
        return False


def fire_model():
    onnx, meta = OUT / "fire_smoke.onnx", OUT / "fire_smoke.json"
    if onnx.exists() and meta.exists() and not FORCE:
        print("Fire and smoke model: already there")
        return True
    print("Fire and smoke model:")
    try:
        from ultralytics import YOLO
    except ImportError:
        print("  needs ultralytics. Run:\n"
              "    pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
              "    pip install ultralytics\n"
              "  then run this script again.")
        return False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            pt = Path(tmp) / "fire_smoke.pt"
            download(FIRE_URL, pt)
            model = YOLO(str(pt))
            print("  exporting to ONNX ...")
            exported = Path(model.export(format="onnx", imgsz=IMGSZ, opset=12, simplify=False, dynamic=False))
            shutil.copy(exported, onnx)
            names = {int(k): str(v) for k, v in model.names.items()}
        meta.write_text(json.dumps({"imgsz": IMGSZ, "names": names, "source": "rabahdev/fire-smoke-yolov8n (AGPL-3.0)"}, indent=2))
        print(f"  saved {onnx.name} ({onnx.stat().st_size / 1e6:.1f} MB), classes {names}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ok_hand, ok_fire = hand_model(), fire_model()
    print()
    print("Hands:", "ready" if ok_hand else "NOT ready")
    print("Fire and smoke:", "ready" if ok_fire else "NOT ready (hands still work without it)")
