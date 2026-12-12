#!/usr/bin/env bash
# One command to run the whole Vyuha digital twin demo.
#
#   ./start.sh                         backend + local AI + fake machine (bearing fault ramps in at 20 s)
#   ./start.sh --tunnel                also a public link for the phone camera (cloudflared)
#   ./start.sh --no-fake               no fake machine (real board / dashboard Simulation mode only)
#   ./start.sh --fault imbalance --after 15 --ramp 25    choose the simulated fault
#
# Ctrl+C stops everything it started. Logs are in logs/.
set -u
cd "$(dirname "$0")"
ROOT=$(pwd)
PORT=8000
FAKE=1; TUNNEL=0; FAULT=bearing; AFTER=20; RAMP=25
while [ $# -gt 0 ]; do
  case "$1" in
    --tunnel) TUNNEL=1 ;;
    --no-fake) FAKE=0 ;;
    --fault) FAULT="$2"; shift ;;
    --after) AFTER="$2"; shift ;;
    --ramp) RAMP="$2"; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (try --help)"; exit 1 ;;
  esac
  shift
done

ok()   { printf '  \033[32m✔\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '  \033[31m✘\033[0m %s\n' "$*"; exit 1; }

PIDS=()
cleanup() {
  echo; echo "Stopping..."
  for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done
  wait 2>/dev/null
  echo "Stopped."
}
trap cleanup EXIT
trap 'exit 0' INT TERM

mkdir -p logs
echo "Vyuha digital twin"

# 1. Python environment
[ -f .venv/bin/activate ] || die "No .venv here. Run: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
# shellcheck disable=SC1091
source .venv/bin/activate
python -c "import fastapi, uvicorn, sklearn, networkx, yaml" 2>/dev/null || {
  warn "installing missing Python packages..."; pip install -q -r requirements.txt || die "pip install failed"; }
ok "Python environment"

# 2. ML models (built once from the CWRU data)
if [ ! -f models/features.json ] || [ ! -f models/rf_fault.joblib ]; then
  warn "no trained models yet: downloading CWRU data and training (a few minutes, once)"
  python scripts/download_cwru.py && python scripts/extract_features.py && python scripts/train_models.py \
    || die "model training failed (see the error above)"
fi
ok "ML models$( [ -f models/metrics.json ] && python - <<'EOF'
import json
m = json.load(open("models/metrics.json")).get("mean", {})
print(f" (accuracy on unseen recordings {m['accuracy']:.1%})" if m.get("accuracy") is not None else "")
EOF
)"

# 3. Port free?
if ss -ltn 2>/dev/null | grep -q ":$PORT\b" || curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/"; then
  die "Port $PORT is busy (an old backend?). Stop it with:  pkill -f 'uvicorn backend.main'   then run ./start.sh again"
fi

# 4. Local AI (Ollama), optional
echo "  … checking local AI"
if command -v ollama >/dev/null 2>&1; then
  if ! curl -s -m 2 http://127.0.0.1:11434/api/tags >/dev/null; then
    ollama serve >logs/ollama.log 2>&1 & PIDS+=($!)
    sleep 2
  fi
  curl -s -m 2 http://127.0.0.1:11434/api/tags | grep -q qwen3 && ok "Local AI (Ollama, qwen3)" \
    || warn "Ollama runs but qwen3 is missing: ollama pull qwen3:8b && ollama pull nomic-embed-text"
else
  warn "Ollama not installed: no offline AI (cloud models still answer). Install: curl -fsSL https://ollama.com/install.sh | sh"
fi

# 5. Backend
echo "  … starting backend (up to 60 s)"
uvicorn backend.main:app --host 0.0.0.0 --port $PORT --no-access-log >logs/backend.log 2>&1 & PIDS+=($!)
for i in $(seq 1 60); do
  curl -s -m 2 "http://127.0.0.1:$PORT/safety/state" >/dev/null && break
  kill -0 "${PIDS[-1]}" 2>/dev/null || { tail -20 logs/backend.log; die "backend crashed (logs/backend.log above)"; }
  sleep 1
done
curl -s -m 2 "http://127.0.0.1:$PORT/safety/state" >/dev/null || die "backend did not start in 60 s (see logs/backend.log)"
ok "Backend on http://localhost:$PORT"

python - "$PORT" <<'EOF'
import json, sys, urllib.request
port = sys.argv[1]
try:
    s = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/llm/status", timeout=15))
    cloud = [n for n, k in (("Qualcomm", "qualcomm_key_set"), ("NVIDIA", "nvidia_key_set")) if s.get(k)]
    print("  ✔ Cloud AI: " + " → ".join(cloud) if cloud else "  ! No cloud AI key in .env (QUALCOMM_API_KEY / NVIDIA_API_KEY)")
except Exception as e:
    print("  ! could not read model status:", e)
try:
    a = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/alerts/status", timeout=5))
    print("  ✔ Phone alerts on (" + ", ".join(a.get("channels") or []) + ")" if a.get("enabled") else "  ! Phone alerts off (set NTFY_TOPIC in .env)")
except Exception:
    pass
EOF

# 6. Fake machine
if [ $FAKE = 1 ]; then
  python scripts/run_fake_machine.py --fault "$FAULT" --after "$AFTER" --ramp "$RAMP" >logs/fake_machine.log 2>&1 & PIDS+=($!)
  ok "Fake machine: $FAULT fault starts at ${AFTER}s and grows over ${RAMP}s (logs/fake_machine.log)"
fi

# 7. Phone camera tunnel, optional
if [ $TUNNEL = 1 ]; then
  if command -v cloudflared >/dev/null 2>&1; then
    cloudflared tunnel --url "http://localhost:$PORT" >logs/tunnel.log 2>&1 & PIDS+=($!)
    URL=""
    for i in $(seq 1 30); do
      URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' logs/tunnel.log | head -1); [ -n "$URL" ] && break; sleep 1
    done
    [ -n "$URL" ] && ok "Phone camera: $URL/camera.html" || warn "tunnel link not ready (logs/tunnel.log)"
  else
    warn "cloudflared not installed, no phone link"
  fi
fi

echo
echo "  Dashboard:  http://localhost:$PORT    (keys 1-5 switch tabs, F full screen)"
echo "  Press Ctrl+C to stop everything."
wait
