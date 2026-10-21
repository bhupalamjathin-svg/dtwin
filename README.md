# dtwin: Digital Twin Machine Health Monitor

Our Infosys hackathon entry. A digital twin that watches a rotating machine, works out what is wrong, explains why, and protects the machine. It runs on the Arduino UNO Q plus a laptop.

> Our twin knows what the machine should be doing, notices when it isn't, explains why, and protects itself.

## How it works

```
Machine (live sensors, CWRU replay, or fake_machine.py)
   │  vibration, current, temperature, rpm
   ▼
UNO Q MCU ── features (RMS, peak, kurtosis, FFT peak) + rule-based safety derate
   │  POST /ingest  (about 10 messages per second)
   ▼
Backend (FastAPI, runs in WSL)
   ├── ML: health score, Isolation Forest (anomaly), Random Forest (fault type)
   ├── Knowledge graph: symptoms → fault → component → action
   ├── LLM (local Qwen2.5 via Ollama): answers questions about the machine
   └── SQLite log + WebSocket broadcast
   │  WS /ws
   ▼
Dashboard (browser): live drawing of the rig, alarms, trends, reasoning chain, work order
```

The AI never controls the motor. Slowing the machine down is rule-based and lives on the MCU. The knowledge graph decides the diagnosis, and the LLM only explains it.

## Folder layout

| Path | What it is |
|---|---|
| `scripts/download_cwru.py` | Downloads the CWRU bearing dataset |
| `scripts/extract_features.py` | Turns raw vibration into features (`data/processed/features.csv`) |
| `scripts/train_models.py` | Trains the scaler, Random Forest and Isolation Forest into `models/` |
| `scripts/ws_test.py` | Prints the live WebSocket stream in the terminal |
| `backend/main.py` | FastAPI app: API routes and serves the dashboard |
| `backend/pipeline.py` | Health score, anomaly detection, KG wiring, derate decision |
| `backend/kg_engine.py` | Knowledge graph reasoning |
| `backend/db.py` | SQLite tables for telemetry and incidents |
| `backend/llm.py` | LLM assistant: sends the live state to the local model and returns its answer |
| `backend/fake_machine.py` | Simulated machine with 4 fault types, for testing without hardware |
| `kg/kg.yaml` | The knowledge graph (43 nodes, 55 edges) |
| `dashboard/index.html` | The dashboard (single file, no build step) |

`data/raw`, `models/` and `*.db` are not in git. You create them with the setup steps below.

## Setup (once)

Needs Python 3.12. On Windows, use WSL Ubuntu.

```bash
git clone https://github.com/bhupalamjathin-svg/dtwin.git
cd dtwin
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_cwru.py
python scripts/extract_features.py
python scripts/train_models.py
```

## Run it

Use two terminals. In each one, first run `cd dtwin && source .venv/bin/activate`.

```bash
# Terminal 1: backend + dashboard
rm -f data/dtwin.db
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000 --no-access-log

# Terminal 2: simulated machine (fault starts after 15 s)
python backend/fake_machine.py --fault imbalance --after 15
```

Open **http://localhost:8000/** in your normal browser (on Windows too, while the backend runs in WSL). The machine runs healthy, then at about 15 seconds the alarm fires and the faulty part turns red.

Fault options: `bearing`, `imbalance`, `looseness`, `overload`.

To reset everything, stop the backend and delete `data/dtwin.db`.

## LLM assistant (optional)

The "Ask the machine" chat uses a local model, so it works offline. Without it the chat still works with built-in answers.

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:7b-instruct          # about 4.7 GB
```

Check it at **http://localhost:8000/llm/status**: you want `"ollama": "up"` and `"model_ready": true`.

On a laptop without a good GPU, use the small model:

```bash
ollama pull qwen2.5:3b
DTWIN_LLM_MODEL=qwen2.5:3b uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000 --no-access-log
```

The first answer takes 10 to 15 seconds while the model loads; after that it stays loaded for 30 minutes. The LLM only explains the knowledge graph's diagnosis. It never controls the machine.

## API

| Endpoint | Use | Who uses it |
|---|---|---|
| `POST /ingest` | Machine data comes in here | Person 1 (UNO Q / replay) |
| `WS /ws` | Live stream of processed messages | Dashboard |
| `GET /history?limit=200` | Recent telemetry | Dashboard |
| `GET /incidents?limit=50` | Fault incident log | Dashboard |
| `POST /ask` | Chat question `{"question", "state"}`, returns `{"answer": ...}` | Dashboard chat |
| `GET /llm/status` | Is Ollama running and the model downloaded | Everyone |
| `GET /docs` | Interactive API docs | Everyone |

## Message format

Every message has this shape. Do not change it without agreeing as a team.

```json
{
  "machine_id": "M1",
  "ts": 1727862000.12,
  "source": "live",
  "rpm": 2850,
  "features": {"rms": 0.42, "peak": 1.3, "crest": 3.1, "kurtosis": 3.4, "fft_peak_hz": 47.5},
  "current_a": 0.81,
  "temp_c": 36.2,
  "health": 92,
  "status": "healthy",
  "diagnosis": null,
  "kg_path": [],
  "action_taken": null
}
```

- **Person 1** fills `source`, `rpm`, `features`, `current_a`, `temp_c`. `source` is `live` or `replay`.
- **Person 2** fills `health`, `status`, `diagnosis`, `kg_path`, `action_taken`. The backend also adds `ml` and `kg_labels`; still to be signed off by the team.
- **Person 3** renders all of it.

Proposed derate command to the MCU (to confirm with Person 1): `{"cmd": "derate", "level": 1 or 2, "reason": "..."}`

## Who owns what

| Person | Area |
|---|---|
| Person 1 | Hardware and embedded: rig, sensors, MCU sketch, replay mode, safety derate, LED matrix |
| Person 2 | AI: ML models, knowledge graph, LLM assistant, backend |
| Person 3 | Dashboard, integration testing, slides and demo script |

## Status

**Working**
- CWRU data, features and trained models
- Knowledge graph with symptom-based fault scoring
- Backend with all API routes and SQLite logging
- Dashboard wired end to end: fake machine → ML → KG → alarm on screen
- LLM chat with a local Qwen2.5 model, grounded in live data

**Next**
- Check all 4 faults highlight the right part on the dashboard
- LLM-written work order when an alarm fires
- UNO Q setup in Arduino App Lab, then the MCU replay sketch sending to `/ingest`
- Networking so the UNO Q and phones can reach the backend (WSL mirrored mode + firewall rule)
- Live demo option: phone accelerometer on a table fan
- Slides, screenshots and rehearsing the 5-minute demo

## Common problems

- **Dashboard says "Reconnecting":** the backend isn't running, or it crashed. Check Terminal 1 for errors.
- **Port 8000 already in use:** another backend is still running. Close it or use `--port 8001`.
- **Another device can't open the dashboard:** WSL needs mirrored networking and a firewall rule for port 8000, and the backend must run with `--host 0.0.0.0`.
- **`ModuleNotFoundError`:** you forgot `source .venv/bin/activate`.
- **Chat gives short canned answers:** the LLM isn't reachable. Open `/llm/status`; if it says `down`, run `ollama serve` in another terminal.
