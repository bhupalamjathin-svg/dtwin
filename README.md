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
   ├── Semantic router: each chat question goes to live data, an NVIDIA cloud model or local Qwen3 8B
   ├── Safety: camera alarms → latched STOP for the machine
   └── SQLite log + WebSocket broadcast
   │  WS /ws
   ▼
Dashboard (browser): drawing and 3D twin, simulation, camera safety, alarms, trends, reasoning chain, work order

Camera (laptop or phone): hand-in-danger-zone, fire and smoke detection run in the browser → POST /safety
```

The AI never controls the motor. Slowing the machine down is rule-based and lives on the MCU, and a safety stop overrides everything. The knowledge graph decides the diagnosis, and the LLM only explains it.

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
| `backend/llm.py` | Local LLM (Ollama): sends the live state to the model and returns its answer |
| `backend/router.py` | Semantic router: picks live data, local model or NVIDIA cloud model per question, with fallbacks |
| `backend/safety.py` | Camera safety events, latched safety stop, phone camera frames |
| `backend/fake_machine.py` | Simulated machine with 4 fault types, for testing without hardware |
| `kg/kg.yaml` | The knowledge graph (43 nodes, 55 edges) |
| `dashboard/index.html` | The dashboard (no build step) |
| `dashboard/camera.html` | Phone safety camera page |
| `dashboard/vision.js` | Hand, fire and smoke detection in the browser |
| `dashboard/vendor/` | Three.js, MediaPipe and ONNX Runtime, bundled so everything works offline |
| `scripts/setup_vision.py` | One-time download of the hand model and export of the fire model |

`data/raw`, `models/`, `*.db` and `.env` are not in git. You create them with the setup steps below.

## Setup (once)

Needs Python 3.12. On Windows, use WSL Ubuntu.

```bash
git clone https://github.com/<owner>/dtwin.git
cd dtwin
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_cwru.py
python scripts/extract_features.py
python scripts/train_models.py
python scripts/setup_vision.py      # only if dashboard/vendor/models/ is empty, see "Camera safety" 
```

## Run it

Use two terminals. In each one, first run `cd dtwin && source .venv/bin/activate`.

```bash
# Terminal 1: backend + dashboard
rm -f data/dtwin.db
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000 --no-access-log

# Terminal 2: simulated machine (fault starts after 15 s), obeying the safety stop
python scripts/run_fake_machine.py --fault imbalance --after 15
```

On stage, add `--ramp 25`: the fault then grows over 25 seconds, so the audience sees the health score slide through **warning** before the **fault** alarm, which is the early-warning story. Without it the fault reaches full size in 3 seconds.

```bash
python scripts/run_fake_machine.py --fault bearing --after 20 --ramp 25
```

Open **http://localhost:8000/** in your normal browser (on Windows too, while the backend runs in WSL). The machine runs healthy, then at about 15 seconds the alarm fires and the faulty part turns red.

Always open the dashboard through the server, never by double-clicking `index.html`: browsers block the 3D model and the camera models on pages opened as files.

### Dashboard tabs

| Tab | Key | What's on it |
|---|---|---|
| Overview | `1` | Everything on one 1080p screen: 3D twin, health and diagnosis, camera and safety, trends, chat |
| Trends and spectrum | `2` | Large RMS, kurtosis and current trends with limits, and the vibration spectrum |
| Diagnostics | `3` | Knowledge-graph reasoning path, symptoms, work order, incident history |
| Camera and safety | `4` | Big camera view, hazard lights, motor state, safety events, how the stop works |
| Ask the machine | `5` | Full chat, plus an AI models panel with a **Test models** button |

- `D` switches light and dark, `F` goes full screen (use it for the demo).
- **3D model / Drawing:** switch on the twin. Drag to rotate, scroll to zoom, double-click to reset.
- **Live data / Simulation:** switch in the header. Simulation opens a drawer with load, fault, time speed, automatic speed limit and a 30-minute forecast. **Hide controls** folds it to one line. Everything is marked "Simulated".
- Tab badges show an alarm from any tab: a count on Diagnostics, **STOP** on Camera and safety.
- **Fault / Repaired** (only while `run_fake_machine.py` runs): **Repaired** makes the fake machine replay the healthy samples it recorded before the fault, so you can test the chat without alarms. **Fault** brings the fault back. The alarm banner also has a **Repair** button. With the real rig these controls don't appear.
- To run with no fault at all: `python scripts/run_fake_machine.py --fault imbalance --after 99999`.

Fault options: `bearing`, `imbalance`, `looseness`, `overload`.

To reset everything, stop the backend and delete `data/dtwin.db`.

## LLM assistant and model router (optional)

The "Ask the machine" chat routes each question by meaning to the cheapest model that can answer it:

| Question type | Answered by |
|---|---|
| Status ("how healthy is it?") | Live data, no LLM (instant) |
| Explanation ("why the alarm?", "what should I check?") | NVIDIA cloud model, then local Qwen3 8B if the cloud is unreachable |
| Deeper analysis ("write a work order", "summarise this shift") | NVIDIA cloud model, with a summary of recent history |
| About the assistant, or off-topic | Fixed answers |

If a model is down, the next one answers instead; if none are reachable, the dashboard's built-in rules answer. Each reply shows which model answered and how long it took. The chat sends the last few turns, so follow-up questions ("and what about the bearing?") work.

To keep everything local even with a key set, start the backend with `DTWIN_PREFER=local`.

**Local model** (works offline):

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3:8b                     # about 5.2 GB, used first if installed
ollama pull nomic-embed-text             # small model the router uses to match questions by meaning
```

**NVIDIA cloud model** (optional, needs internet): sign up free at build.nvidia.com, create an API key (starts with `nvapi-`), and put it in a `.env` file in the dtwin folder:

```bash
echo "NVIDIA_API_KEY=nvapi-your-key-here" > .env
```

NVIDIA retires models every few months (Llama 3.3 70B went in August 2026). The backend tries Nemotron 3.5 Lightning, Mistral Large 4, GLM 5.3 Flash, Muse Glimmer and DeepSeek V4.1 Flash in that order (with their slow "thinking" mode switched off), skips any NVIDIA reports as gone, and if all are gone it asks NVIDIA's model list for a live chat model. To choose yourself, add `NVIDIA_MODEL=publisher/model` to `.env` (a comma list works).

`.env` is in `.gitignore`. Never commit the key. The free tier has limited credits and about 40 requests a minute per model.

Check everything at **http://localhost:8000/llm/test** (or the **Test models** button on the Ask the machine tab). It sends a tiny question to each model and reports `ok`, the time taken, or the exact error. **http://localhost:8000/llm/status** is the quick version that doesn't call the models. The dashboard runs this check by itself a few seconds after it opens and every 10 minutes; the chat panel's subtitle shows which model is answering.

The local model used is the first one installed out of `qwen3:8b`, `qwen2.5:7b-instruct`, `qwen2.5:3b`.

On a laptop without a good GPU, use the small model:

```bash
ollama pull qwen2.5:3b
DTWIN_LLM_MODEL=qwen2.5:3b uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000 --no-access-log
```

The first answer takes 10 to 15 seconds while the model loads; after that it stays loaded for 30 minutes. The LLM only explains the knowledge graph's diagnosis. It never controls the machine.

## Camera safety

A camera watches the fan. Detection runs in the browser, so no video leaves the device; only a small snapshot is sent to the backend when an alarm fires.

- **Hand near the fan:** drag a danger zone around the fan. A hand in the outer zone is a warning; a hand inside the zone is an alarm.
- **Fire and smoke:** a YOLOv8n model trained on the D-Fire dataset, run at 640 px. An alarm needs 2 detections in the last 5 checks. The Fire and Smoke lights show the model's live confidence.
- **Cloud second opinion:** when the local model sees a *possible* fire or smoke (not sure enough to alarm), and an NVIDIA key is set, a snapshot goes to NVIDIA's vision model. If it confirms, the alarm fires and the event says "confirmed by NVIDIA vision". The local model can always alarm on its own, so safety never depends on the cloud.
- **Any alarm latches a safety stop:** the backend sends STOP (`GET /safety/command` returns `{"cmd": "stop"}`), the dashboard shows a hazard banner, and the stop stays until someone presses **Reset safety stop** with the area clear.
- With an NVIDIA key, the vision model adds a one-line description of the snapshot to the safety event.

**One-time setup** (downloads the hand model, exports the fire model to ONNX):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics
python scripts/setup_vision.py
```

On a slow laptop, use `python scripts/setup_vision.py --force --size 320` for a faster but less accurate fire model. Hands work even if the fire model step fails. Once the models exist, commit `dashboard/vendor/models/` so teammates don't need torch or this step.

**Use it:** in the Camera panel, pick the laptop camera, press **Start camera**, then **Set danger zone** and drag a box around the fan.

**Never test fire detection with a real flame near the rig.** Hold up a phone playing a fire video instead.

### Phone as the camera

Phones only allow the camera on `https://` pages, so the phone needs an HTTPS link to the backend.

With internet (easiest), use a Cloudflare quick tunnel, no account needed:

```bash
# install once
curl -L -o cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
sudo dpkg -i cloudflared.deb

cloudflared tunnel --url http://localhost:8000
```

It prints a `https://….trycloudflare.com` address. On the phone, open that address followed by `/camera.html`, press **Start camera**, and set the danger zone. On the dashboard, choose **Phone camera** in the Camera panel to see the phone's view.

This is a demo of vision-based safety, not a certified safety system. Real plants use light curtains and hard-wired emergency stops.

### For Person 1: obey the safety stop

The MCU must stop the motor when `GET /safety/command` returns `{"cmd": "stop"}`, and should also stop on its own if it can't reach the backend. Until it does, the dashboard shows "Stop sent, waiting for the machine".

For the fake machine this is already done: `scripts/run_fake_machine.py` runs `backend/fake_machine.py` unchanged and spins its motor down to 0 rpm while the stop is active, then back up after a reset. Use the same arguments as `fake_machine.py`. Running `fake_machine.py` directly still works, but it ignores the stop.

## Arduino board (Uno + DHT11 + servo + LCD + LEDs + button)

The board plugs into the laptop with the USB cable. `arduino/vyuha_board/vyuha_board.ino` runs on it, and `scripts/arduino_bridge.py` runs on **Windows** (the USB port belongs to Windows, not WSL) and talks to the backend in WSL.

| Part | Job |
|---|---|
| DHT11 | Real temperature and humidity: shown on the dashboard and put into the twin's data |
| Servo | The motor: fast sweep when healthy, slower on a warning or alarm, still on a stop |
| Green LED | Running (blinks on a warning) |
| Red LED | Stopped (blinks on an alarm) |
| White LED | On while the laptop link is alive, blinks when it is lost |
| Button | Emergency stop (safety stop on the dashboard too); press again to ask for a reset |
| LCD | Line 1 temperature and humidity, line 2 the state |

The board also stops the motor by itself above 45 °C (`TEMP_LIMIT`), without the laptop.

1. Arduino IDE: install the libraries "DHT sensor library" (Adafruit) and "LiquidCrystal I2C" (Frank de Brabander), set the pin numbers at the top of the sketch to match the wiring, upload. Close the Serial Monitor afterwards.
2. Windows PowerShell, in the dtwin folder: `pip install pyserial websocket-client` then `python scripts\arduino_bridge.py` (add `--port COM5` if it can't find the board).
3. Run the backend and `run_fake_machine.py` as usual. The dashboard's twin strip shows "Arduino board: 29.4 °C · 58% RH" once readings arrive.

## API

| Endpoint | Use | Who uses it |
|---|---|---|
| `POST /ingest` | Machine data comes in here | Person 1 (UNO Q / replay) |
| `WS /ws` | Live stream of processed messages | Dashboard |
| `GET /history?limit=200` | Recent telemetry | Dashboard |
| `GET /incidents?limit=50` | Fault incident log | Dashboard |
| `POST /ask` | Chat question `{"question", "state"}`, returns `{"answer": ...}` | Dashboard chat |
| `GET /llm/status` | Ollama, embedding model and NVIDIA key status | Everyone |
| `GET /llm/test` | Asks each model a tiny question; reports ok, time or error | Everyone |
| `POST /safety` | Camera reports a hand, fire or smoke event | Camera pages |
| `GET /safety/state` | Safety stop, active detections, recent events | Dashboard |
| `GET /safety/command` | `{"cmd": "stop"}` or `{"cmd": "run"}` | Person 1 (MCU) |
| `POST /safety/reset` | Clear the stop (refused while a hazard is still seen) | Dashboard |
| `POST /safety/frame`, `GET /safety/frame.jpg` | Phone camera's view, for the dashboard | Phone page, dashboard |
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
- LLM chat: an NVIDIA cloud model with local Qwen3 8B as backup, grounded in live data, with follow-up memory
- Semantic router: live data, local model or NVIDIA cloud model per question, with fallbacks
- 3D twin and simulation mode with a 30-minute forecast
- Camera safety: hand danger zone, fire and smoke detection, latched safety stop, phone camera

**Next**
- Check all 4 faults highlight the right part on the dashboard
- Machine obeys `/safety/command` (MCU sketch and `fake_machine.py`)
- Test the real fire model and tune thresholds with the actual camera and lighting
- UNO Q setup in Arduino App Lab, then the MCU replay sketch sending to `/ingest`
- Networking so the UNO Q and phones can reach the backend (WSL mirrored mode + firewall rule)
- Live demo option: phone accelerometer on a table fan
- Slides, screenshots and rehearsing the 5-minute demo

## Common problems

- **Dashboard says "Reconnecting":** the backend isn't running, or it crashed. Check Terminal 1 for errors.
- **Port 8000 already in use:** another backend is still running. Close it or use `--port 8001`.
- **Another device can't open the dashboard:** WSL needs mirrored networking and a firewall rule for port 8000, and the backend must run with `--host 0.0.0.0`.
- **`ModuleNotFoundError`:** you forgot `source .venv/bin/activate`.
- **Chat gives short canned answers:** no model is reachable. Open `/llm/test` to see which part fails. Ollama `down`: run `ollama serve` in another terminal. NVIDIA `401`: the key in `.env` is wrong; restart the backend after fixing it.
- **3D model or camera stays on "Loading…":** the page was opened as a file, or `dashboard/vendor/` is missing. Open it through `http://localhost:8000/`.
- **"Hand model not found" or "Fire model not found":** run `python scripts/setup_vision.py`.
- **Phone says it can't use the camera:** the page isn't `https://`. Use the Cloudflare tunnel link.

## Arduino UNO Q board (no COM port, no Windows bridge)

The UNO Q runs the board itself: `arduino/vyuha_unoq/sketch/sketch.ino` on the MCU (pins) and
`arduino/vyuha_unoq/python/main.py` on its Linux side, which talks to the backend over Wi-Fi.
It polls `GET /board/command` (STOP / ALARM / WARN / RUN, from the safety stop and the state the
dashboard publishes to `/twin/state`) and posts readings to `/hw` and button presses to `/safety`.
Open it in Arduino App Lab, add the libraries DHT11 (Dhruba Saha), Servo (1.3.0+) and
LiquidCrystal I2C, set `BACKEND` in main.py to the tunnel URL or the laptop's address, and press Run.
UNO Q pins are 3.3 V: power the DHT11 and LCD from 3.3V, the servo from 5V.
