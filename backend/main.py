import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from backend import alerts, db, pipeline

class Manager:
    def __init__(self): self.clients = set()
    async def broadcast(self, msg):
        for ws in list(self.clients):
            try: await ws.send_json(msg)
            except Exception: self.clients.discard(ws)

manager = Manager()
engine = None

@asynccontextmanager
async def lifespan(app):
    global engine
    db.init_db()
    engine = pipeline.Pipeline()
    yield

app = FastAPI(title="Digital Twin backend — Person 2", lifespan=lifespan)

@app.post("/ingest")
async def ingest(msg: dict):
    out = engine.process(msg)
    db.insert_telemetry(out)
    alerts.on_machine_state(out)
    await manager.broadcast(out)
    return out

@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    manager.clients.add(sock)
    try:
        while True: await sock.receive_text()
    except WebSocketDisconnect:
        manager.clients.discard(sock)

@app.get("/history")
def history(limit: int = 200): return JSONResponse(db.recent(limit))

@app.get("/incidents")
def incidents(limit: int = 50): return JSONResponse(db.list_incidents(limit))

# ---- LLM assistant ("Ask the machine") ----
from pydantic import BaseModel
from backend.llm import ask_llm, llm_status
from backend.router import route_question, router_status
from backend.safety import safety_router, command as safety_command
app.include_router(safety_router)
from backend.edge import edge_router
app.include_router(edge_router)


class AskIn(BaseModel):
    question: str
    state: dict | None = None


@app.post("/ask")
async def ask(body: AskIn):
    try:
        return await route_question(body.question, body.state or {})
    except Exception as e:
        # The dashboard falls back to its built-in answers when answer is None
        return {"answer": None, "error": str(e)}


@app.get("/ml/metrics")
def ml_metrics():
    """Results of the honest model test (scripts/train_models.py writes models/metrics.json)."""
    import json
    from pathlib import Path
    f = Path(__file__).resolve().parents[1] / "models" / "metrics.json"
    if not f.exists():
        return JSONResponse({"error": "no models/metrics.json yet: run scripts/train_models.py"}, status_code=404)
    out = json.loads(f.read_text())
    cnn = f.parent / "metrics_cnn.json"          # deep-learning comparison (scripts/train_cnn.py), if it has been run
    if cnn.exists():
        out["cnn"] = json.loads(cnn.read_text())
    return JSONResponse(out)


@app.get("/alerts/status")
def alerts_status():
    return {"enabled": alerts.enabled(), "channels": alerts.channels(), "cooldown_s": alerts.COOLDOWN, "log": alerts.LOG[:10]}


@app.post("/alerts/test")
async def alerts_test():
    if not alerts.enabled():
        return {"sent": False, "reason": "Set NTFY_TOPIC (or TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID) in .env, then restart"}
    alerts.notify("test", "✅ Vyuha digital twin: phone alerts are working.", force=True)
    return {"sent": True, "channels": alerts.channels(), "note": "check your phone; GET /alerts/status shows the result"}


@app.get("/llm/status")
async def llm_check():
    return await router_status()


from pathlib import Path
from fastapi.staticfiles import StaticFiles
app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1] / "dashboard", html=True), name="ui")
