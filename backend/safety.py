"""Camera safety: hand-in-danger-zone, fire and smoke alarms.

Detection runs in the browser (laptop or phone camera). The browser reports events here, and this
module is the single place that decides whether the machine must STOP:

    POST /safety            report an event {kind, level, confidence, source, snapshot?}
    GET  /safety/state      current safety state (dashboard polls this)
    GET  /safety/command    what the machine must do right now ({"cmd": "stop"} or {"cmd": "run"})
    POST /safety/reset      clear the stop once the area is clear (a person presses it)
    POST /safety/verify     second opinion from the NVIDIA vision model on a possible fire or smoke
    POST /safety/frame      a phone camera posts its latest annotated JPEG
    GET  /safety/frame.jpg  the dashboard shows the phone's view

A safety stop is latched. Fire, smoke and the stop button stay latched until someone resets them.
A hand stop resumes on its own once no hand has been seen for AUTO_RESUME seconds
(DTWIN_AUTO_RESUME in .env; 0 turns this off, so hand stops also need a manual reset).
A stop always overrides the AI and the speed limit. The MCU should also stop on its own if it hears nothing from the backend.
"""
import asyncio
import os
import time
import uuid

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from backend import alerts
from backend.router import describe_image, nvidia_key, self_test, verify_hazard, warm_up
_warm_task = []

safety_router = APIRouter()

STATE = {
    "stopped": False,          # latched safety stop
    "stopped_by": None,        # the event that caused it
    "stopped_at": None,
    "active": {},              # (source, kind) -> latest event while it is still being seen
    "events": [],              # newest first, capped
    "hand_seen": 0.0,          # last time any camera reported a hand (warning or alarm)
}
_frame = {"bytes": None, "ts": 0.0, "source": None}
ACTIVE_TIMEOUT = 3.0           # seconds without a report before a detection counts as cleared
try:
    AUTO_RESUME = max(0.0, float(os.getenv("DTWIN_AUTO_RESUME", "3")))   # hand stops only; 0 = off
except ValueError:
    AUTO_RESUME = 3.0

KIND_WORDS = {"hand": "Hand in danger zone", "hand_near": "Hand approaching the machine",
              "fire": "Fire detected", "smoke": "Smoke detected", "button": "Emergency stop button pressed"}


_last_verify = {}


class VerifyRequest(BaseModel):
    kind: str                       # fire | smoke
    snapshot: str
    source: str = "laptop"
    local_confidence: float | None = None


class SafetyEvent(BaseModel):
    kind: str                       # hand | fire | smoke
    level: str                      # warning | alarm | clear
    confidence: float | None = None
    source: str = "laptop"          # laptop | phone
    snapshot: str | None = None     # small JPEG data URL, sent with alarms


def _prune():
    now = time.time()
    for k in [k for k, e in STATE["active"].items() if now - e["ts"] > ACTIVE_TIMEOUT]:
        del STATE["active"][k]
    _auto_resume(now)


def _hand_stop() -> bool:
    by = STATE["stopped_by"]
    return bool(STATE["stopped"] and by and by.get("kind") == "hand" and AUTO_RESUME > 0)


def _resume_in(now: float):
    """Seconds left before a hand stop clears itself, or None if this stop will not auto-resume."""
    if not _hand_stop():
        return None
    if any(e["kind"] == "hand" for e in STATE["active"].values()):
        return AUTO_RESUME                      # hand still in view: the countdown has not started
    return max(0.0, AUTO_RESUME - (now - STATE["hand_seen"]))


def _auto_resume(now: float):
    left = _resume_in(now)
    if left is None or left > 0:
        return
    by = STATE["stopped_by"]
    STATE["stopped"], STATE["stopped_by"], STATE["stopped_at"] = False, None, None
    STATE["events"].insert(0, {"id": uuid.uuid4().hex[:8], "ts": now, "kind": "hand", "level": "resume",
                               "source": by.get("source"), "confidence": None, "description": None,
                               "title": "Auto-resumed", "description": f"No hand in the danger zone for {AUTO_RESUME:g} s, so the machine restarted."})
    del STATE["events"][200:]
    alerts.on_safety_resume(by, AUTO_RESUME)


def _public_state():
    _prune()
    return {
        "stopped": STATE["stopped"], "stopped_by": STATE["stopped_by"], "stopped_at": STATE["stopped_at"],
        "auto_resume": AUTO_RESUME, "resume_in": _resume_in(time.time()),
        "active": list(STATE["active"].values()),
        "events": [{k: v for k, v in e.items() if not k.startswith("_")} for e in STATE["events"][:30]],
        "frame_ts": _frame["ts"], "frame_source": _frame["source"],
    }


def command():
    """For the MCU path: include this in the /ingest reply, or let the MCU poll /safety/command."""
    _prune()                                     # lets a hand stop clear itself even if no dashboard is open
    return {"cmd": "stop", "reason": STATE["stopped_by"]["title"]} if STATE["stopped"] else None


async def _describe_later(event):
    text = await describe_image(event.pop("_snapshot", None), event["title"])
    if text:
        event["description"] = text


@safety_router.post("/safety")
async def report(ev: SafetyEvent):
    if ev.kind not in ("hand", "fire", "smoke", "button") or ev.level not in ("warning", "alarm", "clear"):
        raise HTTPException(400, "kind must be hand|fire|smoke|button and level warning|alarm|clear")
    key = f"{ev.source}:{ev.kind}"
    now = time.time()
    if ev.level == "clear":
        STATE["active"].pop(key, None)
        return _public_state()
    if ev.kind == "hand":
        STATE["hand_seen"] = now                 # any hand sighting restarts the auto-resume countdown

    kind_word = "hand" if ev.kind == "hand" and ev.level == "alarm" else ("hand_near" if ev.kind == "hand" else ev.kind)
    prev = STATE["active"].get(key)
    event = {"id": uuid.uuid4().hex[:8], "ts": now, "kind": ev.kind, "level": ev.level, "source": ev.source,
             "confidence": ev.confidence, "title": KIND_WORDS[kind_word], "description": None}
    STATE["active"][key] = event

    # log only rising edges (new detection, or warning -> alarm), not every repeat report
    if prev is None or (prev["level"] == "warning" and ev.level == "alarm"):
        STATE["events"].insert(0, event)
        del STATE["events"][200:]
        if ev.level == "alarm" and ev.snapshot:
            event["_snapshot"] = ev.snapshot
            asyncio.create_task(_describe_later(event))
    else:
        STATE["active"][key] = {**prev, "ts": now, "confidence": ev.confidence}

    if ev.level == "alarm" and STATE["stopped"] and ev.kind != "hand" and _hand_stop():
        # fire/smoke/button during a hand stop: the stop now needs a manual reset
        STATE["stopped_by"] = {k: v for k, v in event.items() if not k.startswith("_")}
        alerts.on_safety_stop(STATE["stopped_by"], ev.snapshot)
    if ev.level == "alarm" and not STATE["stopped"]:
        STATE["stopped"] = True
        STATE["stopped_by"] = {k: v for k, v in event.items() if not k.startswith("_")}
        STATE["stopped_at"] = now
        alerts.on_safety_stop(STATE["stopped_by"], ev.snapshot)
    return _public_state()


@safety_router.post("/safety/verify")
async def verify(req: VerifyRequest):
    """The local model saw a possible fire or smoke. Ask the cloud vision model; if it agrees, raise the alarm.
    The local model can still raise the alarm on its own, so safety never depends on the cloud."""
    now = time.time()
    if now - _last_verify.get(req.source, 0) < 4:
        return {"checked": False, "reason": "rate limited"}
    _last_verify[req.source] = now
    try:
        v = await verify_hazard(req.snapshot, req.kind)
    except Exception as e:
        return {"checked": False, "reason": str(e)[:200]}
    hit = "fire" if v["fire"] else "smoke" if v["smoke"] else None
    confirmed = hit is not None and v["confidence"] >= 0.6
    if confirmed:
        await report(SafetyEvent(kind=hit, level="alarm", confidence=v["confidence"], source=req.source, snapshot=req.snapshot))
        ev = STATE["events"][0] if STATE["events"] else None
        if ev and ev["kind"] == hit:
            ev["via"] = f"confirmed by {v.get('model') or 'AI vision'}"
            if v["what"]:
                ev["description"] = ev.get("description") or v["what"]
        if STATE["stopped_by"] and STATE["stopped_by"].get("kind") == hit:
            STATE["stopped_by"]["via"] = f"confirmed by {v.get('model') or 'AI vision'}"
    return {"checked": True, "confirmed": confirmed, **{k: v[k] for k in ("fire", "smoke", "confidence", "what")}}


@safety_router.get("/llm/test")
async def llm_test():
    """Ask every model a tiny question and report which ones work (shown in the Assistant tab)."""
    return await self_test()


@safety_router.get("/safety/state")
async def state():
    if not _warm_task:   # the dashboard polls this right after the page opens: load the models in the background then
        _warm_task.append(asyncio.create_task(warm_up()))
    return _public_state()


@safety_router.get("/safety/command")
async def get_command():
    return command() or {"cmd": "run"}


# ---- Repair switch for the fake machine (test rig only; a real MCU ignores this) ----
FAKE = {"repaired": False, "seen": 0.0}


@safety_router.get("/fake/state")
async def fake_state(poll: int = 0):
    if poll:                      # the fake-machine wrapper polls with ?poll=1, so the dashboard knows it is running
        FAKE["seen"] = time.time()
    return {"repaired": FAKE["repaired"], "running": time.time() - FAKE["seen"] < 3}


@safety_router.post("/fake/repair")
async def fake_repair(on: bool = True):
    FAKE["repaired"] = on
    return await fake_state()


@safety_router.post("/safety/reset")
async def reset():
    _prune()
    alarms = [e for e in STATE["active"].values() if e["level"] == "alarm"]
    if alarms:
        raise HTTPException(409, f"Cannot reset: {alarms[0]['title'].lower()} is still being detected.")
    STATE["stopped"], STATE["stopped_by"], STATE["stopped_at"] = False, None, None
    return _public_state()


@safety_router.post("/safety/frame")
async def post_frame(request: Request, source: str = "phone"):
    body = await request.body()
    if len(body) > 600_000:
        raise HTTPException(413, "frame too large")
    _frame.update(bytes=body, ts=time.time(), source=source)
    return {"ok": True}


@safety_router.get("/safety/frame.jpg")
async def get_frame():
    if not _frame["bytes"] or time.time() - _frame["ts"] > 5:
        raise HTTPException(404, "no recent phone frame")
    return Response(_frame["bytes"], media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# ---- Readings from the Arduino board (sent by scripts/arduino_bridge.py) ----
HW = {"temp_c": None, "humidity": None, "ts": 0.0, "port": None}


class HwReading(BaseModel):
    temp_c: float | None = None
    humidity: float | None = None
    port: str | None = None


@safety_router.post("/hw")
async def hw_post(r: HwReading):
    if r.temp_c is not None:
        HW["temp_c"] = round(r.temp_c, 1)
    if r.humidity is not None:
        HW["humidity"] = round(r.humidity, 1)
    HW["port"] = r.port or HW["port"]
    HW["ts"] = time.time()
    level = hw_level()
    if level == "alarm" and HW.get("_level") != "alarm":
        alerts.on_temperature(HW["temp_c"], TEMP_ALARM)
    HW["_level"] = level
    return {"ok": True}


# Board temperature limits (°C). Change with DTWIN_TEMP_WARN / DTWIN_TEMP_ALARM before starting uvicorn.
import os as _os
TEMP_WARN = float(_os.environ.get("DTWIN_TEMP_WARN") or 28)
TEMP_ALARM = float(_os.environ.get("DTWIN_TEMP_ALARM") or 30)


def hw_level():
    t = HW["temp_c"]
    if t is None or time.time() - HW["ts"] > 10:
        return "ok"
    return "alarm" if t >= TEMP_ALARM else "warn" if t >= TEMP_WARN else "ok"


@safety_router.get("/hw/latest")
async def hw_latest():
    return {**{k: v for k, v in HW.items() if not k.startswith("_")}, "fresh": time.time() - HW["ts"] < 10, "level": hw_level(),
            "warn_c": TEMP_WARN, "alarm_c": TEMP_ALARM}


# ---- Simulation state from the dashboard, so the real board follows simulated faults too ----
TWIN = {"status": "healthy", "level": 0, "ts": 0.0}


class TwinState(BaseModel):
    status: str = "healthy"
    level: int = 0


@safety_router.post("/twin/state")
async def twin_post(t: TwinState):
    TWIN.update(status=t.status, level=t.level, ts=time.time())
    return {"ok": True}


@safety_router.get("/twin/state")
async def twin_get():
    return {**TWIN, "fresh": time.time() - TWIN["ts"] < 3}


# ---- One word for the board (UNO Q app polls this): STOP / ALARM / WARN / RUN ----
# ---- UNO Q board: pins found with scripts/find_pins_unoq.py, and the pin test it drives ----
import json as _json
_PINS_FILE = "board_pins.json"
BOARD = {"test": None, "test_id": 0, "seen": 0.0, "pins": None}
try:
    BOARD["pins"] = _json.load(open(_PINS_FILE))
except Exception:
    pass


def _board_mode():
    if (command() or {}).get("cmd") == "stop":
        return "STOP"
    hot = hw_level()                          # board temperature counts even with the dashboard closed
    fresh = time.time() - TWIN["ts"] < 3      # the dashboard publishes the machine's state twice a second
    if hot == "alarm" or (fresh and (TWIN["status"] == "fault" or TWIN["level"] >= 2)):
        return "ALARM"
    if hot == "warn" or (fresh and (TWIN["status"] == "warning" or TWIN["level"] == 1)):
        return "WARN"
    return "RUN"


@safety_router.get("/board/command")
async def board_command():
    BOARD["seen"] = time.time()
    test = BOARD["test"]
    if test and time.time() - test["ts"] > 120:   # a forgotten test ends by itself
        BOARD["test"] = test = None
    return {"mode": _board_mode(), "pins": BOARD["pins"],
            "test": {k: test[k] for k in ("pin", "kind", "id")} if test else None}


class PinTest(BaseModel):
    pin: int = -1
    kind: str = "off"          # on | pulse | off


@safety_router.post("/board/test")
async def board_test(t: PinTest):
    BOARD["test_id"] += 1
    BOARD["test"] = None if t.kind == "off" or t.pin < 0 else \
        {"pin": t.pin, "kind": 2 if t.kind == "pulse" else 1, "id": BOARD["test_id"], "ts": time.time()}
    return {"ok": True}


class BoardPins(BaseModel):
    green: int
    red: int
    white: int
    motor: int
    motor_kind: str = "servo"  # servo | dc


@safety_router.post("/board/pins")
async def board_pins(p: BoardPins):
    BOARD["pins"] = p.model_dump()
    try:
        _json.dump(BOARD["pins"], open(_PINS_FILE, "w"))
    except OSError:
        pass
    return {"ok": True, "pins": BOARD["pins"]}


@safety_router.get("/board/info")
async def board_info():
    return {"seen_s_ago": round(time.time() - BOARD["seen"], 1) if BOARD["seen"] else None,
            "pins": BOARD["pins"], "test": BOARD["test"]}
