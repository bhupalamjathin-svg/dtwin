"""Phone alerts through ntfy (simplest: an app, no account) and/or a Telegram bot.

Sends a message when the machine goes into fault, when it recovers, when a safety stop latches
(with the camera snapshot when there is one), and when the board temperature reaches the alarm limit.

Settings in .env (set ntfy, Telegram, or both; with neither, alerts are simply off):
    NTFY_TOPIC           a topic name you make up, e.g. vyuha-sai-8471 (hard to guess: anyone who
                         knows it can read it). Install the ntfy app and subscribe to the same topic.
    NTFY_SERVER          default https://ntfy.sh
    TELEGRAM_BOT_TOKEN   from @BotFather
    TELEGRAM_CHAT_ID     your chat id (send your bot a message, then open
                         https://api.telegram.org/bot<TOKEN>/getUpdates and copy "chat":{"id": ...})
    DTWIN_ALERT_COOLDOWN seconds between two alerts of the same kind, default 60

Alerts never block the machine: they are sent in the background and failures are only logged.
"""
import asyncio
import base64
import os
import time
from pathlib import Path

import httpx


def _load_env():
    env = Path(__file__).resolve().parents[1] / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

COOLDOWN = float(os.getenv("DTWIN_ALERT_COOLDOWN") or 60)
_last = {}                 # kind -> time of the last alert sent
LOG = []                   # newest first: what was sent or why it failed (shown by GET /alerts/status)


def _cfg():
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()


def _ntfy():
    return (os.getenv("NTFY_SERVER") or "https://ntfy.sh").rstrip("/"), os.getenv("NTFY_TOPIC", "").strip()


def channels() -> list:
    token, chat = _cfg()
    return (["ntfy"] if _ntfy()[1] else []) + (["telegram"] if token and chat else [])


def enabled() -> bool:
    return bool(channels())


def _log(kind, ok, detail):
    LOG.insert(0, {"ts": time.time(), "kind": kind, "ok": ok, "detail": str(detail)[:200]})
    del LOG[30:]


TITLES = {"fault": ("Machine fault", "high", "warning"), "recovered": ("Machine recovered", "default", "white_check_mark"),
          "resumed": ("Machine resumed", "default", "white_check_mark"),
          "safety": ("SAFETY STOP", "urgent", "rotating_light"), "temperature": ("Overheating", "high", "thermometer"),
          "test": ("Vyuha test", "default", "bell")}


async def _send_ntfy(kind: str, text: str, snapshot: str | None = None):
    server, topic = _ntfy()
    title, prio, tag = TITLES.get(kind, ("Vyuha alert", "default", "bell"))
    # header values must be plain ASCII; the full text (with emoji) goes in the body
    hdr = {"Title": f"Vyuha: {title}", "Priority": prio, "Tags": tag}
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            if snapshot and snapshot.startswith("data:image"):
                img = base64.b64decode(snapshot.split(",", 1)[1])
                msg = text.encode("ascii", "ignore").decode().replace("\n", " | ").strip()
                r = await client.put(f"{server}/{topic}", content=img,
                                     headers={**hdr, "Filename": "snapshot.jpg", "Message": msg[:900]})
            else:
                r = await client.post(f"{server}/{topic}", content=text.encode(), headers=hdr)
        ok = r.status_code < 400
        _log(kind, ok, "sent by ntfy" if ok else f"ntfy HTTP {r.status_code} {r.text[:150]}")
    except Exception as e:
        _log(kind, False, f"ntfy {type(e).__name__}: {e}")


async def _send(kind: str, text: str, snapshot: str | None = None):
    if _ntfy()[1]:
        await _send_ntfy(kind, text, snapshot)
    token, chat = _cfg()
    if not (token and chat):
        return
    base = f"{os.getenv('DTWIN_TELEGRAM_API', 'https://api.telegram.org')}/bot{token}"
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            if snapshot and snapshot.startswith("data:image"):
                img = base64.b64decode(snapshot.split(",", 1)[1])
                r = await client.post(f"{base}/sendPhoto", data={"chat_id": chat, "caption": text[:1000]},
                                      files={"photo": ("snapshot.jpg", img, "image/jpeg")})
            else:
                r = await client.post(f"{base}/sendMessage", json={"chat_id": chat, "text": text[:4000]})
        ok = r.status_code < 400
        _log(kind, ok, "sent by Telegram" if ok else f"Telegram HTTP {r.status_code} {r.text[:150]}")
    except Exception as e:
        _log(kind, False, f"Telegram {type(e).__name__}: {e}")


def notify(kind: str, text: str, snapshot: str | None = None, force: bool = False) -> bool:
    """Queue an alert. Same-kind alerts closer than COOLDOWN seconds are dropped. Returns True if queued."""
    if not enabled():
        return False
    now = time.time()
    if not force and now - _last.get(kind, 0) < COOLDOWN:
        return False
    _last[kind] = now
    try:
        asyncio.get_running_loop().create_task(_send(kind, text, snapshot))
    except RuntimeError:          # no event loop (called from a plain thread): send synchronously
        asyncio.run(_send(kind, text, snapshot))
    return True


# ---- what each event says ----
_machine = {"status": None}


def on_machine_state(out: dict):
    """Called for every processed reading; alerts only on changes into and out of fault."""
    status, prev = out.get("status"), _machine["status"]
    _machine["status"] = status
    if prev is None or status == prev:
        return
    mid = out.get("machine_id", "machine")
    if status == "fault":
        fault = (out.get("ml") or {}).get("rf_fault") or "fault"
        act = out.get("action_taken") or {}
        text = (f"⚠️ {mid}: FAULT\nHealth {out.get('health')}/100\n"
                f"{out.get('diagnosis') or fault}")
        if isinstance(act, dict) and act.get("level"):
            text += f"\nAction: speed limited (level {act['level']})"
        notify("fault", text)
    elif status == "healthy" and prev == "fault":
        notify("recovered", f"✅ {mid}: back to healthy (health {out.get('health')}/100)")


def on_safety_stop(event: dict, snapshot: str | None = None):
    text = f"🛑 SAFETY STOP: {event.get('title', 'safety stop')}\nSource: {event.get('source', '?')}"
    if event.get("confidence") is not None:
        text += f", confidence {round(float(event['confidence']) * 100)}%"
    auto = event.get("kind") == "hand" and _auto_resume_s() > 0
    text += (f"\nThe motor is stopped. It restarts by itself once no hand is seen for {_auto_resume_s():g} s."
             if auto else "\nThe motor is stopped. Reset on the dashboard once the area is clear.")
    notify("safety", text, snapshot, force=True)       # a stop is always worth a message


def _auto_resume_s() -> float:
    try:
        return max(0.0, float(os.getenv("DTWIN_AUTO_RESUME", "3")))
    except ValueError:
        return 3.0


def on_safety_resume(event: dict, seconds: float):
    notify("resumed", f"▶️ Machine resumed: no hand in the danger zone for {seconds:g} s "
                      f"(stopped for: {event.get('title', 'safety stop')})", force=True)


def on_temperature(temp_c: float, limit: float):
    notify("temperature", f"🌡️ Board temperature {temp_c} °C reached the alarm limit ({limit} °C). The motor is stopped.")
