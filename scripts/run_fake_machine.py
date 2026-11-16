"""Run backend/fake_machine.py with a motor that obeys the safety stop.

    python scripts/run_fake_machine.py --fault imbalance --after 99999

Same arguments as fake_machine.py, which runs unchanged. This wrapper plays the part the
real MCU will play: it checks GET /safety/command a few times a second, and while the
answer is "stop" the simulated motor spins down to 0 rpm. After a reset it spins back up.

Repair switch: the dashboard's "Repair" button sets /fake/repair. While it is on, this wrapper
replays the healthy samples recorded before the fault started, so the machine looks fixed.
A slow backend no longer crashes the fake machine: that sample is skipped and it carries on.
"""
import copy
import datetime
import json
import os
import runpy
import sys
import threading
import time
from pathlib import Path

BASE = os.getenv("DTWIN_URL", "http://127.0.0.1:8000")
FAKE = Path(__file__).resolve().parents[1] / "backend" / "fake_machine.py"

S = {"stop": False, "factor": 1.0, "t": time.time(), "hooked": False, "reachable": None,
     "repaired": False, "healthy": [], "i": 0, "t0": time.time(), "warned": set(), "hw": None}


def _arg(name, default):
    a = sys.argv[1:]
    for i, x in enumerate(a):
        if x == name and i + 1 < len(a):
            return a[i + 1]
        if x.startswith(name + "="):
            return x.split("=", 1)[1]
    return default


AFTER = float(_arg("--after", 15))   # samples before this are healthy, so they can be replayed later


def warn_once(key, text):
    if key not in S["warned"]:
        S["warned"].add(key)
        print(f"\n[safety] {text}", flush=True)


def poll_command():
    import urllib.request
    while True:
        try:
            with urllib.request.urlopen(f"{BASE}/safety/command", timeout=1) as r:
                cmd = json.loads(r.read().decode()).get("cmd")
            if cmd == "stop" and not S["stop"]:
                print("\n[safety] STOP received: spinning the motor down", flush=True)
            if cmd != "stop" and S["stop"]:
                print("\n[safety] stop cleared: spinning the motor back up", flush=True)
            S["stop"], S["reachable"] = (cmd == "stop"), True
            with urllib.request.urlopen(f"{BASE}/fake/state?poll=1", timeout=1) as r:
                rep = bool(json.loads(r.read().decode()).get("repaired"))
            try:
                with urllib.request.urlopen(f"{BASE}/hw/latest", timeout=1) as r:
                    hw = json.loads(r.read().decode())
                if hw.get("fresh") and hw.get("temp_c") is not None:
                    if S["hw"] is None:
                        print("\n[board] real temperature from the Arduino is now in the data", flush=True)
                    S["hw"] = hw
                else:
                    S["hw"] = None
            except Exception:
                S["hw"] = None
            if rep != S["repaired"]:
                print("\n[repair] " + ("REPAIRED from the dashboard: sending healthy data" if rep else "fault is back"), flush=True)
                S["repaired"] = rep
        except Exception:
            S["reachable"] = False   # a real MCU would also stop here; the simulator just keeps going
        time.sleep(0.3)


def motor_factor():
    """1.0 = full speed, 0.0 = stopped. Spins down in about 1.5 s, up in about 3 s."""
    now = time.time()
    dt, S["t"] = now - S["t"], now
    target, tau = (0.0, 0.5) if S["stop"] else (1.0, 1.0)
    S["factor"] += (target - S["factor"]) * min(1.0, dt / tau)
    if S["factor"] < 0.01:
        S["factor"] = 0.0
    return S["factor"]


def shape(msg):
    """Apply the motor state to one telemetry message."""
    if not isinstance(msg, dict) or "rpm" not in msg:
        return msg
    hw = S["hw"]
    if hw:                                    # real temperature and humidity from the board
        msg = dict(msg)
        msg["temp_c"] = hw["temp_c"]
        if hw.get("humidity") is not None:
            msg["humidity"] = hw["humidity"]
    k = motor_factor()
    if k >= 0.999:
        return msg
    m = dict(msg)
    m["rpm"] = (msg.get("rpm") or 0) * k
    if isinstance(msg.get("current_a"), (int, float)):
        m["current_a"] = 0.01 + (msg["current_a"] - 0.01) * k
    f = dict(msg.get("features") or {})
    for key in ("rms", "peak"):
        if isinstance(f.get(key), (int, float)):
            f[key] = f[key] * (0.1 + 0.9 * k)
    for key in ("fft_peak_amp",):
        if isinstance(f.get(key), (int, float)):
            f[key] = f[key] * k
    if isinstance(f.get("fft_peak_hz"), (int, float)) and k < 0.05:
        f["fft_peak_hz"] = 0.0
    if f:
        m["features"] = f
    return m


def fresh_time(v):
    """Same kind of timestamp as v, but now."""
    now = time.time()
    if isinstance(v, (int, float)):
        return int(now * 1000) if v > 1e12 else now if v > 1e9 else v
    if isinstance(v, str):
        try:
            datetime.datetime.fromisoformat(v.replace("Z", "+00:00"))
            return datetime.datetime.now(datetime.timezone.utc).isoformat()
        except ValueError:
            return v
    return v


def repaired_payload(kwargs):
    """Record healthy samples before the fault; while repaired, send those instead of the faulty ones."""
    key = "json" if kwargs.get("json") is not None else next((k for k in ("data", "content") if isinstance(kwargs.get(k), (str, bytes))), None)
    if key is None:
        return kwargs
    raw = kwargs[key]
    try:
        body = raw if key == "json" else json.loads(raw)
    except Exception:
        return kwargs
    if time.time() - S["t0"] < AFTER - 1 and len(S["healthy"]) < 400:
        S["healthy"].append(copy.deepcopy(body))
        return kwargs
    if not S["repaired"]:
        return kwargs
    if not S["healthy"]:
        warn_once("norec", "Repair needs a few healthy seconds first: start with --after 10 or more.")
        return kwargs
    rec = copy.deepcopy(S["healthy"][S["i"] % len(S["healthy"])])
    S["i"] += 1
    for item in (rec if isinstance(rec, list) else [rec]):
        if isinstance(item, dict):
            for k in ("ts", "timestamp", "time", "t"):
                if k in item:
                    item[k] = fresh_time(item[k])
    kwargs[key] = rec if key == "json" else json.dumps(rec)
    return kwargs


def shape_payload(kwargs, url):
    if not str(url).rstrip("/").endswith("/ingest"):
        return kwargs
    S["hooked"] = True
    kwargs = repaired_payload(kwargs)
    if isinstance(kwargs.get("timeout"), (int, float)) and kwargs["timeout"] < 10:
        kwargs["timeout"] = 10      # a busy backend (an LLM loading) can take a few seconds; wait instead of crashing
    if "json" in kwargs and kwargs["json"] is not None:
        j = kwargs["json"]
        kwargs["json"] = [shape(x) for x in j] if isinstance(j, list) else shape(j)
    else:
        for key in ("data", "content"):
            raw = kwargs.get(key)
            if isinstance(raw, (str, bytes)):
                try:
                    j = json.loads(raw)
                    j = [shape(x) for x in j] if isinstance(j, list) else shape(j)
                    kwargs[key] = json.dumps(j)
                except Exception:
                    pass
    return kwargs


class Skipped:
    """Stands in for a reply when the backend was too slow, so fake_machine.py keeps running."""
    status_code, ok, text, content, headers = 503, False, "", b"", {}
    def json(self): return {}
    def raise_for_status(self): pass


def safe(call, url):
    try:
        return call()
    except Exception as e:
        if not str(url).rstrip("/").endswith("/ingest"):
            raise
        print(f"\n[safety] backend slow or down ({type(e).__name__}), skipped one sample", flush=True)
        time.sleep(0.5)
        return Skipped()


def wrap(owner, name, is_method):
    original = getattr(owner, name, None)
    if original is None:
        return
    if is_method:
        def patched(self, url, *a, **kw):
            return safe(lambda: original(self, url, *a, **shape_payload(kw, url)), url)
    else:
        def patched(url, *a, **kw):
            return safe(lambda: original(url, *a, **shape_payload(kw, url)), url)
    setattr(owner, name, patched)


def wrap_async(owner, name):
    original = getattr(owner, name, None)
    if original is None:
        return
    async def patched(self, url, *a, **kw):
        try:
            return await original(self, url, *a, **shape_payload(kw, url))
        except Exception as e:
            if not str(url).rstrip("/").endswith("/ingest"):
                raise
            print(f"\n[safety] backend slow or down ({type(e).__name__}), skipped one sample", flush=True)
            return Skipped()
    setattr(owner, name, patched)


def install_hooks():
    try:
        import httpx
        wrap(httpx, "post", False)
        wrap(httpx.Client, "post", True)
        wrap_async(httpx.AsyncClient, "post")
    except ImportError:
        pass
    try:
        import requests
        wrap(requests, "post", False)
        wrap(requests.Session, "post", True)
    except ImportError:
        pass


def watchdog():
    time.sleep(8)
    if not S["hooked"]:
        print("\n[safety] WARNING: could not see fake_machine.py posting to /ingest, so the stop can't be applied. "
              "Send fake_machine.py to Claude.", flush=True)
    elif S["reachable"] is False:
        print("\n[safety] WARNING: cannot reach /safety/command. Is the backend running?", flush=True)


if __name__ == "__main__":
    install_hooks()
    threading.Thread(target=poll_command, daemon=True).start()
    threading.Thread(target=watchdog, daemon=True).start()
    print(f"[safety] motor obeys {BASE}/safety/command", flush=True)
    sys.argv = [str(FAKE)] + sys.argv[1:]
    sys.path.insert(0, str(FAKE.parents[1]))
    runpy.run_path(str(FAKE), run_name="__main__")
