"""Vyuha board, Linux side of the Arduino UNO Q (replaces arduino_bridge.py on Windows).

Every half second: ask the laptop backend what the machine must do (GET /board/command) and tell
the sketch. Readings and button presses from the sketch go to the backend (POST /hw, /safety).

Set BACKEND to the address the board can reach:
  - the Cloudflare tunnel URL you open on the phone, e.g. "https://abc-xyz.trycloudflare.com"
  - or the laptop on the same Wi-Fi, e.g. "http://192.168.1.20:8000" (needs the WSL port forward)

One connection is kept open and reused (a new HTTPS connection through the tunnel can take
seconds), and a single slow reply does not count as a lost link.
"""
import glob
import http.client
import json
import os
import time
import urllib.parse

from arduino.app_utils import App, Bridge

# Addresses of the laptop backend, tried in order; the first one that answers is used.
#   1. laptop on the same Wi-Fi (fast, steady): run scripts/setup_lan.ps1 once on Windows, it prints this line
#   2. the cloudflared link (changes every time cloudflared restarts)
BACKENDS = [
    "http://LAPTOP-IP:8000",
    "https://leaf-practice-catering-paragraph.trycloudflare.com",
]

MODES = {"RUN": 0, "WARN": 1, "ALARM": 2, "STOP": 3}
S = {"reading": None, "button": None, "sent": None, "mode": None, "fails": 0, "online": None, "shown": 0}
_urls = [urllib.parse.urlparse(u) for u in BACKENDS if "LAPTOP-IP" not in u and "CHANGE-ME" not in u]
_cur = [0]
_conn = [None]
BACKEND = _urls[0].geturl() if _urls else "(none set)"


def _connect(u, timeout):
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    return cls(u.hostname, u.port, timeout=timeout)


def api(method, path, body=None, timeout=4):
    """One request over a kept-open connection. If the current address fails twice, the next
    address in BACKENDS is tried, so a dead tunnel or a changed Wi-Fi does not stop the board."""
    if not _urls:
        raise RuntimeError("no backend address set in BACKENDS")
    last = None
    for attempt in range(2 * len(_urls)):
        u = _urls[_cur[0]]
        try:
            if _conn[0] is None:
                _conn[0] = _connect(u, timeout)
            data = json.dumps(body) if body is not None else None
            _conn[0].request(method, path, body=data, headers={
                "Content-Type": "application/json", "User-Agent": "vyuha-unoq/1.2", "Connection": "keep-alive"})
            r = _conn[0].getresponse()
            text = r.read().decode(errors="ignore")
            if r.status >= 400:
                raise RuntimeError(f"HTTP {r.status}: {text[:120]}")
            if S.get("using") != u.geturl():
                S["using"] = u.geturl()
                print("[vyuha] using backend", S["using"])
            return json.loads(text or "{}")
        except (http.client.HTTPException, OSError, RuntimeError) as e:
            last = e
            try:
                _conn[0].close()
            except Exception:
                pass
            _conn[0] = None
            if isinstance(e, RuntimeError) and str(e).startswith("HTTP 4"):
                raise                                   # the backend answered: not a connection problem
            if attempt % 2 == 1:                        # this address failed twice: try the next one
                _cur[0] = (_cur[0] + 1) % len(_urls)
    raise last


# called from the Bridge thread: only store, the loop does the network calls
def on_reading(t, h, heat):
    S["reading"] = (float(t), float(h), int(heat))


def on_button(pressed):
    S["button"] = int(pressed)


def on_log(text):
    print("[board]", text)


Bridge.provide("reading", on_reading)
Bridge.provide("button", on_button)
Bridge.provide("log", on_log)

# ---- Edge AI: the Random Forest + Isolation Forest run here on the Qualcomm chip (see edge_ml.py) ----
from edge_ml import EdgeRunner
EDGE_EVERY = 5.0                     # seconds between on-board inferences
EDGE = EdgeRunner(api=lambda m, p, timeout=30: api(m, p, timeout=timeout))
S["edge_at"] = 0.0


def edge_step():
    """One on-device inference. Runs with or without the laptop; reports only when online."""
    if time.time() - S["edge_at"] < EDGE_EVERY:
        return
    S["edge_at"] = time.time()
    try:
        r = EDGE.step()
    except Exception as e:
        print("[edge] inference failed:", e)
        return
    if not r:
        return
    print(f"[edge] {r['sample']}: {r['pred']} ({r['confidence']:.0%}) true {r['true_label']} "
          f"{'OK' if r['correct'] else 'WRONG'} | anomaly {r['anomaly']} | {r['total_ms']} ms on board "
          f"| running accuracy {r['running_accuracy']:.0%} of {r['count']}")
    if S.get("online"):
        try:
            api("POST", "/edge/result", r)
        except Exception as e:
            print("[edge] could not report:", e)
print("[vyuha] backend addresses:", ", ".join(u.geturl() for u in _urls) or "NONE: set BACKENDS")
try:
    _udc = glob.glob("/sys/class/udc/*/state")
    print("[vyuha] USB port check:", ", ".join(f"{f.split('/')[4]}={open(f).read().strip()}" for f in _udc) if _udc
          else "not available here (will always send)")
except OSError as e:
    print("[vyuha] USB port check failed:", e)


# pins found by scripts/find_pins_unoq.py on the laptop; kept here too, so a power-bank start uses them
PINS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "board_pins.json")
KIND = {"servo": 0, "dc": 1}
try:
    S["pins"] = json.load(open(PINS_FILE))
    print("[vyuha] saved pins:", S["pins"])
except Exception:
    S["pins"] = None
S["pins_at"] = 0.0
S["test_id"] = None


def send_pins():
    p = S["pins"]
    if p:
        Bridge.notify("set_pins", int(p["green"]), int(p["red"]), int(p["white"]), int(p["motor"]),
                      KIND.get(p.get("motor_kind", "servo"), 0))
    S["pins_at"] = time.time()


def laptop_on_usb():
    """True when the USB-C port is plugged into a computer, False on a power bank / charger.
    Reads the USB device-port state; if that can't be read, assume a laptop (old behaviour)."""
    states = []
    for f in glob.glob("/sys/class/udc/*/state"):
        try:
            states.append(open(f).read().strip())
        except OSError:
            pass
    if not states:
        return True
    return any(st == "configured" for st in states)


def loop():
    edge_step()
    if S["pins"] and time.time() - S["pins_at"] > 10:     # resend now and then (the sketch may have restarted)
        send_pins()
    usb = laptop_on_usb()
    if usb != S.get("usb"):
        print("[vyuha] laptop on USB: sending data to the dashboard" if usb
              else "[vyuha] no laptop on USB (power bank): board runs on its own, nothing sent")
        S["usb"] = usb
        S["online"] = None
    if not usb:
        S["reading"] = S["button"] = None      # stay local; the sketch goes offline after 5 s
        time.sleep(1)
        return

    try:
        reply = api("GET", "/board/command")
        S["mode"] = reply.get("mode", "RUN")
        S["fails"] = 0
        pins = reply.get("pins")
        if pins and pins != S["pins"]:
            S["pins"] = pins
            print("[vyuha] new pins from the laptop:", pins)
            try:
                json.dump(pins, open(PINS_FILE, "w"))
            except OSError as e:
                print("[vyuha] could not save pins:", e)
            send_pins()
        test = reply.get("test")
        tid = test["id"] if test else None
        if tid != S["test_id"]:
            S["test_id"] = tid
            Bridge.notify("test_pin", int(test["pin"]) if test else -1, int(test["kind"]) if test else 0)
            print(f"[vyuha] pin test: pin {test['pin']} {'servo pulses' if test['kind'] == 2 else 'ON'}" if test
                  else "[vyuha] pin test off")
        if S["online"] is not True:
            print("[vyuha] connected to the backend")
            S["online"] = True
    except Exception as e:
        S["fails"] += 1
        if S["fails"] <= 3 or S["fails"] % 20 == 0:
            print(f"[vyuha] backend not answering (try {S['fails']}): {e}")
        if S["fails"] >= 3:                     # 3 tries in a row, not one slow reply
            S["online"] = False

    # keep telling the board the last known state for a few seconds of trouble; after that stop
    # sending, so the board shows NO LINK (and still protects itself)
    if S["mode"] in MODES and S["fails"] < 6:
        if S["mode"] != S["sent"]:
            print("[vyuha] board ->", S["mode"])
            S["sent"] = S["mode"]
        Bridge.notify("set_mode", MODES[S["mode"]])

    r, S["reading"] = S["reading"], None
    if r:
        if S["shown"] < 5:                     # show the first few readings, then stay quiet
            S["shown"] += 1
            print(f"[vyuha] board reading: {r[0]:.1f} C, {r[1]:.0f} %")
        if r[2]:
            print(f"[vyuha] OVERHEAT {r[0]} C: the board stopped the motor by itself")
        if S["online"]:                         # offline: the "not answering" line already said so
            try:
                api("POST", "/hw", {"temp_c": r[0], "humidity": r[1], "port": "UNO Q"})
            except Exception as e:
                print("[vyuha] /hw failed:", e)

    b, S["button"] = S["button"], None
    if b is not None:
        try:
            if b == 1:
                print("[vyuha] STOP button -> safety stop")
                api("POST", "/safety", {"kind": "button", "level": "alarm", "source": "board"})
            else:
                print("[vyuha] button again -> asking to reset")
                api("POST", "/safety/reset")
        except Exception as e:
            print("[vyuha] button call failed (reset refused while a hazard is seen?):", e)

    time.sleep(0.2 if S["test_id"] else 0.5)


App.run(user_loop=loop)
