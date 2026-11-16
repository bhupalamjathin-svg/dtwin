"""Find which pin each LED and the motor is on (Arduino UNO Q), by asking you yes/no questions.

Run in WSL while uvicorn runs and the vyuha-board app is running in App Lab:
    python scripts/find_pins_unoq.py

It switches one pin on at a time; you type what you see. The answer is saved in the backend and
sent to the board straight away (and kept on the board, so a power-bank start uses it too).
"""
import json
import sys
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
NAMES = {14: "A0", 15: "A1", 16: "A2", 17: "A3", 18: "A4", 19: "A5"}
PINS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]   # D2 = DHT11, SDA/SCL = LCD


def name(p):
    return NAMES.get(p, f"D{p}")


def api(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode() or "{}")


def test(pin, kind):
    api("POST", "/board/test", {"pin": pin, "kind": kind})


def ask(question, allowed):
    while True:
        a = input(question + " ").strip().lower()[:1]
        if a in allowed:
            return a
        print("   type one of:", " / ".join(allowed))


try:
    info = api("GET", "/board/info")
except Exception as e:
    sys.exit(f"Backend not reachable at {BASE}: {e}\nStart uvicorn first.")
while True:
    info = api("GET", "/board/info")
    if info.get("seen_s_ago") is not None and info["seen_s_ago"] < 5:
        break
    print("Waiting for the board... (App Lab: press Run on vyuha-board; its console must say 'connected to the backend')")
    time.sleep(3)
print("Board connected.\n")

found = {}
print("STEP 1: LEDs and DC motor. Each pin switches ON. Look at the board, then answer:")
print("   g = green LED lit   r = red LED lit   w = white LED lit   m = motor/fan turned   n = nothing\n")
for p in PINS:
    if all(k in found for k in ("green", "red", "white", "motor")):
        break
    test(p, "on")
    time.sleep(1.5)
    a = ask(f"Pin {name(p)} is ON. What happened? [g/r/w/m/n]", "grwmn")
    test(-1, "off")
    if a == "g": found["green"] = p
    elif a == "r": found["red"] = p
    elif a == "w": found["white"] = p
    elif a == "m": found["motor"], found["motor_kind"] = p, "dc"
    time.sleep(0.6)

if "motor" not in found:
    print("\nSTEP 2: servo. Each pin sends servo signals. Answer y if the motor/servo moves, n if not.\n")
    for p in PINS:
        if p in found.values():
            continue
        test(p, "pulse")
        time.sleep(2.5)
        a = ask(f"Pin {name(p)} sending servo signal. Does the motor move? [y/n]", "yn")
        test(-1, "off")
        time.sleep(0.6)
        if a == "y":
            found["motor"], found["motor_kind"] = p, "servo"
            break

test(-1, "off")
defaults = {"green": 6, "red": 5, "white": 7, "motor": 9, "motor_kind": "servo"}
missing = [k for k in ("green", "red", "white", "motor") if k not in found]
pins = {**defaults, **found}
if missing:
    print("\nNot found:", ", ".join(missing), "- check those wires; keeping the default pin for them.")
api("POST", "/board/pins", pins)
print("\nSaved and sent to the board:")
print(f"   green {name(pins['green'])}, red {name(pins['red'])}, white {name(pins['white'])}, "
      f"motor {name(pins['motor'])} ({'DC motor' if pins['motor_kind'] == 'dc' else 'servo'})")
print("The board console shows 'Pins: ...' and goes back to normal. Warm the DHT11 above 30 C to see red + motor stop.")
