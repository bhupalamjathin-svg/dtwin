"""Bridge between the Arduino (USB cable) and the dtwin backend.

Run it on WINDOWS (the USB port belongs to Windows, not WSL), while the backend runs in WSL:

    pip install pyserial websocket-client
    python arduino_bridge.py              # finds the Arduino by itself
    python arduino_bridge.py --port COM5  # or name the port

What it does:
  board -> backend   temperature and humidity go to POST /hw (they appear on the dashboard and in the data)
                     the stop button raises a safety stop (POST /safety), a second press asks for a reset
  backend -> board   every half second it sends RUN / WARN / ALARM / STOP, from the safety stop and the
                     machine's health on the live stream, so the servo, LEDs and LCD follow the twin
Close the Arduino IDE Serial Monitor first: only one program can use the port.
"""
import argparse
import json
import re
import threading
import time
import urllib.request

import serial
from serial.tools import list_ports

try:
    import websocket          # websocket-client
except ImportError:
    websocket = None

ap = argparse.ArgumentParser()
ap.add_argument("--port", help="COM port, e.g. COM5 (found automatically if left out)")
ap.add_argument("--url", default="http://localhost:8000", help="backend address")
ap.add_argument("--baud", type=int, default=115200)
args = ap.parse_args()
BASE = args.url.rstrip("/")
WS = BASE.replace("http", "ws", 1) + "/ws"

S = {"status": "healthy", "level": 0, "ws_at": 0.0, "stop": False, "backend": None, "sent": None}


def http(method, path, body=None, timeout=2):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def find_port():
    ports = list(list_ports.comports())
    for p in ports:
        text = f"{p.description} {p.manufacturer} {p.hwid}".lower()
        if any(k in text for k in ("arduino", "ch340", "ch341", "usb-serial", "usb serial", "2341:", "1a86:")):
            return p.device
    if len(ports) == 1:
        return ports[0].device
    print("Ports found:", ", ".join(f"{p.device} ({p.description})" for p in ports) or "none")
    raise SystemExit("Could not tell which port is the Arduino. Run again with --port COMx")


def watch_stream():
    """Follow the dashboard's live stream to know the machine's health."""
    if websocket is None:
        print("[bridge] websocket-client not installed: lights follow the safety stop only (pip install websocket-client)")
        return
    while True:
        try:
            ws = websocket.create_connection(WS, timeout=5)
            print("[bridge] following the live data stream")
            while True:
                msg = json.loads(ws.recv())
                st = str(msg.get("status", "healthy")).lower()
                S["status"] = "fault" if any(w in st for w in ("fault", "alarm", "crit")) else "warning" if any(w in st for w in ("warn", "degrad", "anomal")) else "healthy"
                act = msg.get("action_taken")
                S["level"] = (act.get("level") or 1) if isinstance(act, dict) else (1 if act else 0)
                S["ws_at"] = time.time()
        except Exception:
            time.sleep(2)


def mode():
    if S["stop"] or S.get("hot"):          # camera / button stop, or board temperature at the alarm limit
        return "STOP"
    sim = S.get("sim")
    if sim and time.time() - S.get("sim_at", 0) < 3:   # dashboard in Simulation mode
        if sim["status"] == "fault" or sim.get("level", 0) >= 2:
            return "ALARM"
        if sim["status"] == "warning" or sim.get("level", 0) == 1:
            return "WARN"
        return "RUN"
    if time.time() - S["ws_at"] > 5:      # no live data: keep the motor running normally
        return "RUN"
    if S["status"] == "fault" or S["level"] >= 2:
        return "ALARM"
    if S["status"] == "warning" or S["level"] == 1:
        return "WARN"
    return "RUN"


def control(ser):
    """Every half second: read the safety stop, send the board what to do."""
    while True:
        try:
            S["stop"] = http("GET", "/safety/command", timeout=1).get("cmd") == "stop"
            try:
                sim = http("GET", "/twin/state", timeout=1)
                if sim.get("fresh"):
                    S["sim"], S["sim_at"] = sim, time.time()
            except Exception:
                pass                                 # keep the last state through one slow reply
            try:
                hw = http("GET", "/hw/latest", timeout=1)
                hot = bool(hw.get("fresh")) and hw.get("level") == "alarm"
                if hot != S.get("hot"):
                    print(f"[bridge] temperature {hw.get('temp_c')} C:", "at the alarm limit -> motor STOP" if hot else "back to normal")
                S["hot"] = hot
            except Exception:
                pass
            if S["backend"] is not True:
                print("[bridge] connected to the backend at", BASE)
            S["backend"] = True
        except Exception:
            if S["backend"] is not False:
                print("[bridge] cannot reach the backend at", BASE, "- is uvicorn running?")
            S["backend"] = False
        m = mode()
        if m != S["sent"]:
            print(f"[bridge] board -> {m}")
            S["sent"] = m
        try:
            ser.write((m + "\n").encode())
        except Exception as e:
            print("[bridge] write failed:", e)
        time.sleep(0.5)


def from_board(ser, port):
    buf = b""
    while True:
        chunk = ser.read(256)
        if not chunk:
            continue
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.decode(errors="ignore").strip()
            S["rx_at"] = time.time()
            if line.startswith("{"):
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
            else:
                # a simple sketch that prints "Temperature: 27.5 C   Humidity: 57.0 %" also works
                t = re.search(r"temp\w*\s*[:=]?\s*(-?[\d.]+)", line, re.I)
                h = re.search(r"(?:humidity|hum|hmd)\w*\s*[:=]?\s*([\d.]+)", line, re.I)
                if not t:
                    continue
                d = {"t": float(t.group(1)), "h": float(h.group(1)) if h else None}
            try:
                if "t" in d:
                    http("POST", "/hw", {"temp_c": d["t"], "humidity": d.get("h"), "port": port})
                    if d.get("heat"):
                        print(f"[board] OVERHEAT {d['t']} C: the board stopped the motor by itself")
                if d.get("btn") == 1:
                    print("[board] STOP button pressed -> safety stop")
                    http("POST", "/safety", {"kind": "button", "level": "alarm", "source": "board"})
                elif d.get("btn") == 0:
                    print("[board] button pressed again -> asking to reset the stop")
                    try:
                        http("POST", "/safety/reset")
                    except Exception as e:
                        print("[board] reset refused (a hazard is still seen):", e)
            except Exception as e:
                print("[bridge] backend call failed:", e)


if __name__ == "__main__":
    port = args.port or find_port()
    print(f"[bridge] opening {port} at {args.baud} baud (the board restarts, wait 2 s)")
    ser = serial.Serial(port, args.baud, timeout=0.2)
    time.sleep(2)
    # the Vyuha sketch talks at 115200; a plain DHT sketch usually at 9600. Switch if nothing readable arrives.
    t_end, seen = time.time() + 5, False
    while time.time() < t_end and not seen:
        seen = b"{" in ser.read(256) or False
    if not seen and args.baud == 115200:
        ser.baudrate = 9600
        time.sleep(3)
        if b"emp" in ser.read(512):
            print("[bridge] board talks at 9600 baud (simple sketch): only temperature and humidity will flow")
        else:
            ser.baudrate = 115200
            print("[bridge] nothing readable from the board yet. Is the Vyuha sketch uploaded and the Serial Monitor closed?")
    threading.Thread(target=watch_stream, daemon=True).start()
    threading.Thread(target=control, args=(ser,), daemon=True).start()
    try:
        from_board(ser, port)
    except KeyboardInterrupt:
        ser.write(b"RUN\n")
        print("\n[bridge] stopped")
