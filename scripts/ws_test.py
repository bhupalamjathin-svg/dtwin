import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from backend.main import app

with TestClient(app) as client:
    with client.websocket_connect("/ws") as ws:
        print("connected, streaming (Ctrl+C to stop)...")
        while True:
            d = ws.receive_json()
            print(f"health={d['health']:3} status={d['status']:8} diag={(d.get('diagnosis') or '-')[:70]}")
