import json, sqlite3, threading
from contextlib import closing
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "dtwin.db"
_lock = threading.Lock()

def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB_PATH)) as c, c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS telemetry(
          id INTEGER PRIMARY KEY AUTOINCREMENT, machine_id TEXT, ts REAL, source TEXT,
          rpm REAL, features TEXT, current_a REAL, temp_c REAL,
          health INTEGER, status TEXT, diagnosis TEXT, kg_path TEXT, action_taken TEXT);
        CREATE TABLE IF NOT EXISTS incidents(
          id INTEGER PRIMARY KEY AUTOINCREMENT, machine_id TEXT, started REAL, ended REAL,
          fault TEXT, status TEXT, details TEXT);
        """)

def insert_telemetry(m):
    with _lock, closing(sqlite3.connect(DB_PATH)) as c, c:
        c.execute("INSERT INTO telemetry(machine_id,ts,source,rpm,features,current_a,temp_c,health,status,diagnosis,kg_path,action_taken) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (m["machine_id"], m["ts"], m.get("source"), m.get("rpm"), json.dumps(m["features"]),
             m.get("current_a"), m.get("temp_c"), m["health"], m["status"], m.get("diagnosis"),
             json.dumps(m.get("kg_path") or []), json.dumps(m.get("action_taken"))))

def recent(limit=200):
    with closing(sqlite3.connect(DB_PATH)) as c, c:
        c.row_factory = sqlite3.Row
        rows = c.execute("SELECT * FROM telemetry ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) | {"features": json.loads(r["features"]), "kg_path": json.loads(r["kg_path"])} for r in rows][::-1]

def open_incident(machine_id, ts, fault, details):
    with _lock, closing(sqlite3.connect(DB_PATH)) as c, c:
        # One incident per fault episode: a fault that flickers fault -> warning -> fault stays one row
        if c.execute("SELECT 1 FROM incidents WHERE machine_id=? AND status='open'", (machine_id,)).fetchone():
            return
        c.execute("INSERT INTO incidents(machine_id,started,fault,status,details) VALUES(?,?,?,'open',?)",
                  (machine_id, ts, fault, details))

def relabel_open_incident(machine_id, fault):
    """The diagnosis firmed up while the incident was open (e.g. anomaly -> bearing defect)."""
    with _lock, closing(sqlite3.connect(DB_PATH)) as c, c:
        c.execute("UPDATE incidents SET fault=? WHERE machine_id=? AND status='open'", (fault, machine_id))

def close_open_incident(machine_id, ts):
    with _lock, closing(sqlite3.connect(DB_PATH)) as c, c:
        c.execute("UPDATE incidents SET ended=?, status='closed' WHERE machine_id=? AND status='open'", (ts, machine_id))

def list_incidents(limit=50):
    with closing(sqlite3.connect(DB_PATH)) as c, c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,))]
