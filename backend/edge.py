"""Edge AI on the UNO Q: hands the board its models once, and collects what the board infers.

    GET  /edge/model     models/edge_model.json (made by scripts/export_edge.py)
    GET  /edge/samples   models/edge_samples.json (raw vibration windows for the board to test on)
    POST /edge/result    the board reports one on-device inference
    GET  /edge/latest    newest results, for the dashboard
"""
import json
import time
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse

edge_router = APIRouter()
MODELS = Path(__file__).resolve().parents[1] / "models"
EDGE = {"results": [], "seen": 0.0}


def _file(name):
    f = MODELS / name
    if not f.exists():
        return JSONResponse({"error": f"models/{name} missing: run python scripts/export_edge.py"}, status_code=404)
    return FileResponse(f, media_type="application/json")


@edge_router.get("/edge/model")
async def edge_model():
    return _file("edge_model.json")


@edge_router.get("/edge/samples")
async def edge_samples():
    return _file("edge_samples.json")


@edge_router.post("/edge/result")
async def edge_result(r: dict):
    r = {**r, "ts": time.time()}
    EDGE["results"].insert(0, r)
    del EDGE["results"][50:]
    EDGE["seen"] = r["ts"]
    return {"ok": True}


@edge_router.get("/edge/latest")
async def edge_latest():
    res = EDGE["results"]
    ms = [x.get("total_ms") for x in res if isinstance(x.get("total_ms"), (int, float))]
    return {"connected": bool(EDGE["seen"]) and time.time() - EDGE["seen"] < 20,
            "seen_s_ago": round(time.time() - EDGE["seen"], 1) if EDGE["seen"] else None,
            "latest": res[0] if res else None, "recent": res[:8],
            "median_ms": sorted(ms)[len(ms) // 2] if ms else None,
            "exported": (MODELS / "edge_model.json").exists()}
