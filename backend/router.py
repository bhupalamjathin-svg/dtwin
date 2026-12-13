"""Semantic model router for "Ask the machine".

Each question is matched by meaning against example questions for each route, then sent to the
cheapest model that can answer it well:

    status    -> answered straight from live data, no LLM (instant, exact numbers)
    explain   -> local model through Ollama (offline)
    deep      -> cloud model when a key is set and the internet works: Qualcomm AI Inference Suite first
                 (if QUALCOMM_API_KEY is set), then NVIDIA, then the local model
    identity  -> fixed answer about the assistant itself
    offtopic  -> polite refusal

If a model fails, the next one in the chain answers instead, so the chat never goes dead.

Settings come from environment variables or a .env file in the project folder:
    QUALCOMM_API_KEY      key from the Qualcomm Cloud AI playground (aisuite.cirrascale.com), optional
    QUALCOMM_URL          default https://aisuite.cirrascale.com/apis/v2 (OpenAI-compatible)
    QUALCOMM_MODEL        model name(s), comma separated; default Llama-3.3-70B,Llama-3.1-8B
    NVIDIA_API_KEY        nvapi-... key from build.nvidia.com (optional)
    NVIDIA_MODEL          default meta/llama-3.1-70b-instruct
    NVIDIA_VISION_MODEL   default meta/llama-3.2-11b-vision-instruct
    DTWIN_EMBED_MODEL     Ollama embedding model, default nomic-embed-text
    DTWIN_SELF_URL        this backend's own address, default http://127.0.0.1:8000
"""
import asyncio
import json
import math
import os
import re
import time
from pathlib import Path

import httpx

from backend import llm as L
from backend.llm import OLLAMA_URL, SYSTEM, _compact, ask_llm, llm_status


def _load_env():
    env = Path(__file__).resolve().parents[1] / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

NVIDIA_URL = os.getenv("NVIDIA_URL", "https://integrate.api.nvidia.com/v1")
# Tried in order until one answers; set NVIDIA_MODEL=a,b,c in .env to change. NVIDIA retires models often
# (Llama 3.3 70B went in Aug 2026), so a retired one is skipped, and if all are gone the backend asks
# NVIDIA's /v1/models for what exists today and uses the first chat model that answers.
NVIDIA_DEFAULTS = ("nvidia/nemotron-3.5-lightning-30b-a3b,mistralai/mistral-large-4-1t-a52b,z-ai/glm-5-3-flash,"
                   "meta/muse-glimmer-30b,deepseek-ai/deepseek-v4.1-flash")
NVIDIA_MODELS = [m.strip() for m in (os.getenv("NVIDIA_MODEL") or NVIDIA_DEFAULTS).split(",") if m.strip()]
NVIDIA_MODEL = NVIDIA_MODELS[0]
_nv_dead = set()                 # models NVIDIA said are gone (404/410)
_nv_found = {"at": 0.0, "ids": []}
_SKIP = ("embed", "rerank", "guard", "safety", "reward", "parse", "translate", "vision", "-vl", "vl-", "ising", "cosmos",
         "voice", "clip", "retriev", "asr", "tts", "calibration", "detect", "ocr", "omni", "coder", "math", "diffusion",
         "flux", "sdxl", "audio", "speech", "video", "nv-embed", "bge", "e5-", "gemma-3n")
PREFER = os.getenv("DTWIN_PREFER", "cloud")   # cloud: explanations go to NVIDIA first when a key is set; local: Ollama first
NVIDIA_VISION_MODELS = [m.strip() for m in (os.getenv("NVIDIA_VISION_MODEL") or "meta/llama-3.2-11b-vision-instruct,"
                        "nvidia/nemotron-3.5-super-vl-120b-a12b,meta/llama-3.2-90b-vision-instruct").split(",") if m.strip()]
NVIDIA_VISION_MODEL = NVIDIA_VISION_MODELS[0]
EMBED_MODEL = os.getenv("DTWIN_EMBED_MODEL", "nomic-embed-text")
# Local vision model (Ollama), used for the fire/smoke second opinion when there is no NVIDIA key or NVIDIA fails
LOCAL_VISION_MODEL = os.getenv("DTWIN_VISION_LOCAL", "gemma3:4b")
SELF_URL = os.getenv("DTWIN_SELF_URL", "http://127.0.0.1:8000")


def nvidia_key():
    return os.getenv("NVIDIA_API_KEY", "").strip()


# ---------------------------------------------------------------- Qualcomm AI Inference Suite (cloud)
# Runs on Qualcomm Cloud AI accelerators; the API is OpenAI-compatible, so it is asked like NVIDIA.
QUALCOMM_URL = (os.getenv("QUALCOMM_URL") or "https://aisuite.cirrascale.com/apis/v2").rstrip("/")
QUALCOMM_MODELS = [m.strip() for m in (os.getenv("QUALCOMM_MODEL") or "Llama-3.3-70B,Llama-3.1-8B").split(",") if m.strip()]
QUALCOMM_MODEL = QUALCOMM_MODELS[0]
_qc_found = {"at": 0.0, "ids": []}


def qualcomm_key():
    return os.getenv("QUALCOMM_API_KEY", "").strip()


async def _qc_discover(client, key) -> list:
    """Ask the Qualcomm endpoint which models it serves (at most every 10 minutes)."""
    if time.time() - _qc_found["at"] < 600:
        return _qc_found["ids"]
    _qc_found["at"] = time.time()
    try:
        r = await client.get(f"{QUALCOMM_URL}/models", headers={"Authorization": f"Bearer {key}"})
        data = r.json()
        if isinstance(data, dict) and isinstance(data.get("llm"), list):
            items = data["llm"]                     # Qualcomm AI Suite: {"llm": [...], "embedding": [...], ...}
        else:
            items = data.get("data", []) if isinstance(data, dict) else data   # OpenAI style: {"data": [{"id": ...}]}
        ids = [(m.get("id") or m.get("name") or "") if isinstance(m, dict) else str(m) for m in items or []]
        ids = [i for i in ids if i and not any(w in i.lower() for w in ("embed", "bge", "rerank", "whisper",
                                                                        "diffusion", "sdxl", "flux"))]
        # reasoning models (R1, QwQ) think at length before answering: try them last
        ids.sort(key=lambda i: any(w in i.lower() for w in ("r1", "qwq", "reason")))
        _qc_found["ids"] = ids[:6]
    except Exception:
        pass
    return _qc_found["ids"]


async def ask_qualcomm(question: str, state: dict, history: dict | None = None) -> tuple[str, str]:
    """Ask a model on the Qualcomm AI Inference Suite. Returns (answer, model id)."""
    global QUALCOMM_MODEL
    key = qualcomm_key()
    if not key:
        raise RuntimeError("no QUALCOMM_API_KEY set")
    user = f"LIVE STATE:\n{json.dumps(_compact(state))}"
    if history:
        user += f"\n\nRECENT HISTORY SUMMARY:\n{json.dumps(history, default=str)[:6000]}"
    user += f"\n\nQUESTION: {question}"
    errors = []
    hdr = {"Authorization": f"Bearer {key}"}
    async with httpx.AsyncClient(timeout=httpx.Timeout(25, connect=6)) as client:
        order = [QUALCOMM_MODEL] + [m for m in QUALCOMM_MODELS if m != QUALCOMM_MODEL]
        order += [m for m in await _qc_discover(client, key) if m not in order]
        for model in order:
            system = SYSTEM.format(identity=f"You are {model}, running on Qualcomm Cloud AI accelerators, used here for "
                                            "clear explanations and deeper analysis.").replace(
                "at most 3 short sentences", "at most 5 short sentences")
            messages = [{"role": "system", "content": system}, *L.history_messages(state), {"role": "user", "content": user}]
            try:
                r = await client.post(f"{QUALCOMM_URL}/chat/completions", headers=hdr,
                                      json={"model": model, "messages": messages, "temperature": 0.2, "max_tokens": 700})
                if r.status_code == 404 and "model" not in r.text.lower():
                    # endpoint without /chat/completions: plain completions with one prompt
                    prompt = system + "\n\n" + user + "\n\nANSWER:"
                    r = await client.post(f"{QUALCOMM_URL}/completions", headers=hdr,
                                          json={"model": model, "prompt": prompt, "temperature": 0.2, "max_tokens": 700})
            except httpx.TimeoutException:
                errors.append(f"{model}: timed out")
                continue
            if r.status_code in (401, 403):
                raise RuntimeError(f"Qualcomm key rejected (HTTP {r.status_code}). Make a new key in the playground and put it in .env")
            if r.status_code < 400:
                data = r.json()
                text, why = _msg_text(data)
                if not text:
                    choice = (data.get("choices") or [{}])[0]
                    text = L.clean_answer(choice.get("text") or "")
                if text:
                    QUALCOMM_MODEL = model
                    return text, model
                errors.append(f"{model}: {why}")
                continue
            errors.append(f"{model}: HTTP {r.status_code} {r.text[:120]}")
    raise RuntimeError("; ".join(errors[-3:]) or "no Qualcomm model answered")


# ---------------------------------------------------------------- routes
ROUTES = {
    "status": [
        "how healthy is it", "what is the health", "is the machine ok", "current status",
        "what is the rpm", "what is the current", "what is the temperature", "how much vibration",
        "is it running", "show me the readings", "what's the speed limit", "is it speed limited",
    ],
    "explain": [
        "why is it speed limited", "why did the alarm fire", "what is wrong with the machine",
        "what should I check", "what does this fault mean", "explain the diagnosis",
        "is it safe to run", "what caused the vibration", "how do I fix it", "what happens if we ignore it",
        "explain this fault to a new technician",
        "how do I maintain this machine", "what maintenance does it need", "what should a technician check",
        "give me a maintenance checklist", "how often should I lubricate the bearings", "how to keep it running well",
        "what are the routine checks for this machine",
    ],
    "deep": [
        "write a work order", "summarise this shift", "summarize the last hour", "give me a maintenance report",
        "compare with the last incident", "has this happened before", "analyse the trend over time",
        "what is the root cause based on history", "prioritise the maintenance actions", "write a handover note",
    ],
    "identity": [
        "hi", "hello", "who are you", "what are you", "what can you do", "which model are you",
        "how do you work", "are you an llm", "thanks",
    ],
    "offtopic": [
        "tell me a joke", "write a poem", "what is the capital of france", "who won the match",
        "help me with my homework", "what's the weather",
    ],
}

KEYWORDS = [  # used when the embedding model isn't available
    ("deep", r"work order|summar|report|shift|history|before|compare|trend|root cause|prioriti|handover|last (hour|incident)"),
    ("identity", r"^(hi|hello|hey|thanks|thank you)\b|who are you|what are you|which (llm|model)|what can you do|how do you work"),
    ("explain", r"\bwhy\b|what.*(wrong|check|mean|cause)|\bfix|safe|explain|ignore|should i|maint|lubric|routine|checklist|how (do|to|can|should)"),
    ("status", r"how healthy|health\b|status|rpm|speed\b|current\b|temperature|reading|is it (ok|running)"),
    ("offtopic", r"joke|poem|capital of|weather|homework|cricket|movie"),
]

_route_vectors = None  # {route: [unit vectors]}
_embed_down_until = 0.0  # after a failure, skip the embedding model for a minute instead of retrying every question
_embed_error = None


async def _embed(texts):
    global _embed_down_until, _embed_error
    if time.time() < _embed_down_until:
        raise RuntimeError(f"embedding model unavailable: {_embed_error}")
    try:
        async with httpx.AsyncClient(timeout=12) as client:
            # num_gpu 0: run the small embedding model on the CPU so it never pushes the chat model out of GPU memory
            r = await client.post(f"{OLLAMA_URL}/api/embed", json={"model": EMBED_MODEL, "input": texts,
                                                                    "keep_alive": "60m", "options": {"num_gpu": 0}})
            if r.status_code == 404 and "not found" not in r.text:
                # older Ollama: one text per call on /api/embeddings
                vecs = []
                for t in texts:
                    r2 = await client.post(f"{OLLAMA_URL}/api/embeddings", json={"model": EMBED_MODEL, "prompt": t})
                    r2.raise_for_status()
                    vecs.append(r2.json()["embedding"])
            else:
                r.raise_for_status()
                vecs = r.json()["embeddings"]
        _embed_error = None
    except Exception as e:
        _embed_down_until, _embed_error = time.time() + 60, f"{type(e).__name__}: {str(e)[:150]}"
        raise
    out = []
    for v in vecs:
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


async def classify(question: str):
    """Return (route, how) where how is 'meaning' or 'keywords'."""
    global _route_vectors
    try:
        if _route_vectors is None:
            names, texts = [], []
            for route, examples in ROUTES.items():
                for e in examples:
                    names.append(route)
                    texts.append(e)
            vecs = await _embed(texts)
            _route_vectors = {}
            for route, v in zip(names, vecs):
                _route_vectors.setdefault(route, []).append(v)
        q = (await _embed([question]))[0]
        best, best_score = "explain", -1.0
        for route, vecs in _route_vectors.items():
            score = max(sum(a * b for a, b in zip(q, v)) for v in vecs)
            if score > best_score:
                best, best_score = route, score
        if best_score < 0.55:   # unsure: explaining is the safest default
            best = "explain"
        if best == "status" and best_score < 0.72:   # a plain reading is only right for clear status questions
            best = "explain"
        return best, "meaning"
    except Exception:
        t = question.lower().strip()
        for route, pattern in KEYWORDS:
            if re.search(pattern, t):
                return route, "keywords"
        return "explain", "keywords"


# ---------------------------------------------------------------- answerers
def answer_from_data(q: str, state: dict) -> str:
    if not state:
        return "No data has arrived yet. Check that the machine or simulator is connected."
    f = state.get("features") or {}
    act = state.get("action_taken")
    status = str(state.get("status", "unknown")).lower()
    word = {"healthy": "running normally", "warning": "in warning", "fault": "in alarm"}.get(status, status)
    safety = state.get("safety") or {}
    if safety.get("stopped"):
        word = f"stopped by a safety stop ({str(safety.get('reason', 'safety stop')).lower()})"
    parts = [f"Health is {round(state.get('health', 0))} of 100 and the machine is {word}."]
    readings = []
    if state.get("rpm") is not None:
        readings.append(f"{round(state['rpm']):,} rpm")
    if f.get("rms") is not None:
        readings.append(f"vibration {f['rms']:.3f} g rms")
    if f.get("kurtosis") is not None:
        readings.append(f"kurtosis {f['kurtosis']:.2f}")
    if state.get("current_a") is not None:
        readings.append(f"current {state['current_a']:.2f} A")
    if state.get("temp_c") is not None:
        readings.append(f"temperature {state['temp_c']:.1f} °C")
    if readings:
        parts.append("Readings: " + ", ".join(readings) + ".")
    parts.append(f"Speed is limited (level {act.get('level')})." if isinstance(act, dict) and act else "There is no speed limit.")
    return " ".join(parts)


IDENTITY = ("I'm the maintenance assistant for this rig. Questions are routed by meaning: status questions are answered "
            "straight from live data; explanations, work orders and summaries go to a cloud model ({cloud}) when the internet "
            "works, and to the local {local} model on this laptop when it doesn't. The diagnosis itself comes from the "
            "knowledge graph, and I never control the machine.")

OFFTOPIC = "I can only help with this machine: its state, alarms, faults and what to check. Try asking why it is speed-limited."


async def _history_digest():
    """Small numeric summary of recent history and incidents, so the cloud model gets context, not raw rows."""
    out = {}
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            h = (await client.get(f"{SELF_URL}/history", params={"limit": 600})).json()
            inc = (await client.get(f"{SELF_URL}/incidents", params={"limit": 10})).json()
        rows = h if isinstance(h, list) else h.get("rows") or h.get("items") or h.get("data") or []
        if rows:
            def col(*path):
                vals = []
                for r in rows:
                    v = r
                    for p in path:
                        v = v.get(p) if isinstance(v, dict) else None
                    if isinstance(v, (int, float)):
                        vals.append(v)
                return vals
            for name, path in {"health": ("health",), "rms_g": ("features", "rms"),
                               "kurtosis": ("features", "kurtosis"), "current_a": ("current_a",)}.items():
                v = col(*path)
                if v:
                    out[name] = {"min": round(min(v), 3), "max": round(max(v), 3), "mean": round(sum(v) / len(v), 3)}
            st = [str(r.get("status")) for r in rows if isinstance(r, dict)]
            out["status_counts"] = {s: st.count(s) for s in set(st)}
            out["samples"] = len(rows)
        items = inc if isinstance(inc, list) else inc.get("incidents") or inc.get("items") or []
        out["recent_incidents"] = items[:10]
    except Exception as e:
        out["history_error"] = str(e)
    return out


NO_THINK = {"enable_thinking": False, "thinking": False}   # most hosted reasoning models read one of these


def _msg_text(data) -> tuple[str, str]:
    """(answer text, why it is empty). Handles content as a string or as a list of parts."""
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    c = msg.get("content")
    if isinstance(c, list):
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    text = L.clean_answer(c or "")
    if text:
        return text, ""
    think = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return "", f"empty answer (finish={choice.get('finish_reason')}, thinking={len(str(think))} chars)"


def _gone(r) -> bool:
    t = r.text.lower()
    return r.status_code in (404, 410) or (r.status_code == 400 and any(w in t for w in ("not found", "does not exist", "end of life", "unknown model")))


async def _discover(client, key) -> list:
    """Ask NVIDIA which models exist now and keep the likely chat models (checked at most every 10 minutes)."""
    if time.time() - _nv_found["at"] < 600:
        return _nv_found["ids"]
    _nv_found["at"] = time.time()
    try:
        r = await client.get(f"{NVIDIA_URL}/models", headers={"Authorization": f"Bearer {key}"})
        ids = [m.get("id", "") for m in r.json().get("data", [])]
    except Exception:
        return _nv_found["ids"]
    chat = [i for i in ids if i and i not in _nv_dead and not any(w in i.lower() for w in _SKIP)]
    pref = ("flash", "lightning", "instruct", "chat", "super", "large")
    chat.sort(key=lambda i: next((k for k, w in enumerate(pref) if w in i.lower()), len(pref)))
    _nv_found["ids"] = chat[:8]
    return _nv_found["ids"]


async def ask_nvidia(question: str, state: dict, history: dict | None = None) -> tuple[str, str]:
    """Ask the NVIDIA cloud model. Returns (answer, model id). Skips retired models and finds a live one."""
    global NVIDIA_MODEL
    key = nvidia_key()
    if not key:
        raise RuntimeError("no NVIDIA_API_KEY set")
    user = f"LIVE STATE:\n{json.dumps(_compact(state))}"
    if history:
        user += f"\n\nRECENT HISTORY SUMMARY:\n{json.dumps(history, default=str)[:6000]}"
    user += f"\n\nQUESTION: {question}"
    errors = []
    t_end = time.time() + 50
    async with httpx.AsyncClient(timeout=httpx.Timeout(18, connect=5)) as client:
        async def attempt(model):
            system = SYSTEM.format(identity=f"You are {model}, a cloud model served by NVIDIA, used here for clear explanations "
                                            "and deeper analysis.").replace("at most 3 short sentences", "at most 5 short sentences")
            if "nemotron" in model or "qwen3" in model:
                system = "/no_think\n" + system          # skip slow reasoning mode on hybrid models
            payload = {"model": model, "temperature": 0.2, "max_tokens": 1500, "chat_template_kwargs": NO_THINK,
                       "messages": [{"role": "system", "content": system}, *L.history_messages(state),
                                    {"role": "user", "content": user}]}
            hdr = {"Authorization": f"Bearer {key}"}
            r = await client.post(f"{NVIDIA_URL}/chat/completions", json=payload, headers=hdr)
            if r.status_code in (400, 422) and not _gone(r):
                payload.pop("chat_template_kwargs")          # this model doesn't take the switch: ask plainly
                r = await client.post(f"{NVIDIA_URL}/chat/completions", json=payload, headers=hdr)
            if r.status_code < 400:
                text, why = _msg_text(r.json())
                if text:
                    return text
                errors.append(f"{model}: {why}")
                return None
            if r.status_code in (401, 403):
                raise RuntimeError(f"NVIDIA key rejected (HTTP {r.status_code}). Make a new key at build.nvidia.com and put it in .env")
            if _gone(r):
                _nv_dead.add(model)
            errors.append(f"{model}: HTTP {r.status_code} {r.text[:120]}")
            return None

        tried = set()
        for group in ("listed", "discovered"):
            if group == "listed":
                order = [NVIDIA_MODEL] + [m for m in NVIDIA_MODELS if m != NVIDIA_MODEL]
            else:
                order = await _discover(client, key)
            for model in order:
                if model in tried or model in _nv_dead or time.time() > t_end:
                    continue
                tried.add(model)
                try:
                    text = await attempt(model)
                except httpx.TimeoutException:
                    errors.append(f"{model}: timed out")
                    continue
                if text:
                    NVIDIA_MODEL = model           # remember the one that works
                    return text, model
    raise RuntimeError("; ".join(errors[-3:]) or "no NVIDIA model answered")


VISION_OK = {"at": 0.0, "model": None}
NV_TEST = {}
TEST_JPEG = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAoHBwgHBgoICAgLCgoLDhgQDg0NDh0VFhEYIx8lJCIfIiEmKzcvJik0KSEiMEExNDk7Pj4+JS5ESUM8SDc9Pjv/2wBDAQoLCw4NDhwQEBw7KCIoOzs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozv/wAARCABAAGADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDnqKKK8U/QQooooAKKfFFJPII4Y3kduiopJP4Cugs/Bl7MA11NHbAg/KPnYHPfHH61nUrU6fxuxnOpCHxM5yiuluvBV1Gm62uo5yASVZdhPoB1H54rAubW4s5jDcwvE47MOvbI9Rx1pU61Op8DuEKsJ/CyGiiitTQKKKKACiiigAooq/odqt5rVrC+NpfcwK5BCjdjHvjFTKSjFyfQmT5U2zsvD2irpVoHlQfa5B+8bOdo7KP0z7/hWvRRXzE5yqScpbngzm5y5mFUNY0qLVrJonUeaoJic8bW+voe/wD+qr9FKMnCSktxRk4u6PKpYngmeGRdrxsVYZzgjg0ytrxZarba47JgCdBJgLjB5B+uSM/jWLX09KfPBS7nvQlzxUgoooqywooooAK0vD062+vWjuCQX2cerAqP1NZtFTOPNFx7kyjzRa7nrFFZ+i6qmrWKy5RZl4ljU/dP+B6/p2rQr5ecXCTjLdHgSi4uzCiiq2o38Wm2UlzMR8o+VScb27AfWlFOTshJNuyON8YTrLrmxQQYYlRs9zy3H4MKwqkuJ2ubmW4cANK5dgOmSc1HX09KHJBR7Hv048kFEKKKK0LCiiigAooooAns725sJxPaymOTBGRzkehB4NdPZ+NlwFvbQg4OXhOcnP8AdPTj3rkaKxq4enV+JGVSjCp8SOwuvG0ATFpaSMxB5lIUKe3Azn9K5rUNTu9UmEl1Ju252KBhVB9B/k8VUopUsNSpaxWoqdCnT1igooorc2CiiigD/9k="   # red square with a yellow dot, for the self test


VISION_LAST = {"model": None}


async def _vision_local(prompt: str, data_url: str, max_tokens: int = 120) -> str:
    """Same question to a local vision model through Ollama (offline; no key needed)."""
    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=4)) as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json={
            "model": LOCAL_VISION_MODEL, "stream": False, "keep_alive": "30m",
            "options": {"temperature": 0.1, "num_predict": max_tokens},
            "messages": [{"role": "user", "content": prompt, "images": [b64]}]})
        if r.status_code == 404:
            raise RuntimeError(f"local vision model missing: run  ollama pull {LOCAL_VISION_MODEL}")
        r.raise_for_status()
        text = L.clean_answer((r.json().get("message") or {}).get("content") or "")
    if not text:
        raise RuntimeError("local vision model gave an empty answer")
    VISION_OK.update(at=time.time(), model=f"local {LOCAL_VISION_MODEL}")
    VISION_LAST["model"] = f"local {LOCAL_VISION_MODEL}"
    return text


async def _vision_call(prompt: str, data_url: str, max_tokens: int = 120) -> str:
    """NVIDIA vision first when a key is set, otherwise (or if it fails) the local Ollama vision model."""
    if not data_url:
        raise RuntimeError("no image")
    if nvidia_key():
        try:
            return await _vision_nvidia(prompt, data_url, max_tokens)
        except Exception as e:
            try:
                return await _vision_local(prompt, data_url, max_tokens)
            except Exception as e2:
                raise RuntimeError(f"NVIDIA: {e} | local: {e2}")
    return await _vision_local(prompt, data_url, max_tokens)


async def _vision_nvidia(prompt: str, data_url: str, max_tokens: int = 120) -> str:
    """Send one image + prompt to the NVIDIA vision model. Tries the OpenAI image format,
    then NVIDIA's inline <img> format, since hosted vision models differ."""
    key = nvidia_key()
    if not key or not data_url:
        raise RuntimeError("no NVIDIA key or image")
    bodies = [
        [{"role": "user", "content": [{"type": "text", "text": prompt},
                                      {"type": "image_url", "image_url": {"url": data_url}}]}],
        [{"role": "user", "content": f'{prompt} <img src="{data_url}" />'}],
    ]
    global NVIDIA_VISION_MODEL
    last = None
    order = [NVIDIA_VISION_MODEL] + [m for m in NVIDIA_VISION_MODELS if m != NVIDIA_VISION_MODEL]
    async with httpx.AsyncClient(timeout=20) as client:
        for model in order:
            if model in _nv_dead:
                continue
            for messages in bodies:
                r = await client.post(f"{NVIDIA_URL}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                                      json={"model": model, "max_tokens": max_tokens, "temperature": 0.1, "messages": messages})
                if r.status_code < 400:
                    NVIDIA_VISION_MODEL = model
                    VISION_OK.update(at=time.time(), model=model)
                    VISION_LAST["model"] = f"NVIDIA {model}"
                    return _msg_text(r.json())[0]
                last = f"{model}: {r.status_code} {r.text[:160]}"
                if r.status_code in (401, 403):
                    raise RuntimeError(f"vision model refused the request: {last}")
                if _gone(r):
                    _nv_dead.add(model)
                    break
    raise RuntimeError(f"vision model refused the request: {last}")


async def describe_image(jpeg_data_url: str, what: str) -> str | None:
    """One-line description of a safety snapshot for the event log. None if unavailable."""
    prompt = (f"A safety camera watching a small rotating machine (a fan or motor on a bench) raised this alert: {what}. "
              "In one or two short sentences, describe what is visible near the machine. Do not speculate beyond the image.")
    try:
        return await _vision_call(prompt, jpeg_data_url)
    except Exception:
        return None


async def verify_hazard(jpeg_data_url: str, kind: str) -> dict:
    """Second opinion on a possible fire or smoke the local model is unsure about."""
    prompt = ("You are checking a safety camera image. Is there visible fire (flames) or smoke in this image? "
              "A flame shown on a phone or screen held up to the camera counts as fire. "
              'Reply with only JSON: {"fire": true or false, "smoke": true or false, "confidence": 0 to 1, "what": "a few words"}')
    text = await _vision_call(prompt, jpeg_data_url, max_tokens=80)
    m = re.search(r"\{.*\}", text, re.S)
    data = {}
    if m:
        try:
            data = json.loads(m.group(0))
        except Exception:
            data = {}
    if not data:
        low = text.lower()
        data = {"fire": "fire" in low and "no fire" not in low, "smoke": "smoke" in low and "no smoke" not in low,
                "confidence": 0.6, "what": text[:80]}
    try:
        conf = float(data.get("confidence", 0.6))
    except Exception:
        conf = 0.6
    return {"fire": bool(data.get("fire")), "smoke": bool(data.get("smoke")),
            "confidence": max(0.0, min(1.0, conf)), "what": str(data.get("what", ""))[:120], "raw": text[:200],
            "model": VISION_LAST["model"]}


# ---------------------------------------------------------------- main entry
def _with_safety(state: dict) -> dict:
    """Put an active safety stop at the front of the diagnosis so every model sees it."""
    safety = (state or {}).get("safety") or {}
    if not safety.get("stopped"):
        return state
    note = f"SAFETY STOP ACTIVE: {safety.get('reason', 'safety stop')}. The motor has been stopped by the safety system."
    return {**state, "diagnosis": f"{note} {state.get('diagnosis') or ''}".strip()}


async def route_question(question: str, state: dict) -> dict:
    t0 = time.perf_counter()
    state = _with_safety(state or {})
    route, how = await classify(question)
    cloud = (["qualcomm"] if qualcomm_key() else []) + (["nvidia"] if nvidia_key() else [])
    chain = {
        "status": ["data"],
        # if every model fails, the dashboard's built-in rules answer
        "explain": cloud + ["local"] if PREFER == "cloud" and cloud else ["local"] + cloud,
        "deep": cloud + ["local"],
        "identity": ["identity"],
        "offtopic": ["offtopic"],
    }[route]
    errors = []
    for step in chain:
        try:
            if step == "data":
                answer, model = answer_from_data(question, state), "live data (no LLM)"
            elif step == "identity":
                names = (["Qualcomm Cloud AI"] if qualcomm_key() else []) + (["NVIDIA"] if nvidia_key() else [])
                answer = IDENTITY.format(local=await L.pick_local_model(), cloud=", then ".join(names) or "none set up")
                model = "fixed answer"
            elif step == "offtopic":
                answer, model = OFFTOPIC, "fixed answer"
            elif step == "local":
                answer = await ask_llm(question, state)
                model = f"local {L.MODEL}"
            elif step == "qualcomm":
                history = await _history_digest() if route == "deep" else None
                answer, used = await ask_qualcomm(question, state, history)
                model = f"Qualcomm {used}"
            else:
                history = await _history_digest() if route == "deep" else None
                answer, used = await ask_nvidia(question, state, history)
                model = f"NVIDIA {used}"
            return {"answer": answer, "route": route, "matched_by": how, "model": model,
                    "ms": round((time.perf_counter() - t0) * 1000), "fallback": step != chain[0],
                    "errors": errors}
        except Exception as e:
            errors.append(f"{step}: {type(e).__name__}: {str(e)[:160]}")
    return {"answer": None, "route": route, "matched_by": how, "model": None,
            "ms": round((time.perf_counter() - t0) * 1000), "fallback": True, "errors": errors}


_warm = {"started": False}


async def warm_up():
    """Load the embedding and chat models once at start, so the first question isn't slow."""
    if _warm["started"]:
        return
    _warm["started"] = True
    try:
        await _embed(["warm up"])
    except Exception:
        pass
    if (nvidia_key() or qualcomm_key()) and PREFER == "cloud":
        return          # the cloud answers first; load the big local model only if it is ever needed
    try:
        model = await L.pick_local_model()
        async with httpx.AsyncClient(timeout=120) as client:
            await client.post(f"{OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": "60m"})
    except Exception:
        pass


async def router_status() -> dict:
    local = await llm_status()
    global _embed_down_until
    embed_ready = False
    _embed_down_until = 0  # always try fresh when someone checks the status
    try:
        await _embed(["test"])
        embed_ready = True
    except Exception:
        pass
    return {**local, "embed_model": EMBED_MODEL, "embed_ready": embed_ready, "embed_error": None if embed_ready else _embed_error,
            "nvidia_key_set": bool(nvidia_key()), "nvidia_model": NVIDIA_MODEL, "nvidia_models": NVIDIA_MODELS, "prefer": PREFER,
            "qualcomm_key_set": bool(qualcomm_key()), "qualcomm_model": QUALCOMM_MODEL, "qualcomm_url": QUALCOMM_URL,
            "nvidia_vision_model": NVIDIA_VISION_MODEL, "vision_local_model": LOCAL_VISION_MODEL}


async def self_test() -> dict:
    """Ask every model a tiny question, all at once, and report what works. Used by GET /llm/test and the dashboard."""
    global _embed_down_until
    _embed_down_until = 0
    state = {"status": "healthy", "health": 97, "rpm": 2850, "current_a": 0.8}

    async def timed(name, model, coro, extra=None):
        t = time.perf_counter()
        try:
            await coro
            return name, {"ok": True, "model": model() if callable(model) else model, "ms": round((time.perf_counter() - t) * 1000), **(extra or {})}
        except Exception as e:
            return name, {"ok": False, "model": model() if callable(model) else model, "error": f"{type(e).__name__}: {str(e)[:260]}"}

    async def nvidia():
        _, used = await ask_nvidia("In five words, is the machine healthy?", state)
        NV_TEST["model"] = used

    async def qualcomm():
        _, used = await ask_qualcomm("In five words, is the machine healthy?", state)
        NV_TEST["qualcomm"] = used

    jobs = [timed("embedding", EMBED_MODEL, _embed(["self test"])),
            timed("local", lambda: L.MODEL, ask_llm("In five words, is the machine healthy?", state))]
    if qualcomm_key():
        jobs.append(timed("qualcomm", lambda: NV_TEST.get("qualcomm") or QUALCOMM_MODEL, qualcomm()))
    if nvidia_key():
        jobs.append(timed("nvidia", lambda: NV_TEST.get("model") or NVIDIA_MODEL, nvidia()))
    if time.time() - VISION_OK["at"] >= 600:
        jobs.append(timed("vision", lambda: VISION_LAST["model"] or (NVIDIA_VISION_MODEL if nvidia_key() else f"local {LOCAL_VISION_MODEL}"),
                          _vision_call("What two colours are in this image? Answer in three words.", TEST_JPEG, max_tokens=20)))
    out = dict(await asyncio.gather(*jobs))
    if not qualcomm_key():
        out["qualcomm"] = {"ok": False, "model": QUALCOMM_MODEL, "error": "No QUALCOMM_API_KEY in .env (optional)"}
    if not nvidia_key():
        out["nvidia"] = {"ok": False, "model": NVIDIA_MODEL, "error": "No NVIDIA_API_KEY in .env (optional)"}
    if "vision" not in out:
        out["vision"] = {"ok": True, "model": VISION_OK["model"],
                         "note": "worked on a camera alert at " + time.strftime("%H:%M", time.localtime(VISION_OK["at"]))}
    return out
