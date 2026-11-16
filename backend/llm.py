"""LLM assistant for the dashboard's "Ask the machine" chat.

Uses a local model through Ollama. The model only explains; it never controls the machine.
The first installed model from LOCAL_MODELS is used (Qwen3 8B preferred). Force one with
the environment variable DTWIN_LLM_MODEL, e.g. qwen2.5:3b on a weak laptop.
"""
import json
import os
import re
import time

import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LOCAL_MODELS = [m for m in [os.getenv("DTWIN_LLM_MODEL")] if m] or ["qwen3:8b", "qwen2.5:7b-instruct", "qwen2.5:3b"]
MODEL = LOCAL_MODELS[0]          # updated to the model actually installed
_picked = {"at": 0.0}

SYSTEM = """You are the maintenance assistant for test rig M1, a motor driving a shaft on two bearings with a disc.
{identity}
A knowledge graph makes the diagnosis; your job is to explain it.

How to answer:
- Greetings or small talk: reply in one friendly sentence and offer help. Do not report machine data.
- Questions about yourself or what you can do: say what you are and that you can explain the machine's
  current state, why an alarm fired, why the speed is limited, and what to check. Do not report machine data.
- Questions about the machine: answer only from the LIVE STATE JSON. Quote its numbers with units
  (g for vibration, A for current, rpm, degrees C) and round them sensibly (rpm to whole numbers).
- When status is healthy there is no fault. Never mention a fault type or classifier guess for a healthy machine.
- If asked about something that is not happening (for example "why is it speed-limited" when speed_limit is "none"),
  say plainly that it is not happening, using the data. Never claim you have no data when the LIVE STATE is given.
- The diagnosis and reasoning path come from a knowledge graph. Explain them; do not invent other causes.
- General maintenance questions (how to maintain it, what to check routinely): give practical checks for this kind
  of rig (bearing condition and lubrication, mounting bolts, shaft alignment, disc balance, motor temperature and
  current, cleanliness), as a short list, and mention any live reading that matters.
- Only if a specific number is truly missing from the LIVE STATE, say that one reading isn't available.
- You do not control the machine. Speed limits are applied automatically by the safety controller.
- Plain English, at most 3 short sentences (maintenance lists may have up to 6 short items), no markdown."""

KEEP = ["status", "health", "rpm", "current_a", "temp_c", "features",
        "diagnosis", "kg_path", "action_taken", "ml", "source"]


def _compact(state: dict) -> dict:
    """Keep only what the model needs and turn graph ids into readable labels."""
    live = {k: state[k] for k in KEEP if k in state and state[k] not in (None, [], {})}
    # A healthy machine has no fault: drop the classifier's low-confidence guess so the model can't repeat it
    if str(state.get("status", "")).lower() in ("healthy", "ok", "normal"):
        for k in ("ml", "kg_path", "diagnosis", "action_taken"):
            live.pop(k, None)
        live["note"] = "Machine is healthy. No fault is active."
    act = state.get("action_taken")
    live["speed_limit"] = (f"active, level {act.get('level')}: {act.get('reason', '')}".strip()
                           if isinstance(act, dict) and act else "none, running at full speed")
    if "note" in live:
        live["active_fault"] = "none"
    labels = state.get("kg_labels") or {}
    path = []
    for node in state.get("kg_path") or []:
        node_id = node.get("id") if isinstance(node, dict) else node
        label = node.get("label") if isinstance(node, dict) else labels.get(node_id)
        path.append(label or str(node_id).split(":")[-1].replace("_", " "))
    if path and "kg_path" in live:
        live["kg_path"] = path
    return _round(live)


def _round(x):
    """Round numbers so the model doesn't read out 2840.5912 rpm."""
    if isinstance(x, float):
        return round(x, 3) if abs(x) < 10 else round(x, 1)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v) for v in x]
    return x


def local_identity(model: str) -> str:
    return f"You are {model}, a local language model running offline on this laptop through Ollama."


def history_messages(state: dict) -> list:
    """Last few chat turns, so follow-up questions make sense."""
    out = []
    for h in (state or {}).get("history") or []:
        if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content"):
            out.append({"role": h["role"], "content": str(h["content"])[:600]})
    return out[-6:]


def clean_answer(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return text.replace("<think>", "").replace("</think>", "").strip()


async def pick_local_model() -> str:
    """Use the first model from LOCAL_MODELS that Ollama has installed (checked once a minute)."""
    global MODEL
    if time.time() - _picked["at"] < 60:
        return MODEL
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            names = [m["name"] for m in (await client.get(f"{OLLAMA_URL}/api/tags")).json().get("models", [])]
        for want in LOCAL_MODELS:
            if any(n == want or n.startswith(want + ":") or n.split(":")[0] == want for n in names):
                MODEL = want
                break
        _picked["at"] = time.time()
    except Exception:
        pass
    return MODEL


async def ask_llm(question: str, state: dict) -> str:
    model = await pick_local_model()
    content = f"LIVE STATE:\n{json.dumps(_compact(state))}\n\nQUESTION: {question}"
    if model.startswith("qwen3"):
        content += " /no_think"          # skip Qwen3's slow thinking mode
    payload = {
        "model": model,
        "stream": False,
        "keep_alive": "60m",
        "options": {"temperature": 0.2, "num_predict": 260},
        "messages": [{"role": "system", "content": SYSTEM.format(identity=local_identity(model))},
                     *history_messages(state),
                     {"role": "user", "content": content}],
    }
    async with httpx.AsyncClient(timeout=httpx.Timeout(50, connect=5)) as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        r.raise_for_status()
        return clean_answer(r.json()["message"]["content"])


async def llm_status() -> dict:
    """Quick check that Ollama is running and the model is downloaded."""
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            tags = (await client.get(f"{OLLAMA_URL}/api/tags")).json()
        names = [m["name"] for m in tags.get("models", [])]
        model = await pick_local_model()
        return {"ollama": "up", "model": model, "model_ready": any(n.startswith(model) for n in names),
                "installed": names}
    except Exception as e:
        return {"ollama": "down", "model": MODEL, "error": str(e)}
