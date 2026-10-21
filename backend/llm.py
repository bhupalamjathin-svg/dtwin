"""LLM assistant for the dashboard's "Ask the machine" chat.

Uses a local model through Ollama. The model only explains; it never controls the machine.
Change the model with the environment variable DTWIN_LLM_MODEL, e.g. qwen2.5:3b on a weak laptop.
"""
import json
import os

import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("DTWIN_LLM_MODEL", "qwen2.5:7b-instruct")

SYSTEM = """You are the maintenance assistant for test rig M1, a motor driving a shaft on two bearings with a disc.
You are a local language model (Qwen2.5) running offline on this laptop through Ollama.
A knowledge graph makes the diagnosis; your job is to explain it.

How to answer:
- Greetings or small talk: reply in one friendly sentence and offer help. Do not report machine data.
- Questions about yourself or what you can do: say what you are and that you can explain the machine's
  current state, why an alarm fired, why the speed is limited, and what to check. Do not report machine data.
- Questions about the machine: answer only from the LIVE STATE JSON. Quote its numbers with units
  (g for vibration, A for current, rpm, degrees C) and round them sensibly (rpm to whole numbers).
- When status is healthy there is no fault. Never mention a fault type or classifier guess for a healthy machine.
- The diagnosis and reasoning path come from a knowledge graph. Explain them; do not invent other causes.
- If the state does not contain the answer, say you don't have that data.
- You do not control the machine. Speed limits are applied automatically by the safety controller.
- Plain English, at most 3 short sentences, no markdown."""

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


async def ask_llm(question: str, state: dict) -> str:
    payload = {
        "model": MODEL,
        "stream": False,
        "keep_alive": "30m",
        "options": {"temperature": 0.2, "num_predict": 180},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"LIVE STATE:\n{json.dumps(_compact(state))}\n\nQUESTION: {question}"},
        ],
    }
    async with httpx.AsyncClient(timeout=25) as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


async def llm_status() -> dict:
    """Quick check that Ollama is running and the model is downloaded."""
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            tags = (await client.get(f"{OLLAMA_URL}/api/tags")).json()
        names = [m["name"] for m in tags.get("models", [])]
        return {"ollama": "up", "model": MODEL, "model_ready": any(n.startswith(MODEL) for n in names)}
    except Exception as e:
        return {"ollama": "down", "model": MODEL, "error": str(e)}
