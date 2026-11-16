"""One-time helper: wires the model router and camera safety into backend/main.py.

Run from the dtwin folder:  python install_backend.py
Safe to run twice. Makes a backup at backend/main.py.bak first.
"""
from pathlib import Path

MAIN = Path("backend/main.py")
src = MAIN.read_text()
orig = src

if "route_question" not in src:
    old = 'return {"answer": await ask_llm(body.question, body.state or {})}'
    if old not in src:
        raise SystemExit("Could not find the /ask route. Run add_ask_route.py first, or send main.py to Claude.")
    src = src.replace(old, "return await route_question(body.question, body.state or {})")
    src = src.replace("return await llm_status()", "return await router_status()")
    src = src.replace(
        "from backend.llm import ask_llm, llm_status",
        "from backend.llm import ask_llm, llm_status\n"
        "from backend.router import route_question, router_status\n"
        "from backend.safety import safety_router, command as safety_command\n"
        "app.include_router(safety_router)",
    )
    print("Router and safety routes added.")
else:
    print("Already installed, nothing to change.")

if src != orig:
    Path("backend/main.py.bak").write_text(orig)
    MAIN.write_text(src)

gi = Path(".gitignore")
lines = gi.read_text().splitlines() if gi.exists() else []
if ".env" not in lines:
    gi.write_text("\n".join(lines + [".env"]) + "\n")
    print("Added .env to .gitignore (keeps your NVIDIA key out of git).")
