"""Offline demo: an agent that researches, drafts and asks before it emails.

No API key needed: a scripted client stands in for the model. The demo
1. starts the run, which crashes on purpose partway through (a killed worker),
2. recovers it in a fresh process, which replays the finished turns for free,
3. stops at the approval gate before the email tool runs,
4. approves it and prints the run's journal.

    python examples/demo.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from agent_journal import Journal  # noqa: E402
from agent_journal.adapters.claude import AgentConfig, Tool, run_agent  # noqa: E402
from agent_journal.testing import ScriptedClient, crash_if, text_response, tool_response  # noqa: E402

DB = os.environ.get("DEMO_DB") or str(Path(tempfile.gettempdir()) / "agent-journal-demo.db")
CALLS = Path(DB + ".model-calls")

SCRIPT = [
    tool_response("search", {"q": "durable execution for agents"}, "tu_1", text="Let me look this up."),
    tool_response("search", {"q": "idempotency keys"}, "tu_2"),
    tool_response("send_email", {"to": "team@example.com", "body": "Brief: steps are journaled..."}, "tu_3"),
    text_response("Done: the brief is researched and emailed to the team."),
]


class CountingClient(ScriptedClient):
    def create(self, **request):
        with CALLS.open("a") as f:
            f.write("call\n")
        return super().create(**request)


if __name__ == "__main__" and len(sys.argv) == 1:  # the parent starts from a clean database
    for suffix in ("", "-wal", "-shm", ".model-calls"):
        Path(DB + suffix).unlink(missing_ok=True)

journal = Journal(DB, lease_seconds=0.5, sleep=lambda s: None)


def search(q: str) -> dict:
    crash_if("DEMO_CRASH_ON", q)  # simulate the worker being killed mid-run
    return {"results": [f"notes on {q}"]}


def send_email(to: str, body: str, idempotency_key: str) -> str:
    return f"queued for {to} (key {idempotency_key[:8]})"


TOOLS = [
    Tool("search", "Search the web", {"type": "object", "properties": {"q": {"type": "string"}}}, search),
    Tool("send_email", "Send an email", {"type": "object", "properties": {
        "to": {"type": "string"}, "body": {"type": "string"}}}, send_email,
         requires_approval=True, side_effect=True),
]


@journal.workflow()
def research_brief(ctx, topic: str):
    return run_agent(ctx, f"Research {topic} and email the team a brief.", TOOLS,
                     AgentConfig(max_turns=8), client_factory=lambda: CountingClient(SCRIPT))


def child(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, __file__, *args], env={**os.environ, "DEMO_DB": DB, **(env or {})},
                          capture_output=True, text=True)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        journal.start(research_brief, run_id="demo", topic="durable agents")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "recover":
        print(json.dumps([r.__dict__ for r in journal.recover()]))
        return

    print("1. Starting the run; the worker is killed during the second search.")
    p = child("start", env={"DEMO_CRASH_ON": "idempotency keys"})
    calls_before = len(CALLS.read_text().split())
    print(f"   worker exited with code {p.returncode} after {calls_before} model calls")

    time.sleep(0.6)
    print("2. A fresh process recovers the run.")
    p = child("recover")
    [r] = json.loads(p.stdout)
    calls_after = len(CALLS.read_text().split())
    print(f"   status {r['status']}, waiting on {r['waiting_on']!r}; "
          f"{calls_after - calls_before} new model call (turns 1 and 2 were replayed from the journal)")

    print("3. A person approves the email.")
    r = journal.approve("demo", r["waiting_on"], by="reviewer", note="ship it")
    print(f"   status {r.status}: {r.result['text']}")
    print(f"   model calls in total: {len(CALLS.read_text().split())} for {r.result['turns']} turns\n")

    from agent_journal.cli import main as cli
    cli(["--db", DB, "show", "demo"])


if __name__ == "__main__":
    main()
