"""Live check: a real OpenAI model, a real crash, a resume, and proof of what ran.

The agent answers a small stock question with three tools and places one order
(a side effect). The script:

1. starts the run in a child process, which is killed just before its third
   model call (a crash between steps, like a lost worker),
2. recovers the run in a fresh process,
3. checks what happened, from files the tools and the client wrote:
   - the run completed and named the right warehouse,
   - the order was placed exactly once,
   - every tool call ran exactly once, across both processes,
   - no model turn was sent twice: total API calls equal the run's turns.

It prints a JSON summary and exits non-zero if any check fails.

    pip install -e ".[openai]"
    export OPENAI_API_KEY=...
    python examples/openai_live_demo.py --model MODEL_ID
"""
from __future__ import annotations

import argparse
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
from agent_journal.adapters.openai import OpenAIConfig, Tool, run_agent  # noqa: E402

WORK = Path(os.environ.get("LIVE_DIR") or tempfile.mkdtemp(prefix="aj-live-"))
DB = str(WORK / "runs.db")
API_CALLS = WORK / "api-calls.log"
TOOL_LOG = WORK / "tool-calls.log"
ORDERS = WORK / "orders.jsonl"

STOCK = {"Aarhus": {"SKU-77": 12}, "Bergen": {"SKU-77": 55}, "Cork": {"SKU-77": 30}}
PROMPT = ("We need 40 units of SKU-77. Find a warehouse that has at least 40 in stock, "
          "place one order for 40 units from it, then reply with just the warehouse name.")

journal = Journal(DB, lease_seconds=1.0)


def log_tool(name: str, **args) -> None:
    with TOOL_LOG.open("a") as f:
        f.write(json.dumps({"tool": name, **args}, sort_keys=True) + "\n")


def list_warehouses() -> list:
    log_tool("list_warehouses")
    return sorted(STOCK)


def get_stock(warehouse: str, sku: str) -> int:
    log_tool("get_stock", warehouse=warehouse, sku=sku)
    return STOCK.get(warehouse, {}).get(sku, 0)


def place_order(warehouse: str, sku: str, quantity: int, idempotency_key: str) -> str:
    log_tool("place_order", warehouse=warehouse, sku=sku, quantity=quantity)
    with ORDERS.open("a") as f:
        f.write(json.dumps({"warehouse": warehouse, "sku": sku, "quantity": quantity, "key": idempotency_key}) + "\n")
    return f"order placed (ref {idempotency_key[:8]})"


TOOLS = [
    Tool("list_warehouses", "List warehouse names", {"type": "object", "properties": {}}, list_warehouses),
    Tool("get_stock", "Units of a SKU in stock at a warehouse", {
        "type": "object", "properties": {"warehouse": {"type": "string"}, "sku": {"type": "string"}},
        "required": ["warehouse", "sku"]}, get_stock),
    Tool("place_order", "Place an order for units of a SKU from a warehouse", {
        "type": "object", "properties": {"warehouse": {"type": "string"}, "sku": {"type": "string"},
                                         "quantity": {"type": "integer"}},
        "required": ["warehouse", "sku", "quantity"]}, place_order, side_effect=True),
]


class CountingClient:
    """Wraps the real client: logs each API call and can kill the process before one."""

    def __init__(self, crash_before: int | None):
        import openai

        self._client = openai.OpenAI()
        self._crash_before = crash_before
        self._n = 0
        self.responses = self

    def create(self, **request):
        self._n += 1
        if self._crash_before and self._n == self._crash_before:
            os._exit(137)  # no cleanup, like a power cut
        with API_CALLS.open("a") as f:
            f.write(f"{os.getpid()}\n")
        return self._client.responses.create(**request)


def _crash_point() -> int | None:
    v = os.environ.get("LIVE_CRASH_BEFORE_CALL")
    return int(v) if v else None


@journal.workflow()
def restock(ctx, model: str, effort: str):
    return run_agent(ctx, PROMPT, TOOLS, OpenAIConfig(model=model, reasoning_effort=effort or None, max_turns=10),
                     client_factory=lambda: CountingClient(_crash_point()))


def child(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, __file__, *args], capture_output=True, text=True,
                          env={**os.environ, "LIVE_DIR": str(WORK), **(env or {})})


def lines(p: Path) -> list:
    return p.read_text().splitlines() if p.exists() else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", nargs="?", default="all", choices=["all", "start", "recover"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--crash-before-call", type=int, default=3)
    args = ap.parse_args()

    if args.phase == "start":
        journal.start(restock, run_id="live", model=args.model, effort=args.effort)
        return 0
    if args.phase == "recover":
        print(json.dumps([r.__dict__ for r in journal.recover()]))
        return 0

    started = child("start", "--model", args.model, "--effort", args.effort,
                    env={"LIVE_CRASH_BEFORE_CALL": str(args.crash_before_call)})
    calls_before = len(lines(API_CALLS))
    time.sleep(1.5)  # let the dead worker's lease expire
    recovered = child("recover", "--model", args.model, "--effort", args.effort)
    results = json.loads(recovered.stdout or "[]")
    r = results[0] if results else {}
    result = r.get("result") or {}

    tool_calls = lines(TOOL_LOG)
    orders = [json.loads(x) for x in lines(ORDERS)]
    api_calls = lines(API_CALLS)
    checks = {
        "worker_crashed": started.returncode == 137,
        "run_completed": r.get("status") == "completed",
        "right_warehouse": "bergen" in (result.get("text") or "").lower(),
        "order_placed_once": len(orders) == 1 and orders[0]["warehouse"] == "Bergen"
                             and orders[0]["quantity"] == 40,
        "each_tool_call_ran_once": len(tool_calls) == len(set(tool_calls)),
        "no_model_turn_sent_twice": len(api_calls) == result.get("turns"),
        "recovery_replayed_earlier_turns": calls_before > 0 and len(set(api_calls)) == 2,
    }
    summary = {
        "model": args.model,
        "reasoning_effort": args.effort,
        "turns": result.get("turns"),
        "api_calls_before_crash": calls_before,
        "api_calls_after_recovery": len(api_calls) - calls_before,
        "tool_calls": [json.loads(x) for x in tool_calls],
        "orders": [{k: v for k, v in o.items() if k != "key"} for o in orders],
        "answer": result.get("text"),
        "usage": result.get("usage"),
        "checks": checks,
        "passed": all(checks.values()),
    }
    if not summary["passed"]:
        summary["start_stderr"] = started.stderr[-1500:]
        summary["recover_stderr"] = recovered.stderr[-1500:]
        summary["run"] = {k: r.get(k) for k in ("status", "error")}
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
