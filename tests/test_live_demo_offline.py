"""Runs examples/openai_live_demo.py end to end against a stub `openai` package.

The stub answers like the Responses API would for this task, keyed on
previous_response_id, so the crash, the recovery and every check in the demo
run for real, just without the network.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STUB = '''
import json

def call(name, args, cid):
    return {"type": "function_call", "name": name, "arguments": json.dumps(args), "call_id": cid}

SCRIPT = {
    None: [call("list_warehouses", {}, "c1")],
    "resp_1": [call("get_stock", {"warehouse": w, "sku": "SKU-77"}, "c2" + w) for w in ("Aarhus", "Bergen", "Cork")],
    "resp_2": [call("place_order", {"warehouse": "Bergen", "sku": "SKU-77", "quantity": 40}, "c3")],
    "resp_3": [{"type": "message", "content": [{"type": "output_text", "text": "Bergen"}]}],
}

class _Responses:
    def create(self, **request):
        prev = request.get("previous_response_id")
        n = 1 if prev is None else int(prev.split("_")[1]) + 1
        return {"id": f"resp_{n}", "status": "completed", "output": SCRIPT[prev],
                "usage": {"input_tokens": 200, "output_tokens": 20, "input_tokens_details": {"cached_tokens": 0}}}

class OpenAI:
    def __init__(self, **kw):
        self.responses = _Responses()
'''


def test_live_demo_passes_every_check_against_a_stub(tmp_path):
    stub = tmp_path / "stub" / "openai"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text(STUB)
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "stub"), "LIVE_DIR": str(tmp_path / "work")}
    (tmp_path / "work").mkdir()
    p = subprocess.run([sys.executable, str(ROOT / "examples" / "openai_live_demo.py"), "--model", "stub"],
                       capture_output=True, text=True, env=env, timeout=60)
    summary = json.loads(p.stdout)
    assert p.returncode == 0, summary
    assert summary["checks"] == {k: True for k in summary["checks"]}
    assert summary["api_calls_before_crash"] == 2 and summary["api_calls_after_recovery"] == 2
    assert summary["orders"] == [{"warehouse": "Bergen", "sku": "SKU-77", "quantity": 40}]
