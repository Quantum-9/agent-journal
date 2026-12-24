"""The OpenAI adapter, driven by a scripted stand-in for the Responses API (no network, no cost)."""
import json

import pytest

from agent_journal import Journal
from agent_journal.adapters.openai import OpenAIConfig, Tool, run_agent

SEARCH = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
EMAIL = {"type": "object", "properties": {"to": {"type": "string"}, "body": {"type": "string"}}}


def call(name, args, call_id):
    return {"type": "function_call", "name": name, "arguments": json.dumps(args), "call_id": call_id}


def message(text):
    return {"type": "message", "content": [{"type": "output_text", "text": text}]}


class Client:
    """Scripted Responses API: returns one canned response per call and records the requests."""

    def __init__(self, outputs, fail=None):
        self.outputs, self.fail, self.calls = list(outputs), fail, []
        self.responses = self

    def create(self, **request):
        self.calls.append(request)
        if self.fail:
            raise self.fail
        n = len(self.calls)
        return {"id": f"resp_{n}", "status": "completed", "output": [{"type": "reasoning"}, *self.outputs[n - 1]],
                "usage": {"input_tokens": 100, "output_tokens": 10, "input_tokens_details": {"cached_tokens": 40}}}


def make(db, client, sent, searched, **cfg):
    j = Journal(db, sleep=lambda s: None)

    def search(q):
        searched.append(q)
        return {"hits": [f"result for {q}"]}

    def send_email(to, body, idempotency_key):
        sent.append((to, body, idempotency_key))
        return "queued"

    tools = [Tool("search", "Search the web", SEARCH, search),
             Tool("send_email", "Send an email", EMAIL, send_email, requires_approval=True, side_effect=True)]

    @j.workflow()
    def assistant(ctx, prompt):
        return run_agent(ctx, prompt, tools, OpenAIConfig(model="test-model", max_turns=6, **cfg),
                         client_factory=lambda: client)

    return j, assistant


SCRIPT = [
    [call("search", {"q": "mcp spec"}, "call_1")],
    [call("send_email", {"to": "sam@example.com", "body": "Here it is"}, "call_2")],
    [message("Sent Sam the summary.")],
]


def test_loop_runs_tools_pauses_for_approval_and_replays(tmp_path):
    client, sent, searched = Client(SCRIPT), [], []
    j, assistant = make(str(tmp_path / "r.db"), client, sent, searched)

    r = j.start(assistant, prompt="Find the MCP spec and email it to Sam")
    assert (r.status, r.waiting_on) == ("waiting", "send_email:call_2")
    assert searched == ["mcp spec"] and sent == [] and len(client.calls) == 2

    r = j.approve(r.id, "send_email:call_2", by="reviewer")
    assert r.status == "completed" and r.result["text"] == "Sent Sam the summary."
    assert r.result["turns"] == 3
    assert r.result["usage"] == {"input_tokens": 300, "output_tokens": 30, "cached_input_tokens": 120}
    # Resuming replayed turns 1 and 2 from the journal: only turn 3 called the model.
    assert len(client.calls) == 3
    assert searched == ["mcp spec"] and len(sent) == 1 and len(sent[0][2]) == 32


def test_requests_chain_on_the_previous_response(tmp_path):
    client = Client(SCRIPT)
    j, assistant = make(str(tmp_path / "r.db"), client, [], [])
    j.start(assistant, prompt="go")
    first, second = client.calls[0], client.calls[1]
    assert first["model"] == "test-model" and first["reasoning"] == {"effort": "low"}
    assert "previous_response_id" not in first and first["input"] == [{"role": "user", "content": "go"}]
    assert {t["name"] for t in first["tools"]} == {"search", "send_email"}
    assert second["previous_response_id"] == "resp_1"
    assert second["input"] == [{"type": "function_call_output", "call_id": "call_1",
                                "output": json.dumps({"hits": ["result for mcp spec"]})}]


def test_rejected_call_and_bad_json_go_back_as_errors(tmp_path):
    bad = {"type": "function_call", "name": "search", "arguments": "{nope", "call_id": "call_9"}
    client = Client([[bad, call("send_email", {"to": "x@example.com", "body": "b"}, "call_2")],
                     [message("ok, not sending")]])
    sent = []
    j, assistant = make(str(tmp_path / "r.db"), client, sent, [])
    r = j.start(assistant, prompt="go")
    r = j.reject(r.id, "send_email:call_2", by="reviewer", note="wrong person")
    assert r.status == "completed" and sent == []
    outputs = client.calls[1]["input"]
    assert outputs[0]["output"] == "ERROR: tool arguments were not valid JSON"
    assert outputs[1]["output"].startswith("ERROR: A person declined this call: wrong person")


def test_bad_request_fails_without_retrying(tmp_path):
    class BadRequestError(Exception):
        pass

    client = Client([], fail=BadRequestError("Error code: 400 - unsupported parameter"))
    j, assistant = make(str(tmp_path / "r.db"), client, [], [])
    r = j.start(assistant, prompt="go")
    assert r.status == "failed" and "400" in r.error
    assert len(client.calls) == 1


def test_reasoning_can_be_left_out(tmp_path):
    client = Client([[message("hi")]])
    j, assistant = make(str(tmp_path / "r.db"), client, [], [], reasoning_effort=None)
    j.start(assistant, prompt="go")
    assert "reasoning" not in client.calls[0]
