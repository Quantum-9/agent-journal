from agent_journal import Journal
from agent_journal.adapters.claude import AgentConfig, Tool, run_agent
from agent_journal.testing import ScriptedClient, text_response, tool_response

SEARCH = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
EMAIL = {"type": "object", "properties": {"to": {"type": "string"}, "body": {"type": "string"}}}


def make(db, client, sent, searched):
    j = Journal(db, sleep=lambda s: None)

    def search(q):
        searched.append(q)
        return {"hits": [f"result for {q}"]}

    def send_email(to, body, idempotency_key):
        sent.append((to, body, idempotency_key))
        return "queued"

    tools = [
        Tool("search", "Search the web", SEARCH, search),
        Tool("send_email", "Send an email", EMAIL, send_email, requires_approval=True, side_effect=True),
    ]

    @j.workflow()
    def assistant(ctx, prompt):
        return run_agent(ctx, prompt, tools, AgentConfig(max_turns=6), client_factory=lambda: client)

    return j, assistant


SCRIPT = [
    tool_response("search", {"q": "mcp spec"}, "tu_1"),
    tool_response("send_email", {"to": "sam@example.com", "body": "Here it is"}, "tu_2"),
    text_response("Sent Sam the summary."),
]


def test_agent_loop_runs_tools_and_pauses_for_approval(tmp_path):
    client, sent, searched = ScriptedClient(SCRIPT), [], []
    j, assistant = make(str(tmp_path / "r.db"), client, sent, searched)

    r = j.start(assistant, prompt="Find the MCP spec and email it to Sam")
    assert (r.status, r.waiting_on) == ("waiting", "send_email:tu_2")
    assert searched == ["mcp spec"] and sent == []
    assert len(client.calls) == 2

    r = j.approve(r.id, "send_email:tu_2", by="reviewer")
    assert r.status == "completed"
    assert r.result["text"] == "Sent Sam the summary."
    assert r.result["turns"] == 3
    assert r.result["usage"]["input_tokens"] == 300
    # Resuming replayed turns 1 and 2 from the journal: only turn 3 called the model.
    assert len(client.calls) == 3
    assert searched == ["mcp spec"]
    assert len(sent) == 1 and len(sent[0][2]) == 32


def test_fallbacks_go_through_the_beta_endpoint_with_the_header(tmp_path):
    client = ScriptedClient([text_response("hi")])
    j, assistant = make(str(tmp_path / "r.db"), client, [], [])
    j.start(assistant, prompt="hello")
    call = client.calls[0]
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["fallbacks"] == "default"
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"] == {"effort": "high"}


def test_rejected_tool_call_is_reported_to_the_model(tmp_path):
    client, sent = ScriptedClient(SCRIPT), []
    j, assistant = make(str(tmp_path / "r.db"), client, sent, [])
    r = j.start(assistant, prompt="email Sam")
    r = j.reject(r.id, "send_email:tu_2", note="not to Sam")
    assert r.status == "completed" and sent == []
    last_user = client.calls[-1]["messages"][-1]
    assert last_user["content"][0]["is_error"] is True
    assert "not to Sam" in last_user["content"][0]["content"]


def test_refusal_stops_the_loop(tmp_path):
    refusal = {"type": "message", "role": "assistant", "stop_reason": "refusal", "content": [],
               "usage": {"input_tokens": 10, "output_tokens": 0}}
    client = ScriptedClient([refusal])
    j, assistant = make(str(tmp_path / "r.db"), client, [], [])
    r = j.start(assistant, prompt="x")
    assert r.result["stop"] == "refused"


def test_unknown_tool_and_tool_errors_become_tool_results(tmp_path):
    client = ScriptedClient([tool_response("nope", {}, "tu_9"), text_response("ok")])
    j, assistant = make(str(tmp_path / "r.db"), client, [], [])
    r = j.start(assistant, prompt="x")
    assert r.status == "completed"
    result_block = client.calls[1]["messages"][-1]["content"][0]
    assert result_block["is_error"] and "unknown tool" in result_block["content"]
