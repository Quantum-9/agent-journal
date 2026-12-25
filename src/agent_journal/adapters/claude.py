"""A Claude tool-use agent loop where every model call and tool call is a journaled step.

If the process dies on turn 7, resuming the run replays turns 1 to 6 from the
journal: no tokens are spent again and no finished tool call runs again. A tool
call interrupted mid-way runs again on resume (at-least-once), so side-effecting
tools get an idempotency key. Tools marked
``requires_approval`` pause the run until a person approves that exact call.

Needs the optional dependency (pip install "agent-journal[claude]") and
credentials: run `ant auth login`, or set ANTHROPIC_API_KEY.

Refusal fallbacks are on (fallbacks="default"): if the model declines, the API
retries on a fallback model inside the same request, so a long run is not lost
to one refusal. Set fallbacks=None to turn that off.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..engine import ApprovalRejected, Context
from ..retry import FatalError, RetryPolicy

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., Any]
    requires_approval: bool = False
    # Side-effecting tools receive a stable idempotency_key keyword argument.
    side_effect: bool = False
    retry: RetryPolicy | None = None

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


@dataclass
class AgentConfig:
    model: str = "claude-opus-5-5"
    system: str = "You are a careful assistant. Use the tools when they help."
    max_tokens: int = 16000
    max_turns: int = 20
    effort: str = "high"
    fallbacks: Any = "default"
    model_retry: RetryPolicy = field(default_factory=lambda: RetryPolicy(max_attempts=4, initial_delay=2.0))


def _default_client():
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - depends on install
        raise FatalError('the Claude adapter needs: pip install "agent-journal[claude]"') from exc
    return anthropic.Anthropic()


def _dump(response: Any) -> dict:
    return response.model_dump(mode="json") if hasattr(response, "model_dump") else dict(response)


def run_agent(ctx: Context, prompt: str, tools: list[Tool], config: AgentConfig | None = None,
              client_factory: Callable[[], Any] = _default_client) -> dict:
    """Drive the agent loop inside a workflow. Returns the final text and usage totals."""
    cfg = config or AgentConfig()
    by_name = {t.name: t for t in tools}
    client_box: list[Any] = []

    def call_model(**request: Any) -> dict:
        if not client_box:
            client_box.append(client_factory())
        client = client_box[0]
        if request.get("fallbacks") is not None:
            response = client.beta.messages.create(betas=[FALLBACK_BETA], **request)
        else:
            request.pop("fallbacks", None)
            response = client.messages.create(**request)
        return _dump(response)

    messages: list[dict] = [{"role": "user", "content": prompt}]
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
    for turn in range(1, cfg.max_turns + 1):
        response = ctx.step(
            f"model:turn-{turn}", call_model, retry=cfg.model_retry,
            model=cfg.model, max_tokens=cfg.max_tokens, system=cfg.system,
            tools=[t.schema() for t in tools], messages=messages,
            output_config={"effort": cfg.effort}, fallbacks=cfg.fallbacks,
            cache_control={"type": "ephemeral"},
        )
        for key in usage:
            usage[key] += (response.get("usage") or {}).get(key) or 0
        stop = response.get("stop_reason")
        if stop == "refusal":
            return {"stop": "refused", "text": "", "turns": turn, "usage": usage}

        # The whole content list goes back unchanged, thinking blocks included.
        messages.append({"role": "assistant", "content": response["content"]})
        if stop == "pause_turn":
            continue
        tool_uses = [b for b in response["content"] if b.get("type") == "tool_use"]
        if not tool_uses:
            text = "".join(b.get("text", "") for b in response["content"] if b.get("type") == "text")
            return {"stop": stop or "end_turn", "text": text, "turns": turn, "usage": usage}

        results = []
        for block in tool_uses:
            results.append(_run_tool(ctx, by_name, block))
        messages.append({"role": "user", "content": results})
    return {"stop": "max_turns", "text": "", "turns": cfg.max_turns, "usage": usage}


def _run_tool(ctx: Context, by_name: dict[str, Tool], block: dict) -> dict:
    name, args, use_id = block["name"], block.get("input") or {}, block["id"]
    tool = by_name.get(name)
    if tool is None:
        return {"type": "tool_result", "tool_use_id": use_id, "content": f"unknown tool {name}", "is_error": True}
    if tool.requires_approval:
        try:
            ctx.approval(f"{name}:{use_id}", {"tool": name, "input": args})
        except ApprovalRejected as rejected:
            note = rejected.decision.get("note") or "no reason given"
            return {"type": "tool_result", "tool_use_id": use_id,
                    "content": f"A person declined this call: {note}", "is_error": True}

    def invoke(**kw: Any) -> dict:
        try:
            return {"ok": True, "value": tool.fn(**kw)}
        except FatalError as exc:
            return {"ok": False, "value": str(exc)}

    from ..engine import StepFailed  # local import keeps the public surface small
    try:
        out = ctx.step(f"tool:{name}:{use_id}", invoke, retry=tool.retry, pass_key=tool.side_effect, **args)
    except StepFailed as failed:
        out = {"ok": False, "value": failed.error}
    content = out["value"] if isinstance(out["value"], str) else _json(out["value"])
    return {"type": "tool_result", "tool_use_id": use_id, "content": content, "is_error": not out["ok"]}


def _json(value: Any) -> str:
    import json
    return json.dumps(value)
