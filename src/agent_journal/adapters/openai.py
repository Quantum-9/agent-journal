"""An OpenAI tool-calling agent loop where every model call and tool call is a journaled step.

Same guarantees as the Claude adapter: if the process dies on turn 7, resuming
the run replays turns 1 to 6 from the journal, so no tokens are spent again and
no finished tool runs twice. Tools marked ``requires_approval`` pause the run
until a person approves that exact call.

It uses the Responses API and chains turns with previous_response_id. The id of
each response is stored in the journal, so a resumed run continues the same
server-side conversation. That relies on OpenAI keeping responses (store=True,
the API default); runs resumed after OpenAI has dropped a response will fail.

Needs the optional dependency (pip install "agent-journal[openai]") and
OPENAI_API_KEY.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from ..engine import Context
from ..retry import FatalError, RetryPolicy
from .claude import Tool, _run_tool

__all__ = ["OpenAIConfig", "Tool", "run_agent"]

# Errors that will not go away on a retry.
_FATAL_ERRORS = {"BadRequestError", "AuthenticationError", "PermissionDeniedError", "NotFoundError",
                 "UnprocessableEntityError"}


@dataclass
class OpenAIConfig:
    model: str
    instructions: str = "You are a careful assistant. Use the tools when they help."
    max_output_tokens: int = 16000
    max_turns: int = 20
    reasoning_effort: str | None = "low"
    model_retry: RetryPolicy = field(default_factory=lambda: RetryPolicy(max_attempts=4, initial_delay=2.0))


def _default_client():
    try:
        import openai
    except ImportError as exc:  # pragma: no cover - depends on install
        raise FatalError('the OpenAI adapter needs: pip install "agent-journal[openai]"') from exc
    return openai.OpenAI()


def _dump(response: Any) -> dict:
    return response.model_dump(mode="json") if hasattr(response, "model_dump") else dict(response)


def _schema(tool: Tool) -> dict:
    return {"type": "function", "name": tool.name, "description": tool.description,
            "parameters": tool.input_schema, "strict": False}


def _text(output: list) -> str:
    return "".join(c.get("text", "") for item in output if item.get("type") == "message"
                   for c in item.get("content") or [] if c.get("type") == "output_text")


def run_agent(ctx: Context, prompt: str, tools: list[Tool], config: OpenAIConfig,
              client_factory: Callable[[], Any] = _default_client) -> dict:
    """Drive the agent loop inside a workflow. Returns the final text and usage totals."""
    cfg = config
    by_name = {t.name: t for t in tools}
    client_box: list[Any] = []

    def call_model(**request: Any) -> dict:
        if not client_box:
            client_box.append(client_factory())
        try:
            return _dump(client_box[0].responses.create(**request))
        except Exception as exc:
            if type(exc).__name__ in _FATAL_ERRORS or "insufficient_quota" in str(exc):
                raise FatalError(f"{type(exc).__name__}: {exc}"[:500]) from exc
            raise

    usage = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
    input_items: list[dict] = [{"role": "user", "content": prompt}]
    previous: str | None = None
    for turn in range(1, cfg.max_turns + 1):
        request: dict[str, Any] = {"model": cfg.model, "instructions": cfg.instructions, "input": input_items,
                                   "tools": [_schema(t) for t in tools], "max_output_tokens": cfg.max_output_tokens}
        if previous:
            request["previous_response_id"] = previous
        if cfg.reasoning_effort:
            request["reasoning"] = {"effort": cfg.reasoning_effort}
        response = ctx.step(f"model:turn-{turn}", call_model, retry=cfg.model_retry, **request)

        u = response.get("usage") or {}
        usage["input_tokens"] += u.get("input_tokens") or 0
        usage["output_tokens"] += u.get("output_tokens") or 0
        usage["cached_input_tokens"] += (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
        previous = response["id"]
        output = response.get("output") or []

        if any(c.get("type") == "refusal" for item in output if item.get("type") == "message"
               for c in item.get("content") or []):
            return {"stop": "refused", "text": "", "turns": turn, "usage": usage}
        calls = [item for item in output if item.get("type") == "function_call"]
        if not calls:
            stop = "max_tokens" if response.get("status") == "incomplete" else "end_turn"
            return {"stop": stop, "text": _text(output), "turns": turn, "usage": usage}

        input_items = []
        for call in calls:
            try:
                args = json.loads(call.get("arguments") or "{}")
            except json.JSONDecodeError:
                input_items.append({"type": "function_call_output", "call_id": call["call_id"],
                                    "output": "ERROR: tool arguments were not valid JSON"})
                continue
            result = _run_tool(ctx, by_name, {"name": call["name"], "input": args, "id": call["call_id"]})
            content = result["content"]
            input_items.append({"type": "function_call_output", "call_id": call["call_id"],
                                "output": f"ERROR: {content}" if result.get("is_error") else content})
    return {"stop": "max_turns", "text": "", "turns": cfg.max_turns, "usage": usage}
