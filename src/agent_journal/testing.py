"""Test helpers: a scripted stand-in for the Anthropic client, and a crash switch."""
from __future__ import annotations

import copy
import os
from typing import Any


class _Response(dict):
    def model_dump(self, mode: str = "json") -> dict:
        return dict(self)


def text_response(text: str, *, input_tokens: int = 100, output_tokens: int = 20) -> dict:
    return {"type": "message", "role": "assistant", "stop_reason": "end_turn",
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}}


def tool_response(name: str, input: dict, use_id: str, *, text: str = "",
                  input_tokens: int = 100, output_tokens: int = 20) -> dict:
    content: list[dict] = [{"type": "text", "text": text}] if text else []
    content.append({"type": "tool_use", "id": use_id, "name": name, "input": input})
    return {"type": "message", "role": "assistant", "stop_reason": "tool_use", "content": content,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}}


class ScriptedClient:
    """Answers messages.create with a scripted response chosen by turn number.

    The turn is the number of assistant messages already in the request, so a
    fresh process resuming a run gets the right answer for the turn it is on.
    Records every request in .calls so a test can assert how many model calls
    really happened (a replayed turn makes none).
    """

    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.messages = self
        self.beta = self

    def create(self, **request: Any) -> _Response:
        self.calls.append(copy.deepcopy(request))  # the caller keeps mutating its messages list
        turn = sum(1 for m in request.get("messages", []) if m.get("role") == "assistant")
        if turn >= len(self.responses):
            raise RuntimeError(f"ScriptedClient has no response for turn {turn + 1}")
        return _Response(self.responses[turn])


def crash_if(env_var: str, value: str) -> None:
    """Kill the process on the spot (no cleanup, like a power cut) when env_var == value."""
    if os.environ.get(env_var) == value:
        os._exit(137)
