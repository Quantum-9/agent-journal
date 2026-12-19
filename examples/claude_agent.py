"""A real Claude agent whose every model and tool call is journaled.

    pip install -e ".[claude]"
    ant auth login            # or set ANTHROPIC_API_KEY
    python examples/claude_agent.py start "What changed in Python 3.13's GIL story?"
    python examples/claude_agent.py resume <run-id>      # after a crash or Ctrl-C
    agent-journal --db claude-runs.db show <run-id> --events

The note-saving tool needs your approval before it writes anything:
    agent-journal --app examples/claude_agent.py:journal approve <run-id> <gate>
"""
from __future__ import annotations

import sys
from pathlib import Path

from agent_journal import Journal
from agent_journal.adapters.claude import AgentConfig, Tool, run_agent

journal = Journal("claude-runs.db")
NOTES = Path("notes")


def read_file(path: str) -> str:
    return Path(path).read_text()[:20000]


def save_note(title: str, body: str, idempotency_key: str) -> str:
    NOTES.mkdir(exist_ok=True)
    target = NOTES / f"{idempotency_key[:8]}-{title[:40].replace('/', '-')}.md"
    target.write_text(body)  # same key, same file: a replay overwrites rather than duplicates
    return f"saved {target}"


TOOLS = [
    Tool("read_file", "Read a local text file", {
        "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}, read_file),
    Tool("save_note", "Save a markdown note for the user", {
        "type": "object", "properties": {"title": {"type": "string"}, "body": {"type": "string"}},
        "required": ["title", "body"]}, save_note, requires_approval=True, side_effect=True),
]


@journal.workflow()
def assistant(ctx, question: str):
    return run_agent(ctx, question, TOOLS, AgentConfig(
        system="Answer carefully. When the answer is worth keeping, save it as a note.",
        effort="medium",
    ))


if __name__ == "__main__":
    cmd, arg = sys.argv[1], sys.argv[2]
    result = journal.start(assistant, question=arg) if cmd == "start" else journal.resume(arg)
    print(result)
