# agent-journal

Durable, replayable execution for AI agent workflows, in plain Python with SQLite.

Agent runs are long, expensive and full of side effects. A worker that dies on turn 7 of a 10-turn run usually starts over: it pays for turns 1 to 6 again and may send the same email twice. With agent-journal, every model call and tool call is a journaled **step**. When a run resumes after a crash, a deploy or a human approval, finished steps return their recorded result instantly and the run carries on from where it stopped.

```python
from agent_journal import Journal, RetryPolicy

journal = Journal("runs.db")

@journal.workflow()
def research(ctx, topic):
    plan = ctx.step("plan", call_model, f"Plan research on {topic}")
    notes = [ctx.step(f"search:{q}", web_search, q, retry=RetryPolicy(max_attempts=5)) for q in plan["queries"]]
    draft = ctx.step("draft", call_model, f"Write a brief from {notes}")
    ctx.approval("publish", {"draft": draft})          # the run pauses here until a person decides
    return ctx.step("publish", publish, draft, pass_key=True)   # publish() receives a stable idempotency_key

run = journal.start(research, topic="durable agents")    # runs until done, failed, or waiting
journal.approve(run.id, "publish", by="reviewer")          # resumes; earlier steps are not re-run
```

## What it does

- **Crash-safe steps.** Each step's result is committed to SQLite before the workflow moves on. A resumed run fast-forwards through its own history, so finished model calls and tool calls are never repeated.
- **Retries with backoff.** Per-step `RetryPolicy` (exponential backoff, full jitter, fatal vs retryable errors). Every attempt, failure and wait is recorded.
- **Human approval gates.** `ctx.approval(name, request)` pauses the run, with nothing held in memory. Approve or reject later from Python or the CLI, from any process.
- **Idempotency keys.** `pass_key=True` gives the step a key that stays the same across retries and resumes, so the external API can drop duplicates.
- **Determinism checks.** If the code changes so that a resumed run would call a different step, or the same step with different inputs, the run stops with `NonDeterminismError` instead of mixing results from two executions. Workflows also carry a version, and a run won't resume on different code unless you allow it.
- **Leases.** Several worker processes can share one database. A run can be driven by only one worker at a time, and `recover()` picks up runs whose worker died.
- **Claude adapter.** `run_agent()` is a full tool-use loop where each turn and each tool call is a step, tools can require approval, and thinking blocks are passed back unchanged.
- **CLI.** List runs, inspect a run's steps and every attempt, approve or reject gates, resume, recover and cancel.

## Guarantees, stated plainly

| Situation | What happens |
|---|---|
| Step finished, then the process died | The step is never run again for that run |
| Process died *during* a step | That step runs again on resume (at-least-once). Use `pass_key=True` for side effects |
| Step failed for good (fatal error or retries used up) | `StepFailed` is raised inside the workflow, which can catch it and compensate. Replay raises it again |
| Code changed under a paused run | `NonDeterminismError` or `VersionMismatch`, never silent mixing |
| Two workers try to drive one run | The second gets `RunLocked` |

A worker renews its lease at every step boundary, so a single step must finish within `lease_seconds` (default 5 minutes). Steps run one at a time within a run, and many runs can run in parallel.

## Try it (no API key needed)

```bash
pip install -e ".[dev]"
python examples/demo.py
```

The demo runs a research agent with a scripted model. It kills the worker during the second search, recovers the run in a fresh process, stops at the approval gate before the email is sent, then approves it:

```
1. Starting the run; the worker is killed during the second search.
   worker exited with code 137 after 2 model calls
2. A fresh process recovers the run.
   status waiting, waiting on 'send_email:tu_3'; 1 new model call (turns 1 and 2 were replayed from the journal)
3. A person approves the email.
   status completed: Done: the brief is researched and emailed to the team.
   model calls in total: 4 for 4 turns

  # KIND      NAME                         STATUS     TRIES      TIME
  1 step      model:turn-1                 completed      1      0 ms
  2 step      tool:search:tu_1             completed      1      0 ms
  3 step      model:turn-2                 completed      1      0 ms
  4 step      tool:search:tu_2             completed      2    687 ms
  5 step      model:turn-3                 completed      1      1 ms
  6 approval  send_email:tu_3              completed      0     17 ms
  7 step      tool:send_email:tu_3         completed      1      0 ms
  8 step      model:turn-4                 completed      1      0 ms
```

Step 4 shows two tries: the one cut short by the crash, and the rerun.

## With Claude

```bash
pip install -e ".[claude]"
ant auth login        # or set ANTHROPIC_API_KEY
python examples/claude_agent.py start "Summarise README.md and save a note"
agent-journal --app examples/claude_agent.py:journal runs
agent-journal --app examples/claude_agent.py:journal approve <run-id> <gate> --by you
```

The adapter uses `claude-opus-5-5` with adaptive thinking, effort control, prompt caching and server-side refusal fallbacks. Its tests drive it with a scripted client, so CI needs no key. It has not yet been run against the live API in CI.

## CLI

```
agent-journal --db runs.db runs [--status waiting]
agent-journal --db runs.db show RUN [--events]
agent-journal --app app.py:journal approve RUN GATE [--by NAME] [--note TEXT]
agent-journal --app app.py:journal reject  RUN GATE [--note TEXT]
agent-journal --app app.py:journal resume  RUN
agent-journal --app app.py:journal recover
agent-journal --db runs.db cancel RUN
```

Without `--app`, `approve` records the decision and a worker picks the run up later. Add `--json` to any command for machine-readable output.

## Overhead

`python benchmarks/overhead.py` in a small cloud Linux container, 200 no-op steps per run:

| | per step |
|---|---|
| new step (journaled and committed) | 0.20 ms |
| replayed step | 0.05 ms |

Against model calls that take seconds, the cost is noise.

## Design

- `store.py`: SQLite schema with runs, steps and an append-only event log. WAL mode lets readers watch while workers write. `BEGIN IMMEDIATE` transactions and leases keep runs single-writer.
- `engine.py`: the replay engine. A step is identified by its position in the run plus a SHA-256 fingerprint of its name and inputs. An attempt is recorded *before* the step's code runs, so a crash leaves evidence.
- `adapters/claude.py`: the agent loop. Each model turn is a step whose inputs include the whole message history, so any change in history is caught by the determinism check.
- `testing.py`: `ScriptedClient` for testing agents without a model, and `crash_if` for simulating a killed worker.

## Tests

```bash
pytest -q    # 31 tests
```

These include a real crash test: a child process is killed with `os._exit` in the middle of a step, and a second process recovers the run. The test then checks exactly which side effects ran once and which ran twice.

## License

MIT
