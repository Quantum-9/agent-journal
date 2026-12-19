"""Kill a worker process mid-step and check that a second process finishes the run."""
import json
import os
import subprocess
import sys
import textwrap
import time

SCRIPT = textwrap.dedent('''
    import sys
    from pathlib import Path
    from agent_journal import Journal
    from agent_journal.testing import crash_if

    db, log = sys.argv[1], Path(sys.argv[2])
    journal = Journal(db, lease_seconds=0.5)

    def work(i):
        with log.open("a") as f:
            f.write(f"{i}\\n")
        crash_if("CRASH_AT", str(i))   # dies after the side effect, before the result is saved
        return i * i

    @journal.workflow()
    def squares(ctx, n):
        return sum(ctx.step(f"square-{i}", work, i) for i in range(1, n + 1))

    if sys.argv[3] == "start":
        print(journal.start(squares, run_id="run-1", n=5).status)
    else:
        print(json.dumps([r.__dict__ for r in journal.recover()]))
''').replace("import sys\n", "import json, sys\n", 1)


def run(tmp_path, *args, env=None):
    script = tmp_path / "flow.py"
    script.write_text(SCRIPT)
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    full_env = {**os.environ, "PYTHONPATH": src, **(env or {})}
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True,
                          env=full_env, timeout=60)


def test_crashed_run_is_recovered_by_another_process(tmp_path):
    db, log = str(tmp_path / "runs.db"), tmp_path / "side-effects.log"

    first = run(tmp_path, db, str(log), "start", env={"CRASH_AT": "3"})
    assert first.returncode == 137, first.stderr
    assert log.read_text().split() == ["1", "2", "3"]

    time.sleep(0.6)  # let the dead worker's lease expire
    second = run(tmp_path, db, str(log), "recover")
    assert second.returncode == 0, second.stderr
    [result] = json.loads(second.stdout)
    assert result["status"] == "completed"
    assert result["result"] == 1 + 4 + 9 + 16 + 25

    # Steps 1 and 2 ran once. Step 3 ran twice: the attempt that crashed
    # before its result was saved, then the retry (at-least-once).
    assert log.read_text().split() == ["1", "2", "3", "3", "4", "5"]

    from agent_journal import Journal
    j = Journal(db)
    step3 = [s for s in j.store.steps("run-1") if s.name == "square-3"][0]
    assert step3.attempts == 2
    started = [e for e in j.store.events("run-1") if e["seq"] == 3 and e["kind"] == "attempt_started"]
    assert len(started) == 2


def test_recover_ignores_live_leases(tmp_path):
    from agent_journal import Journal
    db = str(tmp_path / "runs.db")
    j = Journal(db, lease_seconds=60)

    @j.workflow()
    def flow(ctx):
        ctx.approval("hold")

    run_id = j.submit(flow)
    j.store.acquire(run_id, "someone-else", 60)
    j.store.set_status(run_id, "running")
    assert j.recover() == []
