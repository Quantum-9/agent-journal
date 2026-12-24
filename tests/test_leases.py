"""Leases under pressure: long steps, a stalled worker taken over, and databases from 0.1.0."""
import sqlite3
import threading
import time

import pytest

from agent_journal import Journal, LeaseLost, RunLocked


def test_heartbeat_keeps_the_lease_through_a_long_step(db):
    j1 = Journal(db, owner="w1", lease_seconds=0.3, sleep=lambda s: None)
    j2 = Journal(db, owner="w2", lease_seconds=0.3, sleep=lambda s: None)
    started = threading.Event()

    def slow():
        started.set()
        time.sleep(1.2)  # four times the lease
        return "done"

    for j in (j1, j2):
        @j.workflow(name="flow")
        def flow(ctx):
            return ctx.step("slow", slow)

    run_id = j1.submit("flow")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", j1.resume(run_id)))
    t.start()
    assert started.wait(5)
    time.sleep(0.7)  # well past the lease: without a heartbeat, w2 could take over now
    with pytest.raises(RunLocked):
        j2.resume(run_id)
    t.join(5)
    assert out["r"].status == "completed" and out["r"].result == "done"


def test_a_stalled_worker_is_fenced_out_after_takeover(db):
    # w1 has no heartbeat, as if its process froze. Its lease expires, w2 takes the run over
    # and finishes it. When w1 wakes up, its late result must not overwrite w2's.
    w1 = Journal(db, owner="w1", lease_seconds=0.2, sleep=lambda s: None, heartbeat=False)
    w2 = Journal(db, owner="w2", lease_seconds=5, sleep=lambda s: None)
    entered, wake = threading.Event(), threading.Event()
    calls = []

    def charge(who):
        calls.append(who)
        if who == "w1":
            entered.set()
            wake.wait(5)
        return f"charged by {who}"

    @w1.workflow(name="pay")
    def pay1(ctx):
        return ctx.step("charge", lambda: charge("w1"))

    @w2.workflow(name="pay")
    def pay2(ctx):
        return ctx.step("charge", lambda: charge("w2"))

    run_id = w1.submit("pay")
    errors = []

    def drive_w1():
        try:
            w1.resume(run_id)
        except LeaseLost as exc:
            errors.append(exc)

    t = threading.Thread(target=drive_w1)
    t.start()
    assert entered.wait(5)
    time.sleep(0.3)  # w1's lease is now expired
    r2 = w2.resume(run_id)
    assert r2.status == "completed" and r2.result == "charged by w2"

    wake.set()
    t.join(5)
    assert len(errors) == 1  # w1's write was refused
    final = w2.get(run_id)
    assert final.status == "completed" and final.result == "charged by w2"
    step = w2.store.steps(run_id)[0]
    assert step.result == "charged by w2"
    # The step's code did run twice (at-least-once); only the journal is protected.
    assert calls == ["w1", "w2"]


def test_each_acquire_bumps_the_lease_epoch(db):
    j = Journal(db, owner="w", lease_seconds=5, sleep=lambda s: None)

    @j.workflow()
    def flow(ctx):
        ctx.approval("wait")

    run_id = j.submit(flow)
    e1 = j.store.acquire(run_id, "w", 5)
    e2 = j.store.acquire(run_id, "w", 5)
    assert e2 == e1 + 1
    assert j.store.acquire(run_id, "someone-else", 5) is None  # still leased to w


def test_opens_a_database_made_before_lease_epochs(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE runs (id TEXT PRIMARY KEY, workflow TEXT NOT NULL, version TEXT NOT NULL,
            status TEXT NOT NULL, input TEXT NOT NULL, result TEXT, error TEXT, waiting_on TEXT,
            owner TEXT, lease_until REAL NOT NULL DEFAULT 0, created_at REAL NOT NULL, updated_at REAL NOT NULL);
        INSERT INTO runs VALUES ('r1', 'flow', '1', 'pending', '{}', NULL, NULL, NULL, NULL, 0, 0, 0);
    """)
    conn.commit()
    conn.close()
    j = Journal(str(path), sleep=lambda s: None)

    @j.workflow()
    def flow(ctx):
        return ctx.step("one", lambda: 1)

    assert j.resume("r1").result == 1
