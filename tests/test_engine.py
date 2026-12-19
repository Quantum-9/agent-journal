import threading

import pytest

from agent_journal import (
    ApprovalRejected,
    FatalError,
    Journal,
    JournalError,
    NonDeterminismError,
    RetryPolicy,
    RunLocked,
    StepFailed,
    VersionMismatch,
)


def test_completed_steps_are_not_run_again(make_journal):
    j = make_journal()
    calls = []

    def fetch(x):
        calls.append(x)
        return x * 2

    @j.workflow()
    def double_twice(ctx, n):
        a = ctx.step("first", fetch, n)
        b = ctx.step("second", fetch, a)
        return b

    r = j.start(double_twice, n=3)
    assert (r.status, r.result) == ("completed", 12)
    assert calls == [3, 6]
    # Resuming a finished run is a no-op.
    assert j.resume(r.id).result == 12
    assert calls == [3, 6]


def test_replay_after_failure_skips_finished_steps(make_journal):
    j = make_journal(default_retry=RetryPolicy(max_attempts=1))
    calls = []
    broken = {"on": True}

    def step_a():
        calls.append("a")
        return "A"

    def step_b():
        calls.append("b")
        if broken["on"]:
            raise RuntimeError("upstream down")
        return "B"

    @j.workflow()
    def flow(ctx):
        a = ctx.step("a", step_a)
        b = ctx.step("b", step_b)
        return a + b

    r = j.start(flow)
    assert r.status == "failed"
    assert "upstream down" in r.error
    # A failed step stays failed on replay: the journal is the truth.
    assert j.resume(r.id).status == "failed"
    assert calls == ["a", "b"]


def test_retries_with_backoff_then_succeeds(make_journal, sleeps):
    j = make_journal()
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("timeout")
        return "ok"

    @j.workflow()
    def flow(ctx):
        return ctx.step("flaky", flaky, retry=RetryPolicy(max_attempts=5, initial_delay=1, jitter=False))

    r = j.start(flow)
    assert r.result == "ok"
    assert len(attempts) == 3
    assert sleeps == [1, 2]
    step = j.store.steps(r.id)[0]
    assert step.attempts == 3
    kinds = [e["kind"] for e in j.store.events(r.id) if e["seq"] == 1]
    assert kinds.count("attempt_failed") == 2


def test_retries_exhausted_fails_the_run(make_journal, sleeps):
    j = make_journal()

    @j.workflow()
    def flow(ctx):
        return ctx.step("down", lambda: (_ for _ in ()).throw(ConnectionError("nope")),
                        retry=RetryPolicy(max_attempts=3, jitter=False))

    r = j.start(flow)
    assert r.status == "failed"
    assert "ConnectionError: nope" in r.error
    assert len(sleeps) == 2


def test_fatal_errors_are_not_retried(make_journal, sleeps):
    j = make_journal()
    tries = []

    def bad():
        tries.append(1)
        raise FatalError("invalid API key")

    @j.workflow()
    def flow(ctx):
        return ctx.step("bad", bad)

    r = j.start(flow)
    assert r.status == "failed" and len(tries) == 1 and sleeps == []


def test_workflow_can_catch_a_failed_step_and_compensate(make_journal):
    j = make_journal(default_retry=RetryPolicy(max_attempts=1))
    undone = []

    def charge():
        raise RuntimeError("card declined")

    @j.workflow()
    def flow(ctx):
        ctx.step("reserve", lambda: "seat-12")
        try:
            ctx.step("charge", charge)
        except StepFailed as failed:
            ctx.step("release", lambda: undone.append("seat-12") or "released")
            return {"ok": False, "why": failed.error}
        return {"ok": True}

    r = j.start(flow)
    assert r.status == "completed"
    assert r.result == {"ok": False, "why": "RuntimeError: card declined"}
    assert undone == ["seat-12"]


def test_changed_step_name_is_a_nondeterminism_error(db, sleeps):
    j1 = Journal(db, sleep=sleeps.append)

    @j1.workflow(name="flow")
    def flow(ctx):
        ctx.step("one", lambda: 1)
        ctx.approval("wait")
        return "v1"

    r = j1.start("flow")
    assert r.status == "waiting"

    j2 = Journal(db, sleep=sleeps.append)

    @j2.workflow(name="flow")
    def flow_edited(ctx):
        ctx.step("renamed", lambda: 1)  # someone edited the code while the run was paused
        ctx.approval("wait")
        return "v2"

    r = j2.approve(r.id, "wait")
    assert r.status == "failed"
    assert "NonDeterminismError" in r.error and "'one'" in r.error


def test_changed_inputs_are_detected(make_journal):
    j = make_journal()
    state = {"arg": 1, "pause": True}

    @j.workflow()
    def flow(ctx):
        ctx.step("lookup", lambda x: x, state["arg"])
        if state["pause"]:
            ctx.approval("go")
        return "done"

    r = j.start(flow)
    assert r.status == "waiting"
    state["arg"] = 2  # the code now passes different input to an already-journaled step
    r = j.approve(r.id, "go")
    assert r.status == "failed"
    assert "different inputs" in r.error


def test_approval_pauses_and_resumes(make_journal):
    j = make_journal()
    sent = []

    @j.workflow()
    def flow(ctx, to):
        draft = ctx.step("draft", lambda: f"Hi {to}")
        decision = ctx.approval("send-email", {"to": to, "draft": draft})
        ctx.step("send", lambda: sent.append(draft) or "sent")
        return {"by": decision["by"]}

    r = j.start(flow, to="sam")
    assert (r.status, r.waiting_on) == ("waiting", "send-email")
    assert sent == []
    r = j.approve(r.id, "send-email", by="reviewer", note="looks good")
    assert r.status == "completed" and r.result == {"by": "reviewer"}
    assert sent == ["Hi sam"]


def test_rejected_approval_raises_inside_workflow(make_journal):
    j = make_journal()

    @j.workflow()
    def flow(ctx):
        try:
            ctx.approval("deploy")
        except ApprovalRejected as no:
            return f"skipped: {no.decision['note']}"
        return "deployed"

    r = j.start(flow)
    r = j.reject(r.id, "deploy", by="reviewer", note="freeze week")
    assert r.result == "skipped: freeze week"


def test_approving_a_gate_that_is_not_waiting_is_an_error(make_journal):
    j = make_journal()

    @j.workflow()
    def flow(ctx):
        return ctx.step("x", lambda: 1)

    r = j.start(flow)
    with pytest.raises(JournalError):
        j.approve(r.id, "nope")


def test_idempotency_key_is_stable_across_retries(make_journal):
    j = make_journal()
    keys = []

    def pay(amount, idempotency_key):
        keys.append(idempotency_key)
        if len(keys) < 2:
            raise ConnectionError("reset")
        return {"paid": amount}

    @j.workflow()
    def flow(ctx):
        return ctx.step("pay", pay, 5, pass_key=True, retry=RetryPolicy(max_attempts=3, jitter=False))

    r = j.start(flow)
    assert r.result == {"paid": 5}
    assert len(keys) == 2 and keys[0] == keys[1] and len(keys[0]) == 32


def test_non_json_result_fails_with_a_clear_message(make_journal):
    j = make_journal()

    @j.workflow()
    def flow(ctx):
        return ctx.step("obj", lambda: object())

    r = j.start(flow)
    assert r.status == "failed" and "not JSON-serialisable" in r.error


def test_results_are_plain_json_on_first_run_and_replay(make_journal):
    j = make_journal()
    seen = []

    @j.workflow()
    def flow(ctx):
        v = ctx.step("tuple", lambda: (1, 2))
        seen.append(v)
        ctx.approval("wait")
        return v

    r = j.start(flow)
    j.approve(r.id, "wait")
    assert seen == [[1, 2], [1, 2]]  # a tuple comes back as a list both times


def test_now_and_uuid_are_stable_on_replay(make_journal):
    j = make_journal()
    seen = []

    @j.workflow()
    def flow(ctx):
        seen.append((ctx.now(), ctx.uuid()))
        ctx.approval("wait")
        return "ok"

    r = j.start(flow)
    j.approve(r.id, "wait")
    assert seen[0] == seen[1]


def test_lease_stops_two_workers_driving_one_run(db, sleeps):
    j1 = Journal(db, owner="worker-1", sleep=sleeps.append)
    j2 = Journal(db, owner="worker-2", sleep=sleeps.append)
    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        release.wait(5)
        return "done"

    for j in (j1, j2):
        @j.workflow(name="flow")
        def flow(ctx):
            return ctx.step("slow", slow)

    run_id = j1.submit("flow")
    t = threading.Thread(target=j1.resume, args=(run_id,))
    t.start()
    assert started.wait(5)
    with pytest.raises(RunLocked):
        j2.resume(run_id)
    release.set()
    t.join(5)
    assert j2.get(run_id).status == "completed"


def test_version_mismatch_blocks_resume(db, sleeps):
    j1 = Journal(db, sleep=sleeps.append)

    @j1.workflow(name="flow", version="1")
    def v1(ctx):
        ctx.approval("wait")
        return 1

    r = j1.start("flow")
    j2 = Journal(db, sleep=sleeps.append)

    @j2.workflow(name="flow", version="2")
    def v2(ctx):
        ctx.approval("wait")
        return 2

    j2.decide(r.id, "wait", True, resume=False)
    with pytest.raises(VersionMismatch):
        j2.resume(r.id)
    assert j2.resume(r.id, allow_version_change=True).result == 2


def test_cancel_stops_at_the_next_step(make_journal):
    j = make_journal()
    ran = []

    @j.workflow()
    def flow(ctx):
        ctx.step("one", lambda: ran.append(1) or 1)
        j.cancel(ctx.run_id)  # e.g. a person cancels from another process
        ctx.step("two", lambda: ran.append(2) or 2)
        return "finished"

    r = j.start(flow)
    assert r.status == "cancelled" and ran == [1]


def test_many_runs_in_parallel_threads(make_journal):
    j = make_journal()

    @j.workflow()
    def flow(ctx, n):
        total = 0
        for i in range(5):
            total += ctx.step(f"add-{i}", lambda x: x, n)
        return total

    results = {}

    def go(n):
        results[n] = j.start(flow, n=n).result

    threads = [threading.Thread(target=go, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert results == {n: n * 5 for n in range(8)}


def test_unknown_workflow_and_duplicate_registration(make_journal):
    j = make_journal()
    with pytest.raises(JournalError):
        j.start("missing")

    @j.workflow(name="dup")
    def a(ctx):
        return 1

    with pytest.raises(JournalError):
        @j.workflow(name="dup")
        def b(ctx):
            return 2


def test_retry_policy_delays():
    p = RetryPolicy(initial_delay=1, multiplier=2, max_delay=5, jitter=False)
    assert [p.delay(i) for i in range(1, 6)] == [1, 2, 4, 5, 5]
    jittered = RetryPolicy(initial_delay=1, max_delay=5)
    assert all(0 <= jittered.delay(3) <= 4 for _ in range(50))
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
