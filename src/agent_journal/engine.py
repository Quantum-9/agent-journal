"""The durable execution engine.

A workflow is ordinary Python. Every call that talks to the outside world (a
model, a tool, an API) goes through ``ctx.step``. The engine records each
step's result in SQLite before moving on, so when a run is resumed after a
crash, a deploy or a human approval, finished steps return their recorded
result instead of running again. The workflow function simply re-executes
from the top and fast-forwards through its own history.

Guarantees, stated plainly:

* A step that finished is never run again for that run.
* A step that was running when the process died runs again on resume
  (at-least-once). Pass ``pass_key=True`` and hand the key to the external
  API so a repeated call is recognised and not applied twice.
* If the workflow takes a different path on replay (a step's name or inputs
  differ from the journal), the run stops with NonDeterminismError rather
  than mixing results from two different executions.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import socket
import time
import uuid as uuidlib
from dataclasses import dataclass
from typing import Any, Callable

from .retry import NO_RETRY, RetryPolicy
from .store import TERMINAL, RunRow, Store


# -- errors ----------------------------------------------------------------
class JournalError(Exception):
    pass


class NonDeterminismError(JournalError):
    """The workflow no longer matches its own journal."""


class RunLocked(JournalError):
    """Another worker holds this run's lease."""


class LeaseLost(JournalError):
    """This worker's lease expired and someone else may now own the run."""


class VersionMismatch(JournalError):
    """The run was started by a different version of the workflow code."""


class StepFailed(JournalError):
    """A step failed for good: a fatal error, or every retry used up."""

    def __init__(self, name: str, error: str):
        super().__init__(f"step {name!r} failed: {error}")
        self.step_name = name
        self.error = error


class ApprovalRejected(JournalError):
    def __init__(self, gate: str, decision: dict):
        super().__init__(f"approval {gate!r} was rejected" + (f": {decision['note']}" if decision.get("note") else ""))
        self.gate = gate
        self.decision = decision


class _Suspend(BaseException):
    """Unwinds the workflow when it has to wait. BaseException so `except Exception` can't swallow it."""

    def __init__(self, gate: str):
        self.gate = gate


class _Cancelled(BaseException):
    pass


# -- helpers ---------------------------------------------------------------
def _canon(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if hasattr(value, "model_dump"):  # pydantic models, including Anthropic SDK objects
        return value.model_dump(mode="json")
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    if isinstance(value, bytes):
        return value.hex()
    raise TypeError(f"{type(value).__name__} is not JSON-serialisable; journaled values must be plain data")


def to_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_canon)


def fingerprint(name: str, args: tuple, kwargs: dict) -> str:
    return hashlib.sha256(to_json([name, list(args), kwargs]).encode()).hexdigest()


def _plain(value: Any) -> Any:
    """Round-trip through JSON so a fresh run and a replay see the same value."""
    return json.loads(to_json(value))


@dataclass
class RunResult:
    id: str
    status: str
    result: Any = None
    error: str | None = None
    waiting_on: str | None = None

    @classmethod
    def from_row(cls, row: RunRow) -> "RunResult":
        return cls(row.id, row.status, row.result, row.error, row.waiting_on)


@dataclass
class _Workflow:
    name: str
    version: str
    fn: Callable[..., Any]


# -- the context a workflow receives ----------------------------------------
class Context:
    def __init__(self, journal: "Journal", run: RunRow):
        self._j = journal
        self.run_id = run.id
        self.input = run.input
        self._seq = 0
        self.replayed = 0  # steps answered from the journal in this execution
        self.executed = 0  # steps actually run in this execution

    @property
    def replaying(self) -> bool:
        """True while the next step is already in the journal."""
        return self._j.store.get_step(self.run_id, self._seq + 1) is not None

    def _next(self) -> int:
        self._j._checkpoint(self.run_id)
        self._seq += 1
        return self._seq

    def idempotency_key(self, seq: int) -> str:
        return hashlib.sha256(f"{self.run_id}:{seq}".encode()).hexdigest()[:32]

    def step(self, name: str, fn: Callable[..., Any], *args: Any, retry: RetryPolicy | None = None,
             pass_key: bool = False, **kwargs: Any) -> Any:
        """Run fn(*args, **kwargs) once for this run and journal its result."""
        store = self._j.store
        seq = self._next()
        fp = fingerprint(name, args, kwargs)
        row = store.get_step(self.run_id, seq)
        if row is not None and row.status in ("completed", "failed"):
            if row.kind != "step" or row.name != name or row.fingerprint != fp:
                raise NonDeterminismError(
                    f"step {seq} was {row.kind} {row.name!r} in the journal but the workflow now calls "
                    f"step {name!r}" + (" with different inputs" if row.name == name else "")
                )
            self.replayed += 1
            if row.status == "failed":
                raise StepFailed(name, row.error or "unknown error")
            return row.result
        if row is not None and (row.name != name or row.fingerprint != fp):
            raise NonDeterminismError(f"step {seq} was {row.name!r} when it was interrupted, now {name!r}")

        store.begin_step(self.run_id, seq, name, "step", fp)
        policy = retry or self._j.default_retry
        if pass_key:
            kwargs = {**kwargs, "idempotency_key": self.idempotency_key(seq)}
        attempt = row.attempts if row is not None else 0  # count attempts lost to a crash
        failures = 0
        while True:
            attempt += 1
            failures_left = policy.max_attempts - failures
            store.begin_attempt(self.run_id, seq, attempt)
            try:
                value = _plain(fn(*args, **kwargs))
            except (_Suspend, _Cancelled):
                raise
            except Exception as exc:
                failures += 1
                error = f"{type(exc).__name__}: {exc}"[:2000]
                if policy.is_retryable(exc) and failures_left > 1:
                    wait = policy.delay(failures, self._j.rng)
                    store.attempt_failed(self.run_id, seq, attempt, error, wait)
                    self._j.sleep(wait)
                    continue
                store.attempt_failed(self.run_id, seq, attempt, error, None)
                store.finish_step(self.run_id, seq, error=error)
                self.executed += 1
                raise StepFailed(name, error) from exc
            store.finish_step(self.run_id, seq, result=value)
            self.executed += 1
            return value

    def approval(self, name: str, request: Any = None) -> dict:
        """Pause the run until a person approves or rejects `name`.

        Returns the decision ({"approved": True, "by": ..., "note": ...}) once
        approved; raises ApprovalRejected if rejected.
        """
        store = self._j.store
        seq = self._next()
        request = _plain(request)
        fp = fingerprint(name, (request,), {})
        row = store.get_step(self.run_id, seq)
        if row is None:
            store.begin_step(self.run_id, seq, name, "approval", fp)
            store.set_step_status(self.run_id, seq, "waiting", {"request": request})
            raise _Suspend(name)
        if row.kind != "approval" or row.name != name or row.fingerprint != fp:
            raise NonDeterminismError(f"step {seq} was {row.kind} {row.name!r} in the journal, now approval {name!r}")
        if row.status == "waiting":
            raise _Suspend(name)
        self.replayed += 1
        decision = row.result or {}
        if not decision.get("approved"):
            raise ApprovalRejected(name, decision)
        return decision

    def now(self) -> float:
        """Wall-clock time, journaled so replays see the same value."""
        return self.step("now", self._j.clock, retry=NO_RETRY)

    def uuid(self) -> str:
        """A random id, journaled so replays see the same value."""
        return self.step("uuid", lambda: uuidlib.uuid4().hex, retry=NO_RETRY)


# -- the journal: registry + runner ---------------------------------------------
class Journal:
    def __init__(self, path: str, *, owner: str | None = None, lease_seconds: float = 300.0,
                 default_retry: RetryPolicy | None = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.time, rng: random.Random | None = None):
        self.store = Store(path, clock=clock)
        self.owner = owner or f"{socket.gethostname()}:{os.getpid()}:{uuidlib.uuid4().hex[:6]}"
        self.lease_seconds = lease_seconds
        self.default_retry = default_retry or RetryPolicy()
        self.sleep = sleep
        self.clock = clock
        self.rng = rng
        self._workflows: dict[str, _Workflow] = {}

    # registration
    def workflow(self, name: str | None = None, version: str = "1"):
        def register(fn):
            wf = _Workflow(name or fn.__name__, version, fn)
            if wf.name in self._workflows:
                raise JournalError(f"workflow {wf.name!r} is already registered")
            self._workflows[wf.name] = wf
            fn.workflow_name = wf.name
            return fn
        return register

    def _lookup(self, name: str) -> _Workflow:
        try:
            return self._workflows[name]
        except KeyError:
            raise JournalError(f"no workflow named {name!r} is registered in this process") from None

    # running
    def submit(self, workflow: str | Callable, *, run_id: str | None = None, **input: Any) -> str:
        """Create a run without executing it."""
        wf = self._lookup(workflow if isinstance(workflow, str) else workflow.workflow_name)
        run_id = run_id or uuidlib.uuid4().hex[:12]
        self.store.create_run(run_id, wf.name, wf.version, _plain(input))
        return run_id

    def start(self, workflow: str | Callable, *, run_id: str | None = None, **input: Any) -> RunResult:
        """Create a run and drive it until it completes, fails or has to wait."""
        return self.resume(self.submit(workflow, run_id=run_id, **input))

    def resume(self, run_id: str, *, allow_version_change: bool = False) -> RunResult:
        run = self._require(run_id)
        if run.status in TERMINAL:
            return RunResult.from_row(run)
        if not self.store.acquire(run_id, self.owner, self.lease_seconds):
            raise RunLocked(f"run {run_id} is being driven by {run.owner}")
        try:
            run = self._require(run_id)
            wf = self._lookup(run.workflow)
            if wf.version != run.version and not allow_version_change:
                raise VersionMismatch(
                    f"run {run_id} was started with {run.workflow} v{run.version}, this process has v{wf.version}"
                )
            self.store.set_status(run_id, "running")
            ctx = Context(self, run)
            try:
                result = wf.fn(ctx, **run.input)
                result = _plain(result)
            except _Suspend as s:
                self.store.set_status(run_id, "waiting", waiting_on=s.gate)
            except _Cancelled:
                pass  # status already says cancelled
            except LeaseLost:
                raise
            except Exception as exc:
                self.store.set_status(run_id, "failed", error=f"{type(exc).__name__}: {exc}"[:2000])
            else:
                self.store.set_status(run_id, "completed", result=result)
            self.store.add_event(run_id, None, "execution_summary",
                                 {"replayed": ctx.replayed, "executed": ctx.executed, "owner": self.owner})
            return RunResult.from_row(self._require(run_id))
        finally:
            self.store.release(run_id, self.owner)

    def _checkpoint(self, run_id: str) -> None:
        """Called at every step boundary: keep the lease and notice cancellation."""
        run = self._require(run_id)
        if run.status == "cancelled":
            raise _Cancelled()
        if not self.store.renew(run_id, self.owner, self.lease_seconds):
            raise LeaseLost(f"lost the lease on run {run_id}")

    def recover(self) -> list[RunResult]:
        """Resume every run whose worker stopped renewing its lease (crashed or killed)."""
        out = []
        for run in self.store.expired_runs():
            if run.workflow not in self._workflows:
                continue
            try:
                out.append(self.resume(run.id))
            except RunLocked:
                continue
        return out

    # people in the loop
    def decide(self, run_id: str, gate: str, approved: bool, *, by: str | None = None,
               note: str | None = None, resume: bool = True) -> RunResult:
        run = self._require(run_id)
        step = self.store.find_step(run_id, gate, "approval")
        if step is None or step.status != "waiting":
            raise JournalError(f"run {run_id} is not waiting on approval {gate!r}")
        decision = {"approved": approved, "by": by, "note": note,
                    "request": (step.result or {}).get("request"), "at": self.clock()}
        self.store.set_step_status(run_id, step.seq, "completed", decision)
        if resume and run.workflow in self._workflows:
            return self.resume(run_id)
        return RunResult.from_row(self._require(run_id))

    def approve(self, run_id: str, gate: str, **kw) -> RunResult:
        return self.decide(run_id, gate, True, **kw)

    def reject(self, run_id: str, gate: str, **kw) -> RunResult:
        return self.decide(run_id, gate, False, **kw)

    def cancel(self, run_id: str) -> RunResult:
        run = self._require(run_id)
        if run.status not in TERMINAL:
            self.store.set_status(run_id, "cancelled")
        return RunResult.from_row(self._require(run_id))

    # reading
    def get(self, run_id: str) -> RunResult:
        return RunResult.from_row(self._require(run_id))

    def _require(self, run_id: str) -> RunRow:
        run = self.store.get_run(run_id)
        if run is None:
            raise JournalError(f"no run with id {run_id!r}")
        return run
