"""SQLite storage for runs, journaled steps and their attempt history.

One database file holds every run. WAL mode lets a reader (the CLI, a
dashboard) look at runs while a worker is writing, and lets several worker
processes share the file. Each run is protected by a lease so two workers can
never drive the same run at once.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            TEXT PRIMARY KEY,
    workflow      TEXT NOT NULL,
    version       TEXT NOT NULL,
    status        TEXT NOT NULL,
    input         TEXT NOT NULL,
    result        TEXT,
    error         TEXT,
    waiting_on    TEXT,
    owner         TEXT,
    lease_until   REAL NOT NULL DEFAULT 0,
    lease_epoch   INTEGER NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_status ON runs(status);

CREATE TABLE IF NOT EXISTS steps (
    run_id        TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    seq           INTEGER NOT NULL,
    name          TEXT NOT NULL,
    kind          TEXT NOT NULL,
    fingerprint   TEXT NOT NULL,
    status        TEXT NOT NULL,
    result        TEXT,
    error         TEXT,
    attempts      INTEGER NOT NULL DEFAULT 0,
    started_at    REAL NOT NULL,
    finished_at   REAL,
    PRIMARY KEY (run_id, seq)
);

CREATE TABLE IF NOT EXISTS events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    seq           INTEGER,
    kind          TEXT NOT NULL,
    detail        TEXT NOT NULL,
    at            REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id, id);
"""

TERMINAL = {"completed", "failed", "cancelled"}

Fence = tuple[str, int]  # (owner, lease epoch) of the worker making a write


class LeaseLost(Exception):
    """A write was refused because this worker no longer holds the run's lease.

    Every acquire bumps the run's lease epoch. A worker whose lease expired (it
    was paused, partitioned or too slow) and was taken over carries an old
    epoch, so its late writes are rejected instead of overwriting the new
    owner's results. This is the fencing-token pattern.
    """


@dataclass
class RunRow:
    id: str
    workflow: str
    version: str
    status: str
    input: Any
    result: Any
    error: str | None
    waiting_on: str | None
    owner: str | None
    lease_until: float
    created_at: float
    updated_at: float


@dataclass
class StepRow:
    run_id: str
    seq: int
    name: str
    kind: str
    fingerprint: str
    status: str
    result: Any
    error: str | None
    attempts: int
    started_at: float
    finished_at: float | None


def _loads(text: str | None) -> Any:
    return None if text is None else json.loads(text)


class Store:
    """A thin, thread-safe wrapper around one SQLite file."""

    def __init__(self, path: str, clock=time.time):
        self.path = path
        self.clock = clock
        self._local = threading.local()
        self._conn().executescript(SCHEMA)  # executescript manages its own transaction
        cols = {r[1] for r in self._conn().execute("PRAGMA table_info(runs)")}
        if "lease_epoch" not in cols:  # databases made by 0.1.0
            self._conn().execute("ALTER TABLE runs ADD COLUMN lease_epoch INTEGER NOT NULL DEFAULT 0")

    # -- connections -------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    @contextmanager
    def _tx(self, run_id: str | None = None, fence: Fence | None = None) -> Iterator[sqlite3.Connection]:
        db = self._conn()
        db.execute("BEGIN IMMEDIATE")
        try:
            if fence is not None:
                row = db.execute("SELECT owner, lease_epoch FROM runs WHERE id = ?", (run_id,)).fetchone()
                if row is None or (row[0], row[1]) != fence:
                    raise LeaseLost(f"run {run_id}: lease epoch {fence[1]} held by {fence[0]} is no longer current")
            yield db
        except BaseException:
            db.execute("ROLLBACK")
            raise
        else:
            db.execute("COMMIT")

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # -- runs --------------------------------------------------------------
    def create_run(self, run_id: str, workflow: str, version: str, input_: Any) -> None:
        now = self.clock()
        with self._tx() as db:
            db.execute(
                "INSERT INTO runs (id, workflow, version, status, input, created_at, updated_at)"
                " VALUES (?, ?, ?, 'pending', ?, ?, ?)",
                (run_id, workflow, version, json.dumps(input_), now, now),
            )
            self._event(db, run_id, None, "run_created", {"workflow": workflow, "version": version})

    def get_run(self, run_id: str) -> RunRow | None:
        row = self._conn().execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return None if row is None else self._run(row)

    def list_runs(self, status: str | None = None, limit: int = 100) -> list[RunRow]:
        sql = "SELECT * FROM runs"
        args: tuple = ()
        if status:
            sql += " WHERE status = ?"
            args = (status,)
        sql += " ORDER BY created_at DESC LIMIT ?"
        return [self._run(r) for r in self._conn().execute(sql, args + (limit,))]

    def acquire(self, run_id: str, owner: str, lease_seconds: float) -> int | None:
        """Take the run's lease if it is free, expired or already ours. Returns the new lease epoch, or None."""
        now = self.clock()
        with self._tx() as db:
            cur = db.execute(
                "UPDATE runs SET owner = ?, lease_until = ?, updated_at = ?, lease_epoch = lease_epoch + 1"
                " WHERE id = ? AND status NOT IN ('completed', 'failed', 'cancelled')"
                " AND (owner IS NULL OR owner = ? OR lease_until < ?)",
                (owner, now + lease_seconds, now, run_id, owner, now),
            )
            if cur.rowcount != 1:
                return None
            return db.execute("SELECT lease_epoch FROM runs WHERE id = ?", (run_id,)).fetchone()[0]

    def renew(self, run_id: str, fence: Fence, lease_seconds: float) -> bool:
        """Extend the lease, but only while it is still unexpired and ours at this epoch."""
        now = self.clock()
        with self._tx() as db:
            cur = db.execute(
                "UPDATE runs SET lease_until = ? WHERE id = ? AND owner = ? AND lease_epoch = ? AND lease_until >= ?",
                (now + lease_seconds, run_id, fence[0], fence[1], now),
            )
            return cur.rowcount == 1

    def release(self, run_id: str, fence: Fence) -> None:
        with self._tx() as db:
            db.execute("UPDATE runs SET owner = NULL, lease_until = 0 WHERE id = ? AND owner = ? AND lease_epoch = ?",
                       (run_id, fence[0], fence[1]))

    def set_status(self, run_id: str, status: str, *, result: Any = None, error: str | None = None,
                   waiting_on: str | None = None, fence: Fence | None = None) -> None:
        now = self.clock()
        with self._tx(run_id, fence) as db:
            # A worker never overwrites a cancellation made from outside while it was running.
            keep = " AND status != 'cancelled'" if fence is not None else ""
            cur = db.execute(
                "UPDATE runs SET status = ?, result = ?, error = ?, waiting_on = ?, updated_at = ? WHERE id = ?" + keep,
                (status, None if result is None else json.dumps(result), error, waiting_on, now, run_id),
            )
            if cur.rowcount == 0:
                return
            self._event(db, run_id, None, f"run_{status}", {"error": error, "waiting_on": waiting_on})

    def prune(self, older_than: float) -> int:
        """Delete finished runs (and their steps and events) last updated before `older_than`.

        The journal keeps model inputs and outputs in plain text, so a retention
        limit is part of running it responsibly. Unfinished runs are never pruned.
        """
        with self._tx() as db:
            cur = db.execute(
                "DELETE FROM runs WHERE status IN ('completed', 'failed', 'cancelled') AND updated_at < ?",
                (older_than,),
            )
            return cur.rowcount

    def expired_runs(self) -> list[RunRow]:
        """Runs a worker was driving when it stopped renewing its lease, e.g. after a crash."""
        now = self.clock()
        rows = self._conn().execute(
            "SELECT * FROM runs WHERE status = 'running' AND lease_until < ? ORDER BY created_at",
            (now,),
        )
        return [self._run(r) for r in rows]

    # -- steps -------------------------------------------------------------
    def get_step(self, run_id: str, seq: int) -> StepRow | None:
        row = self._conn().execute("SELECT * FROM steps WHERE run_id = ? AND seq = ?", (run_id, seq)).fetchone()
        return None if row is None else self._step(row)

    def steps(self, run_id: str) -> list[StepRow]:
        rows = self._conn().execute("SELECT * FROM steps WHERE run_id = ? ORDER BY seq", (run_id,))
        return [self._step(r) for r in rows]

    def begin_step(self, run_id: str, seq: int, name: str, kind: str, fingerprint: str, fence: Fence | None = None) -> None:
        now = self.clock()
        with self._tx(run_id, fence) as db:
            db.execute(
                "INSERT INTO steps (run_id, seq, name, kind, fingerprint, status, started_at)"
                " VALUES (?, ?, ?, ?, ?, 'running', ?)"
                " ON CONFLICT(run_id, seq) DO NOTHING",
                (run_id, seq, name, kind, fingerprint, now),
            )

    def begin_attempt(self, run_id: str, seq: int, attempt: int, fence: Fence | None = None) -> None:
        """Written before the step's code runs, so a crash leaves a trace of the attempt."""
        with self._tx(run_id, fence) as db:
            db.execute("UPDATE steps SET attempts = ? WHERE run_id = ? AND seq = ?", (attempt, run_id, seq))
            self._event(db, run_id, seq, "attempt_started", {"attempt": attempt})

    def attempt_failed(self, run_id: str, seq: int, attempt: int, error: str, retry_in: float | None,
                       fence: Fence | None = None) -> None:
        with self._tx(run_id, fence) as db:
            self._event(db, run_id, seq, "attempt_failed", {"attempt": attempt, "error": error, "retry_in": retry_in})

    def finish_step(self, run_id: str, seq: int, *, result: Any = None, error: str | None = None,
                    fence: Fence | None = None) -> None:
        status = "failed" if error is not None else "completed"
        now = self.clock()
        with self._tx(run_id, fence) as db:
            db.execute(
                "UPDATE steps SET status = ?, result = ?, error = ?, finished_at = ? WHERE run_id = ? AND seq = ?",
                (status, None if error is not None else json.dumps(result), error, now, run_id, seq),
            )
            self._event(db, run_id, seq, f"step_{status}", {"error": error})

    def set_step_status(self, run_id: str, seq: int, status: str, result: Any = None, fence: Fence | None = None) -> None:
        now = self.clock()
        with self._tx(run_id, fence) as db:
            db.execute(
                "UPDATE steps SET status = ?, result = ?, finished_at = ? WHERE run_id = ? AND seq = ?",
                (status, None if result is None else json.dumps(result), now, run_id, seq),
            )
            self._event(db, run_id, seq, f"step_{status}", {})

    def find_step(self, run_id: str, name: str, kind: str) -> StepRow | None:
        row = self._conn().execute(
            "SELECT * FROM steps WHERE run_id = ? AND name = ? AND kind = ? ORDER BY seq DESC LIMIT 1",
            (run_id, name, kind),
        ).fetchone()
        return None if row is None else self._step(row)

    # -- events ------------------------------------------------------------
    def events(self, run_id: str) -> list[dict]:
        rows = self._conn().execute(
            "SELECT seq, kind, detail, at FROM events WHERE run_id = ? ORDER BY id", (run_id,)
        )
        return [{"seq": s, "kind": k, "detail": json.loads(d), "at": a} for s, k, d, a in rows]

    def add_event(self, run_id: str, seq: int | None, kind: str, detail: dict) -> None:
        with self._tx() as db:
            self._event(db, run_id, seq, kind, detail)

    def _event(self, db: sqlite3.Connection, run_id: str, seq: int | None, kind: str, detail: dict) -> None:
        db.execute(
            "INSERT INTO events (run_id, seq, kind, detail, at) VALUES (?, ?, ?, ?, ?)",
            (run_id, seq, kind, json.dumps(detail), self.clock()),
        )

    # -- row mapping -------------------------------------------------------
    @staticmethod
    def _run(r: tuple) -> RunRow:
        return RunRow(r[0], r[1], r[2], r[3], _loads(r[4]), _loads(r[5]), r[6], r[7], r[8], r[9], r[10], r[11])

    @staticmethod
    def _step(r: tuple) -> StepRow:
        return StepRow(r[0], r[1], r[2], r[3], r[4], r[5], _loads(r[6]), r[7], r[8], r[9], r[10])
