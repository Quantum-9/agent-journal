"""Command line: inspect runs, approve or reject gates, resume and recover runs."""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path

from .engine import Journal, JournalError, RunResult


def load_app(spec: str) -> Journal:
    """Load a Journal object from 'path/to/file.py:name' or 'package.module:name'."""
    target, _, attr = spec.partition(":")
    attr = attr or "journal"
    if target.endswith(".py"):
        path = Path(target).resolve()
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        if mod_spec is None or mod_spec.loader is None:
            raise JournalError(f"cannot load {target}")
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[path.stem] = module
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    journal = getattr(module, attr, None)
    if not isinstance(journal, Journal):
        raise JournalError(f"{spec} is not a Journal")
    return journal


def _journal(args) -> Journal:
    if args.app:
        return load_app(args.app)
    if not args.db:
        raise JournalError("give --db PATH or --app MODULE:JOURNAL")
    return Journal(args.db)


def _fmt_secs(start: float, end: float | None) -> str:
    return "-" if end is None else f"{(end - start) * 1000:.0f} ms"


def _print_result(r: RunResult, as_json: bool) -> None:
    if as_json:
        print(json.dumps(r.__dict__))
        return
    line = f"{r.id}  {r.status}"
    if r.waiting_on:
        line += f"  (waiting on approval {r.waiting_on!r})"
    if r.error:
        line += f"  error: {r.error}"
    print(line)


def cmd_runs(j: Journal, args) -> int:
    runs = j.store.list_runs(status=args.status, limit=args.limit)
    if args.json:
        print(json.dumps([{"id": r.id, "workflow": r.workflow, "status": r.status,
                           "waiting_on": r.waiting_on, "error": r.error} for r in runs]))
        return 0
    if not runs:
        print("no runs")
        return 0
    print(f"{'RUN':14} {'WORKFLOW':18} {'STATUS':10} DETAIL")
    for r in runs:
        detail = f"waiting on {r.waiting_on}" if r.waiting_on else (r.error or "")
        print(f"{r.id:14} {r.workflow[:18]:18} {r.status:10} {detail[:60]}")
    return 0


def cmd_show(j: Journal, args) -> int:
    run = j.store.get_run(args.run)
    if run is None:
        raise JournalError(f"no run with id {args.run!r}")
    steps = j.store.steps(args.run)
    events = j.store.events(args.run) if args.events else []
    if args.json:
        print(json.dumps({
            "run": run.__dict__,
            "steps": [s.__dict__ for s in steps],
            "events": events,
        }, default=str))
        return 0
    print(f"run {run.id}  workflow {run.workflow} v{run.version}  status {run.status}")
    print(f"input  {json.dumps(run.input)[:200]}")
    if run.result is not None:
        print(f"result {json.dumps(run.result)[:200]}")
    if run.error:
        print(f"error  {run.error}")
    print()
    print(f"{'#':>3} {'KIND':9} {'NAME':28} {'STATUS':10} {'TRIES':>5} {'TIME':>9}")
    for s in steps:
        print(f"{s.seq:>3} {s.kind:9} {s.name[:28]:28} {s.status:10} {s.attempts:>5} "
              f"{_fmt_secs(s.started_at, s.finished_at):>9}")
    if events:
        print()
        for e in events:
            seq = "" if e["seq"] is None else f"#{e['seq']} "
            detail = {k: v for k, v in e["detail"].items() if v is not None}
            print(f"  {seq}{e['kind']} {json.dumps(detail) if detail else ''}")
    return 0


def cmd_decide(j: Journal, args, approved: bool) -> int:
    r = j.decide(args.run, args.gate, approved, by=args.by, note=args.note, resume=bool(args.app))
    _print_result(r, args.json)
    return 0


def cmd_resume(j: Journal, args) -> int:
    _print_result(j.resume(args.run), args.json)
    return 0


def cmd_recover(j: Journal, args) -> int:
    results = j.recover()
    if not results and not args.json:
        print("nothing to recover")
    for r in results:
        _print_result(r, args.json)
    return 0


def cmd_cancel(j: Journal, args) -> int:
    _print_result(j.cancel(args.run), args.json)
    return 0


def cmd_prune(j: Journal, args) -> int:
    n = j.store.prune(j.clock() - args.older_than_days * 86400)
    print(json.dumps({"deleted": n}) if args.json else f"deleted {n} finished runs")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agent-journal", description=__doc__)
    p.add_argument("--db", help="path to the journal database")
    p.add_argument("--app", help="load workflows from FILE.py:NAME or module:NAME (needed to resume)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("runs", help="list runs")
    s.add_argument("--status", choices=["pending", "running", "waiting", "completed", "failed", "cancelled"])
    s.add_argument("--limit", type=int, default=50)

    s = sub.add_parser("show", help="show one run's steps")
    s.add_argument("run")
    s.add_argument("--events", action="store_true", help="include every attempt, retry and status change")

    for name in ("approve", "reject"):
        s = sub.add_parser(name, help=f"{name} a waiting approval gate (resumes the run when --app is given)")
        s.add_argument("run")
        s.add_argument("gate")
        s.add_argument("--by")
        s.add_argument("--note")

    s = sub.add_parser("resume", help="drive a run forward (needs --app)")
    s.add_argument("run")
    sub.add_parser("recover", help="resume runs whose worker died (needs --app)")
    s = sub.add_parser("cancel", help="cancel a run")
    s.add_argument("run")
    s = sub.add_parser("prune", help="delete finished runs older than N days (journals hold prompts and outputs)")
    s.add_argument("--older-than-days", type=float, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        j = _journal(args)
        if args.cmd in ("resume", "recover") and not args.app:
            raise JournalError(f"{args.cmd} needs --app so the workflow code can be loaded")
        handlers = {
            "runs": cmd_runs, "show": cmd_show, "resume": cmd_resume, "recover": cmd_recover,
            "cancel": cmd_cancel, "prune": cmd_prune,
            "approve": lambda jj, a: cmd_decide(jj, a, True),
            "reject": lambda jj, a: cmd_decide(jj, a, False),
        }
        return handlers[args.cmd](j, args)
    except JournalError as exc:
        print(f"agent-journal: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
