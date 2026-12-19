"""How much does journaling cost per step? Measures a no-op step end to end.

    python benchmarks/overhead.py
"""
from __future__ import annotations

import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from agent_journal import Journal  # noqa: E402

STEPS = 200
RUNS = 5


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        j = Journal(str(Path(tmp) / "bench.db"))

        @j.workflow()
        def many(ctx, n):
            for i in range(n):
                ctx.step(f"s{i}", lambda x: x, i)
            ctx.approval("hold")

        fresh, replay = [], []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            r = j.start(many, n=STEPS)
            fresh.append((time.perf_counter() - t0) / STEPS * 1000)
            t0 = time.perf_counter()
            j.resume(r.id)
            replay.append((time.perf_counter() - t0) / STEPS * 1000)

    print(f"{STEPS} steps x {RUNS} runs, SQLite WAL, synchronous=NORMAL")
    print(f"  new step:      median {statistics.median(fresh):.2f} ms per step")
    print(f"  replayed step: median {statistics.median(replay):.2f} ms per step")


if __name__ == "__main__":
    main()
