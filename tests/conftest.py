import pytest

from agent_journal import Journal


class FakeClock:
    def __init__(self, start: float = 1_000_000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "runs.db")


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
def make_journal(db, sleeps):
    def make(**kw):
        kw.setdefault("sleep", sleeps.append)
        return Journal(db, **kw)
    return make
