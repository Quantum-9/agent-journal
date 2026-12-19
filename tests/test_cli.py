import json
import textwrap

from agent_journal.cli import main

APP = textwrap.dedent('''
    import sys
    from agent_journal import Journal
    journal = Journal(sys.argv_db if hasattr(sys, "argv_db") else "{db}")

    @journal.workflow()
    def publish(ctx, title):
        draft = ctx.step("draft", lambda: f"Post: {{title}}")
        ctx.approval("publish", {{"draft": draft}})
        return ctx.step("publish", lambda: "published")
''')


def setup(tmp_path):
    db = tmp_path / "runs.db"
    app = tmp_path / "app.py"
    app.write_text(APP.format(db=db))
    return str(db), f"{app}:journal"


def test_cli_flow(tmp_path, capsys):
    db, app = setup(tmp_path)
    from agent_journal.cli import load_app
    j = load_app(app)
    r = j.start("publish", run_id="r1", title="Hello")
    assert r.status == "waiting"

    assert main(["--db", db, "runs"]) == 0
    out = capsys.readouterr().out
    assert "r1" in out and "waiting on publish" in out

    assert main(["--db", db, "show", "r1", "--events"]) == 0
    out = capsys.readouterr().out
    assert "draft" in out and "approval" in out and "attempt_started" in out

    assert main(["--app", app, "--json", "approve", "r1", "publish", "--by", "reviewer"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed"

    assert main(["--db", db, "--json", "runs", "--status", "completed"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["id"] == "r1"


def test_cli_errors(tmp_path, capsys):
    db, app = setup(tmp_path)
    assert main(["--db", db, "show", "missing"]) == 2
    assert "no run" in capsys.readouterr().err
    assert main(["--db", db, "resume", "x"]) == 2
    assert "needs --app" in capsys.readouterr().err
    assert main(["runs"]) == 2


def test_cli_approve_without_app_records_only(tmp_path, capsys):
    db, app = setup(tmp_path)
    from agent_journal.cli import load_app
    j = load_app(app)
    j.start("publish", run_id="r2", title="x")
    assert main(["--db", db, "approve", "r2", "publish"]) == 0
    assert "waiting" in capsys.readouterr().out  # recorded; resumes when a worker picks it up
    assert main(["--app", app, "resume", "r2"]) == 0
    assert "completed" in capsys.readouterr().out
