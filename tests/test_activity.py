"""Tests for lib/activity.py — persistent activity logging."""

import importlib
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest


def test_activity_db_honors_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("SP_ACTIVITY_DB", str(tmp_path / "custom.db"))
    import lib.models as models
    importlib.reload(models)
    assert str(models.ACTIVITY_DB) == str(tmp_path / "custom.db")
    # restore default for other tests
    monkeypatch.delenv("SP_ACTIVITY_DB")
    importlib.reload(models)


@pytest.fixture(autouse=True)
def tmp_db(_isolate_activity_db):
    """DB path for tests that reference it explicitly.

    Isolation itself is handled by conftest's autouse _isolate_activity_db;
    this just exposes the same tmp path to tests that assert against it.
    """
    return _isolate_activity_db


from lib import activity


class TestInitDb:
    def test_creates_table_and_indexes(self, tmp_db):
        activity.init_db()
        conn = sqlite3.connect(str(tmp_db))
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='requests'"
        ).fetchall()
        assert len(tables) == 1
        indexes = [
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        ]
        assert "idx_completed_at" in indexes
        assert "idx_tool" in indexes
        conn.close()

    def test_idempotent(self, tmp_db):
        activity.init_db()
        activity.init_db()  # should not raise

    def test_prunes_old_rows(self, tmp_db):
        activity.init_db()
        conn = sqlite3.connect(str(tmp_db))
        old_time = time.time() - (91 * 86400)
        conn.execute(
            "INSERT INTO requests (tool, model, backend, source, status, duration_ms, started_at, completed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("chat", "llama", "ollama", "mcp", "ok", 100, old_time, old_time),
        )
        conn.commit()
        conn.close()
        activity.init_db()
        conn = sqlite3.connect(str(tmp_db))
        count = conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        assert count == 0
        conn.close()


class TestLogRequest:
    def test_inserts_row(self, tmp_db):
        activity.init_db()
        now = time.time()
        activity.log_request(
            tool="chat", model="llama3", backend="ollama", source="mcp",
            status="ok", duration_ms=1500, started_at=now - 1.5, completed_at=now,
        )
        conn = sqlite3.connect(str(tmp_db))
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM requests").fetchall()
        assert len(rows) == 1
        assert rows[0]["tool"] == "chat"
        assert rows[0]["model"] == "llama3"
        assert rows[0]["backend"] == "ollama"
        assert rows[0]["source"] == "mcp"
        assert rows[0]["status"] == "ok"
        assert rows[0]["duration_ms"] == 1500
        assert rows[0]["error_msg"] is None
        conn.close()

    def test_logs_error_with_message(self, tmp_db):
        activity.init_db()
        now = time.time()
        activity.log_request(
            tool="vision", model="qwen", backend="mlx", source="playground",
            status="error", duration_ms=500, started_at=now - 0.5, completed_at=now,
            error_msg="model not found",
        )
        conn = sqlite3.connect(str(tmp_db))
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM requests").fetchone()
        assert row["status"] == "error"
        assert row["error_msg"] == "model not found"
        conn.close()

    def test_never_raises(self, tmp_db):
        # Even without init_db, log_request should silently fail
        activity.log_request(
            tool="chat", model="x", backend="ollama", source="mcp",
            status="ok", duration_ms=100, started_at=0, completed_at=0,
        )


class TestQueryActivity:
    def _seed(self, tmp_db, count=5, tool="chat", status="ok", age_offset=0):
        conn = sqlite3.connect(str(tmp_db))
        now = time.time()
        for i in range(count):
            t = now - age_offset - i
            conn.execute(
                "INSERT INTO requests (tool, model, backend, source, status, duration_ms, started_at, completed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (tool, "llama3", "ollama", "mcp", status, 1000 + i * 100, t - 1, t),
            )
        conn.commit()
        conn.close()

    def test_returns_history_in_period(self, tmp_db):
        activity.init_db()
        self._seed(tmp_db, count=3)
        result = activity.query_activity(3600)
        assert result["total"] == 3
        assert len(result["history"]) == 3
        # Newest first
        assert result["history"][0]["completed_at"] >= result["history"][1]["completed_at"]

    def test_excludes_old_history(self, tmp_db):
        activity.init_db()
        self._seed(tmp_db, count=3, age_offset=7200)  # 2 hours old
        result = activity.query_activity(3600)  # 1 hour window
        assert result["total"] == 0
        assert len(result["history"]) == 0

    def test_tool_stats_with_avg(self, tmp_db):
        activity.init_db()
        self._seed(tmp_db, count=3, tool="chat")
        self._seed(tmp_db, count=2, tool="vision")
        result = activity.query_activity(3600)
        assert result["total"] == 5
        stats_by_tool = {s["tool"]: s for s in result["tool_stats"]}
        assert stats_by_tool["chat"]["count"] == 3
        assert stats_by_tool["vision"]["count"] == 2
        assert stats_by_tool["chat"]["avg_ms"] > 0

    def test_error_count(self, tmp_db):
        activity.init_db()
        self._seed(tmp_db, count=3, status="ok")
        self._seed(tmp_db, count=2, status="error")
        result = activity.query_activity(3600)
        assert result["total"] == 5
        assert result["errors"] == 2

    def test_tool_stats_sorted_by_count(self, tmp_db):
        activity.init_db()
        self._seed(tmp_db, count=5, tool="chat")
        self._seed(tmp_db, count=1, tool="tts")
        self._seed(tmp_db, count=3, tool="vision")
        result = activity.query_activity(3600)
        tools = [s["tool"] for s in result["tool_stats"]]
        assert tools == ["chat", "vision", "tts"]

    def test_respects_limit(self, tmp_db):
        activity.init_db()
        self._seed(tmp_db, count=10)
        result = activity.query_activity(3600, limit=3)
        assert len(result["history"]) == 3
        assert result["total"] == 10  # total count unaffected by limit

    def test_empty_db(self, tmp_db):
        activity.init_db()
        result = activity.query_activity(3600)
        assert result["total"] == 0
        assert result["errors"] == 0
        assert result["history"] == []
        assert result["tool_stats"] == []


def test_migration_adds_machine_column_to_existing_db(tmp_path, monkeypatch):
    # Simulate a v0 DB: create the old schema by hand, then migrate.
    import sqlite3
    db = tmp_path / "old.db"
    monkeypatch.setenv("SP_ACTIVITY_DB", str(db))
    import importlib, lib.models, lib.activity as act
    importlib.reload(lib.models); importlib.reload(act)
    conn = sqlite3.connect(str(db))
    conn.execute("""CREATE TABLE requests (
        id INTEGER PRIMARY KEY AUTOINCREMENT, tool TEXT NOT NULL,
        model TEXT NOT NULL, backend TEXT NOT NULL, source TEXT NOT NULL,
        status TEXT NOT NULL, error_msg TEXT, duration_ms INTEGER NOT NULL,
        started_at REAL NOT NULL, completed_at REAL NOT NULL)""")
    conn.execute("INSERT INTO requests (tool,model,backend,source,status,duration_ms,started_at,completed_at) "
                 "VALUES ('code','x','ollama','mcp','ok',10,1,2)")
    conn.commit(); conn.close()
    act.init_db()  # must not raise; must add the column
    cols = {r[1] for r in sqlite3.connect(str(db)).execute("PRAGMA table_info(requests)")}
    assert "machine" in cols


def test_log_and_query_records_machine(tmp_path):
    activity.init_db()
    now = time.time()
    activity.log_request(tool="vision", model="qwen", backend="ollama",
                         source="mcp", status="ok", duration_ms=42,
                         started_at=now-1, completed_at=now, machine="jerry-laptop")
    data = activity.query_activity(3600)
    assert data["history"][0]["machine"] == "jerry-laptop"


def test_query_excludes_sessions_from_history_but_counts_them(tmp_path):
    activity.init_db()
    now = time.time()
    activity.log_request(tool="code", model="x", backend="ollama", source="mcp",
                         status="ok", duration_ms=5, started_at=now-1, completed_at=now)
    activity.log_request(tool="session", model="claude-code", backend="", source="session",
                         status="ok", duration_ms=0, started_at=now, completed_at=now)
    data = activity.query_activity(3600)
    assert data["total"] == 1               # session not counted as a request
    assert data["sessions"] == 1
    assert all(r["source"] != "session" for r in data["history"])


def test_last_activity_at_ignores_sessions(tmp_path):
    activity.init_db()
    now = time.time()
    activity.log_request(tool="code", model="x", backend="ollama", source="mcp",
                         status="ok", duration_ms=5, started_at=now-10, completed_at=now-10)
    activity.log_request(tool="session", model="claude-code", backend="", source="session",
                         status="ok", duration_ms=0, started_at=now, completed_at=now)
    assert abs(activity.last_activity_at() - (now-10)) < 0.001


def test_junk_rows_pruned_once(tmp_path):
    activity.init_db()
    now = time.time()
    for tool in ("test", "task_0", "first_task", "a", "b", "c", "failing", "test_tool", "task1"):
        activity.log_request(tool=tool, model="x", backend="ollama", source="mcp",
                             status="ok", duration_ms=1, started_at=now, completed_at=now)
    activity.log_request(tool="vision", model="qwen", backend="ollama", source="mcp",
                         status="ok", duration_ms=1, started_at=now, completed_at=now)
    activity.prune_junk_rows()
    data = activity.query_activity(3600)
    tools = {r["tool"] for r in data["history"]}
    assert tools == {"vision"}


def test_init_db_prune_runs_once_via_version_guard(tmp_db):
    """Verify the version guard prevents re-running prune on every init_db()."""
    from lib import models

    activity.init_db()
    # Fresh DB must reach version 2
    v = sqlite3.connect(str(tmp_db)).execute("PRAGMA user_version").fetchone()[0]
    assert v == 2

    # Log a junk-named row AFTER the one-shot migration
    now = time.time()
    activity.log_request(tool="test", model="x", backend="ollama", source="mcp",
                         status="ok", duration_ms=1, started_at=now, completed_at=now)

    # Call init_db() again — must NOT re-prune
    activity.init_db()

    # The junk row must still exist, proving the prune is version-guarded (one-shot)
    remaining = sqlite3.connect(str(tmp_db)).execute(
        "SELECT COUNT(*) FROM requests WHERE tool='test'").fetchone()[0]
    assert remaining == 1, "version guard failed — prune re-ran on second init_db()"


def test_local_usage_summary_groups_by_day_tool_source(tmp_path):
    activity.init_db()
    now = time.time()
    for _ in range(3):
        activity.log_request(tool="vision", model="q", backend="ollama", source="mcp",
                             status="ok", duration_ms=100, started_at=now, completed_at=now)
    activity.log_request(tool="vision", model="q", backend="ollama", source="mcp",
                         status="error", duration_ms=200, started_at=now, completed_at=now)
    summary = activity.local_usage_summary(7)
    row = next(r for r in summary if r["tool"] == "vision")
    assert row["count"] == 4 and row["errors"] == 1 and row["source"] == "mcp"


def test_fleet_upsert_is_idempotent(tmp_path):
    activity.init_db()
    # query_fleet() only returns usage from the last 7 days, so the day must be
    # inside that window — derive it from the clock rather than hardcoding a
    # literal that silently ages out (it did, on 2026-07-18).
    today = time.strftime("%Y-%m-%d", time.gmtime())
    usage = [{"day": today, "tool": "vision", "source": "mcp",
              "count": 5, "errors": 0, "avg_ms": 120}]
    activity.upsert_fleet_report("laptop", "v1.2.0", "client", usage, '{"ok":true}', time.time())
    activity.upsert_fleet_report("laptop", "v1.2.0", "client", usage, '{"ok":true}', time.time())
    fleet = activity.query_fleet()
    rows = [u for u in fleet["usage"] if u["machine"] == "laptop"]
    assert len(rows) == 1 and rows[0]["count"] == 5   # upsert replaced, not doubled
    assert fleet["machines"][0]["machine"] == "laptop"


def test_fleet_last_seen_is_server_stamped(tmp_path):
    activity.init_db()
    t = time.time()
    activity.upsert_fleet_report("laptop", "v1", "client", [], "{}", t)
    assert abs(activity.query_fleet()["machines"][0]["last_seen"] - t) < 0.01


OLD_COLUMNS = ("id INTEGER PRIMARY KEY AUTOINCREMENT, tool TEXT NOT NULL, model TEXT NOT NULL, "
               "backend TEXT NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL, error_msg TEXT, "
               "duration_ms INTEGER NOT NULL, started_at REAL NOT NULL, completed_at REAL NOT NULL, "
               "machine TEXT NOT NULL DEFAULT ''")


def test_two_servers_can_update_the_same_database_at_once(tmp_db):
    """After an update the MCP and profile servers start moments apart."""
    for _ in range(10):
        for leftover in tmp_db.parent.glob(f"{tmp_db.name}*"):
            leftover.unlink()
        with sqlite3.connect(str(tmp_db)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(f"CREATE TABLE requests ({OLD_COLUMNS})")
            db.execute("PRAGMA user_version = 2")
        start = time.time() + 0.5
        servers = [subprocess.Popen(
            [sys.executable, "-c", "import sys, time; sys.path.insert(0, sys.argv[1]); from lib import activity; "
             "time.sleep(float(sys.argv[2]) - time.time()); activity.init_db()",
             str(Path(__file__).resolve().parent.parent), str(start)], stderr=subprocess.PIPE, text=True)
            for _ in range(2)]
        for server in servers:
            assert "OperationalError" not in server.communicate()[1]
            assert server.returncode == 0


@pytest.mark.parametrize("extra, version", [
    (None, 0),
    ("", 2),
    # What an unmerged branch left on some Macs.
    (", input_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0", 3),
], ids=["new", "last release", "unmerged branch"])
def test_every_database_can_record_tokens_and_app(tmp_db, extra, version):
    """log_request hides its errors, so a column missing from an older
    database would end all logging without a sign."""
    from lib import activity
    if extra is not None:
        tmp_db.unlink(missing_ok=True)
        with sqlite3.connect(str(tmp_db)) as db:
            db.execute(f"CREATE TABLE requests ({OLD_COLUMNS}{extra})")
            db.execute("INSERT INTO requests (tool, model, backend, source, status, duration_ms, "
                       "started_at, completed_at) VALUES ('local_vision','m','ollama','mcp','ok',1,?,?)",
                       (time.time(), time.time()))
            db.execute(f"PRAGMA user_version = {version}")
    activity.init_db()
    activity.init_db()
    activity.log_request(tool="api-chat", model="m", backend="ollama", source="api", status="ok",
                         duration_ms=1, started_at=1.0, completed_at=time.time(),
                         input_tokens=7, output_tokens=5, app="my-app")
    rows = sqlite3.connect(str(tmp_db)).execute(
        "SELECT tool, input_tokens, output_tokens, app FROM requests ORDER BY id").fetchall()
    assert rows[-1] == ("api-chat", 7, 5, "my-app")
    assert len(rows) == (1 if extra is None else 2), "earlier requests are kept"
