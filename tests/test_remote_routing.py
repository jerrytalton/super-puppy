"""What a laptop's menu bar does as the desktop comes and goes.

Claude and other software on the laptop use its own server in every mode, so
that server always runs. The route file tells it where the work goes.
"""

import io
import json
import sys
import threading
import urllib.error
from unittest.mock import MagicMock, patch

import pytest


class _RumpsAppBase:
    def __init__(self, *a, **kw):
        pass


_rumps_stub = MagicMock()
_rumps_stub.App = _RumpsAppBase
for mod_name, stub in [("rumps", _rumps_stub), ("objc", MagicMock()),
                       ("AppKit", MagicMock()), ("WebKit", MagicMock())]:
    sys.modules.setdefault(mod_name, stub)
sys.modules["objc"].typedSelector = lambda sig: lambda fn: fn

import app.menubar as menubar  # noqa: E402

DESKTOP = "https://big-mac.example.ts.net:8100"
LOCAL_CLAUDE = "http://127.0.0.1:8100/mcp"


class _Laptop:
    """A laptop's menu bar, with the network and processes stood in for."""

    def __init__(self, folder):
        self.claude_file = folder / "claude.json"
        self.claude_file.write_text(json.dumps({"mcpServers": {"local-models": {
            "type": "http", "url": f"{DESKTOP}/mcp", "headers": {"Authorization": "kept"}}}}))
        self.route_file = folder / "mcp_route.json"
        self.up, self.takes_token, self.api = True, True, 200
        self.local_answers = True
        self.embedding = "embedder:8b"
        self.spawned: list[MagicMock] = []
        self.app = object.__new__(menubar.LocalModelsApp)
        self.app.__dict__.update(
            desktop=False, force_local=False, remote_reachable=False, remote_rejects_token=False,
            ts_hostname="big-mac", desktop_ip="100.64.0.1", desktop_fqdn="big-mac.example.ts.net",
            laya_url="", servers_started=True, mode="offline", mcp_models=[], laya_ok=False,
            _mcp_proc=None, _mcp_proc_pid=None, _mcp_log=None,
            _mcp_lifecycle_lock=threading.Lock())

    def get(self, url, **_):
        if url.endswith("/api/models"):
            return [{"name": "glm-5.2"}] if self.takes_token else None
        return {}

    def open(self, request, timeout=None):
        assert request.full_url == f"{DESKTOP}/v1/models"
        if self.api is None:
            raise TimeoutError
        if self.api != 200:
            raise urllib.error.HTTPError(request.full_url, self.api, "", {}, None)
        return io.BytesIO(json.dumps({"data": [{"id": "embedding", "root": self.embedding}]}).encode())

    def spawn(self, *_args, **_kwargs):
        process = MagicMock()
        process.poll.return_value = None
        self.spawned.append(process)
        return process

    def poll(self):
        with patch.multiple(menubar, MCP_TOOLS_FILE=str(self.claude_file), MCP_ROUTE_FILE=self.route_file,
                            http_get_json=self.get, probe_service=lambda *_: True,
                            mcp_is_healthy=lambda _: self.local_answers,
                            mcp_rejects_token=lambda *_a, **_k: not self.takes_token,
                            get_mcp_models=lambda *_a, **_k: [], get_ollama_models=lambda *_: [],
                            get_mlx_models=lambda *_: []), \
             patch.multiple(menubar.LocalModelsApp, _resolve_desktop=lambda _: self.up,
                            _notify_connection=MagicMock(), _probe_laya=MagicMock(),
                            _get_own_fqdn=lambda _: ""), \
             patch("app.menubar.subprocess.check_output",
                   side_effect=menubar.subprocess.CalledProcessError(1, "lsof")), \
             patch("app.menubar.urllib.request.urlopen", self.open), \
             patch("app.menubar.subprocess.Popen", self.spawn):
            self.app._refresh_client_mode()

    @property
    def claude(self) -> str:
        return json.loads(self.claude_file.read_text())["mcpServers"]["local-models"]["url"]

    @property
    def route(self) -> dict:
        return json.loads(self.route_file.read_text())


@pytest.fixture
def laptop(tmp_path):
    return _Laptop(tmp_path)


def test_in_remote_the_local_server_runs_and_sends_work_to_the_desktop(laptop):
    laptop.poll()
    assert len(laptop.spawned) == 1
    assert laptop.claude == LOCAL_CLAUDE
    assert laptop.route == {"state": "remote", "reason": "", "desktop_name": "big-mac",
                            "desktop_url": DESKTOP, "embedding": "embedder:8b"}


def test_claude_keeps_the_desktops_address_until_this_server_answers(laptop):
    """As an earlier release left it. A server that can't start would
    otherwise take Claude's tools away."""
    laptop.local_answers = False
    laptop.poll()
    assert laptop.claude == f"{DESKTOP}/mcp"
    laptop.local_answers = True
    laptop.poll()
    assert laptop.claude == LOCAL_CLAUDE


def test_when_the_desktop_goes_and_returns_only_the_route_changes(laptop):
    laptop.poll()
    settings = laptop.claude_file.stat().st_mtime_ns
    laptop.up = False
    laptop.poll()
    assert (laptop.route["state"], laptop.route["reason"]) == ("fallback", "big-mac is unreachable")
    assert laptop.route["embedding"] == "embedder:8b", "still needed while the desktop is away"
    laptop.up = True
    laptop.poll()
    assert laptop.route["state"] == "remote"
    assert len(laptop.spawned) == 1, "the server, and every session using it, must survive"
    assert laptop.claude_file.stat().st_mtime_ns == settings, "Claude writes this file too"


def test_choosing_local_sends_nothing_to_the_desktop(laptop):
    laptop.poll()
    laptop.app.force_local = True
    laptop.poll()
    assert (laptop.route["state"], laptop.route["reason"]) == ("local", "")
    assert laptop.route["desktop_url"] == DESKTOP, "background jobs started there are collected there"


def test_a_desktop_too_old_to_take_the_work_is_named(laptop):
    laptop.api = 404
    laptop.poll()
    assert (laptop.route["state"], laptop.route["reason"]) == (
        "fallback", "big-mac needs a newer Super Puppy")


def test_a_desktop_slow_to_list_its_models_still_gets_the_work(laptop):
    """Each request finds out for itself whether the desktop can take it."""
    laptop.poll()
    laptop.api = None
    laptop.poll()
    assert (laptop.route["state"], laptop.route["embedding"]) == ("remote", "embedder:8b")


def test_a_mac_made_the_desktop_stops_sending_work_away(laptop):
    laptop.poll()
    laptop.app.desktop, laptop.app.remote_access_enabled = True, False
    with patch.object(menubar, "MCP_ROUTE_FILE", laptop.route_file), \
         patch.multiple(menubar.LocalModelsApp, _start_local_servers=MagicMock(),
                        _start_mcp_server=MagicMock(), _ensure_active_profile=MagicMock()):
        laptop.app.start_services()
    assert not laptop.route_file.exists()


def test_a_refused_token_is_the_reason_given(laptop):
    laptop.takes_token = False
    laptop.poll()
    assert laptop.route["reason"] == "big-mac refused this Mac's token"


def test_a_dead_server_is_restarted_but_not_on_every_poll(laptop):
    laptop.poll()
    laptop.spawned[0].poll.return_value = 1
    laptop.poll()
    assert len(laptop.spawned) == 1
    laptop.app._mcp_spawned_at -= menubar.MCP_RESPAWN_WAIT_S
    laptop.poll()
    assert len(laptop.spawned) == 2


def test_other_claude_settings_are_kept(laptop):
    laptop.poll()
    entry = json.loads(laptop.claude_file.read_text())["mcpServers"]["local-models"]
    assert entry["headers"] == {"Authorization": "kept"}


@pytest.mark.parametrize("busy, active", [
    ({}, False), ({"ollama": 0, "desktop": 0}, False), ({"ds4": 1}, True),
    ({"mflux": 1}, True), ({"desktop": 1}, True)])
def test_an_update_waits_for_work_anywhere(laptop, busy, active):
    with patch("app.menubar.gpu_active_counts", return_value=busy):
        assert laptop.app._mcp_recently_active() is active
