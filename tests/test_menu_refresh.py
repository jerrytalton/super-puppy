"""Tests for the periodic menu-refresh path in app/menubar.py.

A bug introduced in bc63ba2 (Apr 9 2026) removed `self.menu_share_url` and
`self.menu_restart` from `__init__` but left dangling references in
`_update_menu`. The result was an `AttributeError` on every poll on the
desktop with Remote Access enabled. PyObjC converted it into an NSException;
after ~50 minutes of accumulated faults FrontBoard invalidated the workspace
client connection and the menubar exited cleanly (exit code 0). Because the
launchd KeepAlive policy is `SuccessfulExit: false`, the app stayed dead.

These tests pin `_update_menu` so that any future missing-attribute regression
fails loudly in CI instead of silently piling up in macOS unified logs.
"""

import io
import json
import logging
import sys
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
    sys.modules[mod_name] = stub
sys.modules["objc"].typedSelector = lambda sig: lambda fn: fn

import importlib
if "app.menubar" in sys.modules:
    importlib.reload(sys.modules["app.menubar"])
import app.menubar as menubar


def _json_response(body):
    return io.BytesIO(json.dumps(body).encode())


def _bare_app(**overrides):
    """Build a minimal LocalModelsApp instance for menu-refresh tests."""
    inst = object.__new__(menubar.LocalModelsApp)
    inst.title = None
    inst.desktop = True
    inst.remote_access_enabled = True
    inst.force_local = False
    inst.mode = "server"
    inst.servers_started = True
    inst.app_version = "v1.0.0"
    inst.ollama_models = []
    inst.mlx_models = []
    inst.mcp_models = []
    inst.ollama_ok = False
    inst.mlx_ok = False
    inst.ollama_loading = False
    inst.mlx_loading = False
    inst.ds4_present = False
    inst.ds4_ok = False
    inst.ds4_loading = False
    inst.laya_ok = False
    inst.laya_ready = False
    inst.laya_present = False
    inst.remote_reachable = False
    inst.remote_rejects_token = False
    inst.desktop_profile = ""
    inst.ts_hostname = ""
    inst._mcp_proc = None
    inst._last_restart_attempt = 0
    inst.desktop_ip = ""
    inst.desktop_fqdn = ""
    inst.conf = {}
    for attr in ("menu_status", "menu_remote_access", "menu_profiles",
                 "menu_ollama", "menu_mlx", "menu_ds4", "menu_laya", "menu_mcp",
                 "menu_ollama_restart", "menu_mlx_restart",
                 "menu_ds4_restart", "menu_mcp_restart",
                 "menu_ollama_cancel_pull", "menu_autopull_toggle",
                 "menu_version", "menu_mode_remote", "menu_mode_local",
                 "menu_tools_sub", "menu_playground", "menu_quit"):
        setattr(inst, attr, MagicMock())
    inst.__dict__.update(overrides)
    return inst


@pytest.fixture(autouse=True)
def _silence_rendering():
    """No-op out the AppKit-touching helpers so tests run on any machine."""
    with patch.object(menubar.LocalModelsApp, "_styled_menu",
                      lambda *a, **kw: None), \
         patch.object(menubar.LocalModelsApp, "_start_mcp_server",
                      lambda self: None), \
         patch("app.menubar.load_profiles",
               return_value={"active": None, "profiles": {}}), \
         patch("app.menubar.probe_port", return_value=False):
        yield


class TestUpdateMenuNoMissingAttrs:
    """`_update_menu` must not reference attributes that __init__ never sets.

    Each test exercises a code path that previously raised AttributeError
    after commit bc63ba2 dropped the corresponding menu items.
    """

    def test_desktop_remote_access_enabled(self):
        """Desktop + Remote Access on — used to die at self.menu_share_url."""
        app = _bare_app(remote_access_enabled=True)
        app._update_menu()  # must not raise

    def test_desktop_remote_access_disabled(self):
        """Desktop + Remote Access off — also references menu_share_url."""
        app = _bare_app(remote_access_enabled=False)
        app._update_menu()

    def test_desktop_full_path_runs_to_completion(self):
        """All the way through MCP probe + Restart wiring (line ~2200)."""
        app = _bare_app(remote_access_enabled=True, ollama_ok=True,
                        mlx_ok=True, ollama_models=["m1"], mlx_models=["m2"],
                        mcp_models=["x"])
        app._update_menu()

    def test_laptop_client_mode(self):
        """Laptop in client mode — different code path, must also not raise."""
        app = _bare_app(desktop=False, remote_access_enabled=False,
                        mode="client", remote_reachable=True,
                        mcp_models=["remote-model"])
        app._update_menu()

    def test_desktop_with_ds4_present_and_up(self):
        """512GB tier: ds4 row present and healthy — must not raise, and
        must render through the ds4-specific status branch."""
        app = _bare_app(remote_access_enabled=True, ds4_present=True,
                        ds4_ok=True)
        app._update_menu()

    def test_desktop_with_ds4_present_and_loading(self):
        """512GB tier: ds4 mid cold-load — the yellow/loading branch."""
        app = _bare_app(remote_access_enabled=True, ds4_present=True,
                        ds4_ok=False, ds4_loading=True)
        app._update_menu()

    def test_laptop_client_mode_hides_ds4_row(self):
        """Client mode must hide the ds4 row too, not just Ollama/MLX."""
        app = _bare_app(desktop=False, remote_access_enabled=False,
                        mode="client", remote_reachable=True,
                        ds4_present=True, mcp_models=["remote-model"])
        app._update_menu()
        app.menu_ds4.hide.assert_called_once()


class TestOllamaRowShowsOutdatedServer:
    def test_outdated_ollama_row_is_yellow_with_update_needed(self):
        """A notification is easy to miss; the Ollama row must keep saying
        the server is too old until it's updated."""
        rows = []
        app = _bare_app(ollama_ok=True, ollama_models=["m1"],
                        ollama_version="0.40.20",
                        _ollama_outdated={"qwen4:35b-a3b-nvfp4": "0.40.21"})
        with patch.object(menubar.LocalModelsApp, "_styled_menu",
                          lambda self, *a, **kw: rows.append(a)):
            app._update_menu()
        ollama_row = next(r for r in rows if r[0] is app.menu_ollama)
        assert ollama_row[1] == "\U0001f7e1"
        assert "update needed" in ollama_row[3]
        assert "0.40.20" in ollama_row[3]


class TestRemoteReachabilityRequiresLiveBackend:
    """Tailscale serve listens on 8100 even when the MCP backend is dead.

    The laptop must not declare the desktop "connected" purely on the basis
    of a TCP probe — it has to confirm the backend actually serves. The user
    saw the wrong behavior (status: connected, models: 0) when the desktop
    menubar crashed but tailscale serve was still proxying.
    """

    def test_tcp_up_but_mcp_empty_marks_remote_unreachable(self):
        """probe_port=True + get_mcp_models=[] → remote_reachable=False."""
        app = object.__new__(menubar.LocalModelsApp)
        app.ts_hostname = "super-puppy"
        app.laya_url = "http://localhost:8003"
        app.force_local = False
        app.remote_reachable = True  # was previously connected
        app.servers_started = True
        app.desktop = False
        app.desktop_ip = "100.64.0.1"
        app.desktop_fqdn = "super-puppy.tailnet.ts.net"
        app.mode = "client"
        app.ollama_ok = False
        app.mlx_ok = False
        app.ollama_models = []
        app.mlx_models = []
        app.mcp_models = ["stale"]

        with patch.object(menubar.LocalModelsApp, "_resolve_desktop",
                          return_value=True), \
             patch("app.menubar.http_get_json", return_value=None), \
             patch("app.menubar.get_mcp_models", return_value=[]), \
             patch("app.menubar.mcp_rejects_token", return_value=False), \
             patch("app.menubar.probe_service", return_value=False), \
             patch.object(menubar.LocalModelsApp, "_notify_connection",
                          lambda *a, **kw: None):
            app._refresh_client_mode()

        assert app.remote_reachable is False, \
            "Desktop with dead MCP backend must not count as reachable"

    def test_tcp_up_and_mcp_serving_marks_remote_reachable(self):
        """Healthy backend → remote_reachable stays True."""
        app = object.__new__(menubar.LocalModelsApp)
        app.ts_hostname = "super-puppy"
        app.laya_url = "http://localhost:8003"
        app.force_local = False
        app.remote_reachable = False
        app.servers_started = True
        app.desktop = False
        app.desktop_ip = "100.64.0.1"
        app.desktop_fqdn = "super-puppy.tailnet.ts.net"
        app.mode = "offline"
        app.ollama_ok = False
        app.mlx_ok = False
        app.ollama_models = []
        app.mlx_models = []
        app.mcp_models = []

        live_models = [{"name": "qwen3.6:27b"}, {"name": "tinyllama"}]
        with patch.object(menubar.LocalModelsApp, "_resolve_desktop",
                          return_value=True), \
             patch("app.menubar.http_get_json", return_value=live_models), \
             patch.object(menubar.LocalModelsApp, "_notify_connection",
                          lambda *a, **kw: None):
            app._refresh_client_mode()

        assert app.remote_reachable is True
        assert app.mode == "client"
        assert app.mcp_models == ["qwen3.6:27b", "tinyllama"]


def test_the_menu_names_the_desktops_profile_in_remote():
    """The Models row named this Mac's profile while the desktop's was in use."""
    desktop_profile = {"active": "512gb", "profiles": {"512gb": {"label": "512 GB"}}}

    def desktop(url, **_):
        return desktop_profile if url.endswith("/api/profiles") else [{"name": "glm-5.2"}]

    app = _bare_app(desktop=False, ts_hostname="super-puppy", mode="offline",
                    laya_url="http://localhost:8003", desktop_ip="100.64.0.1",
                    desktop_fqdn="super-puppy.tailnet.ts.net")
    rows = {}
    with patch.object(menubar.LocalModelsApp, "_resolve_desktop", return_value=True), \
         patch("app.menubar.http_get_json", side_effect=desktop), \
         patch("app.menubar.load_profiles", return_value={
             "active": "128gb", "profiles": {"128gb": {"label": "128 GB"}}}), \
         patch("app.menubar.probe_port", return_value=True), \
         patch.object(menubar.LocalModelsApp, "_notify_connection"), \
         patch.object(menubar.LocalModelsApp, "_styled_menu", staticmethod(
             lambda item, dot, label, detail="", bold=False: rows.update({label: detail}))):
        app._refresh_client_mode()
        app._update_menu()
        assert rows["Models"] == "super-puppy: 512 GB"
        desktop_profile["active"] = "32gb"
        desktop_profile["profiles"]["32gb"] = {"label": "32 GB"}
        app._refresh_client_mode()
        app._update_menu()
        assert rows["Models"] == "super-puppy: 32 GB"


class TestDesktopRejectsOurToken:
    """A desktop with a different token still lists models at
    /api/mcp-models, which needs no token. Counting that as reachable
    offered Remote and pointed Claude at a server that answered every
    call with 403, while this Mac's own MCP server was stopped."""

    DESKTOP_TOKEN = "desktop-token"

    def _desktop(self, req, timeout=None):
        url = req.full_url
        authorized = req.get_header("Authorization") == f"Bearer {self.DESKTOP_TOKEN}"
        if url.endswith("/api/mcp-models"):
            return _json_response({"models": ["FLUX.2-klein-4B"]})
        if not authorized:
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        if url.endswith("/mcp"):
            raise urllib.error.HTTPError(url, 400, "Missing session", {}, None)
        raise urllib.error.HTTPError(url, 502, "Profile server down", {}, None)

    def _laptop(self, **overrides):
        return _bare_app(**{
            "desktop": False, "ts_hostname": "super-puppy", "mode": "offline",
            "laya_url": "http://localhost:8003", "desktop_ip": "100.64.0.1",
            "desktop_fqdn": "super-puppy.tailnet.ts.net", **overrides})

    def _refresh(self, app, token):
        with patch.object(menubar.LocalModelsApp, "_resolve_desktop", return_value=True), \
             patch.object(menubar, "_AUTH_TOKEN", token), \
             patch("app.menubar.urllib.request.urlopen", self._desktop), \
             patch("app.menubar.probe_service", return_value=False), \
             patch.object(menubar.LocalModelsApp, "_notify_connection") as notify:
            app._refresh_client_mode()
        return notify

    def test_remote_is_not_offered(self):
        app = self._laptop()
        self._refresh(app, "our-own-token")
        assert app.remote_reachable is False
        assert app.mode == "offline"
        assert app.remote_rejects_token is True

    def test_losing_access_while_connected_names_the_token(self):
        app = self._laptop(mode="client", remote_reachable=True)
        notify = self._refresh(app, "our-own-token")
        assert "token" in notify.call_args.args[0]

    def test_a_matching_token_stays_remote_while_the_page_server_is_down(self):
        app = self._laptop()
        self._refresh(app, self.DESKTOP_TOKEN)
        assert app.remote_reachable is True
        assert app.mode == "client"

    def test_startup_runs_this_macs_servers(self):
        app = self._laptop(mode="starting")
        started = []
        with patch.object(menubar.LocalModelsApp, "_resolve_desktop", return_value=True), \
             patch.object(menubar, "_AUTH_TOKEN", "our-own-token"), \
             patch("app.menubar.urllib.request.urlopen", self._desktop), \
             patch.object(menubar.LocalModelsApp, "_start_local_servers",
                          lambda self: started.append("local")), \
             patch.object(menubar.LocalModelsApp, "_start_mcp_server"), \
             patch.object(menubar.LocalModelsApp, "_ensure_active_profile"), \
             patch("app.menubar.threading.Thread"), \
             patch.object(menubar.LocalModelsApp, "refresh"):
            app.start_services()
        assert started == ["local"]
        assert app.remote_reachable is False


class TestForceLocalDoesNotTrapTheUser:
    """The Remote toggle is the only UI path that clears FORCE_LOCAL=true.
    `_select_remote` early-returns when `remote_reachable` is False, and the
    menu greys the toggle for the same reason. So if `_refresh_client_mode`
    skips the desktop probe whenever `force_local` is True, the laptop ends
    up in a state where the user *can never get out of local override*: the
    probe is gated on `not force_local`, which makes `remote_reachable=False`,
    which disables the toggle that would have cleared `force_local`. One-way
    trap, no UI escape. force_local should control whether we *use* the
    desktop, not whether we know it's there.
    """

    def test_force_local_with_live_desktop_still_marks_remote_reachable(self):
        """force_local=True + healthy desktop → remote_reachable=True, mode≠client."""
        app = object.__new__(menubar.LocalModelsApp)
        app.ts_hostname = "super-puppy"
        app.laya_url = "http://localhost:8003"
        app.force_local = True  # the trap
        app.remote_reachable = False
        app.servers_started = True
        app.desktop = False
        app.desktop_ip = "100.64.0.1"
        app.desktop_fqdn = "super-puppy.tailnet.ts.net"
        app.mode = "offline"
        app.ollama_ok = False
        app.mlx_ok = False
        app.ollama_models = []
        app.mlx_models = []
        app.mcp_models = []

        live_models = [{"name": "qwen3.6:27b"}, {"name": "tinyllama"}]
        with patch.object(menubar.LocalModelsApp, "_resolve_desktop",
                          return_value=True), \
             patch("app.menubar.http_get_json", return_value=live_models), \
             patch("app.menubar.probe_service", return_value=False), \
             patch.object(menubar.LocalModelsApp, "_notify_connection",
                          lambda *a, **kw: None):
            app._refresh_client_mode()

        assert app.remote_reachable is True, \
            "Healthy desktop must register as reachable even under force_local"
        assert app.mode != "client", \
            "force_local must still keep us out of client mode"

    def test_force_local_with_dead_desktop_keeps_remote_unreachable(self):
        """force_local=True + dead desktop → remote_reachable=False (no false positive)."""
        app = object.__new__(menubar.LocalModelsApp)
        app.ts_hostname = "super-puppy"
        app.laya_url = "http://localhost:8003"
        app.force_local = True
        app.remote_reachable = False
        app.servers_started = True
        app.desktop = False
        app.desktop_ip = ""
        app.desktop_fqdn = ""
        app.mode = "offline"
        app.ollama_ok = False
        app.mlx_ok = False
        app.ollama_models = []
        app.mlx_models = []
        app.mcp_models = []

        with patch.object(menubar.LocalModelsApp, "_resolve_desktop",
                          return_value=False), \
             patch("app.menubar.probe_service", return_value=False), \
             patch.object(menubar.LocalModelsApp, "_notify_connection",
                          lambda *a, **kw: None):
            app._refresh_client_mode()

        assert app.remote_reachable is False


class TestTailscaleServeExcludesInternalPorts:
    """The internal-only backends (ds4:8002, laya:8003) must NEVER be exposed
    via `tailscale serve` — the design's security invariant. A future edit
    adding one to the serve tuple should fail this."""

    def test_laya_and_ds4_ports_never_served(self):
        app = _bare_app()
        app._profile_fixed_port = 8101
        app.ollama_port = "11434"
        app.mlx_port = "8000"
        served = []

        def fake_run(argv, **kwargs):
            # argv: ["tailscale","serve","--bg","--https","<port>", "http://..."]
            if "serve" in argv:
                served.append(argv[argv.index("--https") + 1])
            m = MagicMock()
            m.returncode = 0
            return m

        with patch("app.menubar.subprocess.run", side_effect=fake_run):
            app._start_tailscale_serve()

        assert "8003" not in served, "laya (8003) must never be tailscale-served"
        assert "8002" not in served, "ds4 (8002) must never be tailscale-served"

    def test_only_the_token_checking_servers_are_served(self):
        """MLX and Ollama check no token, so serving them let any tailnet
        device run models without one."""
        app = _bare_app()
        app._profile_fixed_port = 8101
        app.ollama_port = "11434"
        app.mlx_port = "8000"
        served = []

        def fake_run(argv, **kwargs):
            if "serve" in argv and "--https" in argv:
                served.append(argv[argv.index("--https") + 1])
            m = MagicMock()
            m.returncode = 0
            return m

        with patch("app.menubar.subprocess.run", side_effect=fake_run):
            app._start_tailscale_serve()

        assert sorted(served) == ["8100", "8101"]

    def test_old_entries_are_reset_first_and_a_failed_reset_says_so(self, caplog):
        """The reset is what removes 11434 and 8000 from a desktop that
        served them before upgrading."""
        app = _bare_app()
        app._profile_fixed_port = 8101
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(argv)
            m = MagicMock()
            m.returncode = 1 if argv == ["tailscale", "serve", "reset"] else 0
            m.stderr = "failed to connect to local tailscaled"
            return m

        with patch("app.menubar.subprocess.run", side_effect=fake_run), \
             caplog.at_level(logging.WARNING):
            app._start_tailscale_serve()

        assert calls[0] == ["tailscale", "serve", "reset"]
        assert "failed to connect to local tailscaled" in caplog.text
