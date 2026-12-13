"""Tests for MCP server lifecycle management in app/menubar.py.

Background: every menubar startup ran `_start_mcp_server`, which unconditionally
SIGTERM'd anything holding port 8100 before spawning a new MCP. Combined with
auto-update (menubar exits, launchd respawns on the new tag), this meant every
release killed every Claude Code session connected to the local MCP — including
sessions on other machines connected through Tailscale serve to this one.

The fix: probe the orphan first. If it's a healthy MCP responding to our
`/api/mcp-models` endpoint, adopt it (just record the PID and update the
Claude config) instead of killing and respawning. Only kill orphans that
look broken.
"""

import socket
import sys
import subprocess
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

import importlib
if "app.menubar" in sys.modules:
    importlib.reload(sys.modules["app.menubar"])
import app.menubar as menubar


def _mcp_app(**overrides):
    """Build an instance configured for `_start_mcp_server` paths."""
    inst = object.__new__(menubar.LocalModelsApp)
    inst.desktop = True            # skip the remote-mode early return
    inst.force_local = True
    inst.remote_reachable = False
    inst._mcp_proc = None
    inst._mcp_proc_pid = None
    inst._mcp_log = None
    inst.ts_hostname = ""
    inst.desktop_fqdn = ""
    inst._mcp_lifecycle_lock = threading.Lock()
    inst.__dict__.update(overrides)
    return inst


class TestStartMcpServerAdoptsHealthyOrphan:
    """When something is already serving on :8100 with our auth and returning
    models, leave it alone — kill+respawn would take down all connected Claude
    sessions for no benefit. Adoption preserves them across menubar restarts.
    """

    def test_healthy_orphan_is_adopted_no_kill_no_spawn(self):
        """lsof finds pid 9999, /api/mcp-models returns models → no SIGTERM, no Popen."""
        app = _mcp_app()
        # lsof says pid 9999 holds 8100
        check_output = MagicMock(return_value="9999\n")
        # Health probe says it's our MCP
        healthy = MagicMock(return_value=True)
        # Spy on os.kill and Popen to assert they're never called
        os_kill = MagicMock()
        popen = MagicMock()
        configure_claude = MagicMock()

        with patch("app.menubar.subprocess.check_output", check_output), \
             patch("app.menubar.mcp_is_healthy", healthy), \
             patch("app.menubar.mcp_rejects_token", return_value=False), \
             patch("app.menubar.os.kill", os_kill), \
             patch("app.menubar.os.getpid", return_value=1), \
             patch("app.menubar.subprocess.Popen", popen), \
             patch.object(menubar.LocalModelsApp, "_configure_claude_mcp",
                          configure_claude):
            app._start_mcp_server()

        os_kill.assert_not_called()
        popen.assert_not_called()
        assert app._mcp_proc_pid == 9999, \
            "Adopted PID must be recorded so _stop_mcp_server can find it later"
        configure_claude.assert_called_once_with("http://127.0.0.1:8100/mcp")

    def test_orphan_that_421s_on_tailscale_host_is_not_adopted(self):
        """Healthy on localhost (/api/mcp-models returns models) but rejects the
        Tailscale FQDN Host on /mcp with 421 'Invalid Host header' — i.e. it was
        started without MCP_ALLOWED_HOSTS. Adopting it would 421 every
        tailscale-serve-proxied request forever, so it must be killed and
        respawned (fresh launch sets MCP_ALLOWED_HOSTS). The /api/mcp-models
        probe alone can't see this: the DNS-rebinding check lives only inside
        the /mcp transport, not the custom status routes."""
        app = _mcp_app(ts_hostname="super-puppy",
                       desktop_fqdn="super-puppy.tail12345.ts.net")
        check_output = MagicMock(return_value="9999\n")
        healthy = MagicMock(return_value=True)
        os_kill = MagicMock()
        popen_proc = MagicMock(pid=12345)
        popen = MagicMock(return_value=popen_proc)
        configure_claude = MagicMock()

        def fake_urlopen(req, timeout=None):
            host = req.get_header("Host", "")
            if host.startswith("super-puppy.tail12345.ts.net"):
                raise urllib.error.HTTPError(
                    req.full_url, 421, "Invalid Host header", {}, None)
            cm = MagicMock()
            cm.__enter__.return_value = MagicMock(status=200)
            cm.__exit__.return_value = False
            return cm

        with patch("app.menubar.subprocess.check_output", check_output), \
             patch("app.menubar.mcp_is_healthy", healthy), \
             patch("app.menubar.urllib.request.urlopen", side_effect=fake_urlopen), \
             patch("app.menubar.os.kill", os_kill), \
             patch("app.menubar.os.getpid", return_value=1), \
             patch("app.menubar.subprocess.Popen", popen), \
             patch("app.menubar.time.sleep", lambda *a, **k: None), \
             patch("builtins.open", MagicMock()), \
             patch.object(menubar.LocalModelsApp, "_get_own_fqdn",
                          MagicMock(return_value="super-puppy.tail12345.ts.net")), \
             patch.object(menubar.LocalModelsApp, "_configure_claude_mcp",
                          configure_claude):
            app._start_mcp_server()

        assert any(c.args and c.args[0] == 9999 for c in os_kill.call_args_list), \
            "Orphan that 421s on the Tailscale Host must be SIGTERM'd, not adopted"
        popen.assert_called_once()
        assert app._mcp_proc is popen_proc

    def test_adopting_forgets_the_dead_server_it_replaces(self):
        """Left in place, the dead one made every poll check the adopted
        server again, and one slow answer got that server killed."""
        dead = MagicMock()
        dead.poll.return_value = 1
        app = _mcp_app(_mcp_proc=dead)
        healthy = MagicMock(side_effect=[True, False])
        os_kill = MagicMock()
        with patch("app.menubar.subprocess.check_output", return_value="9999\n"), \
             patch("app.menubar.mcp_is_healthy", healthy), \
             patch("app.menubar.mcp_rejects_token", return_value=False), \
             patch("app.menubar.probe_port", return_value=True), \
             patch("app.menubar.os.kill", os_kill), \
             patch("app.menubar.subprocess.Popen", MagicMock()), \
             patch.object(menubar.LocalModelsApp, "_configure_claude_mcp"):
            app._start_mcp_server()
            app._start_mcp_server()
        assert healthy.call_count == 1
        assert (9999, menubar.signal.SIGTERM) not in [c.args for c in os_kill.call_args_list]

    def test_an_adopted_server_that_stopped_listening_is_replaced(self):
        app = _mcp_app(_mcp_proc_pid=9999)
        popen = MagicMock()
        with patch("app.menubar.subprocess.check_output",
                   side_effect=subprocess.CalledProcessError(1, ["lsof"])), \
             patch("app.menubar.probe_port", return_value=False), \
             patch("app.menubar.os.kill", MagicMock()), \
             patch("app.menubar.subprocess.Popen", popen), \
             patch("builtins.open", MagicMock()), \
             patch.object(menubar.LocalModelsApp, "_configure_claude_mcp"):
            app._start_mcp_server()
        popen.assert_called_once()

    def test_a_laptop_adopts_one_that_refuses_the_tailscale_host(self):
        """Nothing is proxied to a laptop's server, so killing it over the
        hostname would end its sessions for nothing."""
        app = _mcp_app(desktop=False, ts_hostname="super-puppy",
                       desktop_fqdn="super-puppy.tail12345.ts.net")
        os_kill, popen = MagicMock(), MagicMock()
        with patch("app.menubar.subprocess.check_output", return_value="9999\n"), \
             patch("app.menubar.mcp_is_healthy", return_value=True), \
             patch("app.menubar.mcp_rejects_token", return_value=False), \
             patch("app.menubar.mcp_accepts_host", return_value=False), \
             patch("app.menubar.os.kill", os_kill), \
             patch("app.menubar.subprocess.Popen", popen), \
             patch.object(menubar.LocalModelsApp, "_configure_claude_mcp"):
            app._start_mcp_server()
        assert app._mcp_proc_pid == 9999
        os_kill.assert_not_called()
        popen.assert_not_called()

    def test_orphan_that_rejects_our_token_is_not_adopted(self):
        """One still holding an old token answers the tokenless
        /api/mcp-models, but refuses this Mac's Claude clients and the menu
        bar's /gpu reads, which then see a busy server as idle."""
        app = _mcp_app()
        os_kill = MagicMock()
        popen_proc = MagicMock(pid=12345)
        popen = MagicMock(return_value=popen_proc)
        with patch("app.menubar.subprocess.check_output", MagicMock(return_value="9999\n")), \
             patch("app.menubar.mcp_is_healthy", return_value=True), \
             patch("app.menubar.mcp_rejects_token", return_value=True), \
             patch("app.menubar.os.kill", os_kill), \
             patch("app.menubar.os.getpid", return_value=1), \
             patch("app.menubar.subprocess.Popen", popen), \
             patch("app.menubar.time.sleep", lambda *a, **k: None), \
             patch("builtins.open", MagicMock()), \
             patch.object(menubar.LocalModelsApp, "_configure_claude_mcp", MagicMock()):
            app._start_mcp_server()

        assert any(c.args and c.args[0] == 9999 for c in os_kill.call_args_list)
        popen.assert_called_once()
        assert app._mcp_proc is popen_proc

    def test_unhealthy_orphan_is_killed_and_replaced(self):
        """lsof finds pid 9999, /api/mcp-models returns [] → SIGTERM, then spawn."""
        app = _mcp_app()
        check_output = MagicMock(return_value="9999\n")
        healthy = MagicMock(return_value=False)  # not our MCP, or broken
        os_kill = MagicMock()
        popen_proc = MagicMock(pid=12345)
        popen = MagicMock(return_value=popen_proc)
        configure_claude = MagicMock()

        with patch("app.menubar.subprocess.check_output", check_output), \
             patch("app.menubar.mcp_is_healthy", healthy), \
             patch("app.menubar.os.kill", os_kill), \
             patch("app.menubar.os.getpid", return_value=1), \
             patch("app.menubar.subprocess.Popen", popen), \
             patch("app.menubar.time.sleep", lambda *a, **k: None), \
             patch("builtins.open", MagicMock()), \
             patch.object(menubar.LocalModelsApp, "_configure_claude_mcp",
                          configure_claude):
            app._start_mcp_server()

        # Existing behavior preserved for unhealthy orphan: kill + spawn fresh
        assert any(call.args[0] == 9999 for call in os_kill.call_args_list), \
            "Unhealthy orphan must be SIGTERM'd"
        popen.assert_called_once()
        assert app._mcp_proc is popen_proc

    def test_stop_uses_pid_when_proc_handle_is_none(self):
        """After adoption we have a PID but no Popen — stop must still SIGTERM it."""
        app = _mcp_app(_mcp_proc=None, _mcp_proc_pid=9999)
        os_kill = MagicMock(side_effect=OSError())  # short-circuit alive-poll loop
        with patch("app.menubar.os.kill", os_kill), \
             patch("app.menubar.time.sleep", lambda *a, **k: None):
            app._stop_mcp_server()
        kill_calls = [c.args for c in os_kill.call_args_list]
        assert (9999, menubar.signal.SIGTERM) in kill_calls, \
            "_stop_mcp_server must SIGTERM the adopted PID"
        assert app._mcp_proc_pid is None, "PID must be cleared after stop"

    def test_concurrent_start_does_not_double_spawn(self):
        """Two threads in _start_mcp_server must not both lsof→kill→Popen. The
        auto-update respawn timer and a Local/Remote toggle can fire it at once;
        a double spawn races two servers for port 8100 and can SIGTERM the very
        orphan adoption exists to preserve. A non-blocking lifecycle guard makes
        the second, concurrent entry a no-op. Simulated here by re-entering
        _start_mcp_server from inside the first Popen call (same lock, so a plain
        non-reentrant Lock rejects it exactly as a second thread would)."""
        app = _mcp_app()
        check_output = MagicMock(
            side_effect=subprocess.CalledProcessError(1, ["lsof"]))  # no orphan
        configure_claude = MagicMock()

        popen_calls = {"n": 0}

        def popen_side_effect(*a, **k):
            popen_calls["n"] += 1
            if popen_calls["n"] == 1:
                app._start_mcp_server()  # concurrent entry mid-spawn
            return MagicMock(pid=12345)

        with patch("app.menubar.subprocess.check_output", check_output), \
             patch("app.menubar.mcp_is_healthy", return_value=False), \
             patch("app.menubar.os.kill", MagicMock()), \
             patch("app.menubar.os.getpid", return_value=1), \
             patch("app.menubar.subprocess.Popen",
                   MagicMock(side_effect=popen_side_effect)), \
             patch("app.menubar.time.sleep", lambda *a, **k: None), \
             patch("builtins.open", MagicMock()), \
             patch.object(menubar.LocalModelsApp, "_configure_claude_mcp",
                          configure_claude):
            app._start_mcp_server()

        assert popen_calls["n"] == 1, \
            f"concurrent _start_mcp_server must not double-spawn (got {popen_calls['n']} Popen calls)"

    def test_a_client_connected_to_the_port_is_never_killed(self):
        """Claude Code connected to port 8100 must not be mistaken for the
        server behind it and SIGTERM'd. Real processes and real lsof, on a
        spare port, because the bug was in what lsof reports."""
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        client_code = (
            "import socket, time\n"
            "while True:\n"
            "    try: s = socket.create_connection(('127.0.0.1', %d)); break\n"
            "    except OSError: time.sleep(0.05)\n"
            "print('connected', flush=True); time.sleep(60)" % port)
        server_code = (
            "import socket, time\n"
            "s = socket.socket(); s.bind(('127.0.0.1', %d)); s.listen()\n"
            "c = s.accept(); time.sleep(60)" % port)
        # The client starts first, so it usually has the lower pid, and lsof
        # lists pids in ascending order.
        client = subprocess.Popen([sys.executable, "-c", client_code],
                                  stdout=subprocess.PIPE, text=True)
        # Tailscale can listen on the same port at this Mac's tailnet address.
        other_address = subprocess.Popen(
            [sys.executable, "-c",
             "import socket, time\n"
             "s = socket.socket(socket.AF_INET6); s.bind(('::1', %d)); s.listen()\n"
             "print('listening', flush=True); time.sleep(60)" % port],
            stdout=subprocess.PIPE, text=True)
        assert other_address.stdout.readline().strip() == "listening"
        server = subprocess.Popen([sys.executable, "-c", server_code])
        real_check_output, real_popen = subprocess.check_output, subprocess.Popen

        def lsof_on_spare_port(args, **kwargs):
            with patch("subprocess.Popen", real_popen):
                return real_check_output(
                    [a.replace("8100", str(port)) for a in args], **kwargs)

        os_kill = MagicMock()
        try:
            assert client.stdout.readline().strip() == "connected"
            with patch("app.menubar.subprocess.check_output", lsof_on_spare_port), \
                 patch("app.menubar.mcp_is_healthy", return_value=False), \
                 patch("app.menubar.os.kill", os_kill), \
                 patch("app.menubar.subprocess.Popen", MagicMock()), \
                 patch("app.menubar.time.sleep", MagicMock()), \
                 patch.object(menubar.LocalModelsApp, "_configure_claude_mcp", MagicMock()):
                _mcp_app()._start_mcp_server()
        finally:
            for process in (client, other_address, server):
                process.kill()
                process.wait()

        killed = [call.args[0] for call in os_kill.call_args_list]
        assert client.pid not in killed, "a connected client was SIGTERM'd"
        assert other_address.pid not in killed, "another address's listener was SIGTERM'd"
        assert killed == [server.pid]

    def test_no_orphan_just_spawns(self):
        """lsof returns nothing → no kill, just spawn fresh."""
        app = _mcp_app()
        # lsof exits nonzero when nothing matches
        check_output = MagicMock(
            side_effect=subprocess.CalledProcessError(1, ["lsof"]))
        os_kill = MagicMock()
        popen_proc = MagicMock(pid=12345)
        popen = MagicMock(return_value=popen_proc)
        configure_claude = MagicMock()

        with patch("app.menubar.subprocess.check_output", check_output), \
             patch("app.menubar.mcp_is_healthy", return_value=False), \
             patch("app.menubar.os.kill", os_kill), \
             patch("app.menubar.os.getpid", return_value=1), \
             patch("app.menubar.subprocess.Popen", popen), \
             patch("app.menubar.time.sleep", lambda *a, **k: None), \
             patch("builtins.open", MagicMock()), \
             patch.object(menubar.LocalModelsApp, "_configure_claude_mcp",
                          configure_claude):
            app._start_mcp_server()

        os_kill.assert_not_called()
        popen.assert_called_once()


class _SyncThread:
    """Stand-in for threading.Thread that runs target synchronously."""

    def __init__(self, target=None, daemon=None, **_):
        self._target = target

    def start(self):
        if self._target is not None:
            self._target()


class TestToggleHandlersDoNotCallRestartMcp:
    """`_restart_mcp` does stop → sleep(1) → start. For Local↔Remote toggles
    the sleep+restart wrapping is gratuitous: either way we just want the
    local server running and Claude pointed at the right Mac. Going via the full restart
    path adds an extra dead-window for any active connection, with no
    upside. Both handlers should call `_start_mcp_server` directly (which
    handles both modes correctly via the mode-detection branch at the top).
    """

    def _toggle_app(self, **overrides):
        inst = object.__new__(menubar.LocalModelsApp)
        inst.desktop = False
        inst.force_local = False
        inst.remote_reachable = True
        inst.ram_gb = 64
        inst.servers_started = True
        inst._mcp_proc = None
        inst._mcp_proc_pid = None
        inst._mcp_log = None
        inst.ts_hostname = "super-puppy"
        inst.desktop_fqdn = "super-puppy.tailnet.ts.net"
        inst.desktop_ip = "100.64.0.1"
        inst.__dict__.update(overrides)
        return inst

    def test_select_remote_does_not_call_restart_mcp(self):
        app = self._toggle_app(force_local=True, remote_reachable=True)
        restart_mcp = MagicMock()
        start_mcp = MagicMock()
        with patch("app.menubar.save_force_local", MagicMock()), \
             patch("app.menubar.threading.Thread", _SyncThread), \
             patch.object(menubar.LocalModelsApp, "_restart_mcp", restart_mcp), \
             patch.object(menubar.LocalModelsApp, "_start_mcp_server", start_mcp), \
             patch.object(menubar.LocalModelsApp, "_activate_profile",
                          MagicMock()), \
             patch.object(menubar.LocalModelsApp, "refresh", MagicMock()):
            app._select_remote(None)
        restart_mcp.assert_not_called()
        start_mcp.assert_called_once()

    def test_select_local_does_not_call_restart_mcp(self):
        app = self._toggle_app(force_local=False)
        restart_mcp = MagicMock()
        start_mcp = MagicMock()
        with patch("app.menubar.save_force_local", MagicMock()), \
             patch("app.menubar.load_profiles",
                   return_value={"active": None, "profiles": {}}), \
             patch("app.menubar.pick_profile_for_ram", return_value=None), \
             patch("app.menubar.threading.Thread", _SyncThread), \
             patch.object(menubar.LocalModelsApp, "_restart_mcp", restart_mcp), \
             patch.object(menubar.LocalModelsApp, "_start_mcp_server", start_mcp), \
             patch.object(menubar.LocalModelsApp, "_activate_profile",
                          MagicMock()), \
             patch.object(menubar.LocalModelsApp, "_start_local_servers",
                          MagicMock()), \
             patch.object(menubar.LocalModelsApp, "refresh", MagicMock()):
            app._select_local(None)
        restart_mcp.assert_not_called()
        start_mcp.assert_called_once()
