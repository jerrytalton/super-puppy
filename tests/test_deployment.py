"""Tests for the auto-update, rollback, and post-update deployment pipeline.

Covers:
- get_latest_remote_tag: tag discovery and sorting
- check_repo_update_available: fetch, compare, ancestor detection
- apply_repo_update: checkout with stash/pop, failure handling
- _auto_update: post-update hook, crash marker, rollback on failure
- _startup_rollback_check: crash detection, rollback, skip marking
- _check_for_updates: skip list, idle gate, end-to-end dispatch
- _mcp_code_changed: diff detection
- _mark_startup_healthy: marker cleanup, skip unblock
- _post_update_health_check: regression detection
"""

import importlib.util
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

# Stub macOS-only modules with a real base class for rumps.App so that
# `class LocalModelsApp(rumps.App)` creates a real Python class with
# real methods (MagicMock as a base class swallows the class body).
class _RumpsAppBase:
    def __init__(self, *a, **kw): pass

_rumps_stub = MagicMock()
_rumps_stub.App = _RumpsAppBase

for mod_name, stub in [("rumps", _rumps_stub), ("objc", MagicMock()),
                        ("AppKit", MagicMock()), ("WebKit", MagicMock())]:
    sys.modules[mod_name] = stub
sys.modules["objc"].typedSelector = lambda sig: lambda fn: fn

# Force reimport so the module picks up our real rumps.App base class
# (another test file may have already imported with a MagicMock base).
import importlib
if "app.menubar" in sys.modules:
    importlib.reload(sys.modules["app.menubar"])
import app.menubar as menubar


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_run(returncode=0, stdout="", stderr=""):
    result = MagicMock()
    result.returncode = returncode
    result.stdout = stdout
    result.stderr = stderr
    return result


@pytest.fixture()
def update_dir(tmp_path):
    """Temp directory for update marker files."""
    d = tmp_path / "config"
    d.mkdir()
    patches = {
        "UPDATE_STARTED_FILE": str(d / "update_started"),
        "UPDATE_SKIPPED_FILE": str(d / "update_skipped"),
        "UPDATE_PRE_HASH_FILE": str(d / "update_pre_hash"),
        "PRE_UPDATE_HEALTH_FILE": str(d / "pre_update_health.json"),
        "LAUNCH_ATTEMPTED_FILE": str(d / "launch_attempted"),
    }
    ctx = {}
    for attr, val in patches.items():
        ctx[attr] = patch.object(menubar, attr, val)
    for c in ctx.values():
        c.start()
    yield d
    for c in ctx.values():
        c.stop()


@pytest.fixture()
def app_instance(update_dir):
    """A minimal LocalModelsApp with enough state to test deployment methods."""
    inst = object.__new__(menubar.LocalModelsApp)
    inst.ollama_ok = True
    inst.mlx_ok = True
    inst.mcp_models = ["test-model"]
    inst.app_version = "v1.0.0"
    inst.update_available = 0
    inst.conf = {"AUTO_UPDATE": "true"}
    inst.profile_server = None
    inst._health_checked = False
    inst._launch_hash = "launch000"
    inst._update_defer_count = 0
    inst._rolled_back = False
    return inst


# ---------------------------------------------------------------------------
# is_release_version
# ---------------------------------------------------------------------------

class TestIsReleaseVersion:
    """The gate that keeps untagged code off the fleet.

    Widening this predicate re-opens the bug it exists to close, so the
    shapes get_version() actually emits are pinned here.
    """

    @pytest.mark.parametrize("version", ["v1.6.0", "v1.0.0", "v2.10.3", "v1"])
    def test_exact_tags_are_releases(self, version):
        assert menubar.is_release_version(version)

    @pytest.mark.parametrize("version", [
        "v1.5.0+51",   # the shape thistle rode onto untagged main
        "v1.5.0+1",
        "dev",         # no tags in the repo
        "a1b2c3d",     # git describe --always fallback
        "",
        None,
    ])
    def test_everything_else_is_not(self, version):
        assert not menubar.is_release_version(version)


# ---------------------------------------------------------------------------
# get_latest_remote_tag
# ---------------------------------------------------------------------------

class TestGetLatestRemoteTag:
    def test_returns_latest_tag(self):
        def mock_run(cmd, **kw):
            return _mock_run(stdout="v2.0.0\nv1.1.0\nv1.0.0\n")
        with patch("app.menubar.subprocess.run", side_effect=mock_run), \
             patch("app.menubar.subprocess.check_output", return_value="abc123\n"):
            tag, hash_ = menubar.get_latest_remote_tag()
        assert tag == "v2.0.0"
        assert hash_ == "abc123"

    def test_no_tags(self):
        with patch("app.menubar.subprocess.run", return_value=_mock_run(stdout="")):
            tag, hash_ = menubar.get_latest_remote_tag()
        assert tag == ""
        assert hash_ == ""

    def test_subprocess_failure(self):
        with patch("app.menubar.subprocess.run", side_effect=OSError("no git")):
            tag, hash_ = menubar.get_latest_remote_tag()
        assert tag == ""
        assert hash_ == ""


# ---------------------------------------------------------------------------
# check_repo_update_available
# ---------------------------------------------------------------------------

class TestCheckRepoUpdateAvailable:
    def test_no_tags_returns_zero(self):
        with patch("app.menubar.subprocess.run", return_value=_mock_run()), \
             patch("app.menubar.get_latest_remote_tag", return_value=("", "")):
            behind, tag, hash_ = menubar.check_repo_update_available()
        assert behind == 0

    def test_already_at_latest(self):
        with patch("app.menubar.subprocess.run", return_value=_mock_run()), \
             patch("app.menubar.get_latest_remote_tag", return_value=("v1.0.0", "abc123")), \
             patch("app.menubar.subprocess.check_output", return_value="abc123\n"):
            behind, _, _ = menubar.check_repo_update_available()
        assert behind == 0

    def test_head_ahead_of_tag(self):
        """HEAD is a descendant of the latest tag — no update needed."""
        def mock_run(cmd, **kw):
            if "merge-base" in cmd:
                return _mock_run(returncode=0)  # tag is ancestor of HEAD
            return _mock_run()
        with patch("app.menubar.subprocess.run", side_effect=mock_run), \
             patch("app.menubar.get_latest_remote_tag", return_value=("v1.0.0", "abc123")), \
             patch("app.menubar.subprocess.check_output", return_value="def456\n"):
            behind, _, _ = menubar.check_repo_update_available()
        assert behind == 0

    def test_behind_returns_one(self):
        """HEAD is behind the latest tag — update available."""
        def mock_run(cmd, **kw):
            if "merge-base" in cmd:
                return _mock_run(returncode=1)  # tag is NOT ancestor of HEAD
            return _mock_run()
        with patch("app.menubar.subprocess.run", side_effect=mock_run), \
             patch("app.menubar.get_latest_remote_tag", return_value=("v2.0.0", "new789")), \
             patch("app.menubar.subprocess.check_output", return_value="old123\n"):
            behind, tag, hash_ = menubar.check_repo_update_available()
        assert behind == 1
        assert tag == "v2.0.0"
        assert hash_ == "new789"

    def test_fetch_failure(self):
        with patch("app.menubar.subprocess.run",
                    return_value=_mock_run(returncode=1, stderr="network error")):
            behind, _, _ = menubar.check_repo_update_available()
        assert behind == 0


# ---------------------------------------------------------------------------
# apply_repo_update
# ---------------------------------------------------------------------------

class TestApplyRepoUpdate:
    """Tests for apply_repo_update. All patch verify_tag_signature to isolate checkout logic."""

    @pytest.fixture(autouse=True)
    def _isolate_home(self, tmp_path, monkeypatch):
        """_update_allowed_signers writes ~/.config/git/allowed_signers with a
        real open() even when subprocess.run is mocked. Without this, the test
        fixture's placeholder line clobbers the developer's real file (which is
        a symlink into ~/dotfiles)."""
        monkeypatch.setenv("HOME", str(tmp_path))

    def _verified(self):
        return patch("app.menubar.verify_tag_signature", return_value=(True, "ok"))

    def test_force_checkout(self):
        calls = []
        def mock_run(cmd, **kw):
            calls.append(cmd)
            return _mock_run()
        with self._verified(), \
             patch("app.menubar.subprocess.run", side_effect=mock_run):
            ok, msg = menubar.apply_repo_update("v2.0.0")
        assert ok is True
        assert "v2.0.0" in msg
        # Should use --force, not stash
        checkout_calls = [c for c in calls if "checkout" in c]
        assert len(checkout_calls) == 1
        assert "--force" in checkout_calls[0]
        assert not any("stash" in str(c) for c in calls)

    def test_runs_git_clean(self):
        calls = []
        def mock_run(cmd, **kw):
            calls.append(cmd)
            return _mock_run()
        with self._verified(), \
             patch("app.menubar.subprocess.run", side_effect=mock_run):
            menubar.apply_repo_update("v2.0.0")
        clean_calls = [c for c in calls if "clean" in c]
        assert len(clean_calls) == 1
        assert "-fd" in clean_calls[0]

    def test_checkout_failure(self):
        def mock_run(cmd, **kw):
            if "checkout" in cmd:
                return _mock_run(returncode=1, stderr="error: pathspec")
            return _mock_run()
        with self._verified(), \
             patch("app.menubar.subprocess.run", side_effect=mock_run):
            ok, msg = menubar.apply_repo_update("v99.0.0")
        assert ok is False
        assert "pathspec" in msg

    def test_exception_returns_false(self):
        with self._verified(), \
             patch("app.menubar.subprocess.run", side_effect=OSError("disk full")):
            ok, msg = menubar.apply_repo_update("v2.0.0")
        assert ok is False
        assert "disk full" in msg

    def test_verifies_signature_before_updating_allowed_signers(self):
        """The signed-update trust model requires the *current* allowed_signers
        to approve the *next* one. Verification MUST run first; only after
        the current trust root has signed off do we install the new file."""
        call_order = []
        def mock_run(cmd, **kw):
            if "show" in cmd and "allowed_signers" in str(cmd):
                call_order.append("update_signers")
                return _mock_run(stdout="user@example.com ssh-ed25519 AAAA\n")
            if "config" in cmd and "allowedSignersFile" in cmd:
                return _mock_run()
            if "checkout" in cmd:
                return _mock_run()
            if "clean" in cmd:
                return _mock_run()
            return _mock_run()
        def mock_verify(tag):
            call_order.append("verify")
            return True, "ok"
        with patch("app.menubar.subprocess.run", side_effect=mock_run), \
             patch("app.menubar.verify_tag_signature", side_effect=mock_verify):
            ok, _ = menubar.apply_repo_update("v2.0.0")
        assert ok is True
        assert call_order == ["verify", "update_signers"], (
            "verify_tag_signature MUST run before _update_allowed_signers — "
            "otherwise a malicious tag could ship its own allowed_signers and "
            "self-approve, bypassing the entire signed-update model.")

    def test_unsigned_tag_does_not_install_new_allowed_signers(self):
        """If the tag fails verification, _update_allowed_signers must not run.
        Otherwise an attacker's allowed_signers gets installed on every check."""
        signers_writes = []
        def mock_run(cmd, **kw):
            if "show" in cmd and "allowed_signers" in str(cmd):
                signers_writes.append(cmd)
                return _mock_run(stdout="evil@example.com ssh-ed25519 AAAA\n")
            return _mock_run()
        with patch("app.menubar.subprocess.run", side_effect=mock_run), \
             patch("app.menubar.verify_tag_signature",
                   return_value=(False, "no trusted public key")):
            ok, _ = menubar.apply_repo_update("v99.0.0")
        assert ok is False
        assert signers_writes == [], (
            "Rejected tags must not trigger allowed_signers installation.")

    def test_unsigned_tag_rejected(self):
        with patch("app.menubar.verify_tag_signature",
                   return_value=(False, "tag v99.0.0 is not signed")):
            ok, msg = menubar.apply_repo_update("v99.0.0")
        assert ok is False
        assert "signature" in msg.lower()

    def test_untrusted_key_rejected(self):
        with patch("app.menubar.verify_tag_signature",
                   return_value=(False, "no trusted public key for v2.0.0")):
            ok, msg = menubar.apply_repo_update("v2.0.0")
        assert ok is False
        assert "public key" in msg.lower()


# ---------------------------------------------------------------------------
# _startup_rollback_check
# ---------------------------------------------------------------------------

class TestStartupRollbackCheck:
    def test_no_marker_is_noop(self, app_instance, update_dir):
        """No update_started file → nothing happens."""
        app_instance._startup_rollback_check()
        # Should not raise or change anything

    def test_survived_crash_window(self, app_instance, update_dir):
        """Marker exists but elapsed > crash window → clears marker, no rollback."""
        marker = update_dir / "update_started"
        marker.write_text(str(time.time() - 120))  # 2 minutes ago
        app_instance._startup_rollback_check()
        assert not marker.exists()

    def test_crash_within_window_rolls_back(self, app_instance, update_dir):
        """Marker within crash window → rolls back to pre-update hash."""
        marker = update_dir / "update_started"
        marker.write_text(str(time.time() - 5))  # 5 seconds ago
        pre_hash = update_dir / "update_pre_hash"
        pre_hash.write_text("oldcommit123")

        with patch("app.menubar.subprocess.check_output", return_value="badcommit456\n"), \
             patch("app.menubar.subprocess.run", return_value=_mock_run()) as mock_run, \
             patch("app.menubar.get_version", return_value="v1.0.0"):
            app_instance._startup_rollback_check()

        # Should have checked out the old commit with --force
        checkout_calls = [c for c in mock_run.call_args_list
                          if "checkout" in str(c)]
        assert len(checkout_calls) == 1
        assert "oldcommit123" in str(checkout_calls[0])
        assert "--force" in str(checkout_calls[0])

        # Should have written the bad hash + timestamp to skip file
        skip_file = update_dir / "update_skipped"
        assert skip_file.exists()
        skip_data = skip_file.read_text()
        assert skip_data.startswith("badcommit456\n")
        skip_ts = float(skip_data.split("\n")[1])
        assert time.time() - skip_ts < 5

        # Marker should be cleaned up
        assert not marker.exists()

    def test_crash_no_pre_hash(self, app_instance, update_dir):
        """Crash detected but no pre-hash → logs error, does not crash."""
        marker = update_dir / "update_started"
        marker.write_text(str(time.time() - 5))

        with patch("app.menubar.subprocess.check_output", return_value="bad123\n"), \
             patch("app.menubar.subprocess.run") as mock_run:
            app_instance._startup_rollback_check()

        # Should NOT have attempted checkout (no rollback target)
        checkout_calls = [c for c in mock_run.call_args_list
                          if "checkout" in str(c)]
        assert len(checkout_calls) == 0

    def test_rollback_runs_post_update(self, app_instance, update_dir):
        """Rollback runs post-update.sh to rebuild binary for old code."""
        marker = update_dir / "update_started"
        marker.write_text(str(time.time() - 5))
        pre_hash = update_dir / "update_pre_hash"
        pre_hash.write_text("oldcommit123")

        calls = []
        def mock_run(cmd, **kw):
            calls.append(cmd)
            return _mock_run()

        with patch("app.menubar.subprocess.check_output", return_value="badcommit456\n"), \
             patch("app.menubar.subprocess.run", side_effect=mock_run), \
             patch("app.menubar.get_version", return_value="v1.0.0"), \
             patch("os.path.isfile", return_value=True):
            app_instance._startup_rollback_check()

        post_update_calls = [c for c in calls
                             if isinstance(c, list) and "post-update.sh" in str(c)]
        assert len(post_update_calls) == 1

    def test_rollback_sets_rolled_back_flag(self, app_instance, update_dir):
        """Rollback sets _rolled_back so _mark_startup_healthy won't clear skip."""
        marker = update_dir / "update_started"
        marker.write_text(str(time.time() - 5))
        pre_hash = update_dir / "update_pre_hash"
        pre_hash.write_text("oldcommit123")

        with patch("app.menubar.subprocess.check_output", return_value="badcommit456\n"), \
             patch("app.menubar.subprocess.run", return_value=_mock_run()), \
             patch("app.menubar.get_version", return_value="v1.0.0"), \
             patch("os.path.isfile", return_value=False):
            app_instance._startup_rollback_check()

        assert app_instance._rolled_back is True


# ---------------------------------------------------------------------------
# _check_for_updates (integration of skip + idle + dispatch)
# ---------------------------------------------------------------------------

class TestCheckForUpdates:
    def test_skips_rolled_back_release(self, app_instance, update_dir):
        """A previously rolled-back hash is skipped (within 24h)."""
        skip_file = update_dir / "update_skipped"
        skip_file.write_text(f"badrelease123\n{time.time()}")

        with patch("app.menubar.check_repo_update_available",
                    return_value=(1, "v2.0.0", "badrelease123")), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()

        mock_update.assert_not_called()

    def test_skip_expires_after_24h(self, app_instance, update_dir):
        """A skip entry older than 24h is ignored — retry the update."""
        skip_file = update_dir / "update_skipped"
        old_ts = time.time() - 90000  # 25 hours ago
        skip_file.write_text(f"badrelease123\n{old_ts}")

        with patch("app.menubar.check_repo_update_available",
                    return_value=(1, "v2.0.0", "badrelease123")), \
             patch.object(app_instance, "_mcp_recently_active", return_value=False), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()

        mock_update.assert_called_once_with("v2.0.0")
        assert not skip_file.exists()  # expired skip removed

    def test_skip_without_timestamp_treated_as_expired(self, app_instance, update_dir):
        """Old-format skip file (hash only, no timestamp) is treated as expired."""
        skip_file = update_dir / "update_skipped"
        skip_file.write_text("badrelease123")  # legacy format

        with patch("app.menubar.check_repo_update_available",
                    return_value=(1, "v2.0.0", "badrelease123")), \
             patch.object(app_instance, "_mcp_recently_active", return_value=False), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()

        mock_update.assert_called_once_with("v2.0.0")

    def test_defers_when_mcp_active(self, app_instance, update_dir):
        """Update deferred when MCP was recently active."""
        app_instance._update_defer_count = 0
        with patch("app.menubar.check_repo_update_available",
                    return_value=(1, "v2.0.0", "newrelease")), \
             patch.object(app_instance, "_mcp_recently_active", return_value=True), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()

        mock_update.assert_not_called()
        assert app_instance._update_defer_count == 1

    def test_forces_update_after_max_deferrals(self, app_instance, update_dir):
        """After MAX_UPDATE_DEFERRALS, update proceeds despite MCP activity."""
        app_instance._update_defer_count = menubar.MAX_UPDATE_DEFERRALS - 1
        with patch("app.menubar.check_repo_update_available",
                    return_value=(1, "v2.0.0", "newrelease")), \
             patch.object(app_instance, "_mcp_recently_active", return_value=True), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()

        mock_update.assert_called_once_with("v2.0.0")
        assert app_instance._update_defer_count == 0  # reset after proceeding

    def test_triggers_auto_update(self, app_instance, update_dir):
        """Normal update triggers _auto_update."""
        app_instance._update_defer_count = 0
        with patch("app.menubar.check_repo_update_available",
                    return_value=(1, "v2.0.0", "newrelease")), \
             patch.object(app_instance, "_mcp_recently_active", return_value=False), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()

        mock_update.assert_called_once_with("v2.0.0")

    def test_no_update_available(self, app_instance, update_dir):
        """No remote update and HEAD hasn't moved — no action."""
        with patch("app.menubar.check_repo_update_available",
                    return_value=(0, "", "")), \
             patch.object(app_instance, "_get_head_hash",
                          return_value="launch000"), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()

        mock_update.assert_not_called()
        assert app_instance.update_available == 0

    def test_drift_triggers_restart(self, app_instance, update_dir):
        """HEAD moved since launch (commit/pull on this machine) — restart."""
        app_instance._update_defer_count = 0
        with patch("app.menubar.check_repo_update_available",
                    return_value=(0, "", "")), \
             patch.object(app_instance, "_get_head_hash",
                          return_value="newcommit456"), \
             patch("app.menubar.get_version", return_value="v2.0.0"), \
             patch.object(app_instance, "_mcp_recently_active", return_value=False), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()

        mock_update.assert_called_once_with("v2.0.0")

    def test_drift_to_untagged_commit_does_not_update(self, app_instance, update_dir):
        """Drift onto an untagged commit must never restart the app onto it.

        A checkout left on a branch moves HEAD on every push to that branch,
        and the drift path read that as a release: thistle auto-updated to
        `v1.5.0+51`, then `+52`, then `+54` in one afternoon, running code
        that had never been tagged or gated. Only exact release tags ship.
        """
        app_instance._update_defer_count = 0
        with patch("app.menubar.check_repo_update_available",
                    return_value=(0, "", "")), \
             patch.object(app_instance, "_get_head_hash",
                          return_value="untagged789"), \
             patch("app.menubar.get_version", return_value="v1.5.0+51"), \
             patch.object(app_instance, "_mcp_recently_active", return_value=False), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()

        mock_update.assert_not_called()

    def test_drift_to_exact_tag_still_updates(self, app_instance, update_dir):
        """A manual checkout of a newer tag must still restart onto it."""
        app_instance._update_defer_count = 0
        with patch("app.menubar.check_repo_update_available",
                    return_value=(0, "", "")), \
             patch.object(app_instance, "_get_head_hash",
                          return_value="taggedabc"), \
             patch("app.menubar.get_version", return_value="v1.6.0"), \
             patch.object(app_instance, "_mcp_recently_active", return_value=False), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()

        mock_update.assert_called_once_with("v1.6.0")

    def test_no_drift_no_restart(self, app_instance, update_dir):
        """No remote update, HEAD unchanged — no action."""
        with patch("app.menubar.check_repo_update_available",
                    return_value=(0, "", "")), \
             patch.object(app_instance, "_get_head_hash",
                          return_value="launch000"), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()

        mock_update.assert_not_called()

    def test_skips_during_crash_window(self, app_instance, update_dir):
        """If _auto_update fired less than UPDATE_CRASH_WINDOW seconds ago,
        a follow-up _check_for_updates must NOT fire — back-to-back updates
        would overwrite the rollback markers for the first one."""
        app_instance._last_auto_update_at = time.time() - 30  # 30s < 90s
        with patch("app.menubar.check_repo_update_available") as mock_check, \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()
        mock_check.assert_not_called()
        mock_update.assert_not_called()

    def test_proceeds_after_crash_window(self, app_instance, update_dir):
        """Once UPDATE_CRASH_WINDOW has elapsed since the last update, the
        next check is allowed through."""
        app_instance._last_auto_update_at = (
            time.time() - menubar.UPDATE_CRASH_WINDOW - 5)
        with patch("app.menubar.check_repo_update_available",
                    return_value=(1, "v2.0.0", "newhash")), \
             patch.object(app_instance, "_mcp_recently_active",
                          return_value=False), \
             patch.object(app_instance, "_auto_update") as mock_update:
            app_instance._check_for_updates()
        mock_update.assert_called_once_with("v2.0.0")


class TestAutoUpdateDisable:
    def test_auto_update_false_skips_check(self, app_instance):
        app_instance.conf["AUTO_UPDATE"] = "false"
        app_instance.last_update_check = 0
        with patch("app.menubar.check_repo_update_available") as mock_check:
            app_instance._schedule_update_check()
        mock_check.assert_not_called()
        assert app_instance.last_update_check == 0

    def test_auto_update_true_runs_check(self, app_instance):
        app_instance.conf["AUTO_UPDATE"] = "true"
        app_instance.last_update_check = 0
        with patch("app.menubar.check_repo_update_available",
                    return_value=(0, None, None)), \
             patch.object(app_instance, "_get_head_hash",
                          return_value="launch000"):
            app_instance._schedule_update_check()
        assert app_instance.last_update_check > 0

    def test_auto_update_missing_defaults_to_enabled(self, app_instance):
        app_instance.conf.pop("AUTO_UPDATE", None)
        app_instance.last_update_check = 0
        with patch("app.menubar.check_repo_update_available",
                    return_value=(0, None, None)), \
             patch.object(app_instance, "_get_head_hash",
                          return_value="launch000"):
            app_instance._schedule_update_check()
        assert app_instance.last_update_check > 0


# ---------------------------------------------------------------------------
# _auto_update
# ---------------------------------------------------------------------------

class TestAutoUpdate:
    def test_runs_post_update_hook(self, app_instance, update_dir):
        """post-update.sh is called after successful checkout."""
        post_update_ran = []

        def mock_run(cmd, **kw):
            if isinstance(cmd, list) and "post-update.sh" in str(cmd[-1]):
                post_update_ran.append(cmd)
            return _mock_run(stdout="[post-update] Done")

        with patch("app.menubar.apply_repo_update", return_value=(True, "ok")), \
             patch("app.menubar.subprocess.run", side_effect=mock_run), \
             patch.object(app_instance, "_get_head_hash",
                          return_value="launch000"), \
             patch.object(app_instance, "_mcp_code_changed", return_value=False), \
             patch.object(app_instance, "_stop_mcp_server", create=True), \
             patch("os.path.isfile", return_value=True), \
             patch("os._exit") as mock_exit:
            app_instance._auto_update("v2.0.0")

        assert len(post_update_ran) == 1
        mock_exit.assert_called_once_with(1)

    def test_unsupervised_relaunches_itself_before_exiting(self, app_instance, update_dir):
        """An app launchd isn't supervising must arrange its own comeback.

        _auto_update ends in os._exit(1) on the assumption that KeepAlive
        brings it back. An instance started by `open` — Finder, or the
        Restart menu item — is a LaunchServices process with no KeepAlive,
        so that exit is terminal. The desktop died exactly this way: it
        exited to update at 15:49 and never returned, leaving
        update_started and update_pre_hash stranded on disk.
        """
        with patch.dict(os.environ):
            os.environ.pop("SP_SUPERVISED", None)
            with patch("app.menubar.apply_repo_update", return_value=(True, "ok")), \
                 patch("app.menubar.subprocess.run", return_value=_mock_run()), \
                 patch("app.menubar.subprocess.Popen") as mock_popen, \
                 patch.object(app_instance, "_get_head_hash", return_value="launch000"), \
                 patch.object(app_instance, "_mcp_code_changed", return_value=False), \
                 patch.object(app_instance, "_stop_mcp_server", create=True), \
                 patch("os.path.isfile", return_value=False), \
                 patch("os._exit") as mock_exit:
                app_instance._auto_update("v2.0.0")

        mock_exit.assert_called_once_with(1)
        assert mock_popen.called, \
            "unsupervised app exited for an update without arranging a relaunch"

    def test_supervised_leaves_the_relaunch_to_launchd(self, app_instance, update_dir):
        """Under launchd, KeepAlive restarts us — spawning a second
        instance would race the supervised one for the lock."""
        with patch.dict(os.environ, {"SP_SUPERVISED": "1"}), \
             patch("app.menubar.apply_repo_update", return_value=(True, "ok")), \
             patch("app.menubar.subprocess.run", return_value=_mock_run()), \
             patch("app.menubar.subprocess.Popen") as mock_popen, \
             patch.object(app_instance, "_get_head_hash", return_value="launch000"), \
             patch.object(app_instance, "_mcp_code_changed", return_value=False), \
             patch.object(app_instance, "_stop_mcp_server", create=True), \
             patch("os.path.isfile", return_value=False), \
             patch("os._exit") as mock_exit:
            app_instance._auto_update("v2.0.0")

        mock_exit.assert_called_once_with(1)
        mock_popen.assert_not_called()

    def test_mcp_code_changed_uses_target_tag(self, app_instance, update_dir):
        """For tag updates (HEAD == launch hash), diff target is the new tag."""
        with patch("app.menubar.apply_repo_update", return_value=(True, "ok")), \
             patch("app.menubar.subprocess.run", return_value=_mock_run()), \
             patch.object(app_instance, "_get_head_hash",
                          return_value="launch000"), \
             patch.object(app_instance, "_mcp_code_changed",
                          return_value=True) as mock_mcc, \
             patch.object(app_instance, "_stop_mcp_server", create=True), \
             patch("os.path.isfile", return_value=False), \
             patch("os._exit"):
            app_instance._auto_update("v2.0.0")

        mock_mcc.assert_called_once_with("v2.0.0")

    def test_failed_checkout_rolls_back(self, app_instance, update_dir):
        """Failed checkout rolls back to pre-update hash."""
        with patch("app.menubar.apply_repo_update",
                    return_value=(False, "checkout failed")), \
             patch("app.menubar.subprocess.run") as mock_run, \
             patch.object(app_instance, "_get_head_hash",
                          return_value="launch000"), \
             patch.object(app_instance, "_mcp_code_changed", return_value=False):
            app_instance._auto_update("v2.0.0")

        # Should have checked out pre-update hash with --force
        checkout_calls = [c for c in mock_run.call_args_list
                          if "checkout" in str(c) and "--force" in str(c)]
        assert len(checkout_calls) == 1
        assert "launch000" in str(checkout_calls[0])

    def test_post_update_failure_aborts_restart(self, app_instance, update_dir):
        """If post-update.sh fails, roll back and do NOT call os._exit."""
        def mock_run(cmd, **kw):
            if isinstance(cmd, list) and "post-update.sh" in str(cmd[-1]):
                return _mock_run(returncode=1, stderr="cc: error: no such file")
            return _mock_run()

        with patch("app.menubar.apply_repo_update", return_value=(True, "ok")), \
             patch("app.menubar.subprocess.run", side_effect=mock_run) as mock_sub, \
             patch.object(app_instance, "_get_head_hash",
                          return_value="launch000"), \
             patch.object(app_instance, "_mcp_code_changed", return_value=False), \
             patch("os.path.isfile", return_value=True), \
             patch("os._exit") as mock_exit:
            app_instance._auto_update("v2.0.0")

        # Should NOT have exited
        mock_exit.assert_not_called()
        # Should have rolled back
        rollback_calls = [c for c in mock_sub.call_args_list
                          if "checkout" in str(c) and "--force" in str(c)]
        assert len(rollback_calls) == 1
        assert "launch000" in str(rollback_calls[0])

    def test_writes_crash_marker(self, app_instance, update_dir):
        """update_started file is written after successful checkout."""
        with patch("app.menubar.apply_repo_update", return_value=(True, "ok")), \
             patch("app.menubar.subprocess.run", return_value=_mock_run()), \
             patch.object(app_instance, "_get_head_hash",
                          return_value="launch000"), \
             patch.object(app_instance, "_mcp_code_changed", return_value=False), \
             patch.object(app_instance, "_stop_mcp_server", create=True), \
             patch("os.path.isfile", return_value=False), \
             patch("os._exit"):
            app_instance._auto_update("v2.0.0")

        marker = update_dir / "update_started"
        assert marker.exists()
        ts = float(marker.read_text())
        assert time.time() - ts < 5

    def test_drift_skips_checkout(self, app_instance, update_dir):
        """When HEAD moved since launch (drift), skip checkout and just restart."""
        with patch("app.menubar.apply_repo_update") as mock_checkout, \
             patch("app.menubar.subprocess.run", return_value=_mock_run()), \
             patch.object(app_instance, "_get_head_hash",
                          return_value="drifted999"), \
             patch.object(app_instance, "_mcp_code_changed", return_value=False), \
             patch.object(app_instance, "_stop_mcp_server", create=True), \
             patch("os.path.isfile", return_value=False), \
             patch("os._exit") as mock_exit:
            app_instance._auto_update("v2.0.0")

        mock_checkout.assert_not_called()
        mock_exit.assert_called_once_with(1)


class _ProcessExit(BaseException):
    """Stands in for os._exit, which would end the test run."""

    def __init__(self, code):
        self.code = code


def _exit_process(code):
    raise _ProcessExit(code)


# ---------------------------------------------------------------------------
# restart_app
# ---------------------------------------------------------------------------

class TestRestartApp:
    """Tools → Restart must not turn a supervised app into an orphan.

    `open` on the bundle runs Contents/MacOS/super-puppy directly, so the
    new instance is a LaunchServices process outside the launchd job. Once
    that instance is the surviving one, every later os._exit(1) is fatal.
    """

    def _run_restart(self, app_instance, mock_popen_ctx):
        with patch.dict(sys.modules, {"PyObjCTools": MagicMock()}), \
             patch.object(menubar, "rumps"), \
             patch.object(app_instance, "_stop_mcp_server", create=True), \
             patch("os.unlink"), \
             patch("os._exit", side_effect=_exit_process), \
             mock_popen_ctx as mock_popen, \
             pytest.raises(_ProcessExit) as exited:
            app_instance.restart_app(None)
        return mock_popen, exited.value.code

    def test_supervised_restart_does_not_spawn_a_second_instance(self, app_instance):
        with patch.dict(os.environ, {"SP_SUPERVISED": "1"}):
            mock_popen, _ = self._run_restart(
                app_instance, patch("app.menubar.subprocess.Popen"))
        mock_popen.assert_not_called()

    def test_unsupervised_restart_spawns_relaunch(self, app_instance):
        """Started by hand, nothing else will bring it back — so it must
        launch its replacement itself."""
        with patch.dict(os.environ):
            os.environ.pop("SP_SUPERVISED", None)
            mock_popen, _ = self._run_restart(
                app_instance, patch("app.menubar.subprocess.Popen"))
        assert mock_popen.called

    def test_restart_ends_the_process(self, app_instance):
        """applicationShouldTerminate_ refuses every AppKit quit, so a
        restart that asks rumps to quit leaves the old code running (the
        stand-in rumps here does nothing, like the refused quit). The
        process has to exit on its own, non-zero so launchd relaunches it."""
        with patch.dict(os.environ, {"SP_SUPERVISED": "1"}):
            _, code = self._run_restart(
                app_instance, patch("app.menubar.subprocess.Popen"))
        assert code == 1


# ---------------------------------------------------------------------------
# _mcp_code_changed
# ---------------------------------------------------------------------------

class TestMcpCodeChanged:
    @pytest.mark.parametrize("changed_file, restart_needed", [
        ("mcp/local-models-server.py", True),
        ("lib/hf_scanner.py", True),
        ("app/profiles.html", False),
    ])
    def test_the_server_restarts_when_code_it_runs_changed(
            self, app_instance, tmp_path, changed_file, restart_needed):
        """v1.12.1 changed only lib/, so the update kept a v1.12.0 MCP
        server running, without the release's model discovery fix."""
        def git(*args):
            subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t",
                            "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)

        git("init", "-b", "running")
        for path in ("mcp/local-models-server.py", "lib/hf_scanner.py", "app/profiles.html"):
            (tmp_path / path).parent.mkdir()
            (tmp_path / path).write_text("old")
        git("add", ".")
        git("commit", "-m", "running version")
        git("checkout", "-b", "release")
        (tmp_path / changed_file).write_text("new")
        git("commit", "-am", "release")
        git("checkout", "running")
        with patch.object(menubar, "REPO_DIR", str(tmp_path)):
            assert app_instance._mcp_code_changed("release") is restart_needed

    def test_error_assumes_changed(self, app_instance):
        with patch("app.menubar.subprocess.run", side_effect=OSError("fail")):
            assert app_instance._mcp_code_changed("v2.0.0") is True


# ---------------------------------------------------------------------------
# _mark_startup_healthy
# ---------------------------------------------------------------------------

class TestMarkStartupHealthy:
    def test_clears_update_files(self, app_instance, update_dir):
        (update_dir / "update_started").write_text("123")
        (update_dir / "update_pre_hash").write_text("abc")
        app_instance._mark_startup_healthy()
        assert not (update_dir / "update_started").exists()
        assert not (update_dir / "update_pre_hash").exists()

    def test_unblocks_skipped_on_new_commit(self, app_instance, update_dir):
        """If current HEAD differs from skipped hash, clear the skip file."""
        skip = update_dir / "update_skipped"
        skip.write_text(f"oldbadhash\n{time.time()}")
        with patch("app.menubar.subprocess.check_output", return_value="newgoodhash\n"):
            app_instance._mark_startup_healthy()
        assert not skip.exists()

    def test_keeps_skip_on_same_commit(self, app_instance, update_dir):
        """If HEAD is still the skipped commit, keep the skip file."""
        skip = update_dir / "update_skipped"
        skip.write_text(f"samehash\n{time.time()}")
        with patch("app.menubar.subprocess.check_output", return_value="samehash\n"):
            app_instance._mark_startup_healthy()
        assert skip.exists()

    def test_skips_cleanup_after_rollback(self, app_instance, update_dir):
        """If _rolled_back is set, _mark_startup_healthy is a no-op."""
        app_instance._rolled_back = True
        (update_dir / "update_started").write_text("123")
        skip = update_dir / "update_skipped"
        skip.write_text(f"badhash\n{time.time()}")
        app_instance._mark_startup_healthy()
        # Skip file must survive — rollback wrote it, healthy timer shouldn't clear it
        assert skip.exists()


# ---------------------------------------------------------------------------
# _post_update_health_check
# ---------------------------------------------------------------------------

class TestPostUpdateHealthCheck:
    def test_no_health_file_is_noop(self, app_instance, update_dir):
        app_instance._post_update_health_check()
        assert app_instance._health_checked is True

    def test_no_regressions(self, app_instance, update_dir):
        health = update_dir / "pre_update_health.json"
        health.write_text(json.dumps({
            "ollama": True, "mlx": True, "mcp": True, "version": "v1.0.0"}))
        app_instance._post_update_health_check()
        assert not health.exists()  # cleaned up

    def test_detects_ollama_regression(self, app_instance, update_dir):
        health = update_dir / "pre_update_health.json"
        health.write_text(json.dumps({
            "ollama": True, "mlx": True, "mcp": True, "version": "v1.0.0"}))
        app_instance.ollama_ok = False
        app_instance._post_update_health_check()
        assert not health.exists()

    def test_only_runs_once(self, app_instance, update_dir):
        health = update_dir / "pre_update_health.json"
        health.write_text(json.dumps({
            "ollama": True, "mlx": True, "mcp": True, "version": "v1.0.0"}))
        app_instance._post_update_health_check()
        app_instance._health_checked = True
        # Second call should be a noop (file already deleted)
        app_instance._post_update_health_check()


# ---------------------------------------------------------------------------
# _mcp_recently_active
# ---------------------------------------------------------------------------

class TestMcpRecentlyActive:
    def test_active_gpu_returns_true(self, app_instance):
        body = json.dumps({"ollama": {"active": 1}, "mlx": {"active": 0}}).encode()
        mock_resp = io.BytesIO(body)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            assert app_instance._mcp_recently_active() is True

    def test_idle_gpu_returns_false(self, app_instance):
        body = json.dumps({"ollama": {"active": 0}, "mlx": {"active": 0}}).encode()
        mock_resp = io.BytesIO(body)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            assert app_instance._mcp_recently_active() is False

    def test_unreachable_returns_false(self, app_instance):
        with patch("urllib.request.urlopen", side_effect=ConnectionError):
            assert app_instance._mcp_recently_active() is False

    def test_a_refused_gpu_read_is_logged(self, app_instance, caplog):
        def refusing(req, timeout=None):
            raise urllib.error.HTTPError("http://127.0.0.1:8100/gpu", 403, "Forbidden", {}, None)

        with patch("urllib.request.urlopen", side_effect=refusing), \
             caplog.at_level("WARNING"):
            assert app_instance._mcp_recently_active() is False
        assert "403" in caplog.text

    def test_reads_an_mcp_that_checks_the_token(self, app_instance):
        """Read as idle, a busy MCP server would no longer hold off an
        auto-update."""
        body = json.dumps({"ollama": {"active": 1}, "mlx": {"active": 0}}).encode()

        def mcp_checking_the_token(req, timeout=None):
            if not isinstance(req, urllib.request.Request) or \
                    req.get_header("Authorization") != "Bearer sekret":
                raise urllib.error.HTTPError("http://127.0.0.1:8100/gpu", 403, "Forbidden", {}, None)
            return io.BytesIO(body)

        with patch.object(menubar, "_AUTH_TOKEN", "sekret"), \
             patch("urllib.request.urlopen", side_effect=mcp_checking_the_token):
            assert app_instance._mcp_recently_active() is True


# ---------------------------------------------------------------------------
# quit_app writes sentinel for wrapper
# ---------------------------------------------------------------------------

class TestStayDown:
    def test_quitting_in_remote_stops_this_macs_mcp_server(self, app_instance, tmp_path):
        """It runs in Remote too, and nothing else would ever stop it."""
        server = MagicMock()
        server.poll.return_value = None
        app_instance.__dict__.update(profile_server=None, servers_started=False, mode="client",
                                     _mcp_proc=server)
        with patch("os.path.expanduser", return_value=str(tmp_path / "stay_down")), \
             patch("os._exit", side_effect=_exit_process), pytest.raises(_ProcessExit):
            app_instance.quit_app(None)
        server.terminate.assert_called_once()

    def test_quit_app_writes_stay_down(self, app_instance, tmp_path):
        marker = str(tmp_path / "stay_down")
        app_instance.profile_server = None
        app_instance.servers_started = False
        app_instance.mode = "client"
        with patch.object(menubar, "rumps"), \
             patch("os.path.expanduser", return_value=marker), \
             patch("os._exit", side_effect=_exit_process), \
             pytest.raises(_ProcessExit) as exited:
            app_instance.quit_app(None)
        assert Path(marker).exists()
        assert Path(marker).read_text() == str(os.getpid())
        # Exit 1, not 0: KeepAlive has SuccessfulExit=false, so only a
        # non-zero exit reruns the wrapper, which consumes stay_down and
        # stops. On exit 0 the marker would outlive this session and keep
        # the app down at the next login.
        assert exited.value.code == 1


# ---------------------------------------------------------------------------
# Shell wrapper stay_down startup check
# ---------------------------------------------------------------------------

class TestWrapperStayDown:
    """Test the stay_down startup check in bin/local-models-menubar.

    The wrapper checks for stay_down BEFORE launching the app.
    If present, it removes the file and exits 0 (launchd stops).
    Otherwise it execs the app (which always exits non-zero via C launcher).

    Runs the real block regex-sliced out of the actual wrapper script
    (like TestPostUpdateGlm52MigrationGate) — removing or breaking the
    check in bin/local-models-menubar fails these tests; a hand-copied
    reimplementation would not.
    """

    @pytest.fixture()
    def wrapper_env(self, tmp_path):
        import re

        wrapper = (Path(__file__).parent.parent
                   / "bin" / "local-models-menubar").read_text()
        m = re.search(
            r'(STAY_DOWN="\$CONFIG_DIR/stay_down"\nif \[ .*?\nfi\n)',
            wrapper, re.DOTALL)
        assert m, ("stay_down check not found in bin/local-models-menubar — "
                   "did the block move or get removed?")
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        script = tmp_path / "test_wrapper.sh"
        script.write_text(
            "#!/bin/bash\n"
            f'CONFIG_DIR="{config_dir}"\n'
            f"{m.group(1)}"
            "# Stand-in for exec (C launcher always exits non-zero)\n"
            "exit 1\n")
        script.chmod(0o755)
        return {"script": str(script),
                "stay_down": config_dir / "stay_down"}

    def test_normal_startup_exits_nonzero(self, wrapper_env):
        result = subprocess.run(
            ["bash", wrapper_env["script"]],
            capture_output=True, timeout=5)
        assert result.returncode == 1

    def test_stay_down_exits_zero(self, wrapper_env):
        wrapper_env["stay_down"].write_text("12345")
        result = subprocess.run(
            ["bash", wrapper_env["script"]],
            capture_output=True, timeout=5)
        assert result.returncode == 0
        assert not wrapper_env["stay_down"].exists()

    def test_stay_down_is_one_shot(self, wrapper_env):
        wrapper_env["stay_down"].write_text("12345")
        # First run: exits 0 and removes the file
        subprocess.run(["bash", wrapper_env["script"]], capture_output=True, timeout=5)
        # Second run: no file, exits 1 (app would start)
        result = subprocess.run(
            ["bash", wrapper_env["script"]],
            capture_output=True, timeout=5)
        assert result.returncode == 1


class TestPostUpdateConfigRefs:
    """Guard that every config/mlx-server/*.yaml named in post-update.sh's loop exists in the repo."""

    def test_mlx_server_config_refs_exist(self):
        import re

        repo_root = Path(__file__).parent.parent
        script = (repo_root / "bin" / "post-update.sh").read_text()
        # Extract config names from `for conf in <name1> <name2>; do` loop
        m = re.search(r'for conf in ([^;]+);', script)
        assert m, "Expected a 'for conf in ...' loop in post-update.sh"
        names = [t for t in m.group(1).split() if t.endswith(".yaml")]
        assert names, "Expected at least one .yaml name in the for-conf loop in post-update.sh"
        mlx_dir = repo_root / "config" / "mlx-server"
        for name in names:
            assert (mlx_dir / name).exists(), (
                f"post-update.sh loops over {name} but config/mlx-server/{name} does not exist in the repo"
            )


class TestPostUpdateGlm52MigrationGate:
    """C1: the glm-5.2 → ds4 MLX-yaml migration must additionally require
    the ds4 binary to be present. Auto-update never runs install.sh, so a
    512GB machine that hasn't been provisioned with ds4 would otherwise have
    its working glm-5.2 MLX entry silently stripped with nothing to replace
    it. Runs the real migration block extracted verbatim out of
    post-update.sh (regex-sliced, like TestPostUpdateConfigRefs above)
    against a fake sysctl/HOME/REPO_DIR, so a regression in the actual
    script text fails this test — not a hand-copied reimplementation of it.
    """

    def _extract_migration_block(self):
        import re

        script = (Path(__file__).parent.parent / "bin" / "post-update.sh").read_text()
        m = re.search(
            r"(# One-shot migration.*?\nif \[ \"\$\(sysctl.*?\nfi\n)",
            script, re.DOTALL)
        assert m, "migration block not found in post-update.sh — did the anchor comment move?"
        return m.group(1)

    def _run(self, tmp_path, ds4_present, ram_gb=512):
        mlx_dir = tmp_path / "mlx-server"
        mlx_dir.mkdir()
        (mlx_dir / "config.yaml").write_text(
            "models:\n  - served_model_name: glm-5.2\n")

        ds4_dir = tmp_path / "ds4"
        if ds4_present:
            ds4_dir.mkdir()
            server_bin = ds4_dir / "ds4-server"
            server_bin.write_bytes(b"#!/bin/sh\n")
            server_bin.chmod(0o755)

        home_dir = tmp_path / "home"
        conf_dir = home_dir / ".config" / "local-models"
        conf_dir.mkdir(parents=True)
        (conf_dir / "network.conf").write_text(f'DS4_DIR="{ds4_dir}"\n')

        fake_bin = tmp_path / "fakebin"
        fake_bin.mkdir()
        sysctl = fake_bin / "sysctl"
        sysctl.write_text(
            "#!/bin/bash\n"
            f"echo {ram_gb * 1073741824}\n")
        sysctl.chmod(0o755)

        repo_dir = tmp_path / "repo" / "bin"
        repo_dir.mkdir(parents=True)
        migrate_marker = tmp_path / "migrate_ran"
        stub_migrate = repo_dir / "migrate-mlx-config.py"
        stub_migrate.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            f"open({str(migrate_marker)!r}, 'w').write('ran')\n"
            "sys.exit(0)\n")

        block = self._extract_migration_block()
        script_path = tmp_path / "run.sh"
        script_path.write_text(
            "#!/bin/bash\n"
            "set -euo pipefail\n"
            "log() { echo \"[test] $*\"; }\n"
            f'MLX_DIR="{mlx_dir}"\n'
            f'REPO_DIR="{tmp_path / "repo"}"\n'
            f'HOME="{home_dir}"\n'
            f"{block}\n")
        script_path.chmod(0o755)

        env = dict(os.environ)
        env["PATH"] = f"{fake_bin}:{env['PATH']}"
        result = subprocess.run(
            ["bash", str(script_path)],
            capture_output=True, text=True, timeout=10, env=env)
        return result, migrate_marker

    def test_migration_skipped_when_ds4_not_provisioned(self, tmp_path):
        """512GB tier, no ds4-server binary: migration must not run."""
        result, marker = self._run(tmp_path, ds4_present=False)
        assert result.returncode == 0, result.stderr
        assert not marker.exists(), (
            "migration ran even though ds4 isn't installed — "
            f"stdout={result.stdout!r} stderr={result.stderr!r}")

    def test_migration_runs_when_ds4_provisioned(self, tmp_path):
        """512GB tier, ds4-server present: migration proceeds as before."""
        result, marker = self._run(tmp_path, ds4_present=True)
        assert result.returncode == 0, result.stderr
        assert marker.exists(), (
            "migration should run once ds4-server is present — "
            f"stdout={result.stdout!r} stderr={result.stderr!r}")

    def test_migration_skipped_below_512gb_tier_even_with_ds4(self, tmp_path):
        """Belt-and-suspenders: the pre-existing RAM gate must still hold."""
        result, marker = self._run(tmp_path, ds4_present=True, ram_gb=128)
        assert result.returncode == 0, result.stderr
        assert not marker.exists()


class TestWarmTickWiring:
    """_on_warm_tick must thread the module-level ping_warm with the app's
    ports — an arg mismatch would only surface as a swallowed exception in
    a daemon thread at runtime."""

    def test_on_warm_tick_threads_ping_warm_with_ports(self):
        app = object.__new__(menubar.LocalModelsApp)
        app.mode = "server"
        app.servers_started = True
        app.conf = {}
        app.ollama_port, app.mlx_port = "11434", "8000"
        app.mlx_config_info = {}
        with patch.object(menubar, "load_profiles", return_value={}), \
             patch.object(menubar, "warm_ping_targets",
                          return_value=[("m:1b", "ollama")]), \
             patch.object(menubar.threading, "Thread") as mock_thread:
            app._on_warm_tick(None)
        assert mock_thread.call_args.kwargs["target"] is menubar.ping_warm
        assert mock_thread.call_args.kwargs["args"] == (
            [("m:1b", "ollama")], "11434", "8000")


class TestCopyPlaygroundUrl:
    """The copied Playground URL must carry the auth token: the page's API
    calls need it, and a phone that opens a tokenless link has nothing to
    save."""

    def _run_copy(self, token):
        app = object.__new__(menubar.LocalModelsApp)
        app.profile_port = 8101
        app.remote_access_enabled = True
        pbcopy_calls = []

        def fake_run(cmd, **kw):
            if cmd[0] == "tailscale":
                m = MagicMock(returncode=0)
                m.stdout = json.dumps({"Self": {"DNSName": "box.tail.ts.net."}})
                return m
            pbcopy_calls.append((cmd, kw))
            return MagicMock()

        with patch.object(menubar.subprocess, "run", side_effect=fake_run), \
             patch.object(menubar, "_AUTH_TOKEN", token), \
             patch.object(menubar.rumps, "notification"):
            app._copy_playground_url(None)
        assert pbcopy_calls and pbcopy_calls[0][0] == ["pbcopy"]
        return pbcopy_calls[0][1]["input"].decode()

    def test_copied_url_includes_auth_token(self):
        assert self._run_copy("sekret") == \
            "https://box.tail.ts.net:8101/tools#token=sekret"

    def test_copied_url_omits_empty_token(self):
        assert self._run_copy("") == "https://box.tail.ts.net:8101/tools"

    def test_remote_access_off_copies_nothing(self):
        """Tailscale serves the Playground only while Remote Access is on,
        so a link copied with it off can't open on the phone."""
        app = object.__new__(menubar.LocalModelsApp)
        app.profile_port = 8101
        app.remote_access_enabled = False
        with patch.object(menubar.subprocess, "run") as run, \
             patch.object(menubar.rumps, "notification") as notify:
            app._copy_playground_url(None)
        assert not any(c.args[0] == ["pbcopy"] for c in run.call_args_list)
        assert "Remote Access" in notify.call_args.args[2]

    @pytest.mark.parametrize("tailscale_status", [
        # What the menu bar hit: its Python decoded as ASCII, and a tailnet
        # device's name has a curly apostrophe.
        UnicodeDecodeError("ascii", b"\xe2", 0, 1, "ordinal not in range(128)"),
        MagicMock(returncode=1, stdout="", stderr="failed to connect"),
        MagicMock(returncode=0, stdout=json.dumps({"Self": {"DNSName": ""}})),
    ], ids=["undecodable", "failed", "no-name"])
    def test_no_tailscale_name_copies_nothing(self, tailscale_status):
        """A phone can't open a 127.0.0.1 link: that address is the phone
        itself. Without this Mac's Tailscale name there is no link to copy."""
        app = object.__new__(menubar.LocalModelsApp)
        app.profile_port = 8101
        app.remote_access_enabled = True

        def fake_run(cmd, **kw):
            if cmd[0] == "tailscale":
                if isinstance(tailscale_status, Exception):
                    raise tailscale_status
                return tailscale_status
            return MagicMock()

        with patch.object(menubar.subprocess, "run", side_effect=fake_run) as run, \
             patch.object(menubar, "_AUTH_TOKEN", "sekret"), \
             patch.object(menubar.rumps, "notification") as notify:
            app._copy_playground_url(None)
        assert not any(c.args[0] == ["pbcopy"] for c in run.call_args_list)
        assert "Tailscale name" in notify.call_args.args[2]


# ---------------------------------------------------------------------------
# bin/migrate-mlx-config.py — glm-5.2 → ds4 one-shot migration
# ---------------------------------------------------------------------------

def _load_migrate_module():
    path = Path(__file__).parent.parent / "bin" / "migrate-mlx-config.py"
    spec = importlib.util.spec_from_file_location("migrate_mlx_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SAMPLE_YAML = """\
server:
  host: "127.0.0.1"
  port: 8000

models:
  # Tiny model to verify server works
  - model_path: mlx-community/Llama-3.2-3B-Instruct-4bit
    model_type: lm
    served_model_name: llama-3b
    context_length: 8192

  # Frontier (512GB tier) — GLM-5.2, ~418GB at 4-bit
  - model_path: mlx-community/GLM-5.2-4bit
    model_type: lm
    served_model_name: glm-5.2
    context_length: 131072
    on_demand: true
    on_demand_idle_timeout: 300

  # User-added custom model — must survive untouched
  - model_path: mlx-community/My-Custom-7B
    model_type: lm
    served_model_name: my-custom
    context_length: 4096
"""


class TestMigrateMlxConfig:
    def test_removes_glm52_block_and_its_comment(self):
        mod = _load_migrate_module()
        out, removed = mod.remove_served_model(SAMPLE_YAML, "glm-5.2")
        assert removed is True
        assert "glm-5.2" not in out
        assert "GLM-5.2-4bit" not in out
        assert "Frontier (512GB tier)" not in out          # comment gone too

    def test_preserves_other_entries_including_user_custom(self):
        mod = _load_migrate_module()
        out, _ = mod.remove_served_model(SAMPLE_YAML, "glm-5.2")
        assert "served_model_name: llama-3b" in out
        assert "served_model_name: my-custom" in out
        assert "User-added custom model" in out

    def test_idempotent_second_run(self):
        """post-update.sh runs on every update; the second run must be a
        no-op, not a crash or a mangled file."""
        mod = _load_migrate_module()
        once, _ = mod.remove_served_model(SAMPLE_YAML, "glm-5.2")
        twice, removed = mod.remove_served_model(once, "glm-5.2")
        assert removed is False
        assert twice == once

    def test_cli_rewrites_file_and_exits_zero(self, tmp_path):
        cfg = tmp_path / "config.yaml"
        cfg.write_text(SAMPLE_YAML)
        script = Path(__file__).parent.parent / "bin" / "migrate-mlx-config.py"
        result = subprocess.run(
            ["python3", str(script), str(cfg), "glm-5.2"],
            capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        assert "glm-5.2" not in cfg.read_text()
        # And again — idempotent at the CLI level too.
        result = subprocess.run(
            ["python3", str(script), str(cfg), "glm-5.2"],
            capture_output=True, text=True, timeout=10)
        assert result.returncode == 0

    def test_cli_writes_timestamped_backup_before_first_modification(self, tmp_path):
        cfg = tmp_path / "config.yaml"
        cfg.write_text(SAMPLE_YAML)
        script = Path(__file__).parent.parent / "bin" / "migrate-mlx-config.py"
        result = subprocess.run(
            ["python3", str(script), str(cfg), "glm-5.2"],
            capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        backups = list(tmp_path.glob("config.yaml.pre-ds4-*"))
        assert len(backups) == 1, backups
        assert backups[0].read_text() == SAMPLE_YAML

    def test_cli_does_not_duplicate_backup_on_rerun(self, tmp_path):
        """post-update.sh re-runs this on every update; only the FIRST
        run's pre-migration state is worth keeping."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(SAMPLE_YAML)
        script = Path(__file__).parent.parent / "bin" / "migrate-mlx-config.py"
        subprocess.run(["python3", str(script), str(cfg), "glm-5.2"],
                       capture_output=True, text=True, timeout=10)
        subprocess.run(["python3", str(script), str(cfg), "glm-5.2"],
                       capture_output=True, text=True, timeout=10)
        backups = list(tmp_path.glob("config.yaml.pre-ds4-*"))
        assert len(backups) == 1, backups

    def test_no_backup_written_when_nothing_removed(self, tmp_path):
        cfg = tmp_path / "config.yaml"
        cfg.write_text(SAMPLE_YAML.replace("glm-5.2", "already-gone"))
        script = Path(__file__).parent.parent / "bin" / "migrate-mlx-config.py"
        result = subprocess.run(
            ["python3", str(script), str(cfg), "glm-5.2"],
            capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        assert list(tmp_path.glob("config.yaml.pre-ds4-*")) == []


class TestGlm52PatchRetired:
    """The pinned mlx-lm patch is retired by the ds4 ship. A dangling
    invocation of the deleted script would hard-fail install.sh on 512GB
    machines; a dangling doc reference sends users to a runbook that no
    longer exists."""

    def test_patch_script_deleted_and_unreferenced(self):
        repo = Path(__file__).parent.parent
        assert not (repo / "bin" / "apply-mlx-glm52-patch.sh").exists(), \
            "bin/apply-mlx-glm52-patch.sh should be deleted (retired by ds4)"
        offenders = []
        for sub in ("install.sh", "uninstall.sh", "CLAUDE.md", "README.md"):
            if "apply-mlx-glm52-patch" in (repo / sub).read_text():
                offenders.append(sub)
        for md in (repo / "docs").glob("*.md"):
            if "apply-mlx-glm52-patch" in md.read_text():
                offenders.append(str(md.relative_to(repo)))
        assert not offenders, f"stale glm52-patch references: {offenders}"

    def test_install_provisions_ds4_pinned(self):
        """install.sh must clone the PINNED commit (engine is weeks old;
        an unpinned clone ships whatever antirez pushed last night)."""
        text = (Path(__file__).parent.parent / "install.sh").read_text()
        assert "bd89932" in text
        assert "antirez/ds4" in text
        assert "GLM-5.2-UD-Q2_K_RoutedQ2K.gguf" in text
        assert "ds4flash.gguf" in text


class TestInstallDs4CloneSurvivesBranchDeletion:
    """install.sh pins ds4 by commit, but originally cloned by branch
    (`--branch glm5.2`). If that branch is deleted/renamed upstream (the
    repo is weeks old and still moving), the clone must still succeed by
    falling back to the default branch and fetching the pinned sha
    directly — the commit stays reachable even without the branch."""

    def test_branch_clone_failure_falls_back_to_default_branch_and_pinned_sha(self):
        text = (Path(__file__).parent.parent / "install.sh").read_text()
        assert "git clone --branch glm5.2" in text
        assert "cloning the default branch and checking out the pinned commit directly" in text
        assert 'git clone https://github.com/antirez/ds4 "$DS4_DIR"' in text
        assert 'fetch --quiet origin "$DS4_COMMIT"' in text


class TestInstallDs4GgufSizeVerification:
    """install.sh downloads a 244GiB file over hf; a truncated/corrupt
    download must not be silently treated as ready to serve."""

    def _extract_block(self):
        text = (Path(__file__).parent.parent / "install.sh").read_text()
        start = text.index('if hf download "$DS4_GGUF_REPO"')
        end_marker = '            fi\n        else\n            echo "  Warning: hf CLI unavailable'
        end = text.index(end_marker)
        block = text[start:end] + "            fi\n"
        assert "DS4_MODEL_BYTES" in block
        assert "failed-size-check" in block
        return block

    def _run(self, tmp_path, actual_bytes, expected_bytes, fake_hf_ok=True):
        gguf_dir = tmp_path / "gguf"
        gguf_dir.mkdir()
        gguf_file = "GLM-5.2-UD-Q2_K_RoutedQ2K.gguf"

        # Fake repo checkout: a stub lib/models.py with a controllable
        # DS4_MODEL_BYTES, so the test can exercise match/mismatch with
        # small files instead of a real 244GiB download.
        fake_repo = tmp_path / "fake_repo"
        (fake_repo / "lib").mkdir(parents=True)
        (fake_repo / "lib" / "__init__.py").write_text("")
        (fake_repo / "lib" / "models.py").write_text(
            f"DS4_MODEL_BYTES = {expected_bytes}\n")

        fake_bin = tmp_path / "fakebin"
        fake_bin.mkdir()
        hf_stub = fake_bin / "hf"
        if fake_hf_ok:
            hf_stub.write_text(
                "#!/bin/sh\n"
                f"python3 -c \"open('{gguf_dir}/{gguf_file}', 'wb').write(b'x' * {actual_bytes})\"\n"
                "exit 0\n")
        else:
            hf_stub.write_text("#!/bin/sh\nexit 1\n")
        hf_stub.chmod(0o755)

        script = (
            "#!/bin/bash\n"
            "set -u\n"
            f'DS4_GGUF_REPO="antirez/GLM-5.2-GGUF"\n'
            f'DS4_GGUF_FILE="{gguf_file}"\n'
            f'DS4_DIR="{tmp_path}"\n'
            f'REPO_DIR="{fake_repo}"\n'
            + self._extract_block()
        )
        script_path = tmp_path / "run.sh"
        script_path.write_text(script)
        script_path.chmod(0o755)

        env = dict(os.environ)
        env["PATH"] = f"{fake_bin}:{env['PATH']}"
        result = subprocess.run(
            ["bash", str(script_path)], capture_output=True, text=True,
            timeout=30, env=env)
        return result, gguf_dir / gguf_file, gguf_dir / f"{gguf_file}.failed-size-check"

    def test_matching_size_is_accepted(self, tmp_path):
        result, good_path, failed_path = self._run(
            tmp_path, actual_bytes=1000, expected_bytes=1000, fake_hf_ok=True)
        assert result.returncode == 0, result.stderr
        assert "size mismatch" not in result.stderr
        assert good_path.exists()
        assert not failed_path.exists()

    def test_mismatched_size_is_warned_and_marked_failed(self, tmp_path):
        result, good_path, failed_path = self._run(
            tmp_path, actual_bytes=1234, expected_bytes=1000, fake_hf_ok=True)
        assert result.returncode == 0, result.stderr
        assert "size mismatch" in result.stderr
        assert not good_path.exists()
        assert failed_path.exists()
        assert failed_path.read_bytes() == b"x" * 1234

    def test_hf_download_failure_short_circuits_before_size_check(self, tmp_path):
        result, good_path, failed_path = self._run(
            tmp_path, actual_bytes=0, expected_bytes=1000, fake_hf_ok=False)
        assert result.returncode == 0, result.stderr
        assert "download failed" in result.stdout
        assert not good_path.exists()
        assert not failed_path.exists()


class TestLiveCoverageGate:
    """bin/check-live-coverage.py — refuses a release whose live layer skipped.

    The suites that drive real Ollama/MLX/mflux calls skip when services are
    down or models aren't pulled, and pytest exits 0 either way. v1.5.0
    shipped a broken local_image through exactly that gap, so the gate has to
    distinguish "verified" from "declined to verify".
    """

    SCRIPT = Path(__file__).resolve().parent.parent / "bin" / "check-live-coverage.py"

    @staticmethod
    def _report(tmp_path, cases):
        """cases: list of (classname, skipped) -> junit xml path."""
        parts = ['<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">']
        for i, (classname, skipped) in enumerate(cases):
            body = "<skipped/>" if skipped else ""
            parts.append(f'<testcase classname="{classname}" name="t{i}">{body}</testcase>')
        parts.append("</testsuite></testsuites>")
        path = tmp_path / "junit.xml"
        path.write_text("".join(parts))
        return path

    def _run(self, report, *extra):
        return subprocess.run(
            [sys.executable, str(self.SCRIPT), str(report), *extra],
            capture_output=True, text=True)

    def test_passes_when_live_tests_executed(self, tmp_path):
        report = self._report(tmp_path, [
            ("tests.test_tools_correctness", False),
            ("tests.test_tools_smoke_laptop", False),
        ])
        result = self._run(report)
        assert result.returncode == 0, result.stderr
        assert "2 live test(s) executed" in result.stdout

    def test_fails_when_every_live_test_skipped(self, tmp_path):
        """The v1.5.0 scenario: green suite, nothing actually verified."""
        report = self._report(tmp_path, [
            ("tests.test_tools_correctness", True),
            ("tests.test_tools_smoke_laptop", True),
            ("tests.test_profile_server", False),
        ])
        result = self._run(report)
        assert result.returncode == 1
        assert "0 live test(s) ran" in result.stderr

    def test_unit_tests_alone_do_not_satisfy_the_gate(self, tmp_path):
        """A full green unit suite proves nothing about a live backend."""
        report = self._report(tmp_path, [
            ("tests.test_profile_server", False),
            ("tests.test_mcp_server", False),
            ("tests.test_core", False),
        ])
        assert self._run(report).returncode == 1

    def test_min_threshold_is_enforced(self, tmp_path):
        report = self._report(tmp_path, [("tests.test_tools_correctness", False)])
        assert self._run(report).returncode == 0
        assert self._run(report, "--min", "5").returncode == 1

    def test_missing_report_fails_closed(self, tmp_path):
        result = self._run(tmp_path / "nope.xml")
        assert result.returncode == 1
        assert "no junit report" in result.stderr

    def test_malformed_report_fails_closed(self, tmp_path):
        """An unreadable gate result is not a pass."""
        bad = tmp_path / "junit.xml"
        bad.write_text("<testsuites><unclosed>")
        result = self._run(bad)
        assert result.returncode == 1
        assert "unreadable" in result.stderr


class TestMcpDetectWrapper:
    """bin/local-models-mcp-detect launches this Mac's own MCP server, which
    runs only when this Mac isn't using the desktop's: offline, forced local,
    or with its token rejected. Pointing it at the desktop's MLX and Ollama
    reached them with no token."""

    def test_a_reachable_desktop_backend_is_not_used(self, tmp_path):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()

        def stub(name, body):
            path = bin_dir / name
            path.write_text(f"#!/bin/bash\n{body}\n")
            path.chmod(0o755)

        stub("tailscale", """echo '{"BackendState": "Running", "Peer": {"p": """
                          """{"HostName": "desk", "DNSName": "desk.tail.ts.net."}}}'""")
        stub("curl", "exit 0")
        stub("uv", 'echo "OLLAMA_URL=$OLLAMA_URL"; echo "MLX_URL=$MLX_URL"')
        conf = tmp_path / ".config" / "local-models"
        conf.mkdir(parents=True)
        (conf / "network.conf").write_text("TAILSCALE_HOSTNAME=desk\n")
        (conf / "mcp_auth_token").write_text("placeholder-token\n")

        out = subprocess.run(
            [str(Path(__file__).parent.parent / "bin" / "local-models-mcp-detect")],
            env={"HOME": str(tmp_path), "PATH": f"{bin_dir}:/usr/bin:/bin"},
            capture_output=True, text=True, check=True).stdout

        assert "OLLAMA_URL=http://localhost:11434" in out
        assert "MLX_URL=http://localhost:8000" in out
