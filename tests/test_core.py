"""Tests for pure/near-pure functions in app/menubar.py."""

import importlib
import importlib.util
import json
import os
import socket
import subprocess
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# The menubar module imports macOS-only packages (rumps, objc, AppKit, WebKit)
# at the top level. We mock them so tests run in any environment.
import sys

_MACOS_STUBS = {}
for mod_name in ("rumps", "objc", "AppKit", "WebKit"):
    if mod_name not in sys.modules:
        _MACOS_STUBS[mod_name] = MagicMock()
        sys.modules[mod_name] = _MACOS_STUBS[mod_name]

# objc.typedSelector must return a passthrough decorator
sys.modules["objc"].typedSelector = lambda sig: lambda fn: fn
# LocalModelsApp must be a real class for object.__new__; with a MagicMock
# base these tests only passed when another test module installed one first.
if "rumps" in _MACOS_STUBS:
    _MACOS_STUBS["rumps"].App = type("App", (), {})

import app.menubar as menubar


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_ts_cache():
    """Reset the Tailscale resolution cache between tests."""
    menubar._ts_cache.update({"ip": "", "ts": 0})
    yield


@pytest.fixture()
def mode_conf(tmp_path):
    """Provide a temp file to use as MODE_CONF."""
    path = tmp_path / "mode.conf"
    return path


# ---------------------------------------------------------------------------
# get_version
# ---------------------------------------------------------------------------

class TestGetVersion:
    def test_exact_tag(self):
        """Returns the tag name when HEAD is exactly on a tag."""
        with patch("app.menubar.subprocess") as mock_sub:
            mock_sub.check_output.return_value = "v1.0.0\n"
            mock_sub.DEVNULL = subprocess.DEVNULL
            assert menubar.get_version("HEAD") == "v1.0.0"

    def test_commits_past_tag(self):
        """Returns tag+distance when HEAD is past a tag."""
        with patch("app.menubar.subprocess") as mock_sub:
            mock_sub.check_output.return_value = "v1.0.0-3-gabcdef0\n"
            mock_sub.DEVNULL = subprocess.DEVNULL
            assert menubar.get_version("HEAD") == "v1.0.0+3"

    def test_returns_dev_on_failure(self):
        """Any subprocess error yields 'dev'."""
        with patch("app.menubar.subprocess") as mock_sub:
            mock_sub.check_output.side_effect = subprocess.CalledProcessError(1, "git")
            mock_sub.DEVNULL = subprocess.DEVNULL
            assert menubar.get_version("HEAD") == "dev"

    def test_no_tags(self):
        """Returns short hash when no tags exist."""
        with patch("app.menubar.subprocess") as mock_sub:
            mock_sub.check_output.return_value = "abcdef0\n"
            mock_sub.DEVNULL = subprocess.DEVNULL
            assert menubar.get_version("HEAD") == "abcdef0"


# ---------------------------------------------------------------------------
# load_network_conf
# ---------------------------------------------------------------------------

class TestLoadNetworkConf:
    def test_defaults_when_missing(self, tmp_path):
        """Returns defaults when file doesn't exist."""
        with patch.object(menubar, "NETWORK_CONF", str(tmp_path / "nope.conf")):
            conf = menubar.load_network_conf()
        assert conf["OLLAMA_PORT"] == "11434"
        assert conf["MLX_PORT"] == "8000"
        assert conf["PROBE_TIMEOUT"] == "2"
        assert conf["MODEL_SERVER_HOST"] == ""

    def test_parses_plain_values(self, tmp_path):
        path = tmp_path / "network.conf"
        path.write_text("MODEL_SERVER_HOST=myhost\nOLLAMA_PORT=9999\n")
        with patch.object(menubar, "NETWORK_CONF", str(path)):
            conf = menubar.load_network_conf()
        assert conf["MODEL_SERVER_HOST"] == "myhost"
        assert conf["OLLAMA_PORT"] == "9999"

    def test_strips_quotes(self, tmp_path):
        path = tmp_path / "network.conf"
        path.write_text('MODEL_SERVER_HOST="studio.tail12345.ts.net"\n')
        with patch.object(menubar, "NETWORK_CONF", str(path)):
            conf = menubar.load_network_conf()
        assert conf["MODEL_SERVER_HOST"] == "studio.tail12345.ts.net"

    def test_strips_single_quotes(self, tmp_path):
        path = tmp_path / "network.conf"
        path.write_text("MODEL_SERVER_HOST='studio'\n")
        with patch.object(menubar, "NETWORK_CONF", str(path)):
            conf = menubar.load_network_conf()
        assert conf["MODEL_SERVER_HOST"] == "studio"

    def test_skips_comments_and_blank_lines(self, tmp_path):
        path = tmp_path / "network.conf"
        path.write_text("# comment\n\nOLLAMA_PORT=5555\n")
        with patch.object(menubar, "NETWORK_CONF", str(path)):
            conf = menubar.load_network_conf()
        assert conf["OLLAMA_PORT"] == "5555"
        assert conf["MODEL_SERVER_HOST"] == ""


# ---------------------------------------------------------------------------
# resolve_desktop_tailscale
# ---------------------------------------------------------------------------

def _make_ts_status(hostname, ipv4="100.64.0.2", dns_name="studio.tail.ts.net."):
    return json.dumps({
        "BackendState": "Running",
        "Peer": {
            "abc123": {
                "HostName": hostname,
                "DNSName": dns_name,
                "TailscaleIPs": [ipv4, "fd7a::1"],
            }
        },
    })


class TestResolveDesktopTailscale:
    def test_finds_peer(self):
        result = MagicMock()
        result.returncode = 0
        result.stdout = _make_ts_status("studio")
        with patch("app.menubar.subprocess.run", return_value=result):
            ip, fqdn = menubar.resolve_desktop_tailscale("studio")
        assert ip == "100.64.0.2"
        assert fqdn == "studio.tail.ts.net"

    def test_empty_hostname_returns_empty(self):
        ip, fqdn = menubar.resolve_desktop_tailscale("")
        assert ip == ""
        assert fqdn == ""

    def test_missing_peer_returns_empty(self):
        result = MagicMock()
        result.returncode = 0
        result.stdout = _make_ts_status("other-host")
        with patch("app.menubar.subprocess.run", return_value=result):
            ip, fqdn = menubar.resolve_desktop_tailscale("studio")
        assert ip == ""
        assert fqdn == ""

    def test_cache_hit_avoids_subprocess(self):
        result = MagicMock()
        result.returncode = 0
        result.stdout = _make_ts_status("studio")
        with patch("app.menubar.subprocess.run", return_value=result) as mock_run:
            menubar.resolve_desktop_tailscale("studio")
            menubar.resolve_desktop_tailscale("studio")
            assert mock_run.call_count == 1

    def test_cache_expires(self):
        result = MagicMock()
        result.returncode = 0
        result.stdout = _make_ts_status("studio")
        with patch("app.menubar.subprocess.run", return_value=result) as mock_run:
            menubar.resolve_desktop_tailscale("studio")
            menubar._ts_cache["ts"] = time.time() - 60  # expire
            menubar.resolve_desktop_tailscale("studio")
            assert mock_run.call_count == 2

    def test_backend_not_running_returns_empty(self):
        result = MagicMock()
        result.returncode = 0
        result.stdout = json.dumps({"BackendState": "Stopped", "Peer": {}})
        with patch("app.menubar.subprocess.run", return_value=result):
            ip, fqdn = menubar.resolve_desktop_tailscale("studio")
        assert ip == ""

    def test_subprocess_failure_returns_empty(self):
        with patch("app.menubar.subprocess.run", side_effect=OSError("no tailscale")):
            ip, fqdn = menubar.resolve_desktop_tailscale("studio")
        assert ip == ""
        assert fqdn == ""


# ---------------------------------------------------------------------------
# probe_port
# ---------------------------------------------------------------------------

class TestProbePort:
    def test_open_port(self):
        """probe_port returns True for a port that is listening."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        try:
            assert menubar.probe_port(port) is True
        finally:
            srv.close()

    def test_closed_port(self):
        """probe_port returns False for a port nothing is listening on."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.close()
        assert menubar.probe_port(port) is False

    def test_custom_host(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        try:
            assert menubar.probe_port(port, host="127.0.0.1") is True
        finally:
            srv.close()


# ---------------------------------------------------------------------------
# load_force_local / save_force_local
# ---------------------------------------------------------------------------

class TestForceLocal:
    def test_default_is_false(self, tmp_path):
        with patch.object(menubar, "MODE_CONF", str(tmp_path / "missing.conf")):
            assert menubar.load_force_local() is False

    def test_roundtrip_true(self, tmp_path):
        path = tmp_path / "mode.conf"
        with patch.object(menubar, "MODE_CONF", str(path)):
            menubar.save_force_local(True)
            assert menubar.load_force_local() is True

    def test_roundtrip_false(self, tmp_path):
        path = tmp_path / "mode.conf"
        with patch.object(menubar, "MODE_CONF", str(path)):
            menubar.save_force_local(False)
            assert menubar.load_force_local() is False

    def test_creates_parent_dirs(self, tmp_path):
        path = tmp_path / "sub" / "dir" / "mode.conf"
        with patch.object(menubar, "MODE_CONF", str(path)):
            menubar.save_force_local(True)
            assert path.exists()
            assert menubar.load_force_local() is True

    def test_handles_quoted_value(self, tmp_path):
        path = tmp_path / "mode.conf"
        path.write_text('FORCE_LOCAL="true"\n')
        with patch.object(menubar, "MODE_CONF", str(path)):
            assert menubar.load_force_local() is True

    def test_handles_single_quoted_value(self, tmp_path):
        path = tmp_path / "mode.conf"
        path.write_text("FORCE_LOCAL='false'\n")
        with patch.object(menubar, "MODE_CONF", str(path)):
            assert menubar.load_force_local() is False


class TestComputerUseTask:
    def test_computer_use_in_special_tasks(self):
        from lib.models import SPECIAL_TASKS
        assert "computer_use" in SPECIAL_TASKS

    def test_computer_use_has_prefixes(self):
        from lib.models import SPECIAL_TASKS
        task = SPECIAL_TASKS["computer_use"]
        assert "label" in task
        assert "prefixes" in task
        assert len(task["prefixes"]) > 0

    def test_computer_use_matches_known_models(self):
        from lib.models import SPECIAL_TASKS
        prefixes = SPECIAL_TASKS["computer_use"]["prefixes"]
        assert any("ui-tars" in p for p in prefixes)
        assert any("fara" in p for p in prefixes)


class TestValidateNetworkConf:
    def test_empty_file_gets_defaults(self, tmp_path):
        from lib import models
        conf = tmp_path / "network.conf"
        conf.write_text("")
        template_dir = tmp_path / "config" / "local-models"
        template_dir.mkdir(parents=True)
        (template_dir / "network.conf").write_text("OLLAMA_PORT=11434\n")
        with patch.object(models, "NETWORK_CONF", conf), \
             patch.object(models, "CONFIG_DIR", tmp_path):
            warnings = models.validate_network_conf()
        assert any("missing or empty" in w for w in warnings)
        assert conf.stat().st_size > 0

    def test_non_numeric_port_repaired(self, tmp_path):
        from lib import models
        conf = tmp_path / "network.conf"
        conf.write_text("OLLAMA_PORT=11434abc\nMLX_PORT=8000\n")
        with patch.object(models, "NETWORK_CONF", conf), \
             patch.object(models, "CONFIG_DIR", tmp_path):
            warnings = models.validate_network_conf()
        assert any("non-numeric" in w for w in warnings)
        repaired = conf.read_text()
        assert "OLLAMA_PORT=11434" in repaired
        assert "abc" not in repaired

    def test_ram_with_suffix_repaired(self, tmp_path):
        from lib import models
        conf = tmp_path / "network.conf"
        conf.write_text("SERVER_RAM_GB=512GB\n")
        with patch.object(models, "NETWORK_CONF", conf), \
             patch.object(models, "CONFIG_DIR", tmp_path):
            warnings = models.validate_network_conf()
        assert any("non-numeric" in w for w in warnings)
        assert "SERVER_RAM_GB=512" in conf.read_text()

    def test_valid_config_no_warnings(self, tmp_path):
        from lib import models
        conf = tmp_path / "network.conf"
        conf.write_text("OLLAMA_PORT=11434\nMLX_PORT=8000\nSERVER_RAM_GB=512\n")
        with patch.object(models, "NETWORK_CONF", conf), \
             patch.object(models, "CONFIG_DIR", tmp_path):
            warnings = models.validate_network_conf()
        assert warnings == []

    def test_bad_json_prefs_warned(self, tmp_path):
        from lib import models
        conf = tmp_path / "network.conf"
        conf.write_text("OLLAMA_PORT=11434\n")
        prefs = tmp_path / "prefs.json"
        prefs.write_text("{broken json")
        with patch.object(models, "NETWORK_CONF", conf), \
             patch.object(models, "CONFIG_DIR", tmp_path), \
             patch.object(models, "MCP_PREFS_FILE", prefs):
            warnings = models.validate_network_conf()
        assert any("not valid JSON" in w for w in warnings)


class TestDs4Constants:
    def test_llm_backends_includes_all_three_chat_backends(self):
        from lib.models import LLM_BACKENDS
        assert LLM_BACKENDS == {"ollama", "mlx", "ds4"}

    def test_ds4_metadata_constants(self):
        # These hardcoded values feed BOTH discovery paths (MCP + profile
        # server); a typo here silently drops glm-5.2 from task lists
        # (TASK_FILTERS min_active_b/min_ctx gates) or corrupts memory math.
        from lib import models
        assert models.DS4_MODEL_NAME == "glm-5.2"
        assert models.DS4_MODEL_BYTES == 262_036_650_048
        assert models.DS4_TOTAL_PARAMS_B == 740
        assert models.DS4_ACTIVE_PARAMS_B == 32
        assert models.DS4_CONTEXT == 131072

    def test_ds4_live_context_prefers_live_value(self):
        from lib import models
        response = {"data": [{"id": "glm-5.2", "context_length": 131072}]}
        assert models.ds4_live_context(response) == 131072

    def test_ds4_live_context_falls_back_when_field_missing(self):
        from lib import models
        response = {"data": [{"id": "glm-5.2"}]}
        assert models.ds4_live_context(response) == models.DS4_CONTEXT

    def test_ds4_live_context_falls_back_when_id_does_not_match(self):
        from lib import models
        response = {"data": [{"id": "some-other-model", "context_length": 8192}]}
        assert models.ds4_live_context(response) == models.DS4_CONTEXT

    def test_ds4_live_context_falls_back_on_malformed_response(self):
        from lib import models
        assert models.ds4_live_context({}) == models.DS4_CONTEXT
        assert models.ds4_live_context({"data": "not-a-list"}) == models.DS4_CONTEXT
        assert models.ds4_live_context(
            {"data": [{"id": "glm-5.2", "context_length": "not-an-int"}]}
        ) == models.DS4_CONTEXT
        assert models.ds4_live_context(
            {"data": [{"id": "glm-5.2", "context_length": -1}]}
        ) == models.DS4_CONTEXT

    def test_ds4_live_context_reflects_a_ctx_launch_flag_change(self):
        # This is the regression case: a --ctx launch-flag drift must
        # surface through discovery, not disappear behind the constant.
        from lib import models
        response = {"data": [{"id": "glm-5.2", "context_length": 65536}]}
        assert models.ds4_live_context(response) == 65536

    def test_ds4_dir_default_and_override(self, tmp_path):
        from lib import models
        conf = tmp_path / "network.conf"
        conf.write_text('DS4_PORT=8002\nDS4_DIR="/opt/ds4"\n')
        with patch.object(models, "NETWORK_CONF", conf):
            assert models.ds4_dir() == Path("/opt/ds4")
        conf.write_text("DS4_PORT=8002\n")
        with patch.object(models, "NETWORK_CONF", conf):
            assert models.ds4_dir() == Path(
                "~/.local/share/super-puppy/ds4").expanduser()

    def test_ds4_installed_requires_server_binary(self, tmp_path):
        from lib import models
        conf = tmp_path / "network.conf"
        conf.write_text(f'DS4_DIR="{tmp_path}/ds4"\n')
        with patch.object(models, "NETWORK_CONF", conf):
            assert models.ds4_installed() is False
            (tmp_path / "ds4").mkdir()
            (tmp_path / "ds4" / "ds4-server").write_bytes(b"#!/bin/sh\n")
            assert models.ds4_installed() is True

    def test_ds4_port_repaired_when_non_numeric(self, tmp_path):
        from lib import models
        conf = tmp_path / "network.conf"
        conf.write_text("DS4_PORT=8002abc\n")
        with patch.object(models, "NETWORK_CONF", conf), \
             patch.object(models, "CONFIG_DIR", tmp_path):
            warnings = models.validate_network_conf()
        assert any("non-numeric" in w for w in warnings)
        assert "DS4_PORT=8002" in conf.read_text()

    def test_network_conf_template_has_ds4_keys(self):
        # _NETWORK_DEFAULTS "must match config/local-models/network.conf"
        # (lib/models.py comment) — this catches template drift.
        template = (Path(__file__).resolve().parent.parent
                    / "config" / "local-models" / "network.conf")
        content = template.read_text()
        assert "DS4_PORT=8002" in content
        assert "DS4_DIR=" in content


class TestDs4Menubar:
    def test_ds4_watchdog_threshold_is_generous(self):
        """ds4's cold load is ~70s. The MLX watchdog (60s) copied here
        would SIGKILL every legitimate load, forever. 300s matches the
        readiness deadline in start-local-models and _restart_ds4."""
        assert menubar.DS4_STUCK_LOADING_S == 300
        assert menubar.DS4_STUCK_LOADING_S > 70


class TestLayaFoundation:
    def test_decision_is_a_special_task_matched_by_laya(self):
        from lib.models import SPECIAL_TASKS
        assert "decision" in SPECIAL_TASKS
        assert "laya" in SPECIAL_TASKS["decision"]["prefixes"]

    def test_decision_not_an_llm_task(self):
        """decision must not go through the LLM task filters or backends —
        a typed-decision model and a chat model are not interchangeable."""
        from lib.models import TASK_FILTERS, LLM_BACKENDS
        assert "decision" not in TASK_FILTERS
        assert "laya" not in LLM_BACKENDS

    def test_laya_port_plumbed_into_network_conf(self):
        from lib.models import _NETWORK_DEFAULTS, _NUMERIC_KEYS
        assert _NETWORK_DEFAULTS.get("LAYA_PORT") == "8003"
        assert "LAYA_PORT" in _NUMERIC_KEYS

    def test_all_tiers_pick_laya_multilingual_for_decision(self):
        from lib.models import DEFAULT_PROFILES, LAYA_MULTILINGUAL_REPO
        for tier, prof in DEFAULT_PROFILES["profiles"].items():
            assert prof["tasks"].get("decision") == LAYA_MULTILINGUAL_REPO, tier

    def test_laya_repo_is_in_the_hf_autopull_set(self):
        """The decision pick is an HF repo (/ , no :), so profile_hf_models
        must fetch it via `hf download` — verified to populate the same
        cache laya.load() reads."""
        from lib.models import (DEFAULT_PROFILES, profile_hf_models,
                                LAYA_MULTILINGUAL_REPO)
        prof = DEFAULT_PROFILES["profiles"]["128gb"]
        assert LAYA_MULTILINGUAL_REPO in profile_hf_models(prof)

    def test_laya_is_not_an_ollama_pull(self):
        """The laya repo id must never be handed to `ollama pull`."""
        from lib.models import (DEFAULT_PROFILES, profile_ollama_models,
                                LAYA_MULTILINGUAL_REPO)
        prof = DEFAULT_PROFILES["profiles"]["128gb"]
        assert LAYA_MULTILINGUAL_REPO not in profile_ollama_models(prof)


def test_the_code_task_offers_qwen4():
    """The code filter names model families. Without Qwen4's, the 128GB
    preset's own code pick was missing from the Models page's code list."""
    from lib.models import TASK_FILTERS, model_matches_filter
    assert model_matches_filter("qwen4:35b-a3b-q4_K_M", 3.0, 1048576, TASK_FILTERS["code"])


class TestOllamaSampling:
    def test_qwen_tags_get_temperature_override(self):
        """Ollama's official qwen3.x tags bake temperature 1.0 (verified via
        `ollama show --modelfile`), hotter than Qwen's recommended ~0.7. The
        override brings them down; Ollama merges request options over the
        Modelfile, and top_p/top_k there are already correct so we leave them."""
        from lib.models import ollama_sampling
        for tag in ("qwen3.8:27b-mlx", "qwen3.8:27b",
                    "qwen3-coder-next:latest", "qwen3.8-uncensored:27b",
                    "qwen4:35b-a3b-nvfp4", "qwen4:35b-a3b-q4_K_M"):
            assert ollama_sampling(tag) == {"temperature": 0.7}, tag

    def test_non_qwen_models_untouched(self):
        """Only families with a known too-hot bake are overridden — everything
        else keeps its own defaults (empty dict = send nothing)."""
        from lib.models import ollama_sampling
        for tag in ("glm-5.2", "muse-glimmer:30b-mlx", "dolphin3:8b",
                    "qwen3-embedding:8b"):
            assert ollama_sampling(tag) == {}, tag

    def test_only_temperature_no_penalty(self):
        """Never inject presence_penalty — the playbook documents Qwen tags
        shipping 1.5 that truncates structured output; we only touch temp."""
        from lib.models import ollama_sampling
        assert set(ollama_sampling("qwen3.8:27b")) == {"temperature"}


class TestAutopull:
    def test_profile_ollama_models_classifies_like_install_sh(self):
        """Handing an HF repo id or an MLX/ds4 served-name to `ollama pull`
        would 500 — ':' tags are Ollama's, colon-less names are not."""
        from lib.models import DEFAULT_PROFILES, profile_ollama_models
        prof = DEFAULT_PROFILES["profiles"]["128gb"]
        assert profile_ollama_models(prof) == {
            "qwen3.8:27b-mlx", "qwen4:35b-a3b-q4_K_M",
            "qwen4:35b-a3b-nvfp4", "qwen3-embedding:8b",
        }

    def test_profile_ollama_models_namespaced_tag_is_ollamas(self):
        """A namespaced Ollama tag ("x/z-image-turbo:bf16") carries both
        ':' and '/' — install.sh and warm pings treat it as Ollama's, so
        autopull must too or a namespaced pick never converges."""
        from lib.models import profile_ollama_models
        assert profile_ollama_models({"tasks": {
            "unfiltered": "huihui_ai/dolphin3-abliterated:8b",
            "image_gen": "black-forest-labs/FLUX.2-klein-4B",
            "general": "qwen3.5-small",
        }}) == {"huihui_ai/dolphin3-abliterated:8b"}

    def test_profile_ollama_models_empty_profile(self):
        from lib.models import profile_ollama_models
        assert profile_ollama_models({}) == set()

    def test_profile_hf_models_is_the_install_sh_hf_set(self):
        """HF repo picks (no ':', has '/') are what install.sh downloads
        via `hf download` — image gen/edit, video, TTS, transcription. Ollama tags,
        namespaced Ollama tags, and bare MLX/ds4 names must not leak in:
        `hf download qwen3.8:27b` fails, and a namespaced Ollama tag
        looks deceptively like a repo id."""
        from lib.models import DEFAULT_PROFILES, profile_hf_models
        prof = DEFAULT_PROFILES["profiles"]["128gb"]
        assert profile_hf_models(prof) == {
            "inclusionAI/Ming-Image-0.2-Design",
            "black-forest-labs/flux-3-image-klein",
            # Fallback of the gated FLUX 3 edit pick.
            "black-forest-labs/FLUX.2-klein-4B",
            "AITRADER/Wan2.2-T2V-A14B-mlx-bf16",
            "mlx-community/fish-audio-drama-3-4bit",
            "mlx-community/cohere-transcribe-2.0-8bit",
            "convaiinnovations/laya-multilingual",
        }
        assert profile_hf_models({"tasks": {
            "unfiltered": "huihui_ai/dolphin3-abliterated:8b",
            "general": "qwen3.5-small",
        }}) == set()

    def test_gated_picks_bring_their_fallbacks(self):
        """A machine whose HF login hasn't accepted FLUX 3's license gets a
        401 for it; without its fallback on disk that tier has no image
        model at all. An ungated pick's fallbacks aren't downloaded."""
        from lib.models import profile_hf_models
        profile = {
            "tasks": {"image_edit": "black-forest-labs/flux-3-image-klein",
                      "image_gen": "inclusionAI/Ming-Image-0.2-Design"},
            "fallbacks": {"image_edit": ["black-forest-labs/FLUX.2-klein-4B"],
                          "image_gen": ["black-forest-labs/FLUX.2-klein-9B"]},
        }
        assert profile_hf_models(profile) == {
            "black-forest-labs/flux-3-image-klein",
            "inclusionAI/Ming-Image-0.2-Design",
            "black-forest-labs/FLUX.2-klein-4B",
        }

    def test_flux3_downloads_only_what_mflux_reads(self):
        """The repo's root carries a 23GB single-file checkpoint and
        variants/ that mflux never reads: unscoped, the pull is 43GB
        instead of 20GB."""
        from lib.models import FLUX3_KLEIN_REPO, hf_download_args
        assert hf_download_args(FLUX3_KLEIN_REPO) == [
            "--include", "text_encoder/*", "--include", "transformer/*", "--include", "vae/*"]
        assert hf_download_args("inclusionAI/Ming-Image-0.2-Design") == []

    def test_profile_mlx_subfolder_models_classification(self):
        """Subfolder served-names must be pulled by the local-dir path —
        handing one to `ollama pull` or `hf download` fails, and leaving
        it out means the pick never downloads (mlx-openai-server can't
        fetch a subfolder repo on demand)."""
        from lib.models import (DEFAULT_PROFILES,
                                profile_mlx_subfolder_models)
        prof = DEFAULT_PROFILES["profiles"]["128gb"]
        assert profile_mlx_subfolder_models(prof) == {
            "qwen3.8-uncensored-8bit"}
        assert profile_mlx_subfolder_models({"tasks": {
            "general": "qwen3.5-small",
            "vision": "qwen3.8:27b",
            "image_gen": "black-forest-labs/FLUX.2-klein-4B",
        }}) == set()
        assert profile_mlx_subfolder_models({}) == set()

    def test_mlx_subfolder_present_requires_every_indexed_shard(self, tmp_path):
        """`hf download --local-dir` materializes files one at a time, so
        an interrupted pull leaves a plausible-looking dir missing later
        shards — calling that 'present' would skip the resume forever and
        the model would die at load instead."""
        from lib.models import mlx_subfolder_dir, mlx_subfolder_present
        name = "qwen3.8-uncensored-8bit"
        assert not mlx_subfolder_present(name, tmp_path)
        d = mlx_subfolder_dir(name, tmp_path)
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "tokenizer_config.json").write_text("{}")
        (d / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {"a.weight": "model-00001-of-00002.safetensors",
                            "b.weight": "model-00002-of-00002.safetensors"}}))
        (d / "model-00001-of-00002.safetensors").write_bytes(b"x")
        (d / "model-00002-of-00002.safetensors").write_bytes(b"x")
        # All shards present but tokenizer.json missing — mlx-lm can't
        # load without it, so this must still read as absent.
        assert not mlx_subfolder_present(name, tmp_path)
        (d / "tokenizer.json").write_text("{}")
        assert mlx_subfolder_present(name, tmp_path)
        (d / "model-00002-of-00002.safetensors").unlink()
        assert not mlx_subfolder_present(name, tmp_path)

    def test_mlx_subfolder_present_corrupt_index_is_absent(self, tmp_path):
        """A truncated index (killed mid-write) must read as absent, not
        crash the menu bar's 4-minute tick."""
        from lib.models import mlx_subfolder_dir, mlx_subfolder_present
        name = "qwen3.8-uncensored-6bit"
        d = mlx_subfolder_dir(name, tmp_path)
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors.index.json").write_text('{"weight_map": {')
        assert not mlx_subfolder_present(name, tmp_path)

    def test_repo_mlx_config_matches_subfolder_mapping(self):
        """The YAML's $HOME-templated model_path and lib's SP_MODELS_DIR
        resolution are two hand-maintained sources of truth: if they
        drift, the auto-puller fills one dir while the server loads from
        another, and both look correct in isolation."""
        import yaml
        from lib.models import (MLX_SUBFOLDER_REPOS, SP_MODELS_DIR,
                                mlx_subfolder_dir)
        cfg = yaml.safe_load(
            (Path(__file__).parent.parent
             / "config" / "mlx-server" / "config.yaml").read_text())
        entries = {e.get("served_model_name"): e for e in cfg["models"]}
        home = str(Path.home())
        assert str(SP_MODELS_DIR).startswith(home)
        for name in MLX_SUBFOLDER_REPOS:
            entry = entries.get(name)
            assert entry, f"{name} missing from repo MLX config"
            expected = "$HOME" + str(mlx_subfolder_dir(name))[len(home):]
            assert entry["model_path"] == expected
            assert entry["model_type"] == "lm"
            assert entry["on_demand"] is True

    def test_uncensored_models_stay_out_of_general_pools(self):
        """ALWAYS_EXCLUDE must keep abliterated models from qualifying
        for code/general/reasoning — a picker falling back to one would
        silently serve unaligned output."""
        from lib.models import TASK_FILTERS, model_matches_filter
        for task in ("code", "general", "reasoning"):
            assert not model_matches_filter(
                "qwen3.8-uncensored-8bit", 27, 131072, TASK_FILTERS[task])

    def test_hf_repo_cached_detects_partial_downloads(self, tmp_path):
        """A killed `hf download` leaves *.incomplete blobs while the
        snapshot tree can look plausible — treating that as 'cached'
        would skip the pull forever and the task dies at dispatch
        (seen live: machiabeli/Qwen-Image-2512-4bit-MLX, 79MB of a
        multi-GB repo, 8 .incomplete blobs)."""
        import app.menubar as menubar
        repo = "org/model-9B"
        d = tmp_path / "models--org--model-9B"
        assert not menubar.hf_repo_cached(repo, hub_dir=tmp_path)
        (d / "blobs").mkdir(parents=True)
        (d / "snapshots" / "abc").mkdir(parents=True)
        (d / "blobs" / "aaaa").write_bytes(b"x")
        assert menubar.hf_repo_cached(repo, hub_dir=tmp_path)
        (d / "blobs" / "bbbb.incomplete").write_bytes(b"x")
        assert not menubar.hf_repo_cached(repo, hub_dir=tmp_path)

    def test_hf_repo_cached_ignores_partials_of_finished_files(self, tmp_path):
        """hf 2.x never resumes or deletes the partial a killed download
        leaves, so auto-pull judged a complete FLUX 3 missing and would
        have pulled it again every hour."""
        import app.menubar as menubar
        d = tmp_path / "models--org--model-9B"
        (d / "blobs").mkdir(parents=True)
        (d / "snapshots" / "abc").mkdir(parents=True)
        (d / "blobs" / "aaaa").write_bytes(b"xx")
        (d / "blobs" / "aaaa.4c4a7166.incomplete").write_bytes(b"x")
        assert menubar.hf_repo_cached("org/model-9B", hub_dir=tmp_path)
        (d / "blobs" / "bbbb.1626966c.incomplete").write_bytes(b"x")
        assert not menubar.hf_repo_cached("org/model-9B", hub_dir=tmp_path)

    def test_autopull_stream_handles_error_junk_and_success(self):
        """A full-disk error line must return False without raising (it
        feeds the retry cooldown), junk lines must be skipped, and only
        Ollama's explicit success status may report a completed pull."""
        import io
        import threading
        from unittest.mock import patch
        import app.menubar as menubar

        class Dummy:
            _autopull_current = None

            def __init__(self):
                self._autopull_cancel = threading.Event()

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def run(lines, cancel=False):
            d = Dummy()
            if cancel:
                d._autopull_cancel.set()
            resp = FakeResp(b"".join(l + b"\n" for l in lines))
            with patch.object(menubar.urllib.request, "urlopen",
                              return_value=resp):
                return menubar.LocalModelsApp._autopull_stream(
                    d, "http://localhost:1", "m:1")

        assert run([
            b"not json",
            b'{"total": 100, "completed": 50, "status": "pulling"}',
            b'{"status": "success"}',
        ]) is True
        assert run([b'{"error": "no space left on device"}']) is False
        assert run([b'{"total": 10, "completed": 10}']) is False
        # A user cancel must win even over a success line still in flight.
        assert run([b'{"status": "success"}'], cancel=True) is False

    def test_maybe_autopull_respects_auto_pull_flag(self):
        """AUTO_PULL=false must mean NO giant background downloads —
        the user's opt-out, mirroring AUTO_UPDATE."""
        from unittest.mock import patch
        import app.menubar as menubar
        app = object.__new__(menubar.LocalModelsApp)
        app.conf = {"AUTO_PULL": "false"}
        with patch.object(menubar.threading, "Thread") as mock_thread:
            app._maybe_autopull()
        mock_thread.assert_not_called()
        app.conf = {}
        with patch.object(menubar.threading, "Thread") as mock_thread:
            app._maybe_autopull()
        mock_thread.assert_called_once()

    def test_set_network_conf_value_preserves_user_content(self, tmp_path, monkeypatch):
        """network.conf is hand-edited: updating one key must not clobber
        comments or other keys, and a missing key is appended."""
        import lib.models as models
        conf = tmp_path / "network.conf"
        conf.write_text(
            "# user comment\n"
            'TAILSCALE_HOSTNAME="my-box"\n'
            "AUTO_PULL=true\n"
        )
        monkeypatch.setattr(models, "NETWORK_CONF", conf)
        monkeypatch.setattr(models, "CONFIG_DIR", tmp_path)
        models.set_network_conf_value("AUTO_PULL", "false")
        text = conf.read_text()
        assert "# user comment" in text
        assert 'TAILSCALE_HOSTNAME="my-box"' in text
        assert "AUTO_PULL=false" in text
        assert "AUTO_PULL=true" not in text
        models.set_network_conf_value("NEW_KEY", "1")
        assert "NEW_KEY=1" in conf.read_text()

    def test_autopull_due_skips_installed_and_cooling_failures(self):
        """A full disk or dead network must not retry-storm: a recent
        failure waits out the cooldown, a stale one is retried, and an
        installed model is never pulled again."""
        import app.menubar as menubar
        now = 100_000.0
        due = menubar.autopull_due(
            needed={"a:1", "b:1", "c:1", "d:1"},
            installed={"b:1"},
            failed_at={"c:1": now - 60, "d:1": now - 7200},
            now=now,
        )
        assert due == ["a:1", "d:1"]

    def test_autopull_due_nothing_missing(self):
        import app.menubar as menubar
        assert menubar.autopull_due(
            needed={"a:1"}, installed={"a:1"}, failed_at={}, now=0.0) == []


# Captured live from Homebrew's Ollama 0.40.20 pulling qwen4:35b-a3b-nvfp4.
OLLAMA_TOO_OLD_PULL_STREAM = [
    b'{"status":"pulling manifest"}',
    b'{"error":"pull model manifest: 412: \\nThe model you are attempting to '
    b'pull requires a newer version of Ollama.\\n\\nPlease download the latest '
    b'version at:\\n\\n\\thttps://ollama.com/download\\n"}',
]


@pytest.fixture()
def fake_ollama():
    """A real HTTP server speaking the three Ollama endpoints the version
    check reads. Tests set `.version`, `.tags`, and `.requires`."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = MagicMock()
    state.version = "0.40.21"
    state.tags = []
    state.requires = {}
    state.show_fails = set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/api/version":
                self._send({"version": state.version})
            elif self.path == "/api/tags":
                self._send({"models": [{"name": t} for t in state.tags]})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/api/show":
                self.send_error(404)
                return
            length = int(self.headers["Content-Length"])
            model = json.loads(self.rfile.read(length))["model"]
            if model in state.show_fails:
                self.send_error(500)
                return
            self._send({"requires": state.requires.get(model, ""),
                        "details": {}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.port = server.server_address[1]
    yield state
    server.shutdown()


def _version_check_app(port, active_tasks):
    app = object.__new__(menubar.LocalModelsApp)
    app.ollama_port = port
    app.ollama_version = ""
    app._ollama_outdated = {}
    app._ollama_outdated_notified = set()
    app._ollama_outdated_lock = threading.Lock()
    app._autopull_failed_at = {}
    app._autopull_cancel = threading.Event()
    app._autopull_start_notified = set()
    app._autopull_fail_notified = set()
    app._autopull_current = None
    app._autopull_lock = threading.Lock()
    app._autopull_thread = None
    app._ollama_takeover_notified = set()
    app.conf = {}
    app._profiles = {"active": "p", "profiles": {"p": {"tasks": active_tasks}}}
    # The real check runs `uv tool install mflux==<pin>` against the
    # developer's own tools whenever their mflux differs from the pin.
    app._ensure_mflux_version = lambda: None
    return app


def _no_hf_or_mlx_pulls():
    return (patch.object(menubar, "profile_hf_models", return_value=set()),
            patch.object(menubar, "profile_mlx_subfolder_models",
                         return_value=set()))


CELLAR_OLLAMA = "/opt/homebrew/Cellar/ollama/0.40.20/libexec/ollama"


@pytest.fixture()
def ollama_app(tmp_path):
    """A stand-in Ollama.app with an executable, patched in as OLLAMA_APP."""
    app_dir = tmp_path / "Ollama.app"
    exe = app_dir / "Contents/MacOS/Ollama"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    with patch.object(menubar, "OLLAMA_APP", str(app_dir)):
        yield str(app_dir)


class TestOllamaAppOwnsServer:
    """With Ollama.app installed, the app owns the server: it updates itself
    and passes its settings (context length) to the server it starts.
    Running PATH's `ollama serve` instead swapped in a stale Homebrew binary
    without those settings (seen live: 0.40.20 under a 0.40.21 app). A
    loaded Homebrew service (sh.brew.ollama, KeepAlive) can hold the port
    instead, and launchd respawns it the instant it's killed."""

    def test_app_counts_as_installed_only_with_its_executable(self, tmp_path):
        """A damaged or half-updated bundle must not take the app path:
        `open` on it fails and Ollama stays down."""
        bundle = tmp_path / "Ollama.app"
        bundle.mkdir()
        with patch.object(menubar, "OLLAMA_APP", str(bundle)), \
             patch.object(menubar.shutil, "which",
                          return_value="/opt/homebrew/bin/ollama"):
            assert not menubar.ollama_app_installed()
            assert menubar.ollama_restart_target() == "/opt/homebrew/bin/ollama"

    def test_restart_target_is_the_app_when_installed(self, ollama_app):
        assert menubar.ollama_app_installed()
        assert menubar.ollama_restart_target() == ollama_app

    def test_listener_binary_names_the_process_holding_the_port(self):
        """Advice has to follow what actually serves, not what Restart meant
        to launch."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            binary = menubar.ollama_listener_binary(s.getsockname()[1])
        assert "python" in binary.lower(), binary
        assert menubar.ollama_listener_binary(1) == ""

    def test_takeover_warning_when_homebrew_service_holds_the_port(self, ollama_app):
        """launchd respawns the service the moment Restart kills it, so
        only stopping the service gets the app back."""
        warning = menubar.ollama_takeover_warning(CELLAR_OLLAMA, brew_service=True)
        assert "brew services stop ollama" in warning

    def test_takeover_warning_for_a_stray_server_says_restart(self, ollama_app):
        warning = menubar.ollama_takeover_warning(CELLAR_OLLAMA, brew_service=False)
        assert "Restart Ollama" in warning and "brew services" not in warning

    def test_no_takeover_when_the_app_serves_or_is_absent(self, ollama_app, tmp_path):
        app_server = f"{ollama_app}/Contents/Resources/ollama"
        assert menubar.ollama_takeover_warning(app_server, brew_service=True) is None
        assert menubar.ollama_takeover_warning("", brew_service=True) is None
        with patch.object(menubar, "OLLAMA_APP", str(tmp_path / "absent.app")):
            assert menubar.ollama_takeover_warning(
                CELLAR_OLLAMA, brew_service=True) is None

    def test_update_advice_follows_the_serving_binary(self, ollama_app, tmp_path):
        """Advising "update the app" while Homebrew's service serves sent
        the user around a loop: the app was already current."""
        app_server = f"{ollama_app}/Contents/Resources/ollama"
        assert "Ollama app" in menubar.ollama_update_advice(
            app_server, brew_service=False)
        advice = menubar.ollama_update_advice(CELLAR_OLLAMA, brew_service=True)
        assert "brew services stop ollama" in advice
        assert "Check for Updates" not in advice
        with patch.object(menubar, "OLLAMA_APP", str(tmp_path / "absent.app")):
            assert "brew upgrade ollama" in menubar.ollama_update_advice(
                CELLAR_OLLAMA, brew_service=False)
            assert "brew services restart ollama" in menubar.ollama_update_advice(
                CELLAR_OLLAMA, brew_service=True)
            assert menubar.ollama_update_advice("", brew_service=False)

    def test_ownership_check_warns_once_per_serving_binary(self, ollama_app):
        """Periodic checks stay quiet after one warning; right after a
        Restart that didn't take, the user is told again."""
        app = object.__new__(menubar.LocalModelsApp)
        app.ollama_port = 11434
        app._ollama_takeover_notified = set()
        with patch.object(menubar, "ollama_listener_binary",
                          return_value=CELLAR_OLLAMA), \
             patch.object(menubar, "brew_ollama_service_loaded",
                          return_value=True), \
             patch.object(menubar.rumps, "notification") as notify:
            app._check_ollama_ownership()
            app._check_ollama_ownership()
            assert notify.call_count == 1
            app._check_ollama_ownership(always=True)
            assert notify.call_count == 2
        assert "brew services stop ollama" in notify.call_args.args[2]


def _restart_app():
    app = object.__new__(menubar.LocalModelsApp)
    app.ollama_port = 11434
    app._last_restart_attempt = 0
    app._update_menu = lambda: None
    app.refresh = lambda _: None
    app._check_ollama_ownership = lambda always=False: None
    app._check_ollama_requirements = lambda: None
    return app


def _run_restart(app, script_returncode=0, script_output=""):
    """Run Restart Ollama synchronously, recording the commands it would run
    (running them for real would kill the developer's own Ollama)."""
    commands = []

    def fake_run(cmd, **kw):
        commands.append(cmd)
        rc = script_returncode if cmd[0].endswith("start-local-models") else 1
        return subprocess.CompletedProcess(cmd, rc, stdout=script_output, stderr="")

    with patch.object(menubar.subprocess, "run", fake_run), \
         patch.object(menubar.subprocess, "Popen") as popen, \
         patch.object(menubar, "process_is_running", return_value=False), \
         patch.object(menubar.time, "sleep"), \
         patch.object(menubar.threading, "Thread",
                      lambda target, daemon: types.SimpleNamespace(start=target)), \
         patch.object(menubar.rumps, "notification") as notify:
        app._restart_ollama(None)
    return commands, popen, notify


class TestRestartOllama:
    def test_restart_starts_ollama_the_way_startup_does(self, ollama_app):
        """One launch path: Restart stops Ollama and runs start-local-models,
        so it can't drift back to PATH's `ollama serve` with the app installed."""
        commands, popen, _ = _run_restart(_restart_app())
        # --local: without it the script starts nothing while this Mac is
        # using the desktop, and Ollama would stay stopped.
        assert any(c[0].endswith("start-local-models") and c[1:] == ["--local"] for c in commands)
        popen.assert_not_called()
        assert not any(c[:2] == ["ollama", "serve"] or c[0] == "open"
                       for c in commands)

    def test_restart_kills_only_the_app_process(self, ollama_app):
        """`pkill -f Ollama.app` matched any command line that mentions the
        bundle: shells, editors, other agents working in this repo."""
        commands, _, _ = _run_restart(_restart_app())
        patterns = [c[2] for c in commands if c[:2] == ["pkill", "-f"]]
        assert patterns
        assert all(p.startswith(f"{ollama_app}/Contents/MacOS/") for p in patterns)

    def test_restart_holds_off_the_auto_restart(self, ollama_app):
        """A refresh tick inside the down window would otherwise run
        start-local-models concurrently and kill the app Restart launched."""
        app = _restart_app()
        _run_restart(app)
        assert time.time() - app._last_restart_attempt < 5

    def test_restart_failure_is_reported(self, ollama_app):
        _, _, notify = _run_restart(
            _restart_app(), script_returncode=1,
            script_output="  ERROR: could not launch Ollama.app (no GUI session?).\n")
        assert notify.call_args.args[1] == "Ollama restart failed"
        assert "could not launch" in notify.call_args.args[2]


class TestOllamaVersionCheck:
    """A profile pick can need a newer Ollama than the machine runs (Qwen4
    needs 0.40.21). Without this check the fleet sees only "Model download
    failed", or chat errors when an older binary ends up serving."""

    @pytest.fixture(autouse=True)
    def _no_host_lookups(self):
        """Advice reads the host's listener and launchd; pin both."""
        with patch.object(menubar, "ollama_listener_binary", return_value=""), \
             patch.object(menubar, "brew_ollama_service_loaded",
                          return_value=False):
            yield

    def test_shortfalls_compare_versions_numerically(self):
        """"0.40.9" sorts after "0.40.21" as a string; comparing that way
        would flag the wrong models in both directions."""
        assert menubar.ollama_requirement_shortfalls("0.40.9", {
            "new:1": "0.40.21", "old:1": "0.32.12",
            "same:1": "0.40.9", "unknown:1": "",
        }) == {"new:1": "0.40.21"}
        assert menubar.ollama_requirement_shortfalls(
            "0.40.21", {"a:1": "0.40.9"}) == {}

    def test_shortfalls_treat_prerelease_as_its_release(self):
        assert menubar.ollama_requirement_shortfalls(
            "0.40.21-rc1", {"a:1": "0.40.21"}) == {}

    def test_shortfalls_skip_unknown_server_versions(self):
        """Source builds report "0.0.0" (upstream version/version.go);
        flagging every model on one would be a false alarm."""
        for unknown in ("0.0.0", "dev", ""):
            assert menubar.ollama_requirement_shortfalls(
                unknown, {"a:1": "0.40.21"}) == {}, unknown

    def test_autopull_stream_raises_on_ollama_too_old(self):
        """Ollama's 412 refusal is not a transient failure: the user has to
        update Ollama, so it must not fold into the generic failure path."""
        import io

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        dummy = MagicMock()
        dummy._autopull_cancel = threading.Event()
        resp = FakeResp(b"".join(l + b"\n" for l in OLLAMA_TOO_OLD_PULL_STREAM))
        with patch.object(menubar.urllib.request, "urlopen", return_value=resp):
            with pytest.raises(menubar.OllamaTooOldError):
                menubar.LocalModelsApp._autopull_stream(
                    dummy, "http://localhost:1", "qwen4:35b-a3b-nvfp4")

    def test_check_flags_installed_model_and_notifies_once(self, fake_ollama):
        """The Restart-Ollama trap: an older binary comes up under models it
        can't run. /api/show's `requires` names the version needed."""
        fake_ollama.version = "0.40.20"
        fake_ollama.tags = ["qwen4:35b-a3b-nvfp4", "qwen3.8:27b", "extra:1"]
        fake_ollama.requires = {"qwen4:35b-a3b-nvfp4": "0.40.21",
                                "qwen3.8:27b": "0.32.12",
                                "extra:1": "9.9.9"}
        app = _version_check_app(fake_ollama.port, {
            "long_context": "qwen4:35b-a3b-nvfp4", "vision": "qwen3.8:27b"})
        with patch.object(menubar, "load_profiles", return_value=app._profiles), \
             patch.object(menubar.rumps, "notification") as notify:
            app._check_ollama_requirements()
            app._check_ollama_requirements()
        assert app.ollama_version == "0.40.20"
        assert app._ollama_outdated == {"qwen4:35b-a3b-nvfp4": "0.40.21"}
        notify.assert_called_once()
        body = notify.call_args.args[2]
        assert "0.40.20" in body and "0.40.21" in body
        assert "qwen4:35b-a3b-nvfp4" in body

    def test_upgrade_clears_stale_verdicts_and_retry_cooldown(self, fake_ollama):
        """After the user updates Ollama, a refused pull must retry on the
        next warm tick, not wait out the hour-long failure cooldown."""
        fake_ollama.version = "0.40.21"
        app = _version_check_app(fake_ollama.port, {
            "long_context": "qwen4:35b-a3b-nvfp4"})
        app.ollama_version = "0.40.20"
        app._ollama_outdated = {"qwen4:35b-a3b-nvfp4": ""}
        app._autopull_failed_at = {"qwen4:35b-a3b-nvfp4": time.time(),
                                   "other:1": time.time()}
        with patch.object(menubar, "load_profiles", return_value=app._profiles), \
             patch.object(menubar.rumps, "notification") as notify:
            app._check_ollama_requirements()
        assert app.ollama_version == "0.40.21"
        assert app._ollama_outdated == {}
        assert "qwen4:35b-a3b-nvfp4" not in app._autopull_failed_at
        assert "other:1" in app._autopull_failed_at
        notify.assert_not_called()

    def test_pull_refusal_survives_check_on_same_version(self, fake_ollama):
        """A refused (never-pulled) model has no /api/show to consult, so
        the periodic check must not clear it while the server is unchanged."""
        fake_ollama.version = "0.40.20"
        fake_ollama.tags = ["qwen3.8:27b"]
        app = _version_check_app(fake_ollama.port, {
            "long_context": "qwen4:35b-a3b-nvfp4", "vision": "qwen3.8:27b"})
        app.ollama_version = "0.40.20"
        app._ollama_outdated = {"qwen4:35b-a3b-nvfp4": ""}
        with patch.object(menubar, "load_profiles", return_value=app._profiles), \
             patch.object(menubar.rumps, "notification"):
            app._check_ollama_requirements()
        assert app._ollama_outdated == {"qwen4:35b-a3b-nvfp4": ""}

    def test_autopull_refusal_notifies_update_not_download_failed(self, fake_ollama):
        """What the user sees when the fleet's Ollama is too old for a new
        pick: an update instruction naming the running version."""
        fake_ollama.version = "0.40.20"
        fake_ollama.tags = ["qwen3.8:27b"]
        app = _version_check_app(fake_ollama.port, {
            "long_context": "qwen4:35b-a3b-nvfp4", "vision": "qwen3.8:27b"})
        app._autopull_cancel = threading.Event()
        app._autopull_start_notified = set()
        app._autopull_fail_notified = set()
        app._autopull_current = None

        def refuse(base, name):
            raise menubar.OllamaTooOldError(name)

        with patch.object(menubar, "load_profiles", return_value=app._profiles), \
             patch.object(menubar, "profile_hf_models", return_value=set()), \
             patch.object(menubar, "profile_mlx_subfolder_models",
                          return_value=set()), \
             patch.object(menubar.LocalModelsApp, "_autopull_stream",
                          lambda self, base, name: refuse(base, name)), \
             patch.object(menubar.rumps, "notification") as notify:
            app._autopull_worker()
        subtitles = [c.args[1] for c in notify.call_args_list]
        assert "Model download failed" not in subtitles
        assert "Ollama needs an update" in subtitles
        assert app._ollama_outdated == {"qwen4:35b-a3b-nvfp4": ""}
        assert "qwen4:35b-a3b-nvfp4" in app._autopull_failed_at

    def test_refusal_is_recorded_under_the_version_that_refused(self, fake_ollama):
        """A batch can run for hours; if the server is updated mid-batch, the
        refusal must not be pinned on the new version ("0.40.21 is too
        old") with its retry cooldown left standing."""
        fake_ollama.version = "0.40.20"
        fake_ollama.tags = ["other:1"]
        app = _version_check_app(fake_ollama.port, {
            "long_context": "a:1", "general": "b:1", "vision": "other:1"})

        def pull(self, base, name):
            if name == "a:1":
                raise menubar.OllamaTooOldError(name)
            fake_ollama.version = "0.40.21"
            return True

        hf, mlx = _no_hf_or_mlx_pulls()
        with patch.object(menubar, "load_profiles", return_value=app._profiles), \
             hf, mlx, patch.object(menubar.LocalModelsApp, "_autopull_stream", pull), \
             patch.object(menubar.rumps, "notification") as notify:
            app._autopull_worker()
            bodies = [c.args[2] for c in notify.call_args_list
                      if c.args[1] == "Ollama needs an update"]
            assert len(bodies) == 1 and "Ollama 0.40.20 " in bodies[0]
            app._check_ollama_requirements()
        assert app.ollama_version == "0.40.21"
        assert app._ollama_outdated == {}
        assert "a:1" not in app._autopull_failed_at

    def test_profile_switch_drops_verdicts_for_unused_models(self, fake_ollama):
        """A warning about a model the active profile no longer uses is a
        false alarm that would never clear on its own."""
        fake_ollama.version = "0.40.20"
        fake_ollama.tags = ["qwen4:35b-a3b-nvfp4", "qwen3.8:27b"]
        fake_ollama.requires = {"qwen4:35b-a3b-nvfp4": "0.40.21"}
        app = _version_check_app(fake_ollama.port, {"vision": "qwen3.8:27b"})
        app.ollama_version = "0.40.20"
        app._ollama_outdated = {"qwen4:35b-a3b-nvfp4": "0.40.21",
                                "never-pulled:1": ""}
        with patch.object(menubar, "load_profiles", return_value=app._profiles), \
             patch.object(menubar.rumps, "notification"):
            app._check_ollama_requirements()
        assert app._ollama_outdated == {}

    def test_one_failing_show_does_not_stall_the_check(self, fake_ollama):
        """One broken manifest must not freeze the check: the upgrade still
        has to clear old verdicts and release the refused pull."""
        fake_ollama.version = "0.40.21"
        fake_ollama.tags = ["broken:1", "qwen3.8:27b"]
        fake_ollama.show_fails = {"broken:1"}
        app = _version_check_app(fake_ollama.port, {
            "code": "broken:1", "vision": "qwen3.8:27b",
            "long_context": "qwen4:35b-a3b-nvfp4"})
        app.ollama_version = "0.40.20"
        app._ollama_outdated = {"qwen4:35b-a3b-nvfp4": ""}
        app._autopull_failed_at = {"qwen4:35b-a3b-nvfp4": time.time()}
        with patch.object(menubar, "load_profiles", return_value=app._profiles), \
             patch.object(menubar.rumps, "notification"):
            app._check_ollama_requirements()
        assert app.ollama_version == "0.40.21"
        assert app._ollama_outdated == {}
        assert app._autopull_failed_at == {}

    def test_notification_advice_follows_the_serving_binary(self, fake_ollama, tmp_path):
        fake_ollama.version = "0.40.20"
        fake_ollama.tags = ["qwen4:35b-a3b-nvfp4"]
        fake_ollama.requires = {"qwen4:35b-a3b-nvfp4": "0.40.21"}
        app = _version_check_app(fake_ollama.port, {
            "long_context": "qwen4:35b-a3b-nvfp4"})
        with patch.object(menubar, "load_profiles", return_value=app._profiles), \
             patch.object(menubar, "OLLAMA_APP", str(tmp_path / "absent.app")), \
             patch.object(menubar, "ollama_listener_binary",
                          return_value=CELLAR_OLLAMA), \
             patch.object(menubar.rumps, "notification") as notify:
            app._check_ollama_requirements()
        assert "brew upgrade ollama" in notify.call_args.args[2]

    def test_upgrade_repulls_refused_model_in_the_same_tick(self, fake_ollama):
        """The check must run before the puller on a tick, or the upgrade's
        cooldown release only takes effect a tick later."""
        fake_ollama.version = "0.40.21"
        fake_ollama.tags = ["other:1"]
        app = _version_check_app(fake_ollama.port, {
            "long_context": "q:1", "vision": "other:1"})
        app.ollama_version = "0.40.20"
        app._ollama_outdated = {"q:1": ""}
        app._autopull_failed_at = {"q:1": time.time()}
        pulled = []
        hf, mlx = _no_hf_or_mlx_pulls()
        with patch.object(menubar, "load_profiles", return_value=app._profiles), \
             hf, mlx, patch.object(menubar.LocalModelsApp, "_autopull_stream",
                                   lambda self, base, name: pulled.append(name) or True), \
             patch.object(menubar.rumps, "notification"):
            app._check_ollama_then_autopull()
            app._autopull_thread.join(timeout=10)
        assert pulled == ["q:1"]


class TestModelHasVision:
    def test_model_info_vision_keys_signal_vision(self):
        """GGUF vision models carry the vision tower; Ollama exposes it
        as `<arch>.vision.*` model_info keys. This is the honest signal."""
        from lib.models import model_has_vision
        assert model_has_vision(
            "qwen3.6:27b",
            ollama_model_info={"qwen35.vision.embedding_length": 1280},
        )
        assert model_has_vision(
            "qwen2-vl",
            ollama_model_info={"qwen2vl.vision.image_size": 448},
        )

    def test_mlx_tag_without_vision_tower_is_not_vision(self):
        """Ollama's MLX-converted tags advertise capabilities:[vision]
        but ship no vision tower — model_info has zero vision keys and
        the model silently ignores images. It must NOT be treated as
        vision-capable, or a loud error becomes silent hallucination."""
        from lib.models import model_has_vision
        assert not model_has_vision(
            "qwen3.6:27b-mlx-bf16",
            ollama_model_info={"qwen35.context_length": 262144},
        )

    def test_name_heuristic_still_works(self):
        from lib.models import model_has_vision
        assert model_has_vision("qwen3-vl:7b")
        assert not model_has_vision("nemotron:9b")

    def test_projector_info_signals_vision(self):
        """Ollama ≥0.32 ships some vision encoders as a separate projector
        blob (qwen3.8): model_info has zero vision keys and the honest
        signal moves to /api/show's projector_info block (verified live,
        Ollama 0.32.12 — qwen3.8:27b described a test image correctly)."""
        from lib.models import model_has_vision
        assert model_has_vision(
            "qwen3.8:27b",
            ollama_model_info={"qwen35.context_length": 262144},
            ollama_projector_info={
                "clip.has_vision_encoder": True,
                "clip.projector_type": "qwen3vl_merger",
            },
        )

    def test_absent_or_non_vision_projector_is_not_vision(self):
        """Encoder-less tags return projector_info: null, and detection
        stays structural regardless of engine improvements — the
        capabilities array still must not win. A non-vision projector
        (a future audio mmproj) must not count either, even when it
        carries an explicit `clip.has_vision_encoder: False` — llama.cpp
        mmproj metadata routinely ships both encoder booleans, and the
        key name alone contains "vision"."""
        from lib.models import model_has_vision
        assert not model_has_vision(
            "qwen3.6:27b-mlx",
            ollama_model_info={"qwen35.context_length": 262144},
            ollama_projector_info=None,
        )
        assert not model_has_vision(
            "some-audio:7b",
            ollama_model_info={},
            ollama_projector_info={"clip.has_audio_encoder": True},
        )
        assert not model_has_vision(
            "some-audio:7b",
            ollama_model_info={},
            ollama_projector_info={
                "clip.has_vision_encoder": False,
                "clip.has_audio_encoder": True,
            },
        )


class TestMlxVlmDispatch:
    _SAMPLE = (
        "Fetching 13 files: 100%\n"
        "==========\n"
        "Files: ['/tmp/ui.png'] \n\n"
        "Prompt: <|im_start|>user\n"
        "...Click the Submit button.<|im_end|>\n"
        "<|im_start|>assistant\n\n\n"
        "<answer>\nClick(box=(529,719))\n</answer>\n\n"
        "==========\n"
        "Prompt: 697 tokens\nGeneration: 19 tokens\nPeak memory: 18.6 GB\n"
    )

    def test_parse_output_extracts_generation(self):
        from lib.mlx_vlm import parse_output
        out = parse_output(self._SAMPLE)
        assert "Click(box=(529,719))" in out
        assert "Submit button" not in out
        assert "tokens" not in out and "Peak memory" not in out

    def test_image_dimensions_png(self, tmp_path):
        import struct
        from lib.mlx_vlm import image_dimensions
        png = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
               + struct.pack(">II", 800, 600))
        f = tmp_path / "x.png"
        f.write_bytes(png)
        assert image_dimensions(f) == (800, 600)

    def test_normalize_grounding_denormalizes_to_pixels(self):
        import json
        from lib.mlx_vlm import normalize_grounding
        # 529,719 in 0-1000 space on a 1000x700 image -> (529, 503)
        out = normalize_grounding("<answer>Click(box=(529,719))</answer>", 1000, 700)
        action = json.loads(out)[0]
        assert action["action"] == "click"
        assert action["x"] == 529
        assert action["y"] == 503

    def test_normalize_grounding_passes_through_unknown(self):
        from lib.mlx_vlm import normalize_grounding
        raw = "I cannot determine where to click."
        assert normalize_grounding(raw, 1000, 700) == raw

    def test_normalize_grounding_reads_bracketed_pair(self):
        """UI-Venus-1.5 emits `[x, y]` as often as `Click(box=(x,y))` —
        same 0-1000 space, brackets instead of parens. Live output:
        `<answer> [280, 633] </answer>`."""
        import json
        from lib.mlx_vlm import normalize_grounding
        out = normalize_grounding("<answer> [280, 633] </answer>", 400, 400)
        action = json.loads(out)[0]
        assert (action["x"], action["y"]) == (112, 253)

    def test_normalize_grounding_reads_fractional_coords(self):
        """The same model also answers in 0-1 fractional space. Live
        output for 'click the center': `<answer> [0.5, 0.5] </answer>`.
        Dividing those by 1000 lands every click on the top-left pixel."""
        import json
        from lib.mlx_vlm import normalize_grounding
        out = normalize_grounding("<answer> [0.5, 0.5] </answer>", 400, 400)
        action = json.loads(out)[0]
        assert (action["x"], action["y"]) == (200, 200)

    def test_normalize_grounding_ignores_coords_in_think_block(self):
        """The <think> block is scratch work and routinely contains
        numbers — including wrong ones. Only <answer> is the model's
        actual output; parsing think first grounds the click on prose."""
        import json
        from lib.mlx_vlm import normalize_grounding
        raw = ("<think> The button might be near (900,900), but checking "
               "the layout again it is higher up. </think>\n"
               "<answer> Click(box=(100,200)) </answer>")
        action = json.loads(normalize_grounding(raw, 400, 400))[0]
        assert (action["x"], action["y"]) == (40, 80)

    def test_repo_for_resolves_served_name(self, tmp_path):
        from lib.mlx_vlm import repo_for
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n"
            "  - served_model_name: ui-venus\n"
            "    model_path: mlx-community/UI-Venus-1.5-8B-bf16\n")
        assert repo_for("ui-venus", cfg) == "mlx-community/UI-Venus-1.5-8B-bf16"
        assert repo_for("unknown", cfg) == "unknown"


class TestVideoTask:
    def test_video_in_special_tasks(self):
        from lib.models import SPECIAL_TASKS
        assert "video" in SPECIAL_TASKS

    def test_video_has_prefixes(self):
        from lib.models import SPECIAL_TASKS
        task = SPECIAL_TASKS["video"]
        assert "label" in task
        assert "prefixes" in task
        assert len(task["prefixes"]) > 0

    def test_video_prefixes_match_known_models(self):
        from lib.models import SPECIAL_TASKS
        prefixes = SPECIAL_TASKS["video"]["prefixes"]
        test_names = ["wan2.2-i2v", "ltx-video-2b", "Wan2.1-T2V"]
        for name in test_names:
            assert any(name.lower().startswith(p.lower()) for p in prefixes), (
                f"{name} should match a video prefix")

    def test_video_models_excluded_from_general_tasks(self):
        from lib.models import ALWAYS_EXCLUDE
        assert "wan2" in ALWAYS_EXCLUDE
        assert "ltx" in ALWAYS_EXCLUDE

    @staticmethod
    def _real_classify_model():
        """Get the real _classify_model, bypassing any test mock on the module."""
        # Other test files replace sys.modules["lib.hf_scanner"] with MagicMock.
        # Force a fresh import from the actual source file.
        saved = sys.modules.pop("lib.hf_scanner", None)
        try:
            spec = importlib.util.spec_from_file_location(
                "lib.hf_scanner",
                Path(__file__).resolve().parent.parent / "lib" / "hf_scanner.py",
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod._classify_model
        finally:
            # Restore whatever was there so other tests aren't affected
            if saved is not None:
                sys.modules["lib.hf_scanner"] = saved

    def test_hf_scanner_lists_a_model_with_a_finished_files_partial(self, tmp_path):
        """A partial left by a killed download hid the complete model from
        the Profiles page, the Playground and the MCP server."""
        from lib.hf_scanner import scan_hf_model
        repo = tmp_path / "models--org--whisper"
        (repo / "blobs").mkdir(parents=True)
        (repo / "snapshots" / "abc").mkdir(parents=True)
        (repo / "blobs" / "cfg").write_text('{"model_type": "whisper"}')
        (repo / "snapshots" / "abc" / "config.json").symlink_to(repo / "blobs" / "cfg")
        (repo / "blobs" / "cfg.4c4a7166.incomplete").write_text("{")
        assert scan_hf_model(repo)["name"] == "org/whisper"
        (repo / "blobs" / "weights.1626966c.incomplete").write_text("x")
        assert scan_hf_model(repo) is None

    def test_hf_scanner_classifies_wan_video(self):
        classify = self._real_classify_model()
        config = {"_class_name": "WanTransformer3DModel"}
        assert classify(config, "Wan2.2-T2V-14B") == "video"

    def test_hf_scanner_classifies_ltx_video(self):
        classify = self._real_classify_model()
        config = {"_class_name": "LTXVideoTransformer3DModel"}
        assert classify(config, "Lightricks/LTX-Video-2") == "video"

    def test_hf_scanner_classifies_ltx_by_name(self):
        classify = self._real_classify_model()
        config = {}
        assert classify(config, "ltx-video-2b-v0.9.5") == "video"

    def test_hf_scanner_classifies_wan_by_name(self):
        classify = self._real_classify_model()
        config = {}
        assert classify(config, "Wan2.1-T2V-1.3B") == "video"

    def test_hf_scanner_classifies_drama3_tts(self):
        """Unclassified, the 128/512gb TTS pick never enters the tts pool
        and local_speak falls through to whatever else is cached."""
        classify = self._real_classify_model()
        config = {"model_type": "fish_drama3", "architectures": ["FishOmniModel"]}
        assert classify(config, "mlx-community/fish-audio-drama-3-4bit") == "tts"


    def test_hf_scanner_classifies_flux3_klein(self):
        """FLUX 3's repo root carries no class name; SP downloads only
        transformer/, text_encoder/ and vae/, so the transformer config is
        what the scanner reads."""
        classify = self._real_classify_model()
        config = {"_class_name": "Flux3Transformer2DModel"}
        assert classify(config, "black-forest-labs/flux-3-image-klein") == "image_gen"

    def test_hf_scanner_classifies_ming_image_by_name(self):
        """Ming-Image's root config is a bailingmm LLM config, shared with
        Ming's chat models, so the repo name is what marks it as an image
        model."""
        classify = self._real_classify_model()
        config = {"model_type": "bailingmm_moe_v2_lite"}
        assert classify(config, "inclusionAI/Ming-Image-0.2-Design") == "image_gen"
        assert classify(config, "inclusionAI/Ming-flash-omni-2.0") != "image_gen"

    def test_hf_scanner_classifies_cohere_transcribe(self):
        """Unclassified, the transcription pick never enters the pool and
        every call falls through to Whisper."""
        classify = self._real_classify_model()
        config = {"model_type": "cohere_asr_v2", "architectures": ["CohereAsrV2ForConditionalGeneration"]}
        assert classify(config, "mlx-community/cohere-transcribe-2.0-8bit") == "transcription"


class TestTranscriptionRouting:
    """Cohere Transcribe 2.0 makes about half Whisper's word errors in the
    14 languages it knows, but audio in any other language comes back as
    confident text in the wrong script (Hindi and Turkish as Japanese
    katakana), and it never says which language it heard."""

    def test_cohere_serves_only_named_languages_it_knows(self):
        from lib.models import COHERE_TRANSCRIBE_REPO, transcription_model_handles
        for language in ("en", "DE", "pt-BR", "zh"):
            assert transcription_model_handles(COHERE_TRANSCRIBE_REPO, language), language
        for language in (None, "", "hi", "ru", "English"):
            assert not transcription_model_handles(COHERE_TRANSCRIBE_REPO, language), language

    def test_whisper_serves_any_language_named_or_not(self):
        from lib.models import transcription_model_handles
        for language in (None, "en", "hi"):
            assert transcription_model_handles("whisper-v3-turbo", language)

    def test_cohere_gets_a_bare_language_code(self):
        from lib.models import cohere_language
        assert cohere_language("pt-BR") == "pt"
        assert cohere_language("EN") == "en"
        assert cohere_language("hi") is None

    def test_a_fresh_install_still_transcribes_without_a_language(self):
        """A fresh install's preferences are just the profile's picks. If
        the transcription list held only Cohere, a call naming no language
        would resolve to nothing."""
        from lib.models import (DEFAULT_PROFILES, merge_profile_picks, pick_model_from_prefs,
                                transcription_model_handles)
        for tier, profile in DEFAULT_PROFILES["profiles"].items():
            prefs = merge_profile_picks({}, profile)
            models = {name: {"backend": "mlx", "task": "transcription"}
                      for name in prefs["transcription"]}
            picked = pick_model_from_prefs(
                "transcription", models, prefs,
                is_eligible=lambda name, _b: transcription_model_handles(name, None))
            assert picked is not None and picked[0].startswith("whisper"), tier

    def test_fallbacks_follow_the_pick_without_reordering_a_machines_list(self):
        from lib.models import merge_profile_picks
        profile = {"tasks": {"transcription": "cohere"},
                   "fallbacks": {"transcription": ["whisper-v3-turbo"]}}
        assert merge_profile_picks({}, profile)["transcription"] == ["cohere", "whisper-v3-turbo"]
        existing = {"transcription": ["whisper-v3", "whisper-v3-turbo"]}
        assert merge_profile_picks(existing, profile)["transcription"] == [
            "cohere", "whisper-v3", "whisper-v3-turbo"]

    def test_cohere_runs_in_process_not_on_the_mlx_server(self):
        """mlx-openai-server only serves Whisper; sending Cohere there 404s."""
        from lib.models import hf_model_backend
        assert hf_model_backend("transcription", "cohere_asr_v2") == "mlx-audio"
        assert hf_model_backend("transcription", "whisper") == "mlx"


class TestSuiteConfigIsolation:
    """profile-server's load_profiles() migrates and rewrites profiles.json
    and mcp_preferences.json whenever PROFILES_VERSION changes. Run against
    the real config dir, a branch that bumps the version rewrites the
    developer's live profiles (it happened, 2026-12-08)."""

    def test_lib_config_paths_point_away_from_the_real_config_dir(self):
        import lib.models
        real = Path("~/.config/local-models").expanduser()
        for path in (lib.models.PROFILES_FILE, lib.models.MCP_PREFS_FILE,
                     lib.models.NETWORK_CONF, lib.models.MODEL_PREFS_FILE):
            assert real not in path.parents, path

    def test_menubar_config_paths_point_away_from_the_real_config_dir(self):
        """The menu bar built its own profiles.json path from the home dir,
        so a test reaching its load_profiles or save_profiles unpatched used
        the live file."""
        real = Path("~/.config/local-models").expanduser()
        for path in (menubar.PROFILES_FILE, menubar.MCP_PREFS_FILE):
            assert real not in Path(path).parents, path

    def test_a_test_may_rewrite_the_suite_config(self):
        """With the next test: the suite shares one copy of the config, and
        test_seed_migrates_stale_version rewrote its preferences with the 64gb
        picks, so the live tests at the end of a release run sent 512gb
        glm-5.2 requests to qwen3.8:27b-mlx."""
        import lib.models
        lib.models.MCP_PREFS_FILE.write_text('{"general": ["leaked-by-an-earlier-test"]}')

    def test_the_next_test_starts_from_the_copied_config(self):
        import lib.models
        prefs = lib.models.MCP_PREFS_FILE
        assert not prefs.exists() or "leaked-by-an-earlier-test" not in prefs.read_text()


class TestTtsReferenceVoices:
    """Fish Audio Drama 3 has no built-in voices: without a reference clip
    it invents a new voice on every call (measured: clips from separate
    calls are as dissimilar as two different speakers). SP ships reference
    clips so a voice preset sounds the same call after call."""

    def test_only_drama_needs_a_reference_voice(self):
        from lib.models import tts_needs_reference_voice
        assert tts_needs_reference_voice("mlx-community/fish-audio-drama-3-4bit")
        assert tts_needs_reference_voice("someone/fish-drama3-8bit")
        assert not tts_needs_reference_voice("mlx-community/Voxtral-4B-TTS-2603-mlx-4bit")
        assert not tts_needs_reference_voice("mlx-community/chatterbox-fp16")

    def test_voice_names_map_by_gender(self):
        """local_speak's default voice and every Voxtral preset end in
        _male/_female; those keep working when the profile switches model."""
        from lib.models import tts_reference_voice
        female_clip, _ = tts_reference_voice("female")
        male_clip, _ = tts_reference_voice("male")
        assert female_clip != male_clip
        assert tts_reference_voice("casual_female")[0] == female_clip
        assert tts_reference_voice("de_female")[0] == female_clip
        assert tts_reference_voice("casual_male")[0] == male_clip
        assert tts_reference_voice("FR_MALE")[0] == male_clip

    def test_unknown_voice_fails_loud(self):
        from lib.models import tts_reference_voice
        with pytest.raises(ValueError, match="alloy"):
            tts_reference_voice("alloy")

    def test_reference_clips_ship_at_full_bandwidth(self):
        """Drama copies the reference's bandwidth: a 16 kHz clip gives
        dull speech, and a missing file fails every call."""
        import wave
        from lib.models import TTS_REFERENCE_VOICES, tts_reference_voice
        for name in TTS_REFERENCE_VOICES:
            clip, transcript = tts_reference_voice(name)
            with wave.open(clip) as w:
                assert w.getframerate() >= 44100, clip
                assert 3 <= w.getnframes() / w.getframerate() <= 15, clip
            assert transcript.strip()


class TestDefaultProfilesSeeding:
    """The installer and the menu bar app both seed profiles.json from
    DEFAULT_PROFILES (the profile server only runs when remote access is on).
    These guard the shared data contract and the menu bar seed path."""

    def test_every_preset_resolves_pullable_models(self):
        """Each preset must yield at least one Ollama (':') or HuggingFace
        ('/' without ':') model — otherwise the installer's model-pull step
        would silently resolve nothing for that profile."""
        for name, prof in menubar.DEFAULT_PROFILES["profiles"].items():
            tasks = prof.get("tasks", {})
            assert tasks, f"profile {name} has no tasks"
            pullable = [m for m in tasks.values()
                        if ":" in m or ("/" in m and ":" not in m)]
            assert pullable, f"profile {name} resolves no pullable models"

    def test_seed_writes_presets_when_missing(self, tmp_path):
        """A fresh machine with no profiles.json gets the presets seeded, so
        the installer can resolve models even with the profile server down.
        This is the regression guard for the install bug."""
        prof_path = tmp_path / "profiles.json"
        with patch.object(menubar, "PROFILES_FILE", str(prof_path)):
            assert not prof_path.exists()
            assert menubar.seed_profiles_if_missing() is True
            seeded = json.loads(prof_path.read_text())
        assert set(seeded["profiles"]) == set(menubar.DEFAULT_PROFILES["profiles"])
        assert seeded["active"] == menubar.DEFAULT_PROFILES["active"]

    def test_seed_leaves_existing_profiles_untouched(self, tmp_path):
        """If profiles.json is already at the current version, seeding must be
        a no-op and not clobber existing profiles."""
        prof_path = tmp_path / "profiles.json"
        custom = {"version": menubar.PROFILES_VERSION, "active": "mine",
                  "profiles": {"mine": {"label": "Mine", "max_ram_gb": 16,
                                        "tasks": {"code": "custom:7b"}}}}
        prof_path.write_text(json.dumps(custom))
        with patch.object(menubar, "PROFILES_FILE", str(prof_path)):
            assert menubar.seed_profiles_if_missing() is False
            result = json.loads(prof_path.read_text())
        assert result == custom

    def test_version_bump_refreshes_mcp_prefs(self, tmp_path):
        """A preset fix has to reach mcp_preferences.json, which is what the
        pickers actually read.

        Rewriting profiles.json alone is inert — the stale pref still wins and
        the corrected model never becomes a candidate. That is how the
        image_gen fix would have shipped dead to every existing machine while
        looking correct on disk.
        """
        prof_path = tmp_path / "profiles.json"
        prefs_path = tmp_path / "mcp_preferences.json"
        prof_path.write_text(json.dumps({
            "version": menubar.PROFILES_VERSION - 1, "active": "64gb",
            "profiles": {"64gb": {"label": "64 GB", "max_ram_gb": 64,
                                  "tasks": {"image_gen": "x/stale:tag"}}}}))
        prefs_path.write_text(json.dumps({"image_gen": ["x/stale:tag"]}))

        with patch.object(menubar, "PROFILES_FILE", str(prof_path)), \
             patch.object(menubar, "MCP_PREFS_FILE", str(prefs_path)):
            assert menubar.seed_profiles_if_missing() is True
            prefs = json.loads(prefs_path.read_text())

        expected = menubar.DEFAULT_PROFILES["profiles"]["64gb"]["tasks"]["image_gen"]
        assert prefs["image_gen"][0] == expected, \
            "migrated preset pick must win over the stale pref"
        assert "x/stale:tag" in prefs["image_gen"], \
            "existing entries must survive as fallbacks, not be discarded"

    def test_tiers_present_and_capped(self):
        profs = menubar.DEFAULT_PROFILES["profiles"]
        assert set(profs) == {"32gb", "64gb", "128gb", "512gb"}
        assert [profs[k]["max_ram_gb"] for k in ("32gb", "64gb", "128gb", "512gb")] == [32, 64, 128, 512]
        assert menubar.DEFAULT_PROFILES["active"] == "64gb"

    def test_migrate_drops_retired_presets_and_fixes_active(self):
        from lib.models import migrate_profiles, PROFILES_VERSION
        old = {"version": 25, "active": "everyday",
               "profiles": {"everyday": {"tasks": {"code": "x:1b"}},
                            "mine": {"label": "Mine", "max_ram_gb": 16, "tasks": {"code": "c:1b"}}}}
        out = migrate_profiles(old)
        assert out["version"] == PROFILES_VERSION
        assert "everyday" not in out["profiles"]          # retired preset dropped
        assert "mine" in out["profiles"]                  # real custom kept
        assert set(out["profiles"]) >= {"32gb", "64gb", "128gb", "512gb"}
        assert out["active"] in out["profiles"]           # active repaired (was "everyday")

    def test_migrate_preserves_valid_active(self):
        from lib.models import migrate_profiles
        out = migrate_profiles({"version": 25, "active": "mine",
                                "profiles": {"mine": {"max_ram_gb": 8, "tasks": {}}}})
        assert out["active"] == "mine"

    def test_seed_migrates_stale_version(self, tmp_path):
        prof = tmp_path / "profiles.json"
        prof.write_text(json.dumps({"version": 1, "active": "laptop",
                                    "profiles": {"laptop": {"tasks": {}}}}))
        with patch.object(menubar, "PROFILES_FILE", str(prof)):
            assert menubar.seed_profiles_if_missing() is True
            out = json.loads(prof.read_text())
        assert out["version"] == menubar.PROFILES_VERSION
        assert "laptop" not in out["profiles"]
        assert "64gb" in out["profiles"]

    def test_pick_profile_fallback_is_32gb(self):
        # no profile fits 8GB and none named in fallback set except presets
        assert menubar.pick_profile_for_ram(8, menubar.DEFAULT_PROFILES["profiles"]) == "32gb"

    def test_every_preset_has_valid_warm_keys(self):
        for name, prof in menubar.DEFAULT_PROFILES["profiles"].items():
            warm = prof.get("warm")
            assert warm == ["general", "embedding"], f"{name} warm={warm}"
            for key in warm:
                assert key in prof["tasks"], f"{name} warm key {key} not in tasks"

    def test_warm_model_names_resolves_active(self):
        from lib.models import warm_model_names, DEFAULT_PROFILES
        data = {"active": "128gb", "profiles": DEFAULT_PROFILES["profiles"]}
        names = warm_model_names(data)
        tasks = DEFAULT_PROFILES["profiles"]["128gb"]["tasks"]
        assert names == {tasks["general"], tasks["embedding"]}

    def test_warm_model_names_no_active(self):
        from lib.models import warm_model_names
        assert warm_model_names({"active": None, "profiles": {}}) == set()

    def test_migrate_adds_warm_to_presets_custom_absent(self):
        from lib.models import migrate_profiles
        out = migrate_profiles({"version": 26, "active": "64gb",
                                "profiles": {"mine": {"max_ram_gb": 8, "tasks": {"code": "c:1b"}}}})
        assert out["profiles"]["64gb"]["warm"] == ["general", "embedding"]
        assert "warm" not in out["profiles"]["mine"]   # custom untouched; absent ⇒ on-demand

    def test_warm_ping_targets_classifies_backend(self):
        data = {"active": "t", "profiles": {"t": {
            "warm": ["general", "embedding", "tts"],
            "tasks": {"general": "qwen3.6:27b-mlx", "embedding": "embed:8b",
                      "tts": "mlx-community/Some-TTS", "code": "coder:1b"}}}}
        targets = dict(menubar.warm_ping_targets(data))
        assert targets == {"qwen3.6:27b-mlx": "ollama", "embed:8b": "ollama"}
        # HF-repo TTS excluded (not a keep-warm server target); non-warm 'code' absent

    def test_warm_models_bare_names_are_mlx_or_ds4_served(self):
        """Every bare-name (no ':' and no '/') warm model in a shipped preset
        must be either a served_model_name in config/mlx-server/config.yaml
        or the ds4-served model. This guards warm_ping_targets' string-shape
        heuristic: a bare name in neither set would silently ping the wrong
        backend (or no backend at all)."""
        import yaml
        from lib.models import DS4_MODEL_NAME
        cfg_path = Path(__file__).resolve().parent.parent / "config" / "mlx-server" / "config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text())
        served = {m["served_model_name"] for m in cfg["models"]} | {DS4_MODEL_NAME}
        for name, prof in menubar.DEFAULT_PROFILES["profiles"].items():
            tasks = prof["tasks"]
            for key in prof.get("warm", []):
                model = tasks[key]
                if ":" in model or "/" in model:
                    continue  # ollama tag or HF repo — fine, warm_ping_targets handles them
                assert model in served, (
                    f"profile {name!r} warm bare-name {model!r} "
                    f"is neither an MLX served_model_name nor ds4-served"
                )

    def test_512gb_warm_ping_skips_glm52(self):
        """The concrete ship assertion: with the real repo yaml (glm-5.2
        removed) and the real 512gb preset, warm pings no longer target
        glm-5.2 — it dropped out naturally by leaving the served set."""
        import yaml
        cfg_path = Path(__file__).resolve().parent.parent / "config" / "mlx-server" / "config.yaml"
        served = {m["served_model_name"]
                  for m in yaml.safe_load(cfg_path.read_text())["models"]}
        data = {"active": "512gb", "profiles": menubar.DEFAULT_PROFILES["profiles"]}
        targets = dict(menubar.warm_ping_targets(data, mlx_served=served))
        assert "glm-5.2" not in targets
        assert targets.get("qwen3-embedding:8b") == "ollama"

    def test_warm_ping_targets_excludes_ds4_served_bare_names(self):
        """A bare warm name that is NOT an MLX served-name is ds4-served:
        always resident, no idle unload, so a keep-warm ping is useless —
        and before ds4 existed the old heuristic would have pinged MLX for
        a model MLX doesn't serve (404 every 240s)."""
        data = {"active": "t", "profiles": {"t": {
            "warm": ["general", "embedding"],
            "tasks": {"general": "glm-5.2", "embedding": "qwen3.5-fast"}}}}
        targets = dict(menubar.warm_ping_targets(
            data, mlx_served={"qwen3.5-fast"}))
        assert targets == {"qwen3.5-fast": "mlx"}

    def test_warm_ping_targets_legacy_without_served_set(self):
        """mlx_served=None keeps the old classify-bare-as-mlx behavior."""
        data = {"active": "t", "profiles": {"t": {
            "warm": ["general"], "tasks": {"general": "qwen3.5-fast"}}}}
        assert menubar.warm_ping_targets(data) == [("qwen3.5-fast", "mlx")]


class TestWarmGate:
    """Contention-aware warm pings: refreshes are free, reloads are gated."""

    VM_STAT = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                                97134.\n"
        "Pages active:                           15234131.\n"
        "Pages inactive:                         15856694.\n"
        "Pages speculative:                         12618.\n"
        "Pages purgeable:                           72004.\n"
    )

    def test_parse_vm_stat_available_sums_reclaimable(self):
        got = menubar.parse_vm_stat_available_gb(self.VM_STAT)
        assert got == pytest.approx(244.7, abs=0.1)

    def test_parse_vm_stat_respects_header_page_size(self):
        text = self.VM_STAT.replace("16384", "4096")
        got = menubar.parse_vm_stat_available_gb(text)
        assert got == pytest.approx(244.7 / 4, abs=0.1)

    def test_parse_vm_stat_garbage_is_none(self):
        assert menubar.parse_vm_stat_available_gb("no pages here") is None

    def test_cold_load_blocked_by_inflight(self):
        r = menubar.cold_load_skip_reason({"ollama": 2}, set(), 1, 400.0, 30.0)
        assert r is not None and "ollama=2" in r

    def test_cold_load_blocked_by_foreign_residents(self):
        r = menubar.cold_load_skip_reason({}, {"someone-elses:70b"}, 1, 400.0, 30.0)
        assert r is not None and "someone-elses:70b" in r

    def test_cold_load_blocked_by_pressure(self):
        r = menubar.cold_load_skip_reason({}, set(), 2, 400.0, 30.0)
        assert r is not None and "pressure" in r

    def test_cold_load_blocked_by_insufficient_available(self):
        r = menubar.cold_load_skip_reason({}, set(), 1, 100.0, 390.0)
        assert r is not None and "390" in r and "100" in r

    def test_cold_load_blocked_by_unknown_size(self):
        r = menubar.cold_load_skip_reason({}, set(), 1, 400.0, None)
        assert r is not None and "unknown" in r

    def test_cold_load_allowed_when_quiet_and_fits(self):
        assert menubar.cold_load_skip_reason({}, set(), 1, 400.0, 380.0) is None

    def test_cold_load_headroom_enforced(self):
        assert menubar.cold_load_skip_reason({}, set(), 1, 390.0, 380.0) is not None

    # ── probes ──────────────────────────────────────────────────────

    @staticmethod
    def _fake_response(payload: bytes):
        resp = MagicMock()
        resp.read.return_value = payload
        resp.__enter__ = lambda s: s
        resp.__exit__ = MagicMock(return_value=False)
        return resp

    def test_gpu_active_counts_parses_mcp_shape(self):
        payload = json.dumps({"ollama": {"active": 2, "tasks": []},
                              "mlx": {"active": 0, "tasks": [], "responsive": True}}).encode()
        with patch.object(menubar.urllib.request, "urlopen",
                          return_value=self._fake_response(payload)) as mock_open:
            assert menubar.gpu_active_counts() == {"ollama": 2, "mlx": 0}
        req = mock_open.call_args[0][0]
        assert req.get_full_url() == "http://127.0.0.1:8100/gpu"

    def test_gpu_active_counts_reads_an_mcp_that_checks_the_token(self):
        payload = json.dumps({"ollama": {"active": 1, "tasks": []}}).encode()

        def mcp_checking_the_token(req, timeout=None):
            if req.get_header("Authorization") != "Bearer sekret":
                raise urllib.error.HTTPError(req.get_full_url(), 403, "Forbidden", {}, None)
            return self._fake_response(payload)

        with patch.object(menubar, "_AUTH_TOKEN", "sekret"), \
             patch.object(menubar.urllib.request, "urlopen", side_effect=mcp_checking_the_token):
            assert menubar.gpu_active_counts() == {"ollama": 1}

    def test_a_refused_gpu_read_is_logged(self, caplog):
        """Read as idle, a busy MCP server no longer holds off a warm load,
        so a refusal must not be silent."""
        def refusing(req, timeout=None):
            raise urllib.error.HTTPError(req.get_full_url(), 403, "Forbidden", {}, None)

        with patch.object(menubar.urllib.request, "urlopen", side_effect=refusing), \
             caplog.at_level("WARNING"):
            assert menubar.gpu_active_counts() == {}
        assert "403" in caplog.text

    def test_gpu_active_counts_fails_open(self):
        with patch.object(menubar.urllib.request, "urlopen", side_effect=OSError("down")):
            assert menubar.gpu_active_counts() == {}

    def test_memory_pressure_level_fails_open_to_normal(self):
        with patch.object(menubar.subprocess, "check_output", side_effect=OSError("no sysctl")):
            assert menubar.memory_pressure_level() == 1

    def test_vm_available_gb_fails_open(self):
        with patch.object(menubar.subprocess, "check_output", side_effect=OSError("boom")):
            assert menubar.vm_available_gb() == float("inf")
        with patch.object(menubar.subprocess, "check_output", return_value="garbage"):
            assert menubar.vm_available_gb() == float("inf")

    def test_ollama_resident_models_parses_api_ps(self):
        payload = json.dumps({"models": [
            {"name": "qwen3.6:27b", "size": 35045790186},
            {"name": "dolphin3:8b", "size": 5000000000}]}).encode()
        with patch.object(menubar.urllib.request, "urlopen",
                          return_value=self._fake_response(payload)):
            got = menubar.ollama_resident_models("11434")
        assert got["qwen3.6:27b"] == pytest.approx(32.6, abs=0.1)
        assert set(got) == {"qwen3.6:27b", "dolphin3:8b"}

    def test_ollama_resident_models_fails_open_to_empty(self):
        with patch.object(menubar.urllib.request, "urlopen", side_effect=OSError("down")):
            assert menubar.ollama_resident_models("11434") == {}

    def test_mlx_loaded_ids_parses_v1_models(self):
        payload = json.dumps({"data": [{"id": "whisper-large"}, {"id": "glm-5.2"}]}).encode()
        with patch.object(menubar.urllib.request, "urlopen",
                          return_value=self._fake_response(payload)):
            assert menubar.mlx_loaded_ids("8000") == {"whisper-large", "glm-5.2"}

    def test_ollama_model_size_gb_reads_api_tags(self):
        payload = json.dumps({"models": [{"name": "m:1b", "size": 2147483648}]}).encode()
        with patch.object(menubar.urllib.request, "urlopen",
                          return_value=self._fake_response(payload)):
            assert menubar.ollama_model_size_gb("m:1b", "11434") == pytest.approx(2.0)
            assert menubar.ollama_model_size_gb("missing:1b", "11434") is None

    def test_mlx_model_size_gb_sums_hf_snapshot(self, tmp_path, monkeypatch):
        cfg = tmp_path / "config.yaml"
        cfg.write_text("models:\n  - model_path: org/My-Model\n"
                       "    served_model_name: my-model\n")
        blob_dir = tmp_path / "hub" / "models--org--My-Model" / "snapshots" / "abc"
        blob_dir.mkdir(parents=True)
        (blob_dir / "weights.safetensors").write_bytes(b"x" * 4096)
        monkeypatch.setattr(menubar, "MLX_SERVER_CONFIG_PATH", str(cfg))
        monkeypatch.setattr(menubar, "HF_HUB_CACHE_PATH", str(tmp_path / "hub"))
        assert menubar.mlx_model_size_gb("my-model") == pytest.approx(4096 / 1024 ** 3)
        assert menubar.mlx_model_size_gb("not-served") is None

    # ── the ping round ──────────────────────────────────────────────

    def _machine(self, resident_ollama=None, mlx_ids=None, counts=None,
                 pressure=1, available=400.0):
        return [patch.object(menubar, "ollama_resident_models",
                             return_value=resident_ollama or {}),
                patch.object(menubar, "mlx_loaded_ids", return_value=mlx_ids or set()),
                patch.object(menubar, "gpu_active_counts", return_value=counts or {}),
                patch.object(menubar, "memory_pressure_level", return_value=pressure),
                patch.object(menubar, "vm_available_gb", return_value=available)]

    def test_ping_warm_refreshes_resident_models_unconditionally(self):
        p = self._machine(resident_ollama={"m:1b": 1.0}, mlx_ids={"bare"},
                          counts={"ollama": 3}, pressure=4, available=1.0)
        with p[0], p[1], p[2], p[3], p[4], \
             patch.object(menubar.urllib.request, "urlopen",
                          return_value=self._fake_response(b"{}")) as mock_open:
            stats = menubar.ping_warm([("m:1b", "ollama"), ("bare", "mlx")],
                                      "11434", "8000")
        assert stats == {"refreshed": 2, "loaded": 0, "skipped": 0}
        assert mock_open.call_count == 2
        urls = [c.args[0].get_full_url() for c in mock_open.call_args_list]
        assert urls == ["http://localhost:11434/api/generate",
                        "http://localhost:8000/v1/chat/completions"]

    def test_ping_warm_blocks_reload_when_foreign_resident(self, caplog):
        p = self._machine(resident_ollama={"third-party:70b": 40.0})
        with p[0], p[1], p[2], p[3], p[4], \
             patch.object(menubar, "mlx_model_size_gb", return_value=30.0), \
             patch.object(menubar.urllib.request, "urlopen") as mock_open, \
             caplog.at_level("INFO"):
            stats = menubar.ping_warm([("bare", "mlx")], "11434", "8000")
        assert stats == {"refreshed": 0, "loaded": 0, "skipped": 1}
        mock_open.assert_not_called()
        assert "third-party:70b" in caplog.text

    def test_ping_warm_reloads_evicted_model_on_quiet_machine(self):
        p = self._machine()
        with p[0], p[1], p[2], p[3], p[4], \
             patch.object(menubar, "ollama_model_size_gb", return_value=20.0), \
             patch.object(menubar.urllib.request, "urlopen",
                          return_value=self._fake_response(b"{}")) as mock_open:
            stats = menubar.ping_warm([("m:1b", "ollama")], "11434", "8000")
        assert stats == {"refreshed": 0, "loaded": 1, "skipped": 0}
        assert mock_open.call_count == 1

    def test_ping_warm_blocks_reload_of_unknown_size_model(self, caplog):
        p = self._machine()
        with p[0], p[1], p[2], p[3], p[4], \
             patch.object(menubar, "mlx_model_size_gb", return_value=None), \
             patch.object(menubar.urllib.request, "urlopen") as mock_open, \
             caplog.at_level("INFO"):
            stats = menubar.ping_warm([("bare", "mlx")], "11434", "8000")
        assert stats["skipped"] == 1
        mock_open.assert_not_called()



class TestHeartbeatPayload:
    """build_heartbeat_payload is the pure shape used by the fleet heartbeat
    (Task 9) — the menu bar app POSTs this to /api/fleet/report every 15
    minutes so the fleet view can show per-machine usage + audit status."""

    def test_build_heartbeat_payload_shape(self):
        payload = menubar.build_heartbeat_payload(
            machine="laptop", version="v1.2.0", mode="client",
            summary=[{"day": "2026-07-10", "tool": "vision", "source": "mcp",
                      "count": 3, "errors": 0, "avg_ms": 100}],
            audit=[{"id": "claude-mcp", "status": "pass"}])
        assert payload["machine"] == "laptop"
        assert payload["version"] == "v1.2.0"
        assert payload["mode"] == "client"
        assert payload["usage"][0]["tool"] == "vision"
        assert payload["audit"][0]["status"] == "pass"
        assert "sent_at" in payload


class TestMfluxUpgrade:
    """The puller's worker reinstalls an installed mflux that isn't the pin
    (auto-update never reinstalls tools). Commands are recorded, not run:
    running them would reinstall the developer's own mflux."""

    @staticmethod
    def _app():
        app = object.__new__(menubar.LocalModelsApp)
        app._mflux_upgrade_failed_at = None
        return app

    @staticmethod
    def _run(app, installed_before, install_rc=0, installed_after=None):
        commands = []

        def fake_run(cmd, **kw):
            commands.append(cmd)
            if cmd[:3] == ["uv", "tool", "list"]:
                listed = installed_before if len(commands) == 1 else installed_after
                out = f"mflux v{listed}\n- mflux-generate\n" if listed else ""
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            return subprocess.CompletedProcess(cmd, install_rc)

        with patch.object(menubar.subprocess, "run", fake_run), \
             patch.object(menubar.rumps, "notification") as notify:
            app._ensure_mflux_version()
        installs = [c for c in commands if c[:3] == ["uv", "tool", "install"]]
        return installs, notify

    def test_stale_mflux_is_reinstalled_at_the_pin(self):
        installs, notify = self._run(self._app(), "0.18.1",
                                     installed_after=menubar.MFLUX_VERSION)
        assert installs == [["uv", "tool", "install", "--python", "3.12",
                             f"mflux=={menubar.MFLUX_VERSION}"]]
        notify.assert_not_called()

    def test_pinned_or_absent_mflux_is_left_alone(self):
        for installed in (menubar.MFLUX_VERSION, None):
            installs, _ = self._run(self._app(), installed)
            assert installs == [], installed

    def test_an_unreadable_tool_list_does_not_stop_the_downloads(self):
        """The check runs first in the download worker: if `uv tool list`
        hangs or uv is missing, raising would kill every download, every
        tick."""
        for error in (FileNotFoundError(2, "No such file", "uv"),
                      subprocess.TimeoutExpired(["uv", "tool", "list"], 30)):
            app = self._app()
            with patch.object(menubar.subprocess, "run", side_effect=error):
                app._ensure_mflux_version()
            assert app._mflux_upgrade_failed_at is not None

    def test_an_unreadable_tool_list_after_the_install_counts_as_a_failure(self):
        """The recheck after the install used to run outside any guard: a
        hang there raised out of the download worker and killed the batch."""
        app = self._app()
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            if cmd[:3] == ["uv", "tool", "list"]:
                if len(calls) > 1:
                    raise subprocess.TimeoutExpired(cmd, 30)
                return subprocess.CompletedProcess(cmd, 0, stdout="mflux v0.18.1\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(menubar.subprocess, "run", fake_run), \
             patch.object(menubar.rumps, "notification") as notify:
            app._ensure_mflux_version()
        assert app._mflux_upgrade_failed_at is not None
        assert notify.call_count == 1

    def test_failed_upgrade_notifies_once_then_waits_an_hour(self):
        app = self._app()
        installs, notify = self._run(app, "0.18.1", install_rc=1,
                                     installed_after="0.18.1")
        assert len(installs) == 1
        assert notify.call_count == 1
        retry, _ = self._run(app, "0.18.1", install_rc=1, installed_after="0.18.1")
        assert retry == [], "a failed upgrade retried before the cooldown"


def test_autopull_downloads_flux3_scoped():
    app = _version_check_app(0, {"image_gen": "black-forest-labs/flux-3-image-klein"})
    pulls = []
    with patch.object(menubar, "load_profiles", return_value=app._profiles), \
         patch.object(menubar, "get_ollama_models", return_value=[]), \
         patch.object(menubar, "profile_mlx_subfolder_models", return_value=set()), \
         patch.object(menubar, "hf_repo_cached", return_value=False), \
         patch.object(menubar.LocalModelsApp, "_autopull_hf",
                      lambda self, repo, extra_args=(), verify=None: pulls.append((repo, list(extra_args))) or True), \
         patch.object(menubar.rumps, "notification"):
        app._autopull_worker()
    assert pulls == [("black-forest-labs/flux-3-image-klein",
                      ["--include", "text_encoder/*", "--include", "transformer/*", "--include", "vae/*"])]


def _gated_flux3_run(app, downloads):
    """One worker pass with FLUX 3 not on disk; return the notices sent."""
    flux3 = "black-forest-labs/flux-3-image-klein"
    with patch.object(menubar, "load_profiles", return_value=app._profiles), \
         patch.object(menubar, "get_ollama_models", return_value=[]), \
         patch.object(menubar, "profile_mlx_subfolder_models", return_value=set()), \
         patch.object(menubar, "hf_repo_cached", side_effect=lambda repo: repo != flux3), \
         patch.object(menubar.LocalModelsApp, "_autopull_hf", _downloads_that(downloads)), \
         patch.object(menubar.rumps, "notification") as notify:
        app._autopull_worker()
    return [c.args[1:] for c in notify.call_args_list]


def _downloads_that(outcome):
    def download(self, repo, extra_args=(), verify=None):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    return download


def _refused():
    return menubar.HfAccessRefusedError("black-forest-labs/flux-3-image-klein")


@pytest.fixture
def fresh_license_notices(tmp_path, monkeypatch):
    monkeypatch.setattr(menubar, "LICENSE_NOTICES_FILE", tmp_path / "license_notices.json")


def _flux3_app():
    return _version_check_app(0, {"image_gen": "black-forest-labs/flux-3-image-klein",
                                  "image_edit": "black-forest-labs/FLUX.2-klein-4B"})


def test_a_failed_gated_download_says_where_to_accept_the_license(fresh_license_notices):
    """A 401 on FLUX 3 isn't fixed by retrying hourly: the machine's HF
    login has to accept the license. A generic "download failed" leaves the
    tier on its fallback indefinitely with nobody told why."""
    notices = _gated_flux3_run(_flux3_app(), downloads=_refused())
    messages = [text for _title, text in notices]
    assert any("https://huggingface.co/black-forest-labs/flux-3-image-klein" in m
               and "hf auth login" in m for m in messages), messages


def test_the_license_notice_is_not_repeated_after_a_restart(fresh_license_notices):
    """Every auto-update restarts the app; the notice came back each time,
    and a user who can't accept a non-commercial license could only stop
    it by turning off every download."""
    first_run = ["Downloading new models", "Accept a model license"]
    assert [title for title, _ in _gated_flux3_run(_flux3_app(), downloads=_refused())] == first_run
    assert _gated_flux3_run(_flux3_app(), downloads=_refused()) == []


def test_the_license_notice_returns_once_the_license_was_accepted_and_lost(fresh_license_notices):
    first_run = ["Downloading new models", "Accept a model license"]
    assert [title for title, _ in _gated_flux3_run(_flux3_app(), downloads=_refused())] == first_run
    assert [title for title, _ in _gated_flux3_run(_flux3_app(), downloads=True)] == ["Models ready"]
    assert [title for title, _ in _gated_flux3_run(_flux3_app(), downloads=_refused())] == first_run


def test_a_gated_download_that_fails_for_another_reason_is_not_a_license_problem(fresh_license_notices):
    """Every failure of a gated repo was reported as an unaccepted license
    and then silenced for good: a full disk or a dropped connection on the
    20GB FLUX 3 download sent the user to accept a license they had."""
    notices = _gated_flux3_run(_flux3_app(), downloads=False)
    assert [title for title, _ in notices] == ["Downloading new models", "Model download failed"]
    assert not menubar.LICENSE_NOTICES_FILE.exists()


class TestHfDownloadRefusals:
    """_autopull_hf tells a Hub refusal from any other failure by what
    `hf download` printed on this attempt."""

    GATED_HF2 = "Error: Access denied. Model 'acme/gated' requires approval."
    GATED_HF1 = ("huggingface_hub.errors.GatedRepoError: 403 Client Error.\n\n"
                 "Cannot access gated repo for url https://huggingface.co/api/models/acme/gated.")
    DISK_FULL = "OSError: [Errno 28] No space left on device"

    @pytest.fixture
    def fake_hf(self, tmp_path, monkeypatch):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
        calls = tmp_path / "calls"
        repo = f"sp-test/{tmp_path.name}"
        log = Path(f"/tmp/autopull_hf_{repo.replace('/', '_')}.log")

        def printing(output):
            script = bin_dir / "hf"
            script.write_text(f"#!/bin/sh\necho call >> {calls}\ncat >&2 <<'OUT'\n{output}\nOUT\nexit 1\n")
            script.chmod(0o755)
            return repo

        yield printing, (lambda: calls.read_text().count("call") if calls.exists() else 0), log
        log.unlink(missing_ok=True)

    def _app(self):
        return _version_check_app(0, {})

    @pytest.mark.parametrize("output", [GATED_HF2, GATED_HF1])
    def test_a_gated_refusal_raises_without_the_plain_http_retry(self, fake_hf, output):
        printing, attempts, _log = fake_hf
        with pytest.raises(menubar.HfAccessRefusedError):
            self._app()._autopull_hf(printing(output))
        assert attempts() == 1

    def test_any_other_failure_is_a_failed_download(self, fake_hf):
        printing, attempts, _log = fake_hf
        assert self._app()._autopull_hf(printing(self.DISK_FULL)) is False
        assert attempts() == 2

    def test_an_earlier_refusal_in_the_log_does_not_count(self, fake_hf):
        """The log is appended across runs; a license since accepted must
        not make today's full disk read as a refusal."""
        printing, _attempts, log = fake_hf
        repo = printing(self.DISK_FULL)
        log.write_text(self.GATED_HF2 + "\n")
        assert self._app()._autopull_hf(repo) is False


def test_the_menu_bar_activates_a_profile_the_same_way_as_the_activate_button():
    """Startup and the Remote/Local toggle activate through the menu bar's
    own copy of the merge, which only promoted picks: the profile's
    fallbacks (Whisper behind Cohere Transcribe) and thinking settings
    (off for qwen3.5-small on 32GB) never reached the preferences."""
    from lib.models import DEFAULT_PROFILES, merge_profile_picks
    profiles = {**DEFAULT_PROFILES, "active": "64gb"}
    stale_prefs = {"code": ["qwen3.8:27b-mlx"], "thinking": {"code": True}}
    saved = {}
    app = _version_check_app(0, {})
    with patch.object(menubar, "load_profiles", return_value=json.loads(json.dumps(profiles))), \
         patch.object(menubar, "save_profiles", lambda data: saved.update(profiles=data)), \
         patch.object(menubar, "load_mcp_prefs", return_value=json.loads(json.dumps(stale_prefs))), \
         patch.object(menubar, "save_mcp_prefs", lambda prefs: saved.update(prefs=prefs)):
        app._activate_profile("32gb")
    assert saved["profiles"]["active"] == "32gb"
    assert saved["prefs"] == merge_profile_picks(stale_prefs, DEFAULT_PROFILES["profiles"]["32gb"])


def test_moving_off_32gb_turns_thinking_back_on():
    """The 32GB preset turns thinking off for qwen3.5-small. The merge only
    added thinking entries, so a Mac moved to a bigger tier kept them and
    ran qwen3.8-27B without thinking on every task the small model had."""
    from lib.models import DEFAULT_PROFILES, merge_profile_picks
    presets = DEFAULT_PROFILES["profiles"]
    prefs = merge_profile_picks(merge_profile_picks({}, presets["32gb"]), presets["64gb"])
    turned_off = presets["32gb"]["thinking"]
    assert {t: prefs.get("thinking", {}).get(t, True) for t in turned_off} == {t: True for t in turned_off}


def test_a_thinking_setting_survives_a_merge_that_keeps_the_pick():
    from lib.models import merge_profile_picks
    prefs = {"code": ["qwen3.8:27b-mlx"], "thinking": {"code": False}}
    merged = merge_profile_picks(prefs, {"tasks": {"code": "qwen3.8:27b-mlx"}})
    assert merged["thinking"] == {"code": False}


def test_32gb_text_tasks_run_qwen35_small_without_thinking():
    """Through the MCP's 4096-token cap, qwen3.5-small with thinking on
    ran out of budget on 95 of 135 bake-off prompts and returned only its
    reasoning (no answer); off, it scored higher on every task (math 49 vs
    41/50, code 38 vs 11/40) at a twelfth of the latency. Thinking defaults
    on for every task, so the preset has to turn it off."""
    from lib.models import DEFAULT_PROFILES, merge_profile_picks
    preset = DEFAULT_PROFILES["profiles"]["32gb"]
    prefs = merge_profile_picks({"thinking": {"general": True}}, preset)
    small_tasks = [t for t, m in preset["tasks"].items() if m == "qwen3.5-small"]
    assert small_tasks
    assert {t: prefs["thinking"].get(t, True) for t in small_tasks} == {t: False for t in small_tasks}


def _profile_startup(tmp_path, ram_gb, existing=None):
    prof_path, prefs_path = tmp_path / "profiles.json", tmp_path / "mcp_preferences.json"
    if existing is not None:
        prof_path.write_text(json.dumps(existing))
    app = object.__new__(menubar.LocalModelsApp)
    app.ram_gb = ram_gb
    with patch.object(menubar, "PROFILES_FILE", str(prof_path)), \
         patch.object(menubar, "MCP_PREFS_FILE", str(prefs_path)):
        app._ensure_active_profile()
    return json.loads(prof_path.read_text())["active"], json.loads(prefs_path.read_text())


def test_a_fresh_install_starts_on_the_profile_its_ram_fits(tmp_path):
    """The presets name 64gb as active, and startup kept any active profile
    that exists, so a new 32GB or 512GB Mac ran the 64GB picks, and the
    auto-puller downloaded them."""
    from lib.models import DEFAULT_PROFILES
    active, prefs = _profile_startup(tmp_path, ram_gb=32)
    assert active == "32gb"
    assert prefs["general"][0] == DEFAULT_PROFILES["profiles"]["32gb"]["tasks"]["general"]


@pytest.mark.parametrize("switch", ["_select_remote", "_select_local"])
def test_switching_modes_keeps_the_active_profile(tmp_path, switch):
    """Each switch re-picked a profile by RAM. A saved Custom profile marked
    128GB tied with the 128GB preset and won by name, so turning on Remote
    replaced the code pick with Custom's."""
    from lib.models import DEFAULT_PROFILES
    prof_path, prefs_path = tmp_path / "profiles.json", tmp_path / "mcp_preferences.json"
    prof_path.write_text(json.dumps({
        **DEFAULT_PROFILES, "active": "128gb",
        "profiles": {**DEFAULT_PROFILES["profiles"],
                     "custom": {"label": "Custom", "max_ram_gb": 128,
                                "tasks": {"code": "qwen3:8b"}}}}))
    app = object.__new__(menubar.LocalModelsApp)
    app.ram_gb, app.remote_reachable, app.servers_started = 128, True, True
    with patch.object(menubar, "PROFILES_FILE", str(prof_path)), \
         patch.object(menubar, "MCP_PREFS_FILE", str(prefs_path)), \
         patch.object(menubar, "save_force_local"), \
         patch.object(menubar.threading, "Thread"):
        getattr(app, switch)(None)
    assert json.loads(prof_path.read_text())["active"] == "128gb"


def test_startup_keeps_the_profile_a_user_chose(tmp_path):
    from lib.models import DEFAULT_PROFILES
    chosen = {**DEFAULT_PROFILES, "active": "64gb"}
    active, _ = _profile_startup(tmp_path, ram_gb=32, existing=chosen)
    assert active == "64gb"


def _config_in(tmp_path, monkeypatch, active):
    from lib import models
    monkeypatch.setattr(models, "PROFILES_FILE", tmp_path / "profiles.json")
    monkeypatch.setattr(models, "MCP_PREFS_FILE", tmp_path / "mcp_preferences.json")
    models.PROFILES_FILE.write_text(json.dumps({**models.DEFAULT_PROFILES, "active": active}))
    return models


def test_install_activates_the_profile_it_pulled(tmp_path, monkeypatch):
    """install.sh asked which profile to pull models for, then left the
    seeded 64gb profile active, so the Mac ran models it hadn't pulled."""
    models = _config_in(tmp_path, monkeypatch, active="64gb")
    models.activate_profile("512gb")
    assert json.loads(models.PROFILES_FILE.read_text())["active"] == "512gb"
    assert json.loads(models.MCP_PREFS_FILE.read_text()) == \
        models.merge_profile_picks({}, models.DEFAULT_PROFILES["profiles"]["512gb"])


def test_install_refuses_a_profile_that_does_not_exist(tmp_path, monkeypatch):
    models = _config_in(tmp_path, monkeypatch, active="64gb")
    with pytest.raises(ValueError, match="no profile named '512GB'"):
        models.activate_profile("512GB")
    assert json.loads(models.PROFILES_FILE.read_text())["active"] == "64gb"


def test_moe_tag_without_expert_metadata_reads_its_active_size_from_the_name():
    """Ollama's safetensors tags carry no expert counts, so
    qwen4:35b-a3b-nvfp4 (3B active) counted as fully active and cleared
    reasoning's 10B floor, which its GGUF twin, with expert counts, fails."""
    from lib.models import active_params_b
    assert active_params_b("qwen4:35b-a3b-nvfp4", 56.8, "qwen3_5", None, None) == 3.0
    assert active_params_b("qwen3.8:27b-mlx", 27.8, "qwen3_5", None, None) == 27.8
