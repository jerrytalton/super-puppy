# /// script
# requires-python = ">=3.12"
# dependencies = ["flask==3.1.3", "pyyaml==6.0.3", "requests==2.33.1", "pillow==13.0.0", "mlx-audio[tts]==0.6.10", "mistral-common[audio]==1.13.1", "transformers==5.27.0"]
# ///
"""
Model Profile Server for Super Puppy.

Web-based preference pane for managing which models are loaded
and which back each MCP tool task. Launched from the menu bar app.
"""

import argparse
import copy
import errno
import fcntl
import hmac
import json
import logging
import os
import re
import shlex
import signal
import subprocess
import tempfile
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
import yaml
from flask import (Flask, Response, after_this_request, jsonify, request,
                     send_file, send_from_directory)

from lib import activity
from lib import audit
from lib.chat_replies import ds4_answer, marked_if_cut_off, mlx_answer, mlx_model_thinks_by_default, ollama_answer
from lib.image_prompts import needs_prompt_upsampling, upsampled_prompt, upsampler_request
from lib.media_jobs import one_media_job_at_a_time
from lib.stt import transcribe_in_process
from lib.tts import synthesize_speech
from lib.hf_scanner import (
    check_wan_snapshot_ready,
    hf_newest_snapshot as _hf_newest_snapshot,
    hf_snapshot_dir as _hf_snapshot_dir,
    read_newest_hf_config as _read_newest_hf_config,
)
from lib.models import (
    ALWAYS_EXCLUDE,
    COHERE_TRANSCRIBE_LANGUAGES,
    DEFAULT_PROFILES,
    DOWNLOAD_ON_DEMAND_TASKS,
    DS4_ACTIVE_PARAMS_B,
    DS4_MODEL_BYTES,
    DS4_MODEL_NAME,
    DS4_TOTAL_PARAMS_B,
    HF_TASK_BACKENDS as _HF_TASK_BACKENDS,
    KNOWN_ACTIVE_PARAMS,
    LAYA_BACKEND,
    LAYA_CONTEXT,
    laya_params_b,
    LLM_BACKENDS,
    MFLUX_VERSION,
    ollama_sampling,
    ollama_total_params_b,
    MCP_PREFS_FILE,
    MLX_SERVER_CONFIG,
    local_model_dir_complete,
    NETWORK_CONF,
    PROFILES_FILE,
    PROFILES_VERSION,
    SPECIAL_TASKS,
    STANDARD_TASKS,
    TASK_FILTERS,
    THINK_CAPABLE_TASKS,
    WARM_BUDGET_FRACTION,
    active_params_b,
    cohere_language,
    ds4_installed,
    ds4_live_context,
    hf_download_args,
    hf_download_fetches,
    hf_model_backend,
    hf_unfinished_partials,
    image_candidate_eligible,
    mflux_binary,
    mflux_installed,
    uninstalled_mflux_binary,
    is_cohere_transcribe,
    merge_profile_picks as _merge_profile_picks,
    mflux_edit_command as _mflux_edit_command,
    write_edit_source,
    migrate_profiles,
    mflux_command,
    model_has_vision as _model_has_vision,
    model_matches_filter as _model_matches_filter,
    pick_model_from_prefs as _pick_model_from_prefs,
    validate_network_conf,
    warm_model_names,
    warm_task_keys,
    transcription_model_handles,
    thinking_default,
    tts_model_for_reference_clip,
    tts_needs_reference_voice,
    tts_reference_voice,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)


class _RedactTokens(logging.Filter):
    """Werkzeug logs every request line, query string included, and media
    URLs carry ?token= because an <img> can't send a header. The log is
    readable by every account on the Mac."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "token=" in message:
            record.msg = re.sub(r"token=[^&\s\"']+", "token=REDACTED", message)
            record.args = ()
        return True


for _logger_name in ("", "werkzeug"):
    logging.getLogger(_logger_name).addFilter(_RedactTokens())

# ── Config ───────────────────────────────────────────────────────────

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MLX_URL = os.environ.get("MLX_URL", "http://localhost:8000")
# ds4 is internal-only (port 8002 is never tailscale-served); the menubar
# injects DS4_URL with the configured DS4_PORT.
DS4_URL = os.environ.get("DS4_URL", "http://localhost:8002")
LAYA_URL = os.environ.get("LAYA_URL", "http://localhost:8003")
# Default Ollama keep_alive for every chat/generate/embed request from this
# server. Ollama's built-in default is 5 minutes, which causes cold reloads
# between Playground turns and kills the "model feels warm" illusion. 30m is
# long enough to survive normal interactive use and short enough not to pin
# VRAM indefinitely.
OLLAMA_KEEP_ALIVE = "30m"
OLLAMA_KEEP_ALIVE_ONDEMAND = "30s"  # non-warm models evict promptly after use


def keep_alive_for(model: str) -> str:
    """Long keep_alive for the active profile's warm models, short otherwise.

    Read-only: this runs on every inference request, so it must NOT migrate or
    write profiles.json (load_profiles writes on a version bump). It reads the
    file directly; warm_model_names/warm_task_keys self-heal a stale-version
    file without persisting. On any error it returns the short (safe) default.
    """
    try:
        data = json.loads(PROFILES_FILE.read_text()) if PROFILES_FILE.exists() else {}
        warm = warm_model_names(data)
    except Exception:
        warm = set()
    return OLLAMA_KEEP_ALIVE if model in warm else OLLAMA_KEEP_ALIVE_ONDEMAND


HTML_FILE = Path(__file__).parent / "profiles.html"
TOOLS_HTML = Path(__file__).parent / "tools.html"

IDLE_TIMEOUT = int(os.environ.get("PROFILE_IDLE_TIMEOUT", "600"))

HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"

# ── Model pull registry ──────────────────────────────────────────────
#
# Downloads run in detached subprocesses (new session, decoupled from the
# profile server lifecycle) so they survive server restarts.  The registry
# below is the authoritative record of in-flight and recently-finished pulls,
# stored as JSON under the user's config dir and guarded by an advisory lock
# so concurrent readers/writers don't race.
#
# Each worker periodically writes progress snapshots to its own file under
# PULLS_DIR; the GET endpoint merges those snapshots with registry metadata.

PULLS_DIR = Path.home() / ".config" / "local-models" / "pulls"
PULLS_FILE = PULLS_DIR / "registry.json"
PULLS_LOCK = PULLS_DIR / "registry.lock"


def _pulls_prepare_dir():
    PULLS_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def _pulls_lock():
    _pulls_prepare_dir()
    fd = os.open(str(PULLS_LOCK), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _pulls_read() -> dict:
    try:
        return json.loads(PULLS_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {"pulls": {}}


def _pulls_write(data: dict):
    _pulls_prepare_dir()
    tmp = PULLS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(PULLS_FILE)


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _progress_path(name: str) -> Path:
    return PULLS_DIR / f"{_sanitize_name(name)}.progress.json"


def _log_path(name: str) -> Path:
    return PULLS_DIR / f"{_sanitize_name(name)}.log"


def _pid_alive(pid: int) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError as e:
        return e.errno == errno.EPERM  # EPERM = exists but not ours


def _hf_cache_bytes(name: str) -> int:
    """Sum of real file bytes under the HF cache dir for a repo id.  Counts
    blobs and in-progress .incomplete partials; skips symlink snapshots.
    An absolute name is a local serving dir — sum it directly."""
    root = (Path(name) if Path(name).is_absolute()
            else HF_CACHE / f"models--{name.replace('/', '--')}")
    if not root.exists():
        return 0
    total = 0
    for p in root.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def _hf_download_bytes(name: str) -> int:
    """How much of `name`'s download is on disk, for the progress bar: the
    finished files it fetches, plus the newest partial of each unfinished
    one. The cache can hold more than that (files outside the download,
    partials of killed attempts), so _hf_cache_bytes can exceed the total."""
    root = HF_CACHE / f"models--{name.replace('/', '--')}"
    main_ref = root / "refs" / "main"
    fetched = 0
    if main_ref.exists():
        snapshot = root / "snapshots" / main_ref.read_text().strip()
        blobs = {f.resolve() for f in snapshot.rglob("*")
                 if f.is_file() and hf_download_fetches(name, f.relative_to(snapshot).as_posix())}
        fetched = sum(blob.stat().st_size for blob in blobs)
    newest_partials: dict[str, os.stat_result] = {}
    for partial in hf_unfinished_partials(root / "blobs"):
        try:
            stat = partial.stat()
        except FileNotFoundError:  # finished since the listing
            continue
        blob = partial.name.split(".")[0]
        if blob not in newest_partials or stat.st_mtime > newest_partials[blob].st_mtime:
            newest_partials[blob] = stat
    return fetched + sum(stat.st_size for stat in newest_partials.values())


def _read_progress_file(name: str) -> dict:
    try:
        return json.loads(_progress_path(name).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_progress_file(name: str, data: dict):
    _pulls_prepare_dir()
    p = _progress_path(name)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(p)


def _referenced_hf_models() -> set[str]:
    """Union of HF repo ids referenced by profiles, MCP prefs, and default
    presets.  Used to look for orphaned partial downloads."""
    names = set()
    try:
        data = _pulls_read_profiles_safe()
        for prof in (data.get("profiles") or {}).values():
            for v in (prof.get("tasks") or {}).values():
                if isinstance(v, str) and _is_hf_repo_id(v):
                    names.add(v)
    except Exception as e:
        logging.debug("_referenced_hf_models: profile scan failed: %s", e)
    try:
        prefs = load_default_prefs()
        for v in prefs.values():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and _is_hf_repo_id(item):
                        names.add(item)
    except Exception as e:
        logging.debug("_referenced_hf_models: prefs scan failed: %s", e)
    for prof in DEFAULT_PROFILES["profiles"].values():
        for v in (prof.get("tasks") or {}).values():
            if isinstance(v, str) and _is_hf_repo_id(v):
                names.add(v)
    return names


def _pulls_read_profiles_safe() -> dict:
    try:
        return json.loads(PROFILES_FILE.read_text())
    except Exception:
        return {}


def _hf_has_incomplete_blobs(name: str) -> bool:
    return bool(hf_unfinished_partials(
        HF_CACHE / f"models--{name.replace('/', '--')}" / "blobs"))


def _hf_download_processes() -> list[tuple[int, int, str]]:
    """(pid, parent pid, repo) of every `hf download` into the HF cache."""
    listing = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,command="], text=True, timeout=5)
    found = []
    for line in listing.splitlines():
        # `hf` is a script, so one word (its interpreter) may precede it.
        match = re.match(r"\s*(\d+)\s+(\d+)\s+(?:\S+\s+)?(?:\S*/)?hf download (\S+)", line)
        if match and "--local-dir" not in line:
            found.append((int(match[1]), int(match[2]), match[3]))
    return found


def _hf_downloads_with_a_parent() -> set[str]:
    """Repos some live program is downloading: the menu bar's auto-pull,
    install.sh, a terminal, or one of our own pull workers."""
    return {repo for _pid, ppid, repo in _hf_download_processes() if ppid != 1}


def _scan_orphan_partials(downloading: set[str]):
    """Surface partial HF downloads that have no registry entry.  The UI then
    shows them as 'interrupted' with a Resume button so the user isn't left
    wondering why `du` says 15 GB but nothing is happening.  Repos in
    `downloading` aren't interrupted: another program has them.

    Also cleans up registry entries for repos that are actually done (no
    unfinished blobs on disk) but got stuck as 'interrupted'."""
    with _pulls_lock():
        data = _pulls_read()
        pulls = data.setdefault("pulls", {})
        dismissed = set(data.get("dismissed", []))
        existing_live = {n for n, e in pulls.items() if _pid_alive(e.get("pid", 0))}
        changed = False
        for name in _referenced_hf_models():
            if name in existing_live or name in dismissed:
                continue
            if _hf_cache_bytes(name) <= 0:
                continue
            # Absence of unfinished blobs is the strongest "done" signal
            # we have: if huggingface_hub finished materializing every
            # blob, it atomically renamed the .incomplete file to its
            # content hash.  This check doesn't need a network size oracle
            # and covers the case where the HF API is unreachable or
            # temporarily rate-limiting us.
            fully_cached = not _hf_has_incomplete_blobs(name)
            if fully_cached or name in downloading:
                if name in pulls:
                    del pulls[name]
                    _remove_progress_file(name)
                    changed = True
                continue
            bytes_on_disk = _hf_download_bytes(name)
            total = _estimate_model_bytes(name)
            entry = pulls.get(name, {})
            entry.update({
                "kind": "hf",
                "pid": entry.get("pid", 0),
                "total_bytes": total or entry.get("total_bytes"),
                "started_at": entry.get("started_at") or time.time(),
                "status": "interrupted",
                "completed": bytes_on_disk,
            })
            pulls[name] = entry
            _write_progress_file(name, {"completed": bytes_on_disk,
                                        "total": total or None,
                                        "status": "interrupted"})
            changed = True
        if changed:
            _pulls_write(data)


def _remove_progress_file(name: str):
    try:
        _progress_path(name).unlink()
    except FileNotFoundError:
        pass


def _reconcile_pulls() -> dict:
    """Walk the registry, drop entries whose worker is gone and whose work is
    finished (or was never started), and return the current state.  Called on
    server startup and on every GET /api/models/pulls."""
    with _pulls_lock():
        data = _pulls_read()
        changed = False
        for name in list(data.get("pulls", {}).keys()):
            entry = data["pulls"][name]
            pid = entry.get("pid", 0)
            prog = _read_progress_file(name)
            prog_status = prog.get("status")
            total = entry.get("total_bytes") or prog.get("total") or 0
            completed = prog.get("completed", 0)
            # The worker writes status=success *before* its python process
            # actually exits, so a live PID + success progress file means
            # "just finished, about to exit" — we should respect the terminal
            # state rather than clobbering it back to 'running'.  Same for
            # error.  Absence of unfinished blobs is a done signal for a
            # worker that died before writing one; a live worker has none
            # either while it's between files.
            fully_cached = (entry.get("kind") == "hf"
                            and completed > 0
                            and not _pid_alive(pid)
                            and not _hf_has_incomplete_blobs(name))
            if prog_status == "success" or fully_cached:
                entry["status"] = "success"
                entry["completed"] = total or completed
                entry["total_bytes"] = total or completed
                changed = True
                continue
            if prog_status == "error":
                entry["status"] = "error"
                entry["error"] = prog.get("error", "download failed")
                entry["completed"] = completed
                changed = True
                continue
            if _pid_alive(pid):
                entry["status"] = "running"
                continue
            # Worker exited without a terminal progress marker.  An HF pull
            # that got here has unfinished blobs, whatever its byte count.
            if entry.get("kind") != "hf" and total and completed >= int(total * 0.99):
                entry["status"] = "success"
                entry["completed"] = total
                entry["total_bytes"] = total
            else:
                entry["status"] = "interrupted"
                entry["completed"] = completed
            changed = True
        if changed:
            _pulls_write(data)
        return data


def _start_pull_worker(name: str, kind: str, total_bytes: int | None) -> int:
    """Spawn a detached worker process that pulls the model and writes progress
    snapshots.  Returns the child's PID.  The worker is its own session leader
    so SIGTERM on the profile server does not propagate."""
    _pulls_prepare_dir()
    # Seed the progress file so the UI has something to read immediately.
    seed = {"completed": _hf_download_bytes(name) if kind == "hf" else 0,
            "status": "starting"}
    if total_bytes:
        seed["total"] = int(total_bytes)
    _write_progress_file(name, seed)

    log = _log_path(name).open("ab", buffering=0)
    cmd = [sys.executable, str(Path(__file__).resolve()),
           "--pull-worker",
           "--kind", kind,
           "--name", name]
    if total_bytes:
        cmd.extend(["--total", str(int(total_bytes))])
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log, stderr=log,
        start_new_session=True,
        close_fds=True,
        env={**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"},
    )
    return proc.pid


def _cancel_pull_entry(name: str) -> bool:
    """Send SIGTERM to the worker's process group.  Returns True if something
    was killed, False if the entry wasn't running."""
    with _pulls_lock():
        data = _pulls_read()
        entry = data.get("pulls", {}).get(name)
        if not entry:
            return False
        pid = entry.get("pid", 0)
    killed = False
    if _pid_alive(pid):
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            killed = True
        except (ProcessLookupError, PermissionError):
            pass
    return killed


def _kill_stray_hf_downloads(name: str):
    """Kill any `hf download <name>` whose parent has exited (its parent is
    then launchd, pid 1).  One left by a dead worker keeps holding file locks
    on `.incomplete` blobs, and a new worker's `hf` then blocks forever
    waiting on them.  One with a live parent, such as the menu bar's
    auto-pull, is that program's to stop."""
    for pid, ppid, repo in _hf_download_processes():
        if repo != name or ppid != 1:
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass


_HF_STALL_SECONDS = 180         # bytes must grow at least once per 3 minutes
_HF_MAX_RETRIES = 10            # bounded restart attempts per worker lifetime
_HF_RETRY_BASE_DELAY = 5        # exponential back-off base (seconds)


def _pull_worker_hf(name: str, total_bytes: int | None):
    """HF pull worker body.  Runs `hf download` in a retry loop with a stall
    watchdog that restarts the subprocess when the HF CDN half-closes the
    TCP connection (huggingface_hub's requests call has no socket-level
    timeout, so without this the hf child sits in CLOSE_WAIT forever while
    the worker happily reports 'running')."""
    _kill_stray_hf_downloads(name)
    time.sleep(0.5)

    # The registry's total_bytes was captured at pull-start time and may be
    # missing or wrong.  It only feeds the progress bar.
    try:
        gb = _get_hf_model_size(name)
        if gb:
            total_bytes = int(gb * 1e9)
    except Exception as e:
        logging.debug("HF size re-query for %s failed, using cached total: %s", name, e)

    def _snapshot(status="running", extra=None):
        evt = {"completed": _hf_download_bytes(name), "status": status}
        if total_bytes:
            evt["total"] = int(total_bytes)
        if extra:
            evt.update(extra)
        _write_progress_file(name, evt)

    last_err_tail = ""
    for attempt in range(_HF_MAX_RETRIES):
        # Force the legacy LFS download path in huggingface_hub.  hf_xet
        # (the Rust-based Xet client that newer HF repos ship through by
        # default) doesn't preserve partial-file state across subprocess
        # restarts — killing it truncates and starts from zero — whereas
        # the non-Xet `http_get` path opens .incomplete files in append
        # mode and issues `Range: bytes={size}-` requests, which gives us
        # real byte-level resume.  Our kill/respawn loop is worthless
        # without this.
        #
        # HF_HUB_DOWNLOAD_TIMEOUT / _ETAG_TIMEOUT keep the stdlib requests
        # layer from sitting in CLOSE_WAIT forever when the CDN hangs up.
        env = {**os.environ,
               "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}",
               "HF_HUB_DISABLE_XET": "1",
               "HF_HUB_DOWNLOAD_TIMEOUT": "30",
               "HF_HUB_ETAG_TIMEOUT": "15"}
        # Authenticated downloads get much higher rate limits on HF.
        # huggingface_hub normally picks this up from ~/.cache/huggingface/token,
        # but we set it explicitly to make the downstream CLI stop
        # printing the "unauthenticated requests" warning.
        token_file = Path.home() / ".cache" / "huggingface" / "token"
        if "HF_TOKEN" not in env and token_file.exists():
            try:
                tok = token_file.read_text().strip()
                if tok:
                    env["HF_TOKEN"] = tok
            except OSError:
                pass
        try:
            proc = subprocess.Popen(
                ["hf", "download", name, *hf_download_args(name)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=env,
            )
        except FileNotFoundError:
            _write_progress_file(name, {"status": "error",
                                        "error": "hf CLI not found (brew install huggingface-cli)"})
            return 2

        _snapshot(extra={"attempt": attempt + 1})
        last_bytes = _hf_cache_bytes(name)
        last_growth = time.time()
        stalled = False
        while proc.poll() is None:
            time.sleep(0.5)
            now_bytes = _hf_cache_bytes(name)
            if now_bytes > last_bytes:
                last_bytes = now_bytes
                last_growth = time.time()
            _snapshot(extra={"attempt": attempt + 1})
            if time.time() - last_growth > _HF_STALL_SECONDS:
                stalled = True
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    proc.wait()
                break

        rc = proc.poll() if proc.poll() is not None else proc.wait()

        if proc.stderr:
            try:
                raw_tail = proc.stderr.read().decode(errors="replace")[-400:]
                # Defence-in-depth: scrub anything that looks like an HF
                # token before we persist it.  hf usually masks tokens but
                # has historically leaked them in some error paths, and the
                # tail lands in ~/.config/local-models/pulls/<name>.json
                # which the user might paste into a bug report.
                last_err_tail = re.sub(
                    r"hf_[A-Za-z0-9]{20,}", "<redacted-hf-token>", raw_tail)
            except Exception as e:
                logging.warning("pull worker %s: failed to read stderr tail: %s", name, e)

        # Only hf knows which files the download needs, so its exit code is
        # the one signal that they're all there.  Byte counts can't say: the
        # cache also holds files outside the download.
        if rc == 0:
            final_total = total_bytes or _hf_download_bytes(name)
            _write_progress_file(name, {"completed": final_total,
                                        "total": final_total,
                                        "status": "success"})
            return 0

        # Stall or hf exited short — back off and retry with a fresh process.
        # If we're not making any forward progress at all between attempts,
        # don't spin uselessly.
        if attempt < _HF_MAX_RETRIES - 1:
            delay = _HF_RETRY_BASE_DELAY * (2 ** attempt)
            reason = "stalled" if stalled else f"exited with {rc}"
            _snapshot(extra={"attempt": attempt + 1,
                             "note": f"{reason}; retrying in {delay}s"})
            time.sleep(delay)
            continue

        # Out of retries.
        status = "error" if rc != 0 and not stalled else "interrupted"
        payload = {"completed": _hf_download_bytes(name), "status": status}
        if total_bytes:
            payload["total"] = int(total_bytes)
        if status == "error":
            payload["error"] = (last_err_tail
                                or f"hf exited with code {rc} after {_HF_MAX_RETRIES} attempts")
        else:
            payload["error"] = (f"{name}: stalled after {_HF_MAX_RETRIES} retries"
                                if stalled else last_err_tail or "interrupted")
        _write_progress_file(name, payload)
        return rc if rc else 1

    return 0


_OLLAMA_PULL_RE = re.compile(
    r"(\d+)%.*?([\d.]+)\s*([KMGT]?B)/\s*([\d.]+)\s*([KMGT]?B)")


def _parse_ollama_units(value: float, unit: str) -> int:
    mul = {"B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}
    return int(value * mul.get(unit.upper(), 1))


def _pull_worker_ollama(name: str):
    """Ollama pull worker body.  Uses the HTTP streaming API (JSON per line)
    so progress is structured rather than ANSI-tqdm."""
    try:
        resp = requests.post(f"{OLLAMA_URL}/api/pull",
                             json={"name": name, "stream": True},
                             stream=True, timeout=None)
    except Exception as e:
        _write_progress_file(name, {"status": "error", "error": f"ollama unreachable: {e}"})
        return 2

    completed = 0
    total = 0
    last_snap = 0.0
    error = None
    last_line_status = ""

    def _snapshot(status="running"):
        evt = {"completed": completed, "status": status}
        if total:
            evt["total"] = total
        if last_line_status:
            evt["message"] = last_line_status
        _write_progress_file(name, evt)

    _snapshot()
    try:
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in chunk:
                error = chunk["error"]
                break
            if "completed" in chunk:
                completed = int(chunk["completed"])
            if "total" in chunk:
                total = int(chunk["total"])
            status_msg = chunk.get("status", "")
            if status_msg:
                last_line_status = status_msg
            now = time.time()
            if now - last_snap >= 0.5:
                last_snap = now
                _snapshot()
            if status_msg == "success":
                _write_progress_file(name, {"completed": total or completed,
                                            "total": total or completed,
                                            "status": "success",
                                            "message": status_msg})
                return 0
    except Exception as e:
        error = str(e)

    _write_progress_file(name, {"completed": completed, "total": total or None,
                                "status": "error",
                                "error": error or "pull stream closed unexpectedly"})
    return 1


def _run_pull_worker(kind: str, name: str, total_bytes: int | None):
    """Entry point for --pull-worker subprocesses.  Ignore SIGINT (Ctrl-C on
    the parent terminal); only an explicit cancel (SIGTERM to our pgroup)
    should stop us."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if kind == "hf":
        return _pull_worker_hf(name, total_bytes)
    return _pull_worker_ollama(name)


def resolve_hf_snapshot(repo_id: str) -> Path | None:
    """Return the newest local snapshot directory for an HF repo id, or None
    if the repo isn't downloaded. CLI tools like mlx_video.generate_wan want a
    filesystem path for --model-dir, not the repo id."""
    return _hf_newest_snapshot(repo_id)

# Playground request tracking — keyed by thread ID so overlapping requests don't clobber
_playground_lock = threading.Lock()
_playground_active: dict[int, dict] = {}  # thread_id → {tool, model, backend, started}
PORT = int(os.environ.get("PROFILE_SERVER_PORT", "0"))  # 0 = random
HOST = os.environ.get("PROFILE_HOST", "127.0.0.1")

def load_default_prefs() -> dict[str, list[str]]:
    """Load ranked model preferences from config file."""
    if MCP_PREFS_FILE.exists():
        try:
            prefs = json.loads(MCP_PREFS_FILE.read_text())
            return {k: (v if isinstance(v, (list, dict)) else [v]) for k, v in prefs.items()}
        except Exception:
            pass
    return {}

# ── Idle shutdown ────────────────────────────────────────────────────

_last_request = time.time()


def _idle_watcher():
    if IDLE_TIMEOUT <= 0:
        return  # disabled — keep running forever
    while True:
        time.sleep(30)
        if time.time() - _last_request > IDLE_TIMEOUT:
            logging.info("Idle timeout — shutting down.")
            sys.exit(0)


# ── Ollama queries ───────────────────────────────────────────────────

def ollama_get(path, timeout=10):
    try:
        return requests.get(f"{OLLAMA_URL}{path}", timeout=timeout).json()
    except Exception as e:
        logging.warning("ollama_get %s failed: %s: %s", path, type(e).__name__, e)
        return None


def ollama_post(path, body, timeout=10):
    try:
        return requests.post(f"{OLLAMA_URL}{path}", json=body, timeout=timeout).json()
    except Exception as e:
        logging.warning("ollama_post %s failed: %s: %s", path, type(e).__name__, e)
        return None


def _is_remote_ollama():
    from urllib.parse import urlparse
    host = urlparse(OLLAMA_URL).hostname or ""
    return host not in ("localhost", "127.0.0.1", "::1")


def _read_server_ram_gb():
    """Read SERVER_RAM_GB from network.conf (set for the remote desktop)."""
    if NETWORK_CONF.exists():
        for line in NETWORK_CONF.read_text().splitlines():
            line = line.strip()
            if line.startswith("SERVER_RAM_GB="):
                val = line.partition("=")[2].strip().strip('"').strip("'")
                digits = "".join(c for c in val if c.isdigit())
                if digits:
                    v = int(digits)
                    if v > 0:
                        return v
    return None


def _query_server_ram_gb():
    """Query the remote server's RAM via Tailscale SSH (best-effort, cached)."""
    if not hasattr(_query_server_ram_gb, "_cache"):
        _query_server_ram_gb._cache = None
    if _query_server_ram_gb._cache is not None:
        return _query_server_ram_gb._cache
    ts_hostname = ""
    if NETWORK_CONF.exists():
        for line in NETWORK_CONF.read_text().splitlines():
            line = line.strip()
            if line.startswith("TAILSCALE_HOSTNAME="):
                ts_hostname = line.partition("=")[2].strip().strip('"').strip("'")
    if not ts_hostname:
        return None
    try:
        raw = subprocess.check_output(
            ["ssh", "-o", "ConnectTimeout=3", "-o", "BatchMode=yes",
             ts_hostname, "sysctl -n hw.memsize"],
            text=True, timeout=5).strip()
        gb = int(raw) >> 30
        if gb > 0:
            _query_server_ram_gb._cache = gb
            return gb
    except Exception:
        pass
    return None


def get_system_info():
    try:
        if _is_remote_ollama():
            try:
                url = f"{_desktop_profile_server_url()}/api/system"
                resp = requests.get(url, headers=_remote_auth_headers(), timeout=5)
                if resp.status_code in (401, 403):
                    return {"total_ram_bytes": 0, "total_ram_gb": 0, "mode": "client",
                            "desktop": _desktop_name(),
                            "error": f"{_desktop_name()} rejected this Mac's token. Copy "
                                     "~/.config/local-models/mcp_auth_token from it "
                                     "to this Mac, then restart Super Puppy."}
                resp.raise_for_status()
                return {**resp.json(), "mode": "client", "desktop": _desktop_name()}
            except Exception:
                pass
            gb = _read_server_ram_gb() or _query_server_ram_gb()
            if gb:
                return {"total_ram_bytes": gb << 30, "total_ram_gb": gb,
                        "mode": "client", "desktop": _desktop_name()}
        raw = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
        gb = raw >> 30
        mode = "server" if gb >= 256 else "offline"
        return {"total_ram_bytes": raw, "total_ram_gb": gb, "mode": mode}
    except Exception:
        return {"total_ram_bytes": 0, "total_ram_gb": 0, "mode": "unknown"}


def compute_active_params(model_name, total_b, mi, family):
    """Multi-strategy active param calculation for MoE models.

    Extracts architecture fields from Ollama model_info and delegates
    to lib.models.active_params_b.
    """
    def _get(suffix, default=None):
        for k, v in mi.items():
            if k.endswith(suffix) and ".vision." not in k:
                return v
        return default

    expert_count = _get(".expert_count")
    expert_used = _get(".expert_used_count")
    if expert_count:
        expert_count = int(expert_count)
    if expert_used:
        expert_used = int(expert_used)

    return active_params_b(
        model_name=model_name,
        total_b=total_b,
        family=family,
        expert_count=expert_count,
        expert_used=expert_used,
        expert_ffn=int(_get(".expert_feed_forward_length", 0) or 0),
        embed_len=int(_get(".embedding_length", 0) or 0),
        block_count=int(_get(".block_count", 0) or 0),
    )


_MODEL_CACHE_TTL = 60  # seconds
# This server starts before ds4 (~70s to load) and laya (~24s): a list
# built in that window, kept a full minute, showed their models as gone.
_MODEL_CACHE_TTL_WHILE_BACKENDS_START = 5
_model_cache = {"data": None, "ts": 0, "ttl": _MODEL_CACHE_TTL}


def _local_backend_still_starting(models) -> bool:
    if _is_remote_ollama():
        return False
    backends = {info["backend"] for info in models.values()}
    return (ds4_installed() and "ds4" not in backends) or "laya" not in backends


def get_all_models(force_refresh: bool = False):
    """Aggregate all Ollama + MLX models with metadata. Cached for 60s, or
    5s while ds4 or laya hasn't come up yet or the list is empty (in client
    mode, a desktop that refused or was unreachable)."""
    now = time.time()
    if (not force_refresh
            and _model_cache["data"] is not None
            and now - _model_cache["ts"] < _model_cache["ttl"]):
        return _model_cache["data"]
    models = _fetch_all_models()
    _model_cache["data"] = models
    _model_cache["ts"] = now
    _model_cache["ttl"] = (_MODEL_CACHE_TTL_WHILE_BACKENDS_START
                           if not models or _local_backend_still_starting(models)
                           else _MODEL_CACHE_TTL)
    return models


def _desktop_name():
    from urllib.parse import urlparse
    return (urlparse(OLLAMA_URL).hostname or "").split(".")[0]


def _desktop_profile_server_url():
    """Derive the desktop's profile-server URL from OLLAMA_URL.  Always
    https — `tailscale serve` only listens on https, never plain http."""
    from urllib.parse import urlparse
    parsed = urlparse(OLLAMA_URL)
    return f"https://{parsed.hostname}:8101"


_KNOWN_MLX_PARAMS = {
    "whisper": 1.5,
}

_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"


def _hf_model_downloaded(model_path):
    """True if the HF snapshot has real weights (safetensors/npz/bin/pth) or at
    minimum a config.json. Also checks one level of subdirectories for
    component layouts like transformer/.

    An absolute model_path is a local serving dir (MLX subfolder repos have
    no HF-cache snapshot — the cache-name mangling below would never match),
    gated on checkpoint completeness instead."""
    if not model_path:
        return False
    if Path(model_path).is_absolute():
        return local_model_dir_complete(Path(model_path))
    cache_dir = _hf_snapshot_dir(model_path)
    if not cache_dir.exists():
        return False
    for snap in sorted(cache_dir.iterdir(), reverse=True):
        for ext in ("*.safetensors", "*.npz", "*.bin", "*.pth", "config.json"):
            if list(snap.glob(ext)):
                return True
        for sub in snap.iterdir():
            if sub.is_dir():
                for ext in ("*.safetensors", "*.npz", "*.bin", "*.pth"):
                    if list(sub.glob(ext)):
                        return True
    return False


def _hf_model_is_known(model_path):
    """Gate for "may we accept this user-supplied HF model id?"  True if it's
    already in the local cache OR explicitly configured in some profile's
    task or in mcp_preferences.json's candidate lists.  False for arbitrary
    repos the operator has never opted into — protects against Playground
    callers triggering large HF downloads of unrelated repos."""
    if not model_path or "/" not in model_path:
        return False
    if _hf_model_downloaded(model_path):
        return True
    try:
        profiles = load_profiles().get("profiles", {})
        for profile in profiles.values():
            if model_path in profile.get("tasks", {}).values():
                return True
    except Exception:
        pass
    try:
        prefs = load_default_prefs()
        for candidates in prefs.values():
            if isinstance(candidates, list) and model_path in candidates:
                return True
    except Exception:
        pass
    return False


def _remote_auth_headers():
    """Headers to use when calling the desktop's profile server. The desktop
    requires bearer auth on every endpoint (no localhost shortcut), so we
    always forward the token if we have one."""
    if _PROFILE_AUTH_TOKEN:
        return {"Authorization": f"Bearer {_PROFILE_AUTH_TOKEN}"}
    return {}


def _fetch_remote_models():
    """Client mode: fetch the aggregated list from the desktop's profile server."""
    try:
        url = f"{_desktop_profile_server_url()}/api/models"
        resp = requests.get(url, headers=_remote_auth_headers(), timeout=10)
        if resp.status_code != 200:
            logging.warning(
                "Desktop profile server returned %s for /api/models — "
                "check MCP_AUTH_TOKEN matches the desktop's token.",
                resp.status_code)
            return None
        return {m["name"]: m for m in resp.json()}
    except Exception as e:
        logging.warning("Failed to fetch models from desktop profile server: %s", e)
        return None


def _fetch_ollama_models():
    """Enumerate Ollama models via /api/tags and /api/show, then overlay
    per-model loaded state (VRAM, expires_at) from /api/ps."""
    models = {}
    tags = ollama_get("/api/tags") or {}
    for m in tags.get("models", []):
        name = m["name"]
        details = m.get("details", {})
        disk_bytes = m.get("size", 0)

        show = ollama_post("/api/show", {"name": name}, timeout=5) or {}
        mi = show.get("model_info", {})
        total_b = ollama_total_params_b(mi, details.get("parameter_size"))
        family = show.get("details", {}).get("family", details.get("family", ""))
        ctx = 0
        for k, v in mi.items():
            if k.endswith(".context_length"):
                ctx = int(v)
                break
        has_vision = _model_has_vision(
            name, ollama_model_info=mi,
            ollama_projector_info=show.get("projector_info"))

        active_b = compute_active_params(name, total_b, mi, family) if total_b else 0

        models[name] = {
            "name": name,
            "backend": "ollama",
            "disk_bytes": disk_bytes,
            "vram_bytes": int(disk_bytes * 1.2),
            "total_params_b": round(total_b, 1),
            "active_params_b": round(active_b, 1),
            "context": ctx,
            "has_vision": has_vision,
            "family": family,
            "quant": details.get("quantization_level", ""),
            "is_loaded": False,
            "expires_at": None,
        }

    running = ollama_get("/api/ps") or {}
    for m in running.get("models", []):
        name = m["name"]
        if name in models:
            models[name]["is_loaded"] = True
            # Keep vram_bytes as the static weights-only estimate so profile-
            # fit math is consistent regardless of load state. The /api/ps
            # figure includes KV cache + vision projector + compute buffers
            # — real resident memory, but context-dependent and useless for
            # "does this model fit in the RAM budget" planning. Record it
            # separately for anyone who wants live observability.
            models[name]["live_vram_bytes"] = m.get("size_vram", m.get("size", 0))
            models[name]["expires_at"] = m.get("expires_at")

    return models


def _mlx_loaded_ids():
    try:
        resp = requests.get(f"{MLX_URL}/v1/models", timeout=5)
        return {m["id"] for m in resp.json().get("data", [])}
    except Exception:
        return set()


def _load_mlx_config():
    if not MLX_SERVER_CONFIG.exists():
        return {}
    try:
        cfg = yaml.safe_load(MLX_SERVER_CONFIG.read_text())
        return {entry.get("served_model_name", ""): entry
                for entry in cfg.get("models", [])}
    except Exception:
        return {}


def _parse_mlx_params(model_path, served_name):
    """Pull (total_b, active_b) from a model path like 'Qwen3.5-397B-A17B-4bit'.
    Falls back to _KNOWN_MLX_PARAMS for models that don't encode it in the name."""
    total_b, active_b = 0, 0
    total_match = re.search(r'(\d+)B', model_path)
    if total_match:
        total_b = int(total_match.group(1))
    else:
        for prefix, params in _KNOWN_MLX_PARAMS.items():
            if prefix in model_path.lower() or prefix in served_name.lower():
                total_b = params
                break
    active_match = re.search(r'A(\d+)B', model_path)
    if active_match:
        active_b = int(active_match.group(1))
    if not active_b:
        active_b = total_b
    return total_b, active_b


def _mlx_model_has_vision(model_path):
    """Thin wrapper around the canonical model_has_vision helper for MLX
    models served by mlx-openai-server. Reads config.json from the
    newest HF snapshot if one exists, then defers to the shared
    name-and-config classifier."""
    if not model_path:
        return False
    return _model_has_vision(
        model_path, hf_config=_read_newest_hf_config(model_path))


_QUANT_BYTES_PER_PARAM = (
    # Ordered most-specific-first so "mxfp8" doesn't fall through to "8bit".
    # Hyphenated spellings cover subfolder-repo local dirs (".../6-bit").
    ("2-bit", 0.25),
    ("3bit",  0.375),
    ("3-bit", 0.375),
    ("4bit",  0.5),
    ("4-bit", 0.5),
    ("nvfp4", 0.5),
    ("fp4",   0.5),
    ("5bit",  0.625),
    ("5-bit", 0.625),
    ("6bit",  0.75),
    ("6-bit", 0.75),
    ("mxfp8", 1.0),
    ("8bit",  1.0),
    ("8-bit", 1.0),
    ("fp8",   1.0),
    ("bf16",  2.0),
    ("fp16",  2.0),
    ("fp32",  4.0),
)


def _mlx_quant_footprint(model_path: str) -> tuple[float, str]:
    """Return (bytes-per-param, display-quant) derived from the model path.
    Default to bf16 when no marker is present — most MLX community repos are."""
    p = model_path.lower()
    for marker, bpp in _QUANT_BYTES_PER_PARAM:
        if marker in p:
            return bpp, marker
    return 2.0, "bf16"


def _fetch_mlx_models(existing):
    """MLX models: the YAML config is the source of truth for what SHOULD be
    installed, the HF cache confirms what IS, the MLX server marks what's
    currently loaded. Skips any name already covered by Ollama."""
    models = {}
    mlx_loaded = _mlx_loaded_ids()
    for mid, cfg in _load_mlx_config().items():
        if mid in existing:
            continue
        if mid == DS4_MODEL_NAME and ds4_installed():
            # ds4 owns glm-5.2 on machines where it's provisioned: when
            # ds4 is down the model must be absent, not resurface as a
            # stale MLX entry inviting a 418GB cold load. Machines
            # without a ds4 install (laptops, deliberate MLX fallback)
            # keep the MLX path.
            continue
        model_path = cfg.get("model_path", "")
        if not _hf_model_downloaded(model_path):
            continue

        total_b, active_b = _parse_mlx_params(model_path, mid)
        bpp, quant = _mlx_quant_footprint(model_path)
        # The model is downloaded (checked above), so its real on-disk size is
        # authoritative. Fall back to the params×quant estimate only if the cache
        # scan is empty — models whose name lacks a parseable param count and
        # aren't in _KNOWN_MLX_PARAMS (e.g. GLM-5.2-4bit) would otherwise size to 0.
        est_bytes = int(total_b * 1e9 * bpp) if total_b else 0
        disk_bytes = _hf_cache_bytes(model_path) or est_bytes

        models[mid] = {
            "name": mid,
            "backend": "mlx",
            "disk_bytes": disk_bytes,
            "vram_bytes": disk_bytes,
            "total_params_b": total_b,
            "active_params_b": active_b,
            "context": cfg.get("context_length", 0),
            # A checkpoint's vision tower is unreachable when served as
            # `lm` (text-only handler) — advertising it would route image
            # requests to a model that silently ignores them.
            "has_vision": (cfg.get("model_type") != "lm"
                           and _mlx_model_has_vision(model_path)),
            "family": "mlx",
            "quant": quant,
            "is_loaded": mid in mlx_loaded,
            "expires_at": None,
            "on_demand": cfg.get("on_demand", False),
        }
    return models


def _fetch_ds4_models(existing):
    """ds4-served glm-5.2 (512GB tier). ds4's /v1/models returns no
    params/vision metadata, so those fields are hardcoded from lib.models:
    the GGUF is not an HF snapshot and none of the existing sizing paths
    can see it. It DOES report context_length; ds4_live_context() prefers
    that live value over the DS4_CONTEXT constant so a --ctx launch-flag
    drift can't silently diverge from what's advertised here.
    Always-resident (loads at startup, never unloads): is_loaded=True,
    on_demand=False, and vram==disk counts the full 244GiB as fixed
    residency in the memory bar. Unreachable ds4 ⇒ empty dict — glm-5.2
    absent, same semantics as MLX-down."""
    if DS4_MODEL_NAME in existing:
        return {}
    try:
        resp = requests.get(f"{DS4_URL}/v1/models", timeout=2)
        if not resp.ok:
            return {}
        context = ds4_live_context(resp.json())
    except Exception:
        return {}
    return {DS4_MODEL_NAME: {
        "name": DS4_MODEL_NAME,
        "backend": "ds4",
        "disk_bytes": DS4_MODEL_BYTES,
        "vram_bytes": DS4_MODEL_BYTES,
        "total_params_b": DS4_TOTAL_PARAMS_B,
        "active_params_b": DS4_ACTIVE_PARAMS_B,
        "context": context,
        "has_vision": False,
        "family": "ds4",
        "quant": "q2k",
        "is_loaded": True,
        "expires_at": None,
        "on_demand": False,
    }}


def _fetch_laya_models(existing):
    """laya typed-decision models (the `laya` backend). /v1/models lists only
    loaded+ready models, so a cold/loading laya shows none (transient).
    Metadata is hardcoded — laya's /v1/models carries none — and `decision`
    has no TASK_FILTERS gate, but the Profiles UI and memory bar still want
    the numbers. This discovery branch is also what puts the laya repo id in
    the registry so a `decision -> convaiinnovations/laya-multilingual` pref
    resolves by exact match (decision is deliberately absent from
    HF_TASK_BACKENDS, so on-demand HF-repo resolution doesn't apply)."""
    models = {}
    try:
        resp = requests.get(f"{LAYA_URL}/v1/models", timeout=2)
        if not resp.ok:
            return {}
        entries = resp.json().get("data", [])
    except Exception:
        return {}
    for entry in entries:
        name = entry.get("id")
        if not name or name in existing:
            continue
        params = laya_params_b(name)
        models[name] = {
            "name": name,
            "backend": LAYA_BACKEND,
            "disk_bytes": 0,
            "vram_bytes": int(params * 1e9 * 2),  # fp16-ish resident estimate
            "total_params_b": params,
            "active_params_b": params,
            "context": LAYA_CONTEXT,
            "has_vision": False,
            "family": LAYA_BACKEND,
            "quant": "fp16",
            "is_loaded": True,
            "expires_at": None,
            "on_demand": False,
        }
    return models


def _fetch_hf_cache_models(existing):
    """TTS / transcription / image / video models discovered via the HF cache
    scanner (not served by Ollama or MLX-OpenAI-Server)."""
    from lib.hf_scanner import scan_hf_cache
    models = {}
    for hf_model in scan_hf_cache(_HF_TASK_BACKENDS.keys()):
        name = hf_model["name"]
        if name in existing:
            continue
        quant_str = f"{hf_model['quant_bits']}bit" if hf_model["quant_bits"] else ""
        if not quant_str and hf_model["dtypes"]:
            quant_str = hf_model["dtypes"][0].lower()
        models[name] = {
            "name": name,
            "backend": hf_model_backend(hf_model["task"], hf_model["model_type"]),
            "disk_bytes": hf_model["disk_bytes"],
            "vram_bytes": hf_model["vram_bytes"],
            "total_params_b": hf_model["total_params_b"],
            "active_params_b": hf_model["total_params_b"],
            "context": 0,
            "has_vision": False,
            "family": hf_model["task"],
            "quant": quant_str,
            "is_loaded": False,
            "on_demand": True,
            "expires_at": None,
        }
    return models


def _fetch_all_models():
    if _is_remote_ollama():
        # Only through the desktop's profile server, which checks the token:
        # its MLX and Ollama check none and aren't tailscale-served.
        return _fetch_remote_models() or {}
    models = _fetch_ollama_models()
    # ds4 before MLX: an unmigrated user yaml may still list glm-5.2 as an
    # MLX served-name; when ds4 answers, ds4 is the backend that actually
    # serves it.
    models.update(_fetch_ds4_models(existing=models))
    models.update(_fetch_mlx_models(existing=models))
    models.update(_fetch_laya_models(existing=models))
    models.update(_fetch_hf_cache_models(existing=models))
    return models


def model_matches_filter(name, model_info, task_filter):
    return _model_matches_filter(
        name,
        model_info.get("active_params_b", 0),
        model_info.get("context", 0),
        task_filter,
    )


_LLM_BACKENDS = LLM_BACKENDS


def get_eligible_tasks(name, model_info):
    """Return list of task keys this model qualifies for."""
    tasks = []
    backend = model_info.get("backend", "")

    # TASK_FILTERS (code, general, reasoning, etc.) only apply to LLM backends
    if backend in _LLM_BACKENDS:
        for task, filt in TASK_FILTERS.items():
            if model_matches_filter(name, model_info, filt):
                tasks.append(task)

    # SPECIAL_TASKS match by name prefix (vision, image_gen, tts, etc.)
    for task, spec in SPECIAL_TASKS.items():
        name_lower = name.lower()
        if any(name.startswith(p) or p.lower() in name_lower for p in spec["prefixes"]):
            tasks.append(task)

    # HF-scanned models carry a task from the scanner — ensure it's included
    family = model_info.get("family", "")
    if family in SPECIAL_TASKS and family not in tasks:
        tasks.append(family)

    if model_info.get("has_vision") and "vision" not in tasks:
        tasks.append("vision")

    # An abliterated model may serve only unfiltered and vision — never the
    # general LLM pools (code/general/reasoning), whose filters already drop
    # it via ALWAYS_EXCLUDE. Vision survives only when the tower is actually
    # reachable (has_vision, i.e. a real projector) — so an lm-served
    # uncensored MLX entry stays unfiltered-only while the GGUF (with mmproj)
    # becomes vision-eligible for on-demand use. It is never a default vision
    # pick; the profile's vision task keeps pointing at the aligned model.
    if "unfiltered" in tasks:
        return [t for t in ("unfiltered", "vision") if t in tasks]
    return tasks


# ── Profiles ─────────────────────────────────────────────────────────

def load_profiles():
    if PROFILES_FILE.exists():
        try:
            data = json.loads(PROFILES_FILE.read_text())
        except Exception:
            # Existing but unparseable — likely a transient torn read from a
            # concurrent writer, or genuine corruption. Either way, never
            # clobber it with defaults (that would wipe custom profiles); serve
            # defaults in memory and leave the file for the next clean read.
            return copy.deepcopy(DEFAULT_PROFILES)
        if data.get("version", 0) == PROFILES_VERSION:
            return data
        refreshed = migrate_profiles(data)
        save_profiles(refreshed)
        # Refresh the prefs the pickers read, for the same reason the menu bar
        # does on its startup migration: whichever process wins the race must
        # leave mcp_preferences.json consistent with the new presets, or a
        # corrected pick stays permanently shadowed by a stale one. The merge
        # is idempotent, so both doing it is harmless.
        profile = (refreshed.get("profiles") or {}).get(refreshed.get("active"))
        if profile:
            save_mcp_prefs(_merge_profile_picks(load_default_prefs(), profile))
        return refreshed
    save_profiles(DEFAULT_PROFILES)
    return copy.deepcopy(DEFAULT_PROFILES)


def save_profiles(data):
    PROFILES_FILE.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write: a concurrent reader (the other process or another Flask
    # thread) sees either the old or the new complete file, never a torn one.
    # Unique temp name per writer (process + thread): two concurrent writers
    # must not share one temp file, or they'd interleave into it (garbage
    # commit) and the loser's os.replace would hit FileNotFoundError.
    tmp = PROFILES_FILE.with_name(f"{PROFILES_FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, PROFILES_FILE)


def save_mcp_prefs(prefs):
    MCP_PREFS_FILE.parent.mkdir(parents=True, exist_ok=True)
    MCP_PREFS_FILE.write_text(json.dumps(prefs, indent=2))


# ── Flask app ────────────────────────────────────────────────────────

app = Flask(__name__)

# ── Bearer token auth for remote access ─────────────────────────────
# Every request must carry MCP_AUTH_TOKEN as a bearer header (or `?token=`
# query param for native media elements that can't set headers).  No
# localhost shortcut: Tailscale serve forwards remote requests as if they
# came from 127.0.0.1, so trusting the loopback address would silently
# bypass auth for any tailnet peer.

_PROFILE_AUTH_TOKEN = os.environ.get("MCP_AUTH_TOKEN", "")
# SP_ALLOW_NO_AUTH=1 is the explicit escape hatch for unit tests and local
# dev. Production startup (__main__) refuses to launch without either a
# token or this flag. Defense in depth: _check_auth also denies when both
# are absent, so a future refactor that runs Flask without going through
# __main__ stays fail-closed.
_ALLOW_NO_AUTH = os.environ.get("SP_ALLOW_NO_AUTH") == "1"

# Routes that are intentionally exempt from auth.  /api/identity returns
# only a pid + a per-launch random token used by the menubar to confirm
# it's talking to the child it just spawned (orphan detection); the
# handshake is the auth.
_AUTH_EXEMPT_PATHS = {"/api/identity"}

# A home-screen web app opens the manifest's tokenless start_url, with
# storage separate from Safari's, so the Playground must load before it can
# ask for the link; its nav reaches Models and Activity. These are static
# files from the public repo that hold no data: every /api/ route still
# needs the token.
_PHONE_PAGE_PATHS = frozenset({
    "/tools", "/profiles", "/activity",
    "/manifest.json", "/sw.js",
    "/pwa/icon-152.png", "/pwa/icon-180.png",
    "/pwa/icon-192.png", "/pwa/icon-512.png",
})


def _same_secret(given: str, expected: str) -> bool:
    """Constant-time, so response timing can't reveal how much of a guess
    was right. As bytes: compare_digest raises on non-ASCII str."""
    return hmac.compare_digest(given.encode("utf-8", "surrogatepass"),
                               expected.encode("utf-8", "surrogatepass"))


@app.before_request
def _check_auth():
    global _last_request
    _last_request = time.time()

    if not _PROFILE_AUTH_TOKEN:
        if _ALLOW_NO_AUTH:
            return  # explicit dev/test mode
        return jsonify({"error": "auth not configured"}), 503

    if request.path in _AUTH_EXEMPT_PATHS:
        return

    if request.method in ("GET", "HEAD") and request.path in _PHONE_PAGE_PATHS:
        return

    auth = request.headers.get("Authorization", "")
    if _same_secret(auth, f"Bearer {_PROFILE_AUTH_TOKEN}"):
        return

    # Native <img>/<audio>/<video>/<a download> can't set headers; accept
    # the token as a query param for those routes only.  Restricting it
    # here means an attacker who somehow learns the token still can't
    # use it as a clickable URL against arbitrary mutation routes.
    if (request.method == "GET"
            and _same_secret(request.args.get("token", ""), _PROFILE_AUTH_TOKEN)):
        return

    return jsonify({"error": "unauthorized"}), 403


# ── Content-Security-Policy ─────────────────────────────────────────
# Defense-in-depth behind the textContent-only render in activity.html:
# machine/version/mode/audit strings come from network payloads (fleet
# reports), so even a future render bug shouldn't be able to execute
# injected markup. Widened beyond the minimal baseline for two things the
# existing Playground/Profiles pages need: `media-src 'self'` for the
# playground's <audio>/<video> test-result players (same-origin
# /api/test/audio|video URLs), and `manifest-src 'self'` for the PWA
# <link rel="manifest"> tag every page includes. Inline styles/scripts and
# onclick="..." handlers already in tools.html/profiles.html are allowed by
# 'unsafe-inline' on script-src/style-src (no nonces/hashes are used, so
# 'unsafe-inline' is not ignored here). `frame-ancestors 'none'` because the
# phone pages load without the token, so another site could otherwise frame
# them and trick a click.
_CSP = (
    "default-src 'none'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "media-src 'self'; "
    "manifest-src 'self'; "
    "frame-ancestors 'none'"
)


@app.after_request
def _set_security_headers(response):
    response.headers["Content-Security-Policy"] = _CSP
    return response


@app.route("/")
def index():
    return send_file(str(HTML_FILE))


@app.route("/profiles")
def profiles_page():
    return send_file(str(HTML_FILE))


@app.route("/api/system")
def api_system():
    return jsonify(get_system_info())


# Identity token + pidfile so the menu-bar app can tell which profile-server
# process is actually answering on our port.  Without this, a restart race
# (previous server orphaned to init, new menubar fails to bind 8101, readiness
# probe gets a 200 from the orphan) silently leaves the UI pointing at stale
# code for the rest of the session.
PROFILE_SERVER_PIDFILE = Path.home() / ".config" / "local-models" / "profile-server.pid"
PROFILE_SERVER_TOKEN = os.environ.get("PROFILE_SERVER_TOKEN", "")
_profile_server_started_at = time.time()


@app.route("/api/identity")
def api_identity():
    """Return this process's pid + the token it was spawned with.  The menu
    bar readiness probe compares the token to what it passed via the env, and
    only considers the server healthy when they match — guaranteeing it's
    talking to the process it just spawned, not an orphan from the previous
    session that happens to be bound to the same port."""
    return jsonify({
        "pid": os.getpid(),
        "token": PROFILE_SERVER_TOKEN,
        "started_at": _profile_server_started_at,
    })


def _tailscale_fqdn():
    """This machine's tailnet FQDN, or "" if tailscale is unavailable."""
    try:
        result = subprocess.run(["tailscale", "status", "--json"],
                                capture_output=True, text=True, timeout=3)
        data = json.loads(result.stdout)
        return data.get("Self", {}).get("DNSName", "").rstrip(".")
    except Exception:
        return ""


@app.route("/api/share-url")
def api_share_url():
    """Canonical tokened Playground URL for phone/tablet bookmarking.

    The page strips the token from the address bar after load, so its own
    URL carries none to share. The token rides in the fragment, which the
    browser never sends to a server: it can't land in a request log, a
    Referer or the service worker's cache. The caller already authenticated to
    reach this route, so returning the token is not an escalation; served
    over the tailnet FQDN so the link works off-machine.
    """
    fqdn = _tailscale_fqdn()
    if fqdn:
        base = f"https://{fqdn}:{PORT}/tools"
    else:
        base = f"http://localhost:{PORT}/tools"
    return jsonify({"url": f"{base}#token={_PROFILE_AUTH_TOKEN}"})


def _write_profile_pidfile():
    try:
        PROFILE_SERVER_PIDFILE.parent.mkdir(parents=True, exist_ok=True)
        PROFILE_SERVER_PIDFILE.write_text(json.dumps({
            "pid": os.getpid(),
            "port": PORT,
            "token": PROFILE_SERVER_TOKEN,
            "started_at": _profile_server_started_at,
        }))
    except OSError:
        logging.exception("failed to write profile-server pidfile")


def _remove_profile_pidfile():
    try:
        data = json.loads(PROFILE_SERVER_PIDFILE.read_text())
        if data.get("pid") == os.getpid():
            PROFILE_SERVER_PIDFILE.unlink()
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        pass


@app.route("/api/models")
def api_models():
    force = request.args.get("refresh") == "1"
    models = get_all_models(force_refresh=force)
    for name, info in models.items():
        info["eligible_tasks"] = get_eligible_tasks(name, info)
    return jsonify(list(models.values()))


@app.route("/api/tasks")
def api_tasks():
    proxied = _proxy_to_desktop("/api/tasks", method="GET")
    if proxied is not None:
        return proxied
    prefs = load_default_prefs()
    thinking = prefs.get("thinking", {})
    all_tasks = {}
    for key, label in STANDARD_TASKS.items():
        all_tasks[key] = {"label": label, "defaults": prefs.get(key, []),
                          "thinking": thinking.get(key, thinking_default(key)),
                          "think_capable": key in THINK_CAPABLE_TASKS,
                          "download_on_demand": key in DOWNLOAD_ON_DEMAND_TASKS}
    for key, spec in SPECIAL_TASKS.items():
        all_tasks[key] = {"label": spec["label"], "defaults": prefs.get(key, []),
                          "prefixes": spec["prefixes"],
                          "thinking": thinking.get(key, thinking_default(key)),
                          "think_capable": key in THINK_CAPABLE_TASKS,
                          "download_on_demand": key in DOWNLOAD_ON_DEMAND_TASKS}
    return jsonify(all_tasks)


def _refuse_profile_edit_if_client():
    """In client mode the page shows the desktop's profiles, so saving from
    it would write the desktop's picks into this Mac's own file."""
    if _is_remote_ollama():
        return jsonify({"error": f"These are {_desktop_name()}'s profiles. "
                                 f"Change them on {_desktop_name()}."}), 403
    return None


@app.route("/api/profiles", methods=["GET"])
def api_profiles_get():
    # In client mode the desktop's picks are the ones in use. Read live, so
    # this Mac follows every change made there and keeps no copy.
    proxied = _proxy_to_desktop("/api/profiles", method="GET")
    if proxied is not None:
        return proxied
    data = load_profiles()
    # Surface models that the active profile references but aren't installed,
    # so the UI can prompt the user to pull them.  Respect the pulls
    # registry's `dismissed` list — if the user explicitly dismissed a repo
    # from the Downloads panel, they don't want to be re-prompted on every
    # page load.
    active = data.get("active")
    profile = data.get("profiles", {}).get(active, {}) if active else {}
    tasks = profile.get("tasks") or {}
    if tasks:
        missing, _ = _profile_missing_models(profile)
        try:
            with _pulls_lock():
                dismissed = set(_pulls_read().get("dismissed", []))
        except Exception:
            dismissed = set()
        missing = [m for m in missing if m not in dismissed]
        if missing:
            data["missing"] = _resolve_model_sizes(missing)
    return jsonify(data)


@app.route("/api/profiles", methods=["POST"])
def api_profiles_save():
    err = _refuse_profile_edit_if_client()
    if err:
        return err
    data = load_profiles()
    body = request.json
    name = body.get("name", "")
    if not name:
        return jsonify({"error": "name required"}), 400
    # Keep what the editor doesn't show (a preset's fallbacks and warm set):
    # the pickers and the auto-downloader depend on them.
    profile = {
        **data["profiles"].get(name, {}),
        "label": body.get("label", name),
        "description": body.get("description", ""),
        "keep_loaded": body.get("keep_loaded", []),
        "tasks": body.get("tasks", {}),
    }
    for key in ("thinking", "max_ram_gb", "fallbacks", "warm"):
        if key in body:
            profile[key] = body[key]
    data["profiles"][name] = profile
    save_profiles(data)
    return jsonify({"ok": True})


@app.route("/api/profiles/<name>", methods=["DELETE"])
def api_profiles_delete(name):
    err = _refuse_profile_edit_if_client()
    if err:
        return err
    data = load_profiles()
    data["profiles"].pop(name, None)
    if data["active"] == name:
        data["active"] = None
    save_profiles(data)
    return jsonify({"ok": True})


def _check_missing_models(prefs):
    """Check prefs for models not available in any backend.

    Returns (missing_pullable, stale_warnings) where missing_pullable is a list
    of model names that can be downloaded (Ollama or HuggingFace), and
    stale_warnings is a list of descriptive strings for references that can't
    be resolved by any known mechanism.
    """
    models = get_all_models()
    missing_pullable = []
    stale_warnings = []
    if not models:
        return missing_pullable, stale_warnings

    def _model_exists(name):
        return name in models or any(n.startswith(name + ":") for n in models)

    seen = set()
    for task, candidates in prefs.items():
        if task == "thinking" or not isinstance(candidates, list):
            continue
        # Download-on-demand backends (mflux, mlx-audio, mlx-video) fetch HF
        # repos on first use, so a profile-assigned HF path for one of these
        # tasks isn't "missing" — flagging it would nag the user to pre-pull
        # something pick() already handles transparently.
        on_demand = task in DOWNLOAD_ON_DEMAND_TASKS
        for c in candidates:
            if on_demand and "/" in c:
                continue
            # ds4-served models are pre-provisioned by install.sh, not
            # pullable — prompting would dead-end in `ollama pull glm-5.2`.
            if c == DS4_MODEL_NAME:
                continue
            # A server still loading a repo (laya at startup) doesn't list
            # it yet; offering to download what's on disk changes nothing.
            if "/" in c and _hf_model_downloaded(c):
                continue
            if not _model_exists(c) and c not in seen:
                seen.add(c)
                missing_pullable.append(c)
    return missing_pullable, stale_warnings


def _profile_missing_models(profile):
    """Models the profile's OWN task picks reference but aren't installed.

    Scopes the missing check to the profile's chosen model per task — not the
    full default-prefs fallback lists — so the UI only ever prompts to download
    what the active profile actually uses, not every alternate candidate.
    """
    tasks = profile.get("tasks") or {}
    return _check_missing_models({task: [pick] for task, pick in tasks.items()})


def _resolve_model_sizes(model_names):
    """Get download sizes for Ollama models via local API or registry.

    Returns a list of {name, size_gb} dicts. size_gb is null if unknown.
    """
    result = []
    for name in model_names:
        if "/" in name and ":" not in name:
            size_gb = _get_hf_model_size(name)
        else:
            size_gb = _get_ollama_model_size(name)
        result.append({"name": name, "size_gb": size_gb})
    return result


def _get_hf_model_size(name):
    """Resolve a HuggingFace model's on-disk size in GB.

    The /tree/main endpoint is authoritative — it sums the exact files that
    `hf download` will write, given `recursive` (without it, only the root's
    files are listed) and the repo's download scope.  The /api/models/{id}
    endpoint's `usedStorage` field is HF's *storage-side* metric and includes
    historical revisions and LFS dedup accounting, so for something like
    Voxtral-bf16 it reports 19.5GB when the main-branch files total 8.0GB.
    Prefer tree; fall back to the weaker signals only if the tree API is
    unreachable."""
    try:
        total = 0
        page = f"https://huggingface.co/api/models/{name}/tree/main?recursive=true"
        while page:
            resp = requests.get(page, timeout=10)
            resp.raise_for_status()
            total += sum(f["size"] for f in resp.json()
                         if f["type"] == "file" and hf_download_fetches(name, f["path"]))
            page = resp.links.get("next", {}).get("url")
        if total > 0:
            return round(total / 1e9, 2)
    except (requests.RequestException, ValueError) as e:
        logging.info("HF file listing for %s failed, using its summary: %s", name, e)
    try:
        resp = requests.get(
            f"https://huggingface.co/api/models/{name}",
            timeout=5)
        if resp.ok:
            data = resp.json()
            safet = data.get("safetensors")
            if isinstance(safet, dict) and safet.get("total"):
                return round(int(safet["total"]) / 1e9, 2)
            sibs_total = sum((s.get("size") or 0) for s in data.get("siblings", []))
            if sibs_total > 0:
                return round(sibs_total / 1e9, 2)
            used = data.get("usedStorage")
            if used:
                return round(int(used) / 1e9, 2)
    except Exception:
        pass
    return None


def _get_ollama_model_size(name):
    """Resolve model size in GB. Tries local API first, then registry."""
    # Try local /api/show (works for installed models with cached manifests)
    try:
        info = ollama_post("/api/show", {"name": name})
        if info and "size" in info:
            return round(info["size"] / 1e9, 1)
    except Exception:
        pass
    # Try Ollama registry manifest (works for any published model)
    try:
        parts = name.split(":")
        model = parts[0]
        tag = parts[1] if len(parts) > 1 else "latest"
        # Handle namespaced models (e.g. "avil/ui-tars")
        if "/" in model:
            org, repo = model.split("/", 1)
            manifest_url = f"https://registry.ollama.ai/v2/{org}/{repo}/manifests/{tag}"
        else:
            manifest_url = f"https://registry.ollama.ai/v2/library/{model}/manifests/{tag}"
        resp = requests.get(manifest_url,
                            headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"},
                            timeout=5)
        if resp.ok:
            data = resp.json()
            total = sum(layer.get("size", 0) for layer in data.get("layers", []))
            if total > 0:
                return round(total / 1e9, 1)
    except Exception:
        pass
    return None


@app.route("/api/profiles/<name>/activate", methods=["POST"])
def api_profiles_activate(name):
    """Save preferences only. Does not touch running models.

    Returns missing models (Ollama or HuggingFace, pullable) separately from
    truly stale references so the UI can offer to download them.
    """
    err = _refuse_profile_edit_if_client()
    if err:
        return err
    data = load_profiles()
    profile = data["profiles"].get(name)
    if not profile:
        return jsonify({"error": f"Profile '{name}' not found"}), 404

    current = _merge_profile_picks(load_default_prefs(), profile)

    # The prompt lists only the profile's own picks, but `current` (the merged
    # fallback lists) is what gets saved so the MCP server keeps its fallbacks.
    missing_ollama, stale_warnings = _profile_missing_models(profile)

    save_mcp_prefs(current)

    data["active"] = name
    save_profiles(data)

    return jsonify({
        "ok": True,
        "warnings": stale_warnings,
        "missing": _resolve_model_sizes(missing_ollama),
    })


def _is_hf_repo_id(name: str) -> bool:
    """HuggingFace models are org/name; Ollama tags are name[:tag]."""
    return "/" in name and ":" not in name


def _refuse_if_client():
    """Downloads must happen on the machine that actually serves the model —
    reject pull calls on a laptop pointed at a desktop Tailscale server."""
    if _is_remote_ollama():
        return jsonify({
            "error": "Pulls are only allowed on the machine that hosts the models. "
                     "Run this on the server (desktop) directly."
        }), 403
    return None


@app.route("/api/models/pull", methods=["POST"])
def api_models_pull():
    """Kick off one or more detached model pulls.  Returns immediately with
    the list of names that were accepted; progress is observed via
    GET /api/models/pulls, which is persistent across server restarts."""
    err = _refuse_if_client()
    if err is not None:
        return err
    body = request.get_json(silent=True) or {}
    model_names = body.get("models", [])
    if not model_names:
        return jsonify({"error": "No models specified"}), 400

    started, skipped = [], []
    downloading = _hf_downloads_with_a_parent()
    with _pulls_lock():
        data = _pulls_read()
        pulls = data.setdefault("pulls", {})
        dismissed = set(data.get("dismissed", []))
        # Explicit resume overrides a previous dismissal.
        if dismissed & set(model_names):
            data["dismissed"] = sorted(dismissed - set(model_names))
        for requested in model_names:
            # A bare MLX served-name (no "/", no ":") isn't an Ollama tag — it
            # maps to an HF repo in the MLX config. Resolve it to that model_path
            # so we hf-download it, rather than `ollama pull <served-name>`, which
            # 404s with "file does not exist" on the manifest.
            name = requested
            if "/" not in requested and ":" not in requested:
                resolved = _load_mlx_config().get(requested, {}).get("model_path")
                if resolved:
                    name = resolved
            entry = pulls.get(name)
            if name in downloading or (entry and _pid_alive(entry.get("pid", 0))):
                skipped.append(name)
                continue
            kind = "hf" if _is_hf_repo_id(name) else "ollama"
            total_bytes = None
            if kind == "hf":
                try:
                    size_gb = _get_hf_model_size(name)
                    if size_gb:
                        total_bytes = int(size_gb * 1e9)
                except Exception:
                    pass
            pid = _start_pull_worker(name, kind, total_bytes)
            pulls[name] = {
                "kind": kind,
                "pid": pid,
                "total_bytes": total_bytes,
                "started_at": time.time(),
                "status": "running",
            }
            started.append(name)
        _pulls_write(data)

    return jsonify({"started": started, "skipped": skipped}), 202


@app.route("/api/models/pulls", methods=["GET"])
def api_models_pulls():
    """Return all known pulls with live byte counts merged in from the
    per-repo progress files, plus the downloads other programs are running,
    which the page can show but not cancel."""
    err = _refuse_if_client()
    if err is not None:
        return err
    downloading = _hf_downloads_with_a_parent()
    _scan_orphan_partials(downloading)
    data = _reconcile_pulls()
    out = [{
        "name": name,
        "kind": "hf",
        "status": "running",
        "completed": _hf_download_bytes(name),
        "total": _estimate_model_bytes(name),
        "started_at": None,
        "error": None,
        "message": None,
        "pid": None,
        "alive": True,
        "cancelable": False,
    } for name in sorted((downloading & _referenced_hf_models()) - set(data.get("pulls", {})))]
    for name, entry in data.get("pulls", {}).items():
        prog = _read_progress_file(name)
        completed = prog.get("completed", entry.get("completed", 0))
        total = prog.get("total") or entry.get("total_bytes") or 0
        # Terminal state from the progress file wins over the registry's
        # best guess — the worker writes `success`/`error` immediately before
        # exiting, and the registry doesn't see that until the next reconcile.
        prog_status = prog.get("status")
        status = entry.get("status", "running")
        if prog_status in ("success", "error"):
            status = prog_status
        # Normalize the numbers so the UI's bar hits exactly 100% on done.
        if status == "success" and total:
            completed = total
        out.append({
            "name": name,
            "kind": entry.get("kind"),
            "status": status,
            "completed": int(completed or 0),
            "total": int(total or 0),
            "started_at": entry.get("started_at"),
            "error": entry.get("error") or prog.get("error"),
            "message": prog.get("message"),
            "pid": entry.get("pid"),
            "alive": _pid_alive(entry.get("pid", 0)),
            "cancelable": True,
        })
    out.sort(key=lambda e: e.get("started_at") or 0, reverse=True)
    return jsonify({"pulls": out})


@app.route("/api/models/pulls/<path:name>", methods=["DELETE"])
def api_models_pull_cancel(name):
    """Cancel (SIGTERM) a running pull or forget an interrupted/error/done one.

    `?dismiss=1` also adds the repo to a persistent ignore list, so the
    orphan-partial scanner won't re-surface it on the next GET.  The cache
    bytes are left on disk either way — only the registry state is touched.
    """
    err = _refuse_if_client()
    if err is not None:
        return err
    dismiss = request.args.get("dismiss") == "1"
    _cancel_pull_entry(name)
    with _pulls_lock():
        data = _pulls_read()
        if name in data.get("pulls", {}):
            del data["pulls"][name]
        if dismiss:
            dismissed = set(data.get("dismissed", []))
            dismissed.add(name)
            data["dismissed"] = sorted(dismissed)
        _pulls_write(data)
    try:
        _progress_path(name).unlink()
    except FileNotFoundError:
        pass
    return jsonify({"ok": True})


@app.route("/api/profiles/<name>/warm", methods=["POST"])
def api_profiles_warm(name):
    """Pre-load the preferred models into server memory."""
    proxied = _proxy_to_desktop(f"/api/profiles/{name}/warm")
    if proxied is not None:
        return proxied
    data = load_profiles()
    profile = data["profiles"].get(name)
    if not profile:
        return jsonify({"error": f"Profile '{name}' not found"}), 404

    tasks = profile.get("tasks", {})
    if not tasks:
        return jsonify({"ok": True, "loaded": []})

    models = get_all_models()
    warm_keys = warm_task_keys(name, profile)
    candidates = list(dict.fromkeys(tasks[k] for k in warm_keys if k in tasks))

    ollama_to_load = []
    mlx_to_load = []
    for name in candidates:
        if name not in models:
            continue
        backend = models[name]["backend"]
        if backend == "ollama":
            ollama_to_load.append(name)
        elif backend == "mlx":
            mlx_to_load.append(name)

    # Skip Ollama models already in memory
    ps = ollama_get("/api/ps") or {}
    already = {m["name"] for m in ps.get("models", [])}
    ollama_to_load = [m for m in ollama_to_load if m not in already]

    loaded = []

    for model in ollama_to_load:
        try:
            requests.post(f"{OLLAMA_URL}/api/generate",
                          json={"model": model, "prompt": "",
                                "keep_alive": OLLAMA_KEEP_ALIVE},
                          timeout=300)
            loaded.append(model)
        except Exception as e:
            logging.warning("warm: failed to preload ollama %s: %s", model, e)

    # MLX on-demand models: a tiny completion request triggers loading.
    # They persist in memory for their idle_timeout (120-300s).
    for model in mlx_to_load:
        try:
            requests.post(f"{MLX_URL}/v1/chat/completions",
                          json={"model": model, "max_tokens": 1,
                                "messages": [{"role": "user", "content": "hi"}]},
                          timeout=120)
            loaded.append(model)
        except Exception as e:
            logging.warning("warm: failed to preload mlx %s: %s", model, e)

    _model_cache["data"] = None
    return jsonify({"ok": True, "loaded": loaded})


_model_size_cache = {}


def _estimate_model_bytes(model):
    """Best-effort size (bytes) for a model not present locally, via the HF tree
    API. Resolves bare MLX served-names to their model_path. Cached — model
    sizes are static. Returns 0 when no size can be determined."""
    if model in _model_size_cache:
        return _model_size_cache[model]
    path = model
    if "/" not in model and ":" not in model:
        path = _load_mlx_config().get(model, {}).get("model_path") or model
    est = 0
    if "/" in path:
        try:
            gb = _get_hf_model_size(path)
            if gb:
                est = int(gb * 1e9)
        except Exception:
            est = 0
    _model_size_cache[model] = est
    return est


def _estimate_model_bytes_bulk(model_names):
    """Estimate several models concurrently (each is a blocking HF call)."""
    if not model_names:
        return {}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(8, len(model_names))) as ex:
        return dict(zip(model_names, ex.map(_estimate_model_bytes, model_names)))


@app.route("/api/profiles/<name>/memory", methods=["GET"])
def api_profiles_memory(name):
    """Residency math for the memory bar: warm set vs budget, transient peak, state."""
    proxied = _proxy_to_desktop(f"/api/profiles/{name}/memory", method="GET")
    if proxied is not None:
        return proxied
    data = load_profiles()
    profile = data.get("profiles", {}).get(name)
    if not profile:
        return jsonify({"error": f"Profile '{name}' not found"}), 404

    models = get_all_models()
    tasks = profile.get("tasks", {})
    warm_keys = warm_task_keys(name, profile)

    def local_size(model):
        info = models.get(model) or {}
        return int(info.get("vram_bytes") or info.get("disk_bytes") or 0)

    warm_names = list(dict.fromkeys(tasks[k] for k in warm_keys if k in tasks))
    warm_set = set(warm_names)
    on_names = list(dict.fromkeys(
        m for k, m in tasks.items() if k not in warm_keys and m not in warm_set))

    def task_for(model):
        return next((k for k, m in tasks.items() if m == model), None)

    # Models not present locally (e.g. viewing a higher-RAM tier's profile) have
    # no local size. Estimate them from HF so the bar shows a real figure rather
    # than 0, and flag them as estimated/not-downloaded for the UI.
    all_names = warm_names + on_names
    local = {m: local_size(m) for m in all_names}
    estimates = _estimate_model_bytes_bulk([m for m in all_names if local[m] <= 0])

    def entry(m):
        b = local[m] or estimates.get(m, 0)
        return {"name": m, "task": task_for(m), "bytes": b,
                "downloaded": local[m] > 0,
                "estimated": local[m] <= 0 and b > 0}

    warm = [entry(m) for m in warm_names]
    on_demand = [entry(m) for m in on_names]

    cap_bytes = int(profile.get("max_ram_gb", 0)) << 30
    budget_bytes = int(cap_bytes * WARM_BUDGET_FRACTION)
    warm_bytes = sum(x["bytes"] for x in warm)
    largest_on_demand = max((x["bytes"] for x in on_demand), default=0)
    peak_bytes = warm_bytes + largest_on_demand

    if warm_bytes > cap_bytes:
        state = "thrash"
    elif warm_bytes > budget_bytes or peak_bytes > cap_bytes:
        state = "tight"
    else:
        state = "ok"

    return jsonify({
        "cap_bytes": cap_bytes, "budget_bytes": budget_bytes,
        "warm": warm, "warm_bytes": warm_bytes,
        "on_demand": on_demand, "largest_on_demand_bytes": largest_on_demand,
        "peak_bytes": peak_bytes, "state": state,
    })


# ── Tool tester ──────────────────────────────────────────────────────


@app.route("/tools")
def tools_page():
    return send_file(str(TOOLS_HTML))


@contextmanager
def _track_playground(tool, model, backend):
    """Track what the playground is currently doing so /api/gpu can report it."""
    tid = threading.get_ident()
    started = time.time()
    with _playground_lock:
        _playground_active[tid] = {"tool": tool, "model": model, "backend": backend,
                                   "started": started}
    status, error_msg = "ok", None
    try:
        yield
    except GeneratorExit:
        # A streamed response the browser stopped (Stop, closed tab): Flask
        # closes the generator mid-stream. Not a backend error.
        status, error_msg = "cancelled", "client disconnected before the response finished"
        raise
    except Exception as e:
        status, error_msg = "error", str(e)
        raise
    finally:
        with _playground_lock:
            _playground_active.pop(tid, None)
        completed_at = time.time()
        activity.log_request(
            tool=tool, model=model, backend=backend, source="playground",
            status=status,
            duration_ms=int((completed_at - started) * 1000),
            started_at=started, completed_at=completed_at,
            error_msg=error_msg,
        )


def _pick_model_for_task(task, language=None):
    """Resolve preferred model for a task. Returns (model_name, backend, warning).

    Wraps the shared `pick_model_from_prefs` with the profile-server-
    specific behaviors: HF download-on-demand is enabled (so a freshly-
    set profile can dispatch the first call against an unpulled model);
    no fallback to "general" prefs (the Playground caller has its own
    higher-level fallback logic).
    """
    prefs = load_default_prefs()
    models = get_all_models()
    candidates = prefs.get(task, [])
    if isinstance(candidates, str):
        candidates = [candidates]
    # Vision needs a real encoder, not just a resolvable name: Ollama's
    # `-mlx` tags advertise vision they can't do. Skip the impostors.
    is_eligible = None
    if task == "vision":
        is_eligible = lambda name, _b: models.get(name, {}).get("has_vision", False)
    elif task in ("image_gen", "image_edit"):
        is_eligible = image_candidate_eligible(task)
    elif task == "transcription":
        is_eligible = lambda name, _b: transcription_model_handles(name, language)
    result = _pick_model_from_prefs(
        task, models, prefs,
        allow_hf_on_demand=True,
        fallback_to_general=False,
        is_eligible=is_eligible,
    )
    if result:
        return result[0], result[1], None
    warning = None
    if candidates:
        warning = (f"Profile models for '{task}' not available: {', '.join(candidates)} "
                   f"— using fallback")
    return None, None, warning


def _chat_url(backend):
    """Return the chat endpoint URL for a backend."""
    if backend == "mlx":
        return f"{MLX_URL}/v1/chat/completions"
    if backend == "ds4":
        return f"{DS4_URL}/v1/chat/completions"
    return f"{OLLAMA_URL}/api/chat"


_MISSING_TOOL_HELP = {
    "mflux-generate": f"mflux {MFLUX_VERSION} is not installed (or an older mflux lacks this model's tool). Install with: uv tool install --python 3.12 mflux=={MFLUX_VERSION}",
    "mflux-generate-kontext": f"mflux {MFLUX_VERSION} is not installed. Install with: uv tool install --python 3.12 mflux=={MFLUX_VERSION}",
    "ffmpeg": "ffmpeg is not installed. Install with: brew install ffmpeg",
}


def _friendly_error(e, tool_name: str = "") -> str:
    """Turn common exceptions into actionable messages."""
    if isinstance(e, FileNotFoundError):
        cmd = str(e).split("'")[-2] if "'" in str(e) else ""
        hint = _MISSING_TOOL_HELP.get(cmd, "")
        return hint or f"{tool_name}: {e}"
    if isinstance(e, requests.RequestException):
        return f"{tool_name}: {_requests_error_detail(e)}"
    return f"{tool_name}: {e}"


def _requests_error_detail(e):
    """Extract a useful error message from a requests exception."""
    if isinstance(e, requests.HTTPError) and e.response is not None:
        body = e.response.text[:500] if e.response.text else ""
        if e.response.status_code == 404 and "not found" in body.lower():
            import re
            model_match = re.search(r"model '([^']+)'", body)
            model_name = model_match.group(1) if model_match else "the model"
            return (f"Model {model_name} is not downloaded. "
                    f"Pull it first: ollama pull {model_name}")
        if "libmlxc.dylib not found" in body:
            return ("Ollama's MLX image-gen runner can't find libmlxc.dylib "
                    "(OLLAMA_LIBRARY_PATH missing from its env). Quit Ollama "
                    "and relaunch it — Super Puppy has already pushed the "
                    "correct value into launchd, so the next start will work.")
        return f"HTTP {e.response.status_code} from {e.response.url} — {body or '(empty body)'}"
    if isinstance(e, requests.ConnectionError):
        return f"Cannot connect to backend — is it running? ({e})"
    if isinstance(e, requests.Timeout):
        return f"Request timed out ({e})"
    return str(e)


def _attach_image(messages, image_b64, backend):
    messages = [dict(m) for m in messages]
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            msg = messages[i]
            if backend == "mlx":
                text = msg["content"] if isinstance(msg["content"], str) else ""
                msg["content"] = [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/png;base64,{image_b64}"}},
                ]
            else:
                msg["images"] = [image_b64]
            break
    return messages


# mlx-openai-server allows 1,000,000 tokens to a request with no cap, and
# its timeout ends only the HTTP call: a qwen3.5-small thinking loop held
# the model's one inference thread for 20 minutes. local_generate's default.
PLAYGROUND_MAX_TOKENS = 8192


def _chat(model, backend, messages, timeout=600, tool="chat", image_b64=None, think=True):
    """Send a chat request to the appropriate backend.

    If image_b64 is set, the last user message is augmented in the backend's
    native image format (OpenAI image_url for mlx, `images` field for ollama).

    think=False disables chain-of-thought for models that support it — Qwen3
    (including 3.6) via MLX uses `chat_template_kwargs.enable_thinking`;
    Ollama uses its native `think: false` flag; ds4 uses its own native
    `"thinking": {"type": "disabled"}` field (its MLX-convention shim is
    verified broken — never send it chat_template_kwargs).

    timeout=600 because a cold on-demand load of a frontier-tier MLX model
    (~400GB, 80-140s) stacks with a thinking-model generation; 300s cut off
    real requests while the backend was still working."""
    if image_b64:
        messages = _attach_image(messages, image_b64, backend)
    with _track_playground(tool, model, backend):
        try:
            if backend == "ds4":
                # ds4's own MLX-convention shim (chat_template_kwargs.
                # enable_thinking) is verified broken (reasoning migrates
                # into `content`) — never forward that key. ds4 has a
                # NATIVE thinking control instead (verified live
                # 2026-07-23): thinking is default-on; think=False disables
                # it via `"thinking": {"type": "disabled"}`.
                body = {"model": model, "messages": messages, "stream": False,
                        "max_tokens": PLAYGROUND_MAX_TOKENS}
                if not think:
                    body["thinking"] = {"type": "disabled"}
                resp = requests.post(f"{DS4_URL}/v1/chat/completions",
                                     json=body, timeout=timeout)
                resp.raise_for_status()
                # strict=False: ds4 emits unescaped control chars in long
                # reasoning_content; resp.json() intermittently raises.
                return ds4_answer(model, json.loads(resp.text, strict=False), PLAYGROUND_MAX_TOKENS, think)
            elif backend == "mlx":
                body = {"model": model, "messages": messages, "stream": False,
                        "max_tokens": PLAYGROUND_MAX_TOKENS}
                if not think:
                    body["chat_template_kwargs"] = {"enable_thinking": False}
                resp = requests.post(f"{MLX_URL}/v1/chat/completions",
                                     json=body, timeout=timeout)
                resp.raise_for_status()
                return mlx_answer(model, resp.json(), PLAYGROUND_MAX_TOKENS, think)
            else:
                # Ollama would otherwise drop the start of a prompt that
                # doesn't fit, and answer anyway.
                body = {"model": model, "messages": messages, "stream": False, "truncate": False,
                        "keep_alive": keep_alive_for(model),
                        "options": {"num_predict": PLAYGROUND_MAX_TOKENS, **ollama_sampling(model)}}
                if not think:
                    body["think"] = False
                resp = requests.post(f"{OLLAMA_URL}/api/chat", json=body,
                                     timeout=timeout)
                resp.raise_for_status()
                return ollama_answer(model, resp.json(), PLAYGROUND_MAX_TOKENS)
        except requests.RequestException as e:
            raise RuntimeError(f"Chat ({model} via {backend}): {_requests_error_detail(e)}") from e


def _rest_of_streamed_answer(streamed, judged):
    """The part of the judged answer (lib/chat_replies.py) the stream hasn't
    sent: all of it when nothing streamed as answer (a Qwen reply on MLX
    that never closed its thinking is its answer, as in _chat), otherwise
    the cut-off marker, if any."""
    marker = marked_if_cut_off("", PLAYGROUND_MAX_TOKENS, True)
    if not streamed.strip():
        rest = judged
    else:
        rest = marker if judged.endswith(marker) else ""
    if rest:
        yield f"data: {json.dumps({'token': rest})}\n\n"


def _chat_stream(model, backend, messages, think=True, tool="chat"):
    """Stream chat tokens as SSE events. Yields 'data: {...}\\n\\n' strings.

    The whole body runs inside _track_playground, like every other
    Playground call, so the stream shows on /api/gpu while it runs and is
    logged to the activity DB when it ends: ok, error (a backend failure
    mid-stream, or a reply with no answer), or cancelled (the browser
    stopped it). Reasoning streams as `thinking` events, never as tokens.
    """
    with _track_playground(tool, model, backend):
        if backend == "ds4":
            # OpenAI-style SSE like MLX, but: never forward the MLX-
            # convention chat_template_kwargs.enable_thinking shim (broken
            # on ds4 — use ds4's native `thinking` field instead), and
            # parse chunks with strict=False (unescaped control chars in
            # streamed reasoning/content).
            body = {"model": model, "messages": messages, "stream": True,
                    "max_tokens": PLAYGROUND_MAX_TOKENS}
            if not think:
                body["thinking"] = {"type": "disabled"}
            try:
                # timeout=600: no SSE chunk flows during prefill, and a
                # 131072-ctx prompt measured 323s of prefill — a 300s
                # first-chunk read timeout would kill exactly the long
                # requests the raised context exists for. ds4 also
                # serializes requests, so queueing adds to first-byte time.
                resp = requests.post(f"{DS4_URL}/v1/chat/completions",
                                     json=body, stream=True, timeout=600)
                resp.raise_for_status()
                yield f"data: {json.dumps({'model': model})}\n\n"
                content, reasoning, finish_reason = "", "", None
                for line in resp.iter_lines():
                    if not line:
                        continue
                    text = line.decode("utf-8", errors="replace")
                    if text.startswith("data: "):
                        text = text[6:]
                    if text.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(text, strict=False)
                    except json.JSONDecodeError:
                        continue
                    choice = (chunk.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    finish_reason = choice.get("finish_reason") or finish_reason
                    if delta.get("reasoning_content"):
                        reasoning += delta["reasoning_content"]
                        yield f"data: {json.dumps({'thinking': True})}\n\n"
                    if delta.get("content"):
                        content += delta["content"]
                        yield f"data: {json.dumps({'token': delta['content']})}\n\n"
            except requests.RequestException as e:
                raise RuntimeError(
                    f"Stream ({model} via {backend}): "
                    f"{_requests_error_detail(e)}") from e
            reply = {"choices": [{"message": {"content": content, "reasoning_content": reasoning},
                                  "finish_reason": finish_reason}]}
            yield from _rest_of_streamed_answer(content, ds4_answer(model, reply, PLAYGROUND_MAX_TOKENS, think))
        elif backend == "mlx":
            # The usage chunk is how mlx_answer tells a reply cut off at the cap.
            body = {"model": model, "messages": messages, "stream": True,
                    "max_tokens": PLAYGROUND_MAX_TOKENS, "stream_options": {"include_usage": True}}
            if not think:
                body["chat_template_kwargs"] = {"enable_thinking": False}

            def answer_in(content):
                # Qwen's reasoning streams first, closed by </think> (see mlx_answer).
                if not (think and mlx_model_thinks_by_default(model)):
                    return content
                _reasoning, closed, after = content.partition("</think>")
                return after.lstrip() if closed else ""

            try:
                resp = requests.post(f"{MLX_URL}/v1/chat/completions",
                                     json=body, stream=True, timeout=300)
                resp.raise_for_status()
                yield f"data: {json.dumps({'model': model})}\n\n"
                content, streamed, finish_reason, usage = "", "", None, {}
                for line in resp.iter_lines():
                    if not line:
                        continue
                    text = line.decode("utf-8", errors="replace")
                    if text.startswith("data: "):
                        text = text[6:]
                    if text.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    usage = chunk.get("usage") or usage
                    choice = (chunk.get("choices") or [{}])[0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    token = (choice.get("delta") or {}).get("content") or ""
                    if not token:
                        continue
                    content += token
                    answer_so_far = answer_in(content)
                    if len(answer_so_far) > len(streamed):
                        yield f"data: {json.dumps({'token': answer_so_far[len(streamed):]})}\n\n"
                        streamed = answer_so_far
                    else:
                        yield f"data: {json.dumps({'thinking': True})}\n\n"
            except requests.RequestException as e:
                raise RuntimeError(
                    f"Stream ({model} via {backend}): "
                    f"{_requests_error_detail(e)}") from e
            reply = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
                     "usage": usage}
            yield from _rest_of_streamed_answer(streamed, mlx_answer(model, reply, PLAYGROUND_MAX_TOKENS, think))
        else:
            body = {"model": model, "messages": messages, "stream": True, "truncate": False,
                    "keep_alive": keep_alive_for(model),
                    "options": {"num_predict": PLAYGROUND_MAX_TOKENS, **ollama_sampling(model)}}
            if not think:
                body["think"] = False
            try:
                resp = requests.post(f"{OLLAMA_URL}/api/chat", json=body,
                                     stream=True, timeout=300)
                resp.raise_for_status()
                yield f"data: {json.dumps({'model': model})}\n\n"
                content, done_reason = "", None
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                        msg = chunk.get("message", {})
                        token = msg.get("content", "")
                        thinking = msg.get("thinking", "")
                        if thinking:
                            yield f"data: {json.dumps({'thinking': True})}\n\n"
                        if token:
                            content += token
                            yield f"data: {json.dumps({'token': token})}\n\n"
                        if chunk.get("done"):
                            done_reason = chunk.get("done_reason")
                            break
                    except json.JSONDecodeError:
                        pass
            except requests.RequestException as e:
                raise RuntimeError(
                    f"Stream ({model} via {backend}): "
                    f"{_requests_error_detail(e)}") from e
            reply = {"message": {"content": content}, "done_reason": done_reason}
            yield from _rest_of_streamed_answer(content, ollama_answer(model, reply, PLAYGROUND_MAX_TOKENS))
        yield "data: {\"done\": true}\n\n"


STREAM_TOOLS = {"code", "general", "review", "translate", "summarize"}


_MAX_PROXY_HOPS = 3

# Playground upload limits.  Extensions cover the inputs each tool accepts
# (image_edit/vision/computer_use → images; transcribe → audio; speak ref-audio
# → wav/mp3/flac).  Without an allowlist a multipart filename of ".dylib" or
# ".plist" would let an attacker pick the on-disk extension and collide with
# anything that consumes /tmp/test_upload_* by glob.
_UPLOAD_ALLOWED_EXTS = {
    ".png", ".jpg", ".jpeg", ".webp", ".gif",
    ".wav", ".mp3", ".m4a", ".flac", ".ogg",
    ".mp4", ".mov", ".webm",
    ".txt", ".pdf",
}
_UPLOAD_MAX_BYTES = 100 * 1024 * 1024  # 100 MB


def _proxy_to_desktop(path: str, method: str = "POST"):
    """In client mode, forward requests to the desktop's profile server.

    Returns a Flask Response if proxied, or None if running locally.
    """
    if not _is_remote_ollama():
        return None
    hops = int(request.headers.get("X-SP-Proxy-Hops", "0"))
    if hops >= _MAX_PROXY_HOPS:
        return jsonify({"error": "Proxy loop detected — too many hops between servers"}), 502
    try:
        url = f"{_desktop_profile_server_url()}{path}"
        proxy_headers = {"X-SP-Proxy-Hops": str(hops + 1)}
        if _PROFILE_AUTH_TOKEN:
            proxy_headers["Authorization"] = f"Bearer {_PROFILE_AUTH_TOKEN}"
        if method == "POST":
            resp = requests.post(url, json=request.json, headers=proxy_headers,
                                 timeout=300, stream=True)
        else:
            resp = requests.get(url, params=request.args, headers=proxy_headers,
                                timeout=30, stream=True)
        excluded = {"transfer-encoding", "content-encoding", "connection"}
        headers = {k: v for k, v in resp.headers.items() if k.lower() not in excluded}
        return Response(resp.iter_content(chunk_size=4096),
                        status=resp.status_code, headers=headers,
                        content_type=resp.headers.get("content-type"))
    except Exception as e:
        return jsonify({"error": f"Desktop unreachable: {e}"}), 502


@app.route("/api/test/stream", methods=["POST"])
def api_test_stream():
    proxied = _proxy_to_desktop("/api/test/stream")
    if proxied is not None:
        return proxied
    body = request.json
    tool = body.get("tool")
    override = body.get("model")
    think = body.get("think", True)

    _override_warning = []

    def _pick(task):
        if override:
            models = get_all_models()
            if override in models:
                return override, models[override]["backend"]
            _override_warning.append(f"Model '{override}' not found in available models — fell back to profile default for '{task}'")
        model, backend, stale_warning = _pick_model_for_task(task)
        if stale_warning:
            _override_warning.append(stale_warning)
        if not model:
            raise ValueError(f"No model available for task '{task}' — check that Ollama/MLX are running and models are loaded")
        return model, backend

    try:
        if tool == "code":
            try:
                model, backend = _pick("code")
            except ValueError:
                model, backend = _pick("general")
            messages = [{"role": "user", "content": body["prompt"]}]
        elif tool == "general":
            try:
                model, backend = _pick("general")
            except ValueError:
                model, backend = _pick("code")
            messages = [{"role": "user", "content": body["prompt"]}]
        elif tool == "review":
            model, backend = _pick("reasoning")
            messages = [
                {"role": "system", "content": "Review this code. Be concise."},
                {"role": "user", "content": body["code"]},
            ]
        elif tool == "translate":
            model, backend = _pick("translation")
            messages = [
                {"role": "system",
                 "content": f"Translate to {body['target']}. Output only the translation."},
                {"role": "user", "content": body["text"]},
            ]
        elif tool == "summarize":
            model, backend = _pick("long_context")
            fp = body["file_path"]
            if not _is_safe_test_path(fp):
                return jsonify({"error": _PLAYGROUND_PATH_ERROR}), 403
            text = Path(fp).read_text(errors="replace")[:50000]
            messages = [
                {"role": "system", "content": "Summarize this content concisely."},
                {"role": "user", "content": text},
            ]
        elif tool == "unfiltered":
            model, backend = _pick("unfiltered")
            messages = [{"role": "user", "content": body["prompt"]}]
        else:
            return jsonify({"error": "Not a streaming tool"}), 400
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    def _safe_stream():
        if _override_warning:
            yield f"data: {json.dumps({'warning': '; '.join(_override_warning)})}\n\n"
        try:
            yield from _chat_stream(model, backend, messages, think=think, tool=tool)
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        finally:
            with _playground_lock:
                _playground_active.pop(threading.get_ident(), None)

    return Response(_safe_stream(), mimetype="text/event-stream")


_COMPUTER_USE_SYSTEM_PROMPT = (
    "You are a GUI automation assistant. Given a screenshot and an intent, "
    "return a JSON array of actions to accomplish the intent.\n\n"
    "Each action is one of:\n"
    '- {"action": "click", "x": <int>, "y": <int>, "description": "<what>"}\n'
    '- {"action": "type", "text": "<text>", "description": "<where>"}\n'
    '- {"action": "scroll", "direction": "up"|"down", "amount": <int>, "description": "<why>"}\n'
    '- {"action": "key", "key": "<key combo>", "description": "<why>"}\n'
    '- {"action": "wait", "seconds": <float>, "description": "<why>"}\n\n'
    "Return ONLY the JSON array."
)


def _subprocess_env():
    return {**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"}


def _read_image_b64(image_path):
    import base64
    return base64.b64encode(Path(image_path).read_bytes()).decode()


def _handle_test_code(body, pick):
    tool = body.get("tool")
    task = "code" if tool == "code" else "general"
    try:
        model, backend = pick(task)
    except ValueError:
        model, backend = pick("general" if task == "code" else "code")
    result = _chat(model, backend,
                   [{"role": "user", "content": body["prompt"]}],
                   tool=tool, think=body.get("think", True))
    return jsonify({"result": result, "model": model})


def _handle_test_review(body, pick):
    model, backend = pick("reasoning")
    result = _chat(model, backend, [
        {"role": "system", "content": "Review this code. Be concise."},
        {"role": "user", "content": body["code"]},
    ], tool="review", think=body.get("think", True))
    return jsonify({"result": result, "model": model})


def _handle_test_vision(body, pick):
    model, backend = pick("vision")
    if not _is_safe_test_path(body["image_path"]):
        return jsonify({"error": _PLAYGROUND_PATH_ERROR}), 403
    prompt = body.get("prompt", "Describe this image.")
    result = _chat(model, backend,
                   [{"role": "user", "content": prompt}],
                   tool="vision", timeout=120, think=False,
                   image_b64=_read_image_b64(body["image_path"]))
    return jsonify({"result": result, "model": model})


def _handle_test_computer_use(body, pick):
    model, backend = pick("computer_use")
    image_path = body.get("image_path")
    if not image_path:
        return jsonify({"error": "Screenshot required"}), 400
    if not _is_safe_test_path(image_path):
        return jsonify({"error": _PLAYGROUND_PATH_ERROR}), 403
    intent = body.get("intent", "Describe what actions to take")
    if backend == "ollama":
        result = _chat(model, backend, [
            {"role": "system", "content": _COMPUTER_USE_SYSTEM_PROMPT},
            {"role": "user", "content": intent},
        ], tool="computer_use", timeout=300, think=False,
           image_b64=_read_image_b64(image_path))
        return jsonify({"result": result, "model": model})
    # MLX: one-shot mlx_vlm subprocess. The :8000 server's VLM generation
    # hangs on the mlx 0.31.2 thread-local-stream bug (mlx-lm #1256).
    from lib import mlx_vlm
    repo = mlx_vlm.repo_for(model, MLX_SERVER_CONFIG)
    with _track_playground("computer_use", model, backend):
        try:
            raw = mlx_vlm.generate(
                repo, image_path, _COMPUTER_USE_SYSTEM_PROMPT, intent,
                max_tokens=1024)
        except Exception as e:
            return jsonify({"error": f"computer_use via mlx_vlm: {str(e)[:300]}"})
    w_h = mlx_vlm.image_dimensions(image_path)
    result = mlx_vlm.normalize_grounding(raw, *(w_h or (None, None)))
    return jsonify({"result": result, "model": model})


def _upsample_image_prompt(image_model, prompt, image_b64=None):
    """`prompt` expanded by the vision model into the caption `image_model`
    was trained on. Picked here rather than through the playground's pick(),
    whose model override names the image model, never its upsampler."""
    upsampler, backend, _ = _pick_model_for_task("vision")
    if not upsampler:
        raise ValueError("no vision model is available to expand the prompt")
    request = upsampler_request(image_model, prompt, backend, upsampler, image_b64)
    base_url = OLLAMA_URL if backend == "ollama" else MLX_URL
    resp = requests.post(f"{base_url}{request.path}", json=request.body, timeout=300)
    resp.raise_for_status()
    return upsampled_prompt(image_model, backend, resp.json())


def _handle_test_image_edit(body, pick):
    model, backend = pick("image_edit")
    image_path = body.get("image_path", "")
    if not _is_safe_test_path(image_path):
        return jsonify({"error": _PLAYGROUND_PATH_ERROR}), 403
    with tempfile.TemporaryDirectory() as scratch:
        try:
            source = write_edit_source(image_path, scratch)
        except OSError as e:
            return jsonify({"error": f"image_edit: can't read {image_path} as an image: {e}"})
        return _edit_image(model, backend, source, body.get("prompt", ""))


def _edit_image(model, backend, source, prompt):
    if needs_prompt_upsampling(model):
        try:
            prompt = _upsample_image_prompt(model, prompt, _read_image_b64(source))
        except (ValueError, requests.RequestException) as e:
            return jsonify({"error": _friendly_error(e, "image_edit: expanding the request")})
    out_path = f"/tmp/playground_edit_{int(time.time())}.png"
    edit = _mflux_edit_command(model)
    cmd = [edit.binary, *edit.extra_args,
           edit.image_flag, source,
           "--prompt", prompt,
           "--output", out_path]
    if edit.supports_strength:
        cmd += ["--image-strength", "0.75"]
    with _track_playground("image_edit", model, backend):
        try:
            result = subprocess.run(
                cmd,
                capture_output=True, text=True, timeout=600,
                env=_subprocess_env(),
            )
            if result.returncode != 0:
                return jsonify({"error": f"image_edit: {edit.binary} failed:\n{result.stderr[-300:]}"})
            return jsonify({
                "result": f"Saved to {out_path}",
                "image_path": out_path,
                "model": model,
            })
        except Exception as e:
            return jsonify({"error": _friendly_error(e, "image_edit")})


def _handle_test_image_gen(body, pick):
    import base64
    model, backend = pick("image_gen")
    out = f"/tmp/test_image_{int(time.time())}.png"
    prompt = body["prompt"]
    if needs_prompt_upsampling(model):
        try:
            prompt = _upsample_image_prompt(model, prompt)
        except (ValueError, requests.RequestException) as e:
            return jsonify({"error": _friendly_error(e, "image_gen: expanding the prompt")})

    if backend == "mflux":
        with _track_playground("image_gen", model, backend):
            binary, extra_args = mflux_command(model)
            try:
                result = subprocess.run(
                    [binary, *extra_args,
                     "--prompt", prompt,
                     "--output", out],
                    capture_output=True, text=True, timeout=600,
                    env=_subprocess_env(),
                )
            except FileNotFoundError:
                return jsonify({"error": _MISSING_TOOL_HELP["mflux-generate"]})
            if result.returncode != 0:
                return jsonify({"error": f"image_gen: {binary} failed:\n{result.stderr[-300:]}"})
        if not Path(out).exists():
            return jsonify({"error": f"image_gen: output image was not created at {out}"})
        return jsonify({"result": f"Saved to {out}", "image_path": out, "model": model})

    with _track_playground("image_gen", model, backend):
        try:
            resp = requests.post(f"{OLLAMA_URL}/api/generate", json={
                "model": model, "prompt": prompt, "stream": False,
                "keep_alive": keep_alive_for(model),
            }, timeout=300)
            resp.raise_for_status()
            image_b64 = resp.json().get("image", "")
        except Exception as e:
            return jsonify({"error": _friendly_error(e, "image_gen")})
    if not image_b64:
        return jsonify({"error": f"image_gen: {model} did not return an image — "
                                 f"this model may not support image generation."})
    Path(out).write_bytes(base64.b64decode(image_b64))
    return jsonify({"result": f"Saved to {out}", "image_path": out, "model": model})


def _build_video_cmd(runner_prefix, model, prompt, image_path, out_path,
                     width_str, height_str, frames_str, mode):
    def _maybe_add_dims(cmd):
        if width_str:
            cmd.extend(["--width", width_str])
        if height_str:
            cmd.extend(["--height", height_str])
        if frames_str:
            cmd.extend(["--num-frames", frames_str])

    if mode == "audio":
        cmd = runner_prefix + ["mlx_video.generate_av",
                               "--prompt", prompt, "--output-path", out_path]
        _maybe_add_dims(cmd)
        return cmd, None
    if "ltx" in model.lower():
        cmd = runner_prefix + ["mlx_video.generate",
                               "--prompt", prompt, "--output-path", out_path]
        if image_path:
            cmd.extend(["--image", image_path])
        _maybe_add_dims(cmd)
        return cmd, None
    snapshot = resolve_hf_snapshot(model)
    if snapshot is None:
        return None, (jsonify({"error": f"video: model {model} is not downloaded — pull it from the profiles page first."}), 400)
    not_ready = check_wan_snapshot_ready(snapshot)
    if not_ready:
        return None, (jsonify({"error":
            f"video: {model} is still downloading ({not_ready}). "
            f"Wait for the Downloads panel to hit 100% and try again."
        }), 409)
    cmd = runner_prefix + ["mlx_video.generate_wan",
                           "--model-dir", str(snapshot),
                           "--prompt", prompt, "--output-path", out_path]
    if image_path:
        cmd.extend(["--image", image_path])
    _maybe_add_dims(cmd)
    return cmd, None


def _handle_test_video(body, pick):
    model, backend = pick("video")
    image_path = body.get("image_path", "")
    if image_path and not _is_safe_test_path(image_path):
        return jsonify({"error": _PLAYGROUND_PATH_ERROR}), 403
    audio_genre = body.get("audio_genre", "")
    out = f"/tmp/playground_video_{int(time.time())}.mp4"

    mode = "audio" if audio_genre else ("i2v" if image_path else "t2v")
    video_runner = Path(__file__).parent / "mlx-video-run.py"
    runner_prefix = ["uv", "run", "--python", "3.12", "--script", str(video_runner)]

    cmd, err = _build_video_cmd(
        runner_prefix, model, body.get("prompt", ""), image_path, out,
        body.get("width", ""), body.get("height", ""), body.get("num_frames", ""),
        mode,
    )
    if err is not None:
        return err

    with _track_playground("video", model, backend):
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=1200,
                env=_subprocess_env(),
            )
        except FileNotFoundError:
            return jsonify({"error": "mlx-video is not installed. Install with: pip install git+https://github.com/Blaizzy/mlx-video.git"}), 500
        except subprocess.TimeoutExpired:
            return jsonify({"error": "video: generation timed out after 20 minutes."})
        if result.returncode != 0:
            return jsonify({"error": f"video: generation failed:\n{result.stderr[-300:]}"})

    if not Path(out).exists():
        return jsonify({"error": f"video: output was not created at {out}"})
    return jsonify({"result": f"Saved to {out}", "video_path": out, "model": model})


def _handle_test_transcribe(body, pick):
    language = body.get("language") or None
    model, backend = pick("transcription", language)
    if not model:
        model = "whisper-v3"
    if not _is_safe_test_path(body["audio_path"]):
        return jsonify({"error": _PLAYGROUND_PATH_ERROR}), 403
    audio_path = Path(body["audio_path"])
    if is_cohere_transcribe(model):
        code = cohere_language(language)
        if code is None:
            return jsonify({"error": f"transcribe: {model} only transcribes "
                                     f"{', '.join(sorted(COHERE_TRANSCRIBE_LANGUAGES))}; "
                                     f"got {language!r}"})
        with _track_playground("transcribe", model, "mlx-audio"):
            text = transcribe_in_process(model=model, audio_path=str(audio_path), language=code)
        return jsonify({"result": text, "model": model})
    suffix = audio_path.suffix.lstrip(".")

    if suffix == "webm":
        wav_path = audio_path.with_suffix(".wav")
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(audio_path), str(wav_path)],
                capture_output=True, timeout=30)
        except FileNotFoundError:
            return jsonify({"error": _MISSING_TOOL_HELP["ffmpeg"]})
        audio_path = wav_path
        suffix = "wav"

    ct_map = {"mp3": "audio/mpeg", "wav": "audio/wav",
              "m4a": "audio/mp4", "ogg": "audio/ogg"}
    ct = ct_map.get(suffix, "application/octet-stream")
    url = MLX_URL if backend == "mlx" else OLLAMA_URL
    with _track_playground("transcribe", model, backend):
        resp = requests.post(f"{url}/v1/audio/transcriptions",
                             files={"file": (audio_path.name, audio_path.read_bytes(), ct)},
                             data={"model": model, **({"language": language} if language else {})},
                             timeout=300)
        resp.raise_for_status()
    return jsonify({"result": resp.json().get("text", resp.text), "model": model})


def _handle_test_speak(body, pick):
    # pick() honors body['model'] through the gated path that rejects
    # arbitrary HF repos.  We don't second-override below — earlier code
    # had `model = body.get("model") or model` after pick(), which silently
    # restored a model that pick() had already rejected.
    model, backend = pick("tts")
    voice = body.get("voice") or "casual_male"
    lang = body.get("language", "en")
    text = body.get("text", "")
    ref_audio = body.get("ref_audio")
    if ref_audio and not _is_safe_test_path(ref_audio):
        return jsonify({"error": _PLAYGROUND_PATH_ERROR}), 403
    if ref_audio:
        try:
            model = tts_model_for_reference_clip(model, named_by_caller=model == _explicit_model(body, "tts"))
        except ValueError as e:
            return jsonify({"error": f"speak: {e}"})
    ref_text = None
    if not ref_audio and tts_needs_reference_voice(model):
        try:
            ref_audio, ref_text = tts_reference_voice(voice)
        except ValueError as e:
            return jsonify({"error": f"speak: {e}"})
    out_path = f"/tmp/playground_tts_{int(time.time())}.wav"
    with _track_playground("speak", model, backend):
        try:
            synthesize_speech(text=text, model=model, voice=voice, language=lang,
                              output_path=out_path, ref_audio=ref_audio, ref_text=ref_text)
        except Exception as e:
            return jsonify({"error": f"speak: {e}"})
    return jsonify({
        "result": f"Audio saved to {out_path}",
        "audio_path": out_path, "model": model.split("/")[-1],
    })


def _handle_test_translate(body, pick):
    model, backend = pick("translation")
    result = _chat(model, backend, [
        {"role": "system",
         "content": f"Translate to {body['target']}. Output only the translation."},
        {"role": "user", "content": body["text"]},
    ], tool="translate", think=False)
    return jsonify({"result": result, "model": model})


def _handle_test_summarize(body, pick):
    model, backend = pick("long_context")
    if not _is_safe_test_path(body["file_path"]):
        return jsonify({"error": _PLAYGROUND_PATH_ERROR}), 403
    text = Path(body["file_path"]).read_text(errors="replace")[:50000]
    result = _chat(model, backend, [
        {"role": "system", "content": "Summarize this content concisely."},
        {"role": "user", "content": text},
    ], tool="summarize", think=body.get("think", True))
    return jsonify({"result": result, "model": model})


def _handle_test_embed(body, pick):
    model, backend = pick("embedding")
    if not model:
        model, backend = "qwen3-embedding:8b", "ollama"
    with _track_playground("embed", model, backend):
        if backend == "mlx":
            resp = requests.post(f"{MLX_URL}/v1/embeddings", json={
                "model": model, "input": [body["text"]],
            }, timeout=60)
            resp.raise_for_status()
            embeddings = [d["embedding"] for d in resp.json().get("data", [])]
        else:
            resp = requests.post(f"{OLLAMA_URL}/api/embed", json={
                "model": model, "input": [body["text"]], "truncate": False,
                "keep_alive": keep_alive_for(model),
            }, timeout=60)
            resp.raise_for_status()
            embeddings = resp.json().get("embeddings", [])
    return jsonify({
        "embeddings": embeddings,
        "dimensions": len(embeddings[0]) if embeddings else 0,
        "count": len(embeddings),
        "model": model,
    })


def _handle_test_decide(body, pick):
    """Typed-decision playground handler. Dispatches to the laya service and
    returns the calibrated typed answers."""
    model, backend = pick("decision")
    # The playground sends state/questions as JSON strings (textareas); the
    # MCP tool sends dicts. Accept both.
    def _as_obj(v, name):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except ValueError:
                raise ValueError(f"{name} is not valid JSON")
        return v
    try:
        state = _as_obj(body.get("state"), "state")
        questions = _as_obj(body.get("questions"), "questions")
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not isinstance(state, dict) or not state:
        return jsonify({"error": "state must be a non-empty object of text fields"}), 400
    if not isinstance(questions, dict) or not questions:
        return jsonify({"error": "questions must be a non-empty object"}), 400
    with _track_playground("decide", model, backend):
        resp = requests.post(f"{LAYA_URL}/decide", json={
            "model": model, "state": state, "questions": questions,
        }, timeout=60)
    if resp.status_code != 200:
        detail = resp.json().get("error", resp.text) if resp.headers.get(
            "content-type", "").startswith("application/json") else resp.text
        return jsonify({"error": f"decide: {detail}"}), resp.status_code
    result = resp.json()
    result["model"] = model
    return jsonify(result)


_TEST_HANDLERS = {
    "code": _handle_test_code,
    "general": _handle_test_code,
    "review": _handle_test_review,
    "vision": _handle_test_vision,
    "computer_use": _handle_test_computer_use,
    "image_edit": _handle_test_image_edit,
    "image_gen": _handle_test_image_gen,
    "video": _handle_test_video,
    "transcribe": _handle_test_transcribe,
    "speak": _handle_test_speak,
    "translate": _handle_test_translate,
    "summarize": _handle_test_summarize,
    "embed": _handle_test_embed,
    "decide": _handle_test_decide,
}

# One at a time across this and the MCP server (lib/media_jobs.py).
_MEDIA_JOB_TOOLS = {"image_edit", "image_gen", "video"}


def _explicit_model(body, task):
    """The model the caller named for this task, if any. The Playground UI
    sends the active profile's pick as `model` on every request; treating
    that as a choice skipped the fallbacks local_* tools get when no model
    is named (Chatterbox for a clip on Voxtral, klein when FLUX 3's mflux
    binary is missing)."""
    model = body.get("model")
    profiles = load_profiles()
    profile_pick = (profiles["profiles"].get(profiles.get("active")) or {}).get("tasks", {}).get(task)
    return model if model and model != profile_pick else None


def _missing_mflux_message(binary):
    return (f"{binary} is not installed, or this mflux predates it. Install with: "
            f"uv tool install --python 3.12 mflux=={MFLUX_VERSION}")


def _require_mflux_binary(task, model):
    # Before the upsampler: it loads 18GB, then mflux would fail anyway.
    if task in ("image_gen", "image_edit") and not mflux_installed(mflux_binary(task, model)):
        raise ValueError(_missing_mflux_message(mflux_binary(task, model)))


@app.route("/api/test", methods=["POST"])
def api_test():
    proxied = _proxy_to_desktop("/api/test")
    if proxied is not None:
        return proxied
    body = request.json
    tool = body.get("tool")
    handler = _TEST_HANDLERS.get(tool)
    if handler is None:
        return jsonify({"error": f"Unknown tool: {tool}"}), 400

    override_warning = []

    def pick(task, language=None):
        override = _explicit_model(body, task)
        if override:
            models = get_all_models()
            if override in models:
                _require_mflux_binary(task, override)
                return override, models[override]["backend"]
            # Download-on-demand HF backends: accept an HF path only if it's
            # already in the local cache OR appears in some profile's task
            # list.  Without this gate, anyone with Playground access can
            # POST {"tool": "speak", "model": "evil/repo"} and force an
            # arbitrary HF download into the user's cache (disk-fill DoS;
            # supply-chain attack surface).
            if ("/" in override
                    and task in _HF_TASK_BACKENDS
                    and _hf_model_is_known(override)):
                _require_mflux_binary(task, override)
                return override, _HF_TASK_BACKENDS[task]
            override_warning.append(f"Model '{override}' not found in available models — fell back to profile default for '{task}'")
        model, backend, stale_warning = _pick_model_for_task(task, language)
        if stale_warning:
            override_warning.append(stale_warning)
        if not model and task in ("image_gen", "image_edit"):
            candidates = ([override] if override else []) + load_default_prefs().get(task, [])
            binary = uninstalled_mflux_binary(task, candidates)
            if binary:
                raise ValueError(_missing_mflux_message(binary))
        if not model:
            raise ValueError(f"No model available for task '{task}' — check that Ollama/MLX are running and models are loaded")
        return model, backend

    @after_this_request
    def _inject_warning(response):
        if override_warning and response.content_type == "application/json":
            try:
                data = response.get_json()
                if isinstance(data, dict):
                    data["warning"] = "; ".join(override_warning)
                    response.set_data(json.dumps(data))
            except Exception:
                pass
        return response

    try:
        if tool in _MEDIA_JOB_TOOLS:
            with one_media_job_at_a_time():
                return handler(body, pick)
        return handler(body, pick)
    except requests.RequestException as e:
        return jsonify({"error": f"{tool}: {_requests_error_detail(e)}"}), 500
    except Exception as e:
        return jsonify({"error": f"{tool}: {e}"}), 500


@app.route("/api/test/screenshot", methods=["POST"])
def api_test_screenshot():
    """Interactive screenshot via system UI (Cmd-Shift-5 style).

    Uses osascript to invoke the system screenshot, which inherits screen
    recording permission from the frontmost app rather than requiring the
    profile server's Python binary to be individually authorized.
    """
    import time as _time
    dest = f"/tmp/screenshot_{int(_time.time())}.png"
    result = subprocess.run(
        ["screencapture", "-i", dest],
        capture_output=True, text=True, timeout=60)
    if not Path(dest).exists():
        stderr = (result.stderr or "").strip()
        if "not allowed" in stderr or "could not create image" in stderr:
            return jsonify({
                "error": "Screen recording permission needed. "
                         "System Settings → Privacy & Security → Screen Recording "
                         "→ enable the terminal or app you launched Super Puppy from."
            }), 403
        return jsonify({"error": "Screenshot cancelled."})
    return jsonify({"path": dest})


@app.route("/api/test/upload", methods=["POST"])
def api_test_upload():
    """Save an uploaded file to /tmp and return its path.

    In client mode, the file must end up on the desktop's /tmp (that's where
    the model backends will read it from), so the multipart body is forwarded
    to the desktop's profile server. The proxy can't go through
    _proxy_to_desktop because that helper assumes JSON bodies.
    """
    if _is_remote_ollama():
        hops = int(request.headers.get("X-SP-Proxy-Hops", "0"))
        if hops >= _MAX_PROXY_HOPS:
            return jsonify({"error": "Proxy loop detected — too many hops between servers"}), 502
        try:
            url = f"{_desktop_profile_server_url()}/api/test/upload"
            proxy_headers = {
                "X-SP-Proxy-Hops": str(hops + 1),
                "Content-Type": request.content_type or "application/octet-stream",
            }
            if _PROFILE_AUTH_TOKEN:
                proxy_headers["Authorization"] = f"Bearer {_PROFILE_AUTH_TOKEN}"
            resp = requests.post(url, data=request.get_data(), headers=proxy_headers,
                                 timeout=300)
            return Response(resp.content, status=resp.status_code,
                            content_type=resp.headers.get("content-type"))
        except Exception as e:
            return jsonify({"error": f"Desktop unreachable: {e}"}), 502

    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file uploaded"}), 400
    # Validate filename: take ONLY the basename's suffix from a fixed
    # allowlist.  Without this, a multipart filename of "../../etc/foo.png"
    # or ".dylib" would let the caller pick the extension on disk and
    # collide with anything that downstream consumes test_upload_* by
    # extension.
    raw_name = f.filename or ""
    ext = Path(Path(raw_name).name).suffix.lower()
    if ext not in _UPLOAD_ALLOWED_EXTS:
        return jsonify({
            "error": (f"upload rejected: extension {ext or '<none>'} not "
                      f"allowed.  Permitted: "
                      f"{', '.join(sorted(_UPLOAD_ALLOWED_EXTS))}")
        }), 400
    # Random basename so concurrent uploads don't collide and so callers
    # can't predict the path before saving (defence-in-depth against any
    # downstream that might consume /tmp/test_upload_* by glob).
    import secrets as _secrets
    dest = f"/tmp/test_upload_{_secrets.token_hex(8)}{ext}"
    # Cap the size: stream + bail if we exceed the limit instead of
    # trusting Content-Length headers (which clients can lie about).
    fp = f.stream
    written = 0
    chunk_size = 64 * 1024
    with open(dest, "wb") as out:
        while True:
            buf = fp.read(chunk_size)
            if not buf:
                break
            written += len(buf)
            if written > _UPLOAD_MAX_BYTES:
                out.close()
                Path(dest).unlink(missing_ok=True)
                return jsonify({
                    "error": (f"upload rejected: file exceeds "
                              f"{_UPLOAD_MAX_BYTES // (1024 * 1024)} MB limit")
                }), 413
            out.write(buf)
    return jsonify({"path": dest})


_PLAYGROUND_PATH_ERROR = (
    "Playground file access is restricted to uploaded files in /tmp/. "
    "Use the file picker to upload your file, or use the equivalent MCP tool "
    "via Claude Code to access files in your home directory."
)


def _is_safe_test_path(path: str) -> bool:
    """Only allow serving files from /tmp/ (test outputs, screenshots, uploads)."""
    try:
        resolved = str(Path(path).resolve())
        return resolved.startswith("/tmp/") or resolved.startswith("/private/tmp/")
    except (ValueError, OSError):
        return False


@app.route("/api/test/image")
def api_test_image():
    proxied = _proxy_to_desktop("/api/test/image", method="GET")
    if proxied is not None:
        return proxied
    path = request.args.get("path", "")
    if not path or not _is_safe_test_path(path) or not Path(path).exists():
        return "Not found", 404
    as_download = "download" in request.args
    return send_file(path, as_attachment=as_download, download_name=Path(path).name if as_download else None)


@app.route("/api/test/audio")
def api_test_audio():
    proxied = _proxy_to_desktop("/api/test/audio", method="GET")
    if proxied is not None:
        return proxied
    path = request.args.get("path", "")
    if not path or not _is_safe_test_path(path) or not Path(path).exists():
        return "Not found", 404
    as_download = "download" in request.args
    return send_file(path, mimetype="audio/wav", as_attachment=as_download,
                     download_name=Path(path).name if as_download else None)


@app.route("/api/test/video")
def api_test_video():
    proxied = _proxy_to_desktop("/api/test/video", method="GET")
    if proxied is not None:
        return proxied
    path = request.args.get("path", "")
    if not path or not _is_safe_test_path(path) or not Path(path).exists():
        return "Not found", 404
    as_download = "download" in request.args
    return send_file(path, mimetype="video/mp4", as_attachment=as_download,
                     download_name=Path(path).name if as_download else None)


MCP_PORT = int(os.environ.get("MCP_PORT", "8100"))


@app.route("/api/gpu")
def api_gpu():
    """Report playground activity and GPU contention."""
    proxied = _proxy_to_desktop("/api/gpu", method="GET")
    if proxied is not None:
        return proxied
    # What the playground is doing right now (pick most recent if multiple)
    with _playground_lock:
        own = None
        if _playground_active:
            own = max(_playground_active.values(), key=lambda x: x["started"])

    # Check if other things are using the GPU (MCP server tasks)
    other_active = False
    try:
        resp = requests.get(f"http://127.0.0.1:{MCP_PORT}/gpu", timeout=2,
                            headers={"Authorization": f"Bearer {_PROFILE_AUTH_TOKEN}"})
        mcp = resp.json()
        other_active = (mcp.get("ollama", {}).get("active", 0) > 0
                        or mcp.get("mlx", {}).get("active", 0) > 0)
    except Exception:
        pass

    return jsonify({
        "playground": own,
        "other_active": other_active,
    })


@app.route("/api/activity")
def api_activity():
    """Activity dashboard: persistent history + live active requests."""
    proxied = _proxy_to_desktop("/api/activity", method="GET")
    if proxied is not None:
        return proxied

    period = int(request.args.get("period", 86400))
    db_data = activity.query_activity(period)

    # Live active requests from MCP server
    active = []
    server_uptime_s = 0
    try:
        resp = requests.get(f"http://127.0.0.1:{MCP_PORT}/activity?period=1", timeout=3,
                            headers={"Authorization": f"Bearer {_PROFILE_AUTH_TOKEN}"})
        mcp_data = resp.json()
        active = mcp_data.get("active", [])
        server_uptime_s = mcp_data.get("server_uptime_s", 0)
    except Exception:
        pass

    # Merge playground in-flight requests
    now = time.time()
    with _playground_lock:
        for task in _playground_active.values():
            active.append({
                "tool": task["tool"],
                "model": task["model"],
                "backend": task["backend"],
                "started": task["started"],
                "elapsed_ms": int((now - task["started"]) * 1000),
                "source": "playground",
            })

    return jsonify({
        "active": active,
        "server_uptime_s": server_uptime_s,
        "last_activity_at": activity.last_activity_at(),
        **db_data,
    })


_FLEET_FIELD_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# Versions also allow '+': a checkout past its last tag reports "v1.11.0+9".
_FLEET_VERSION_RE = re.compile(r"^[A-Za-z0-9._+-]{1,64}$")
_FLEET_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FLEET_MIN_INTERVAL = 300  # one accepted report per machine per 5 min
_FLEET_RATE_MAX_ENTRIES = 1000
_fleet_rate: dict[str, float] = {}
_fleet_rate_lock = threading.Lock()


def _valid_usage(usage) -> bool:
    if not isinstance(usage, list) or len(usage) > 5000:
        return False
    for u in usage:
        if not isinstance(u, dict):
            return False
        if not _FLEET_DAY_RE.match(str(u.get("day", ""))):
            return False
        if not _FLEET_FIELD_RE.match(str(u.get("tool", ""))):
            return False
        if not _FLEET_FIELD_RE.match(str(u.get("source", ""))):
            return False
        for k in ("count", "errors", "avg_ms"):
            if not isinstance(u.get(k), int):
                return False
    return True


@app.route("/api/fleet/report", methods=["POST"])
def api_fleet_report():
    """Ingest a fleet usage/audit report pushed from a client machine."""
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify({"error": "body must be a JSON object"}), 400
    machine = str(body.get("machine", ""))
    version = str(body.get("version", ""))
    mode = str(body.get("mode", ""))
    if not (_FLEET_FIELD_RE.match(machine) and _FLEET_VERSION_RE.match(version)
            and _FLEET_FIELD_RE.match(mode)):
        return jsonify({"error": "invalid machine/version/mode"}), 400
    if not _valid_usage(body.get("usage", [])):
        return jsonify({"error": "invalid usage payload"}), 400
    now = time.time()
    with _fleet_rate_lock:
        last = _fleet_rate.get(machine, 0)
        if now - last < _FLEET_MIN_INTERVAL:
            return jsonify({"error": "rate limited"}), 429
        if len(_fleet_rate) >= _FLEET_RATE_MAX_ENTRIES:
            oldest_machine = min(_fleet_rate, key=_fleet_rate.get)
            del _fleet_rate[oldest_machine]
        _fleet_rate[machine] = now
    audit_json = json.dumps(body.get("audit", []))[:100_000]
    activity.upsert_fleet_report(machine, version, mode, body.get("usage", []), audit_json, now)
    return jsonify({"ok": True}), 200


@app.route("/api/fleet")
def api_fleet():
    """Fleet dashboard data: per-machine last-seen/audit + usage rollup."""
    proxied = _proxy_to_desktop("/api/fleet", method="GET")
    if proxied is not None:
        return proxied
    return jsonify(activity.query_fleet())


@app.route("/activity")
def activity_page():
    return send_file(os.path.join(SCRIPT_DIR, "activity.html"))


@app.route("/audit")
def audit_page():
    return send_file(os.path.join(SCRIPT_DIR, "audit.html"))


@app.route("/api/audit")
def api_audit():
    proxied = _proxy_to_desktop("/api/audit", method="GET")
    if proxied is not None:
        return proxied
    return jsonify(audit.run_all())


@app.route("/api/audit/fix", methods=["POST"])
def api_audit_fix():
    """Apply the fixable failing checks for one tool group and return the
    fresh audit. Config-writing fixes are user-initiated (this endpoint is
    only reached from an explicit "Fix" click) — spec §S2."""
    proxied = _proxy_to_desktop("/api/audit/fix")
    if proxied is not None:
        return proxied
    body = request.get_json(silent=True) or {}
    group = str(body.get("group", ""))
    if not group.isalnum():
        return jsonify({"error": "invalid group"}), 400
    try:
        summaries = audit.fix_group(group, token=_PROFILE_AUTH_TOKEN or None)
    except Exception as e:
        return jsonify({"error": f"fix failed: {e}"}), 500
    return jsonify({"summaries": summaries, "checks": audit.run_all()})


@app.route("/diagnostics")
def diagnostics_page():
    return send_file(os.path.join(SCRIPT_DIR, "diagnostics.html"))


@app.route("/api/diagnostics")
def api_diagnostics():
    """Return diagnostic info for the diagnostics pane."""
    info = get_system_info()
    try:
        info["chip"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
    except Exception:
        info["chip"] = "unknown"
    try:
        info["macos_version"] = subprocess.check_output(
            ["sw_vers", "-productVersion"], text=True, timeout=2).strip()
    except Exception:
        info["macos_version"] = "unknown"
    models = get_all_models()
    ollama_models = [n for n, m in models.items() if m.get("backend") == "ollama"]
    mlx_models = [n for n, m in models.items() if m.get("backend") == "mlx"]

    # Service health
    ollama_up = bool(ollama_get("/api/tags"))
    mlx_up = False
    try:
        resp = requests.get("http://127.0.0.1:8000/v1/models", timeout=2)
        mlx_up = resp.ok
    except Exception:
        pass
    mcp_up = False
    try:
        resp = requests.get(f"http://127.0.0.1:{MCP_PORT}/activity", timeout=2,
                            headers={"Authorization": f"Bearer {_PROFILE_AUTH_TOKEN}"})
        mcp_up = resp.ok
    except Exception:
        pass
    ds4_up = None
    if ds4_installed():
        ds4_up = False
        try:
            resp = requests.get(f"{DS4_URL}/v1/models", timeout=2)
            ds4_up = resp.ok
        except Exception:
            pass

    # Network config
    from lib.models import NETWORK_CONF
    net_conf = {}
    if NETWORK_CONF.exists():
        for line in NETWORK_CONF.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                net_conf[k.strip()] = v.strip().strip('"')

    # Recent log lines
    log_lines = []
    try:
        with open("/tmp/local-models-menubar.log", encoding="utf-8", errors="replace") as f:
            log_lines = [l.rstrip() for l in f.readlines()[-30:]]
    except Exception:
        pass

    # Active profile
    profiles = load_profiles()

    return jsonify({
        "system": info,
        "services": {
            "ollama": ollama_up,
            "mlx": mlx_up,
            "ds4": ds4_up,
            "mcp": mcp_up,
        },
        "models": {
            "ollama": len(ollama_models),
            "mlx": len(mlx_models),
            "total": len(models),
        },
        "network": net_conf,
        "profile": profiles.get("active", ""),
        "version": profiles.get("version", 0),
        "log": log_lines,
    })


# ── PWA assets ───────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


@app.route("/manifest.json")
def pwa_manifest():
    return send_file(os.path.join(SCRIPT_DIR, "manifest.json"),
                     mimetype="application/manifest+json")


@app.route("/sw.js")
def pwa_service_worker():
    resp = send_file(os.path.join(SCRIPT_DIR, "sw.js"),
                     mimetype="application/javascript")
    resp.headers["Cache-Control"] = "no-cache"
    resp.headers["Service-Worker-Allowed"] = "/"
    return resp


@app.route("/pwa/<path:filename>")
def pwa_assets(filename):
    pwa_dir = os.path.join(SCRIPT_DIR, "pwa")
    return send_from_directory(pwa_dir, filename)


# ── Main ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _worker_parser = argparse.ArgumentParser(add_help=False)
    _worker_parser.add_argument("--pull-worker", action="store_true")
    _worker_parser.add_argument("--kind", choices=("hf", "ollama"))
    _worker_parser.add_argument("--name")
    _worker_parser.add_argument("--total", type=int, default=0)
    _worker_args, _ = _worker_parser.parse_known_args()
    if _worker_args.pull_worker:
        sys.exit(_run_pull_worker(
            _worker_args.kind, _worker_args.name,
            _worker_args.total or None))

    if not _PROFILE_AUTH_TOKEN and not _ALLOW_NO_AUTH:
        print("profile-server: ERROR: MCP_AUTH_TOKEN not set. "
              "Refusing to start without auth. Set SP_ALLOW_NO_AUTH=1 "
              "to override for local dev.", file=sys.stderr, flush=True)
        sys.exit(1)

    validate_network_conf(logger=logging.getLogger())
    activity.init_db()
    # Reconcile any pulls that were running (or stranded) from a previous run
    # before we start serving requests, so the UI never sees stale "running"
    # entries pointing at dead PIDs.
    try:
        _scan_orphan_partials(_hf_downloads_with_a_parent())
        _reconcile_pulls()
    except Exception:
        logging.exception("pull registry reconcile failed")
    threading.Thread(target=_idle_watcher, daemon=True).start()

    import socket
    if PORT == 0:
        s = socket.socket()
        s.bind((HOST, 0))
        PORT = s.getsockname()[1]
        s.close()

    _write_profile_pidfile()
    import atexit
    atexit.register(_remove_profile_pidfile)
    # SIGTERM is the default signal sent by `subprocess.terminate()`, which is
    # how the menu bar app asks us to stop.  Flask doesn't install its own
    # handler, so without this we'd only exit cleanly on Ctrl-C / SIGINT and
    # the pidfile would be left behind after launchd stops the menu bar.
    def _sig_shutdown(*_):
        _remove_profile_pidfile()
        os._exit(0)
    signal.signal(signal.SIGTERM, _sig_shutdown)

    # Plain HTTP always. Tailscale encrypts the WireGuard tunnel for remote
    # access. HTTPS would break the local webview (cert is for the Tailscale
    # FQDN, not 127.0.0.1).
    print(f"http://{HOST}:{PORT}", flush=True)  # menu bar reads this
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
