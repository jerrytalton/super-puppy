# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp[cli]==1.26.0", "httpx==0.28.1", "pillow==13.0.0", "sentence-transformers==5.3.0", "torch==2.11.0", "pyyaml==6.0.3", "mlx-audio[tts]==0.6.10", "mistral-common[audio]==1.13.1", "transformers==5.27.0", "mlx-video @ git+https://github.com/Blaizzy/mlx-video.git@9ab4826d20e39286af13a26615c33b403d48be72", "mlx-video-with-audio==0.1.33", "numba>=0.60"]
# ///
"""
Local Models MCP Server for Super Puppy.

Exposes Ollama and MLX models as tools for Claude Code.
Claude reasons; local models do heavy lifting.
"""

import anyio
import asyncio
import base64
import fcntl
import hmac
import json
import logging
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import CallToolResult, TextContent

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib import activity
from lib.api_media import MEDIA
from lib.api_requests import ApiError, Target
from lib.chat_replies import ds4_answer, mlx_answer, ollama_answer
from lib.local_api import LocalApi, error_response, read_route
from lib.mac_to_mac import LostWhileWorking, NotServed, ReplyLost
from lib.image_prompts import needs_prompt_upsampling, upsampled_prompt, upsampler_request
from lib.media_jobs import open_media_job_lock
from lib.stt import transcribe_in_process
from lib.private_folders import remove_abandoned_folders
from lib.tool_files import (
    AUDIO_EXTS,
    TOOL_INPUT_FILES,
    TOOL_OUTPUT_FILE,
    NewVersion,
    default_output_path,
    tool_call_uses_files,
)
from lib.tool_forwarding import ForwardedCalls, call_on_desktop, input_paths
from lib.tts import synthesize_speech
from lib.hf_scanner import (
    check_wan_snapshot_ready,
    hf_newest_snapshot,
    hf_snapshot_dir,
    read_newest_hf_config,
)
from lib.models import (
    ALWAYS_EXCLUDE,
    COHERE_TRANSCRIBE_LANGUAGES,
    DS4_ACTIVE_PARAMS_B,
    DS4_MODEL_NAME,
    DS4_TOTAL_PARAMS_B,
    HF_TASK_BACKENDS,
    LAYA_BACKEND,
    LAYA_CONTEXT,
    LAYA_MULTILINGUAL_REPO,
    laya_params_b,
    LLM_BACKENDS,
    default_max_tokens,
    ollama_sampling,
    MCP_PREFS_FILE,
    MCP_ROUTE_FILE,
    MLX_SERVER_CONFIG,
    NETWORK_CONF,
    PROFILES_FILE,
    active_params_b,
    ollama_total_params_b,
    cohere_language,
    ds4_installed,
    ds4_live_context,
    hf_model_backend,
    image_candidate_eligible,
    mflux_binary,
    mflux_installed,
    uninstalled_mflux_binary,
    is_cohere_transcribe,
    MFLUX_VERSION,
    write_edit_source,
    mflux_command,
    mflux_edit_command,
    model_has_vision,
    pick_model_from_prefs,
    transcription_model_handles,
    thinking_default,
    tts_model_for_reference_clip,
    tts_needs_reference_voice,
    tts_reference_voice,
)
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
logging.getLogger("httpx").setLevel(logging.WARNING)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MLX_URL = os.environ.get("MLX_URL", "http://localhost:8000")
# ds4 is internal-only (never tailscale-served) so this is always localhost;
# bin/local-models-mcp-detect exports it with the configured DS4_PORT.
DS4_URL = os.environ.get("DS4_URL", "http://localhost:8002")
LAYA_URL = os.environ.get("LAYA_URL", "http://localhost:8003")
MCP_HOST = os.environ.get("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.environ.get("MCP_PORT", "8100"))

# --- Bearer token auth (token comes from 1Password via wrapper) ---
MCP_AUTH_TOKEN = os.environ.get("MCP_AUTH_TOKEN", "")
if not MCP_AUTH_TOKEN:
    print("local-models MCP: ERROR: MCP_AUTH_TOKEN not set. Refusing to start without auth.",
          file=sys.stderr, flush=True)
    sys.exit(1)

# Allow Tailscale FQDN in Host header (tailscale serve proxies with original Host)
_EXTRA_HOSTS = os.environ.get("MCP_ALLOWED_HOSTS", "")
_allowed_hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
if _EXTRA_HOSTS:
    _allowed_hosts.extend(h.strip() for h in _EXTRA_HOSTS.split(",") if h.strip())

from mcp.server.transport_security import TransportSecuritySettings
_transport_security = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=_allowed_hosts,
)
_SERVER_INSTRUCTIONS = (
    "Super Puppy — local model infrastructure on your own hardware/tailnet. "
    "Reach for these tools whenever a task needs a capability you lack "
    "(audio, image or video generation, or vision if your model can't read "
    "images) or cheap parallel compute (bulk transforms, "
    "second opinions, delegated reasoning while you keep working). "
    "Call local_models_status for what's live."
)


_REMOTE_FILES_REFUSED = (
    "This tool ran on another Mac, which can't open your files or save results "
    "to your disk. Update Super Puppy on your Mac, then restart Claude Code."
)

_THIS_MAC = (re.sub(r"[^A-Za-z0-9._-]", "-", socket.gethostname().split(".")[0])[:64] or "this-mac")

# The Mac a forwarded call came from. It has no MCP request to read that from.
_forwarded_from: ContextVar[str] = ContextVar("forwarded_from", default="")

# The Mac and app behind a tool that the local API is running.
_api_caller: ContextVar[tuple[str, str] | None] = ContextVar("api_caller", default=None)


class _LocalModelsMCP(FastMCP):
    async def call_tool(self, name: str, arguments: dict[str, Any]):
        """Every tool call passes through here. In Remote it runs on the
        desktop, with the caller's files; otherwise, or when the desktop can't
        take it, on this Mac."""
        if _is_from_another_mac():
            # A Mac whose Super Puppy can't forward yet. Its paths would be
            # resolved here: at best "not found", at worst a different file.
            if tool_call_uses_files(name, arguments):
                logging.warning("refused %s from %s: it uses files on another Mac",
                                name, _current_client() or "unknown-client")
                raise ToolError(_REMOTE_FILES_REFUSED)
            return await super().call_tool(name, arguments)
        route = read_route(MCP_ROUTE_FILE)
        why_here = route.why_not_desktop
        if name == "local_collect":
            # The job is wherever it was started, which the mode may not say.
            if arguments.get("job_id") in _jobs or not route.desktop_url:
                return await super().call_tool(name, arguments)
        elif route.state != "remote":
            return await self._call_here(name, arguments, why_here)
        try:
            return await self._call_on_desktop(route, name, arguments)
        except NotServed as error:
            why_here = f"{route.desktop_name} couldn't take it ({error})"
            if name == "local_collect":
                raise ToolError(f"{why_here}. The job may still be there, so try again.") from error
            return await self._call_here(name, arguments, why_here)

    async def _call_here(self, name: str, arguments: dict[str, Any], why_here: str):
        if not why_here:
            return await super().call_tool(name, arguments)
        logging.warning("ran %s here: %s", name, why_here)
        note = f"[Ran on this Mac: {why_here}]\n\n"
        try:
            content, structured = await super().call_tool(name, arguments)
        except ToolError as error:
            raise ToolError(f"{note}{error}") from error
        return ([TextContent(type="text", text=note + content[0].text), *content[1:]],
                {"result": note + structured["result"]})

    async def _call_on_desktop(self, route, name: str, arguments: dict[str, Any]) -> CallToolResult:
        tool = self._tool_manager.get_tool(name)
        if tool is None:
            raise ToolError(f"Unknown tool: {name}")
        # As the tool itself would read them: lists can arrive as JSON text.
        parsed = tool.fn_metadata.pre_parse_json(arguments)
        try:
            tool.fn_metadata.arg_model.model_validate(parsed)
        except ValueError as error:
            raise ToolError(f"Error executing tool {name}: {error}") from error
        _prepare_files(name, parsed)
        headers = {"authorization": f"Bearer {MCP_AUTH_TOKEN}",
                   "x-sp-client": _current_client() or _THIS_MAC}
        with _forwarded_request(f"{name.removeprefix('local_')}:{route.desktop_name}", source="mcp"):
            try:
                return CallToolResult.model_validate(
                    await call_on_desktop(route.desktop_url, headers, name, parsed))
            except (LostWhileWorking, ReplyLost) as error:
                raise ToolError(
                    f"The connection to {route.desktop_name} broke off while it was working "
                    f"({error}). It may have finished there, so this wasn't run again.") from error
            except (ApiError, OSError) as error:
                raise ToolError(str(error)) from error

    async def run_forwarded(self, name: str, arguments: dict[str, Any], machine: str) -> str:
        """Run another Mac's call. Its files are already here."""
        _forwarded_from.set(machine or "unknown-client")
        try:
            content, structured = await super().call_tool(name, arguments)
            result = CallToolResult(content=list(content), structuredContent=structured)
        except ToolError as error:
            result = CallToolResult(content=[TextContent(type="text", text=str(error))], isError=True)
        return result.model_dump_json(exclude_none=True)


mcp = _LocalModelsMCP("local-models", host=MCP_HOST, port=MCP_PORT,
              instructions=_SERVER_INSTRUCTIONS,
              transport_security=_transport_security)


# ── Path validation ─────────────────────────────────────────────────
# All tools that accept file paths must validate them to prevent
# path traversal attacks (reading /etc/passwd, ~/.ssh/id_rsa, etc.).

def _load_allowed_roots() -> tuple[Path, ...]:
    """Load allowed path roots from MCP_ALLOWED_PATHS in network.conf, or use defaults."""
    defaults = (Path.home(), Path("/tmp"), Path("/private/tmp"))
    if not NETWORK_CONF.exists():
        return defaults
    for line in NETWORK_CONF.read_text().splitlines():
        line = line.strip()
        if line.startswith("MCP_ALLOWED_PATHS="):
            val = line.partition("=")[2].strip().strip('"').strip("'")
            if val:
                roots = [Path(p).resolve() for p in val.split(":") if p]
                roots.extend([Path("/tmp"), Path("/private/tmp")])
                return tuple(roots)
    return defaults


_ALLOWED_ROOTS: tuple[Path, ...] = _load_allowed_roots()


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"}
_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}

# Tools that ingest the contents of arbitrary files (translate, summarize,
# embed, etc.) gate on this allowlist.  The threat model is prompt-injected
# tool calls like local_summarize(file_paths=["~/.ssh/id_rsa", ...]) that
# would otherwise read secrets off disk and feed them to a model whose
# output ends up in tool results / activity history.  Extensionless files
# (id_rsa, .netrc, known_hosts) are rejected because the suffix check
# fails.  When in doubt, expand this list rather than leaving a tool
# unrestricted.
_TEXT_EXTS = {
    # source code
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".rs", ".go", ".java", ".kt", ".kts", ".scala", ".swift",
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx",
    ".cs", ".rb", ".php", ".lua", ".pl", ".r", ".jl", ".dart",
    ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat", ".cmd",
    ".vim", ".el", ".clj", ".cljs", ".cljc", ".edn", ".ex", ".exs",
    ".erl", ".hrl", ".hs", ".ml", ".mli", ".fs", ".fsi", ".nim",
    ".zig", ".v", ".sv", ".vhd", ".vhdl",
    # web / markup
    ".html", ".htm", ".css", ".scss", ".sass", ".less",
    ".vue", ".svelte", ".astro",
    # data / config
    ".json", ".jsonl", ".ndjson", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".conf", ".properties", ".env.example",
    ".csv", ".tsv", ".xml", ".svg",
    # docs / text
    ".md", ".mdx", ".markdown", ".rst", ".txt", ".text",
    ".org", ".tex", ".bib", ".adoc", ".asciidoc",
    # queries
    ".sql", ".graphql", ".gql",
    # notebooks
    ".ipynb",
    # logs (often debugged)
    ".log",
}


def _validate_path(path: str, must_exist: bool = True,
                   allowed_exts: set[str] | None = None) -> str | None:
    """Validate a file path is under $HOME or /tmp.  When allowed_exts is
    set, also require an extension match — without it, a prompt-injected
    call like local_image_edit(image_path="~/.ssh/id_rsa") would pass the
    root check and reach the model, which would still read the file off
    disk before failing.

    Returns None if safe, or an error message string if not.
    """
    try:
        resolved = Path(path).resolve()
    except (ValueError, OSError) as e:
        return f"Invalid path '{path}': {e}"
    if not any(resolved == root or resolved.is_relative_to(root) for root in _ALLOWED_ROOTS):
        return f"Path not allowed (must be under $HOME or /tmp): {path}"
    if must_exist and not resolved.exists():
        return f"File not found: {path}"
    if allowed_exts is not None:
        ext = resolved.suffix.lower()
        if ext not in allowed_exts:
            return (f"Path rejected: extension {ext or '<none>'} not allowed "
                    f"for this tool (permitted: {', '.join(sorted(allowed_exts))})")
    return None


def _validate_paths(paths: list[str], must_exist: bool = True,
                    allowed_exts: set[str] | None = None) -> str | None:
    """Validate a list of file paths. Returns first error or None."""
    for p in paths:
        err = _validate_path(p, must_exist=must_exist, allowed_exts=allowed_exts)
        if err:
            return f"Error: {err}"
    return None


def _prepare_output(path: str) -> str | None:
    """Make the folder for a tool's result. Returns why it can't be saved
    there, which is worth knowing before minutes of work."""
    error = _validate_path(path, must_exist=False)
    if error:
        return error
    target = Path(path).resolve()
    if target.is_dir():
        return f"Can't save to {path}: it is a folder"
    if target.exists() and not os.access(target, os.W_OK):
        return f"Can't replace {path}: it is read-only"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return f"Can't save to {path}: {e}"
    return None if os.access(target.parent, os.W_OK) else f"Can't save to {target.parent}"


_INPUT_EXTS = {"text": _TEXT_EXTS, "image": _IMAGE_EXTS, "audio": AUDIO_EXTS}


def _prepare_files(tool: str, arguments: dict[str, Any]) -> None:
    """Refuse here what the tool would refuse: sent first, a secret file would
    already have left this Mac. Paths become the real ones that were checked:
    after a link, `..` means another folder than the text suggests."""
    if tool in TOOL_INPUT_FILES:
        argument, kind = TOOL_INPUT_FILES[tool]
        paths = input_paths(tool, arguments)
        error = _validate_paths(paths, allowed_exts=_INPUT_EXTS[kind])
        if error:
            raise ToolError(error)
        unreadable = next((path for path in paths if not Path(path).is_file()), None)
        if unreadable:
            raise ToolError(f"Error: not a file: {unreadable}")
        if paths:
            arguments[argument] = (os.path.realpath(paths[0]) if isinstance(arguments[argument], str)
                                   else [os.path.realpath(path) for path in arguments[argument]])
    if tool in TOOL_OUTPUT_FILE:
        argument, _ = TOOL_OUTPUT_FILE[tool]
        target = arguments.get(argument) or default_output_path(tool)
        error = _prepare_output(target)
        if error:
            raise ToolError(f"Error: {error}")
        arguments[argument] = os.path.realpath(target)


# Only the media models' names. The menu bar reads it without the token
# (adopting a running server, its model list), and so do releases before
# v1.0.21 checking whether the desktop is up.
_AUTH_EXEMPT_PATHS = {"/api/mcp-models"}
_MAX_SESSIONS = 1000
_authenticated_sessions: OrderedDict[str, None] = OrderedDict()
_session_lock = threading.Lock()

# Identifies which fleet machine issued a request, from the X-SP-Client
# header the local-models-mcp-detect wrapper sends on every request.
# _current_client() reads it off the CURRENT tool call's Starlette Request,
# which FastMCP's streamable-HTTP transport threads through as
# get_context().request_context.request (mcp/server/streamable_http.py builds
# ServerMessageMetadata(request_context=request) per POST; the low-level
# server exposes it via request_ctx). This works from inside a tool handler,
# and the _gpu_request it wraps, because the low-level server sets request_ctx
# on the SAME receive-loop task that runs the handler
# (mcp/server/lowlevel/server.py:_handle_request). A contextvar set in the
# ASGI middleware task would NOT propagate here — the receive loop is a
# different, already-forked task. Validated so an untrusted header can't
# inject garbage/markup into the activity DB.
_CLIENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _validated_client(raw: str) -> str:
    return raw if isinstance(raw, str) and _CLIENT_RE.match(raw) else ""


def _current_client() -> str:
    """Validated X-SP-Client of the request being handled, or "".

    Returns "" outside any request context (nothing to attribute) or when the
    header is absent/invalid; callers stamp that as "unknown-client".
    """
    if _forwarded_from.get():
        return _forwarded_from.get()
    try:
        request = mcp.get_context().request_context.request
    except (LookupError, ValueError):
        return ""
    if request is None:
        return ""
    return _validated_client(request.headers.get("x-sp-client", ""))


def _is_from_another_mac() -> bool:
    """Whether the request being handled came in through `tailscale serve`.

    It sets these headers itself, replacing anything the caller sent. Host
    can't tell: the caller chooses it.
    """
    try:
        request = mcp.get_context().request_context.request
    except (LookupError, ValueError):
        return False
    return request is not None and (
        "x-forwarded-host" in request.headers or "x-forwarded-for" in request.headers)


class BearerAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if not MCP_AUTH_TOKEN:
            return await call_next(request)
        path = request.url.path
        if path in _AUTH_EXEMPT_PATHS:
            return await call_next(request)
        if ".well-known" in path or path == "/register":
            return await call_next(request)
        # Session-bound requests: validate against authenticated session set
        session_id = request.query_params.get("session_id")
        if path.startswith("/messages") and session_id:
            with _session_lock:
                if session_id in _authenticated_sessions:
                    return await call_next(request)
            return JSONResponse({"error": "unauthorized"}, status_code=403)
        auth = request.headers.get("authorization", "")
        # Constant-time, so response timing can't reveal how much of a guess
        # was right. As bytes: compare_digest raises on non-ASCII str.
        if hmac.compare_digest(auth.encode("utf-8", "surrogatepass"),
                               f"Bearer {MCP_AUTH_TOKEN}".encode("utf-8", "surrogatepass")):
            # Track session ID from authenticated /mcp init requests
            if path == "/mcp" and session_id:
                with _session_lock:
                    if len(_authenticated_sessions) >= _MAX_SESSIONS and _authenticated_sessions:
                        _authenticated_sessions.popitem(last=False)
                    _authenticated_sessions[session_id] = None
            response = await call_next(request)
            # Also capture session IDs from response headers (MCP protocol)
            new_sid = response.headers.get("mcp-session-id")
            if new_sid:
                with _session_lock:
                    _authenticated_sessions[new_sid] = None
            return response
        if path.startswith("/v1/"):
            return error_response(ApiError(
                401, "Wrong or missing API key. Use this Mac's Super Puppy token, "
                     "which is in ~/.config/local-models/mcp_auth_token.", "invalid_api_key"))
        return JSONResponse({"error": "unauthorized"}, status_code=403)

# ── GPU activity tracking ────────────────────────────────────────────
# Tracks concurrent requests per backend so tools can warn about contention.
# Also maintains a ring buffer of completed requests for the activity dashboard.

# defaultdict so any backend is trackable — TTS (mlx-audio), image
# (mflux) and video (mlx-video) dispatch to subprocess backends beyond
# ollama/mlx; a plain dict KeyError'd on them (broke local_speak).
_gpu_active: dict[str, int] = defaultdict(int)
_gpu_active_details: dict[str, list[dict]] = defaultdict(list)
_gpu_lock = threading.Lock()
_REQUEST_HISTORY_MAX = 200
_request_history: list[dict] = []
_request_stats: dict[str, int] = {}  # tool:count
_server_start_time = time.time()


class _gpu_request:
    """Context manager to track active GPU requests per backend."""

    def __init__(self, backend: str, description: str, *, source: str = "mcp",
                 machine: str = "", app: str = ""):
        if _api_caller.get():
            source, (machine, app) = "api", _api_caller.get()
        self.backend = backend
        self.description = description
        self.source = source
        self.machine = machine
        self.app = app
        self.started = 0.0
        self.input_tokens = 0
        self.output_tokens = 0

    def __enter__(self):
        self.started = time.time()
        # Hold a reference to *this* call's entry so __exit__ can remove it
        # by identity. Filtering by description would also remove other
        # concurrent calls with the same tool:model pair and desync the
        # list against the counter.
        self.entry = {"description": self.description, "started": self.started,
                      "source": self.source}
        with _gpu_lock:
            _gpu_active[self.backend] += 1
            _gpu_active_details[self.backend].append(self.entry)
        return self

    def __exit__(self, exc_type, exc_val, _tb):
        completed_at = time.time()
        elapsed_ms = int((completed_at - self.started) * 1000)
        status = ("ok" if exc_type is None
                  else "cancelled" if issubclass(exc_type, asyncio.CancelledError) else "error")
        tool = self.description.split(":")[0]
        model = ":".join(self.description.split(":")[1:])
        with _gpu_lock:
            _gpu_active[self.backend] -= 1
            try:
                _gpu_active_details[self.backend].remove(self.entry)
            except ValueError:
                pass  # already gone — shouldn't happen, but don't crash
            _request_history.append({
                "description": self.description,
                "backend": self.backend,
                "duration_ms": elapsed_ms,
                "completed_at": completed_at,
                "status": status,
            })
            if len(_request_history) > _REQUEST_HISTORY_MAX:
                _request_history.pop(0)
            _request_stats[tool] = _request_stats.get(tool, 0) + 1
        activity.log_request(
            tool=tool, model=model, backend=self.backend, source=self.source,
            status=status, duration_ms=elapsed_ms,
            started_at=self.started, completed_at=completed_at,
            error_msg=str(exc_val) if exc_val else None,
            machine=self.machine or _current_client() or "unknown-client",
            input_tokens=self.input_tokens, output_tokens=self.output_tokens, app=self.app,
        )


@contextmanager
def _forwarded_request(description: str, source: str):
    """Count a request the desktop is running for this Mac, so an update waits
    for it. The desktop logs it."""
    entry = {"description": description, "started": time.time(), "source": source}
    with _gpu_lock:
        _gpu_active["desktop"] += 1
        _gpu_active_details["desktop"].append(entry)
    try:
        yield
    finally:
        with _gpu_lock:
            _gpu_active["desktop"] -= 1
            _gpu_active_details["desktop"].remove(entry)


def _gpu_contention_warning(backend: str) -> str:
    """Return a warning string if there are other active requests on the backend."""
    with _gpu_lock:
        others = _gpu_active[backend] - 1
        if others <= 0:
            return ""
        descs = [e["description"] for e in _gpu_active_details[backend]]
        queue_info = f" ({', '.join(descs[:3])})" if descs else ""
        return (f"⚠ GPU contention: {others} other request{'s' if others > 1 else ''} "
                f"active on {backend}{queue_info}. Response may be slow.\n\n")


# ── Model Discovery ─────────────────────────────────────────────────

_models: dict = {}  # populated at startup, then every MODEL_REFRESH_INTERVAL_S

MODEL_REFRESH_INTERVAL_S = 30

# A tag's /api/show facts are fixed for a given manifest digest and Ollama
# version (projector_info, which decides vision, varies by version), so
# they're fetched once per (name, digest, version). Ollama logs every
# /api/show; without this, each refresh would log one line per tag.
_ollama_show_cache: dict[tuple[str, str, str], dict] = {}

_backend_reachable: dict[str, bool] = {}


def _note_backend_reachability(backend: str, reachable: bool,
                               problem: object = "",
                               level: int = logging.WARNING) -> None:
    """Log a backend's reachability only when it changes. Discovery reruns
    every 30s, and a backend that isn't installed on this machine (ds4
    below the 512gb tier) would otherwise be logged on every run."""
    previous = _backend_reachable.get(backend)
    _backend_reachable[backend] = reachable
    if previous == reachable:
        return
    if not reachable:
        logging.log(level, "%s discovery: unreachable (%s)", backend, problem)
    elif previous is False:
        logging.info("%s discovery: reachable again", backend)

# Background job store for async dispatch/collect pattern
_jobs: dict[str, dict] = {}  # job_id -> {task, status, result, model, created}
_JOB_TTL = 3600  # expire uncollected jobs after 1 hour


def _mlx_can_chat(model_path: str) -> bool:
    """Whether a model from the MLX settings is on disk and takes chats. They
    also list models the MLX server would download on first use: glm-5.2,
    418GB, on Macs that could never run it."""
    config = read_newest_hf_config(model_path)
    return bool(config) and config.get("model_type") != "whisper"


async def discover_models():
    """Query Ollama, MLX, and ds4 for available models and capabilities."""
    models = {}
    # Outer client timeout has to comfortably exceed N_models * per-call —
    # at 10s, a cold Ollama with 30+ tagged models would time out the
    # whole client mid-gather (asyncio cancels in-flight calls and we
    # surface an empty registry as "no model available for ...").  60s is
    # generous; per-call timeouts on /api/show below still bound any
    # single hung request.
    async with httpx.AsyncClient(timeout=60) as client:
        # Ollama
        try:
            ollama_version = ""
            try:
                ollama_version = (await client.get(
                    f"{OLLAMA_URL}/api/version", timeout=5)).json().get("version", "")
            except Exception:
                pass  # Without a version nothing is cached; see below.
            resp = await client.get(f"{OLLAMA_URL}/api/tags")
            tag_models = resp.json().get("models", [])
            _note_backend_reachability("ollama", True)

            async def _show_model(m):
                name = m["name"]
                cache_key = (name, m.get("digest", ""), ollama_version)
                if cache_key in _ollama_show_cache:
                    return name, dict(_ollama_show_cache[cache_key])
                details = m.get("details", {})
                mi = {}
                ctx, has_vision = 0, False
                capabilities: list[str] = []
                expert_count, expert_used = None, None
                family = ""
                expert_ffn, embed_len, block_count = 0, 0, 0
                shown = False
                try:
                    show = await client.post(
                        f"{OLLAMA_URL}/api/show",
                        json={"name": name}, timeout=5,
                    )
                    mi = show.json().get("model_info", {})
                    family = show.json().get("details", {}).get("family", "")
                    capabilities = show.json().get("capabilities") or []
                    has_vision = model_has_vision(
                        name, ollama_model_info=mi,
                        ollama_projector_info=show.json().get("projector_info"))
                    for k, v in mi.items():
                        if k.endswith(".context_length"):
                            ctx = int(v)
                        elif k.endswith(".expert_count"):
                            expert_count = int(v)
                        elif k.endswith(".expert_used_count"):
                            expert_used = int(v)
                        elif k.endswith(".expert_feed_forward_length"):
                            expert_ffn = int(v)
                        elif k.endswith(".embedding_length") and ".vision." not in k:
                            embed_len = int(v)
                        elif k.endswith(".block_count") and ".vision." not in k:
                            block_count = int(v)
                    shown = show.status_code == 200
                except Exception:
                    pass
                total_b = ollama_total_params_b(mi, details.get("parameter_size"))

                ab = active_params_b(
                    name, total_b, family,
                    expert_count, expert_used,
                    expert_ffn, embed_len, block_count,
                )
                info = {
                    "backend": "ollama",
                    "total_params_b": round(total_b),
                    "active_params_b": round(ab),
                    "context": ctx,
                    "vision": has_vision,
                    "capabilities": capabilities,
                }
                # A failed show leaves the entry degraded (no context, no
                # vision); caching it would keep it degraded until restart.
                if shown and cache_key[1] and cache_key[2]:
                    _ollama_show_cache[cache_key] = dict(info)
                return name, info

            results = await asyncio.gather(
                *[_show_model(m) for m in tag_models],
                return_exceptions=True)
            for r in results:
                if isinstance(r, Exception):
                    continue
                name, info = r
                models[name] = info
                base = name.split(":")[0]
                if base not in models or info["total_params_b"] > models[base]["total_params_b"]:
                    models[base] = info
        except Exception as e:
            _note_backend_reachability("ollama", False, e)

        # MLX
        # Load MLX server config to map served names → HuggingFace paths
        _mlx_cfg_map = {}
        if MLX_SERVER_CONFIG.exists():
            try:
                import yaml
                _mcfg = yaml.safe_load(MLX_SERVER_CONFIG.read_text())
                for entry in _mcfg.get("models", []):
                    sn = entry.get("served_model_name", "")
                    mp = entry.get("model_path", "")
                    if sn and mp:
                        _mlx_cfg_map[sn] = mp
            except Exception:
                pass
        try:
            resp = await client.get(f"{MLX_URL}/v1/models")
            for m in resp.json().get("data", []):
                mid = m["id"]
                model_path = _mlx_cfg_map.get(mid, mid)
                models[mid] = {
                    "backend": "mlx",
                    "total_params_b": 0,
                    "active_params_b": 0,
                    "context": 0,
                    "vision": model_has_vision(
                        model_path,
                        hf_config=read_newest_hf_config(model_path)),
                    "can_chat": mid not in _mlx_cfg_map or _mlx_can_chat(model_path),
                }
            _note_backend_reachability("mlx", True)
        except Exception as e:
            _note_backend_reachability("mlx", False, e)

        # Register on-demand MLX models from config that aren't loaded yet
        for sn, mp in _mlx_cfg_map.items():
            if sn in models:
                continue
            if sn == DS4_MODEL_NAME and ds4_installed():
                # Mirrors the profile server's gate: ds4 owns glm-5.2 on
                # machines where it's provisioned. When ds4 is down the
                # model must be absent, not resurface as a stale MLX
                # entry inviting a 418GB cold load. Machines without a
                # ds4 install keep the MLX fallback path.
                continue
            models[sn] = {
                "backend": "mlx",
                "total_params_b": 0,
                "active_params_b": 0,
                "context": 0,
                "vision": model_has_vision(
                    mp, hf_config=read_newest_hf_config(mp)),
                "can_chat": _mlx_can_chat(mp),
            }

        # ds4 (glm-5.2, 512GB tier). Its /v1/models returns no params/vision
        # metadata, so those two fields are hardcoded from lib.models — see
        # the audit spec. It DOES report context_length; ds4_live_context()
        # prefers that over the DS4_CONTEXT constant so a --ctx launch-flag
        # drift can't silently diverge from what discovery advertises.
        # Placed after MLX and overwriting any stale claim: an unmigrated
        # user yaml may still list glm-5.2 as an MLX served-name, but when
        # ds4 answers, ds4 is the backend that actually serves it.
        # If ds4 is unreachable, glm-5.2 is simply absent (same semantics
        # as MLX-down today).
        try:
            resp = await client.get(f"{DS4_URL}/v1/models", timeout=5)
            if resp.status_code == 200:
                models[DS4_MODEL_NAME] = {
                    "backend": "ds4",
                    "total_params_b": DS4_TOTAL_PARAMS_B,
                    "active_params_b": DS4_ACTIVE_PARAMS_B,
                    "context": ds4_live_context(resp.json()),
                    "vision": False,
                }
                _note_backend_reachability("ds4", True)
            else:
                _note_backend_reachability(
                    "ds4", False, f"HTTP {resp.status_code}", logging.INFO)
        except Exception as e:
            _note_backend_reachability("ds4", False, e, logging.INFO)

        # laya (typed-decision backend). Its /v1/models lists only models
        # that are loaded and ready, so a cold/loading laya simply shows no
        # decision model (transient). Short timeout so the ~24s load can't
        # stall the whole discovery gather. Metadata is hardcoded (laya's
        # /v1/models carries none) — decision has no TASK_FILTERS gate, but
        # status/UI still want the numbers.
        try:
            resp = await client.get(f"{LAYA_URL}/v1/models", timeout=5)
            if resp.status_code == 200:
                for entry in resp.json().get("data", []):
                    mid = entry.get("id")
                    if not mid:
                        continue
                    models[mid] = {
                        "backend": LAYA_BACKEND,
                        "task": "decision",
                        "total_params_b": laya_params_b(mid),
                        "active_params_b": laya_params_b(mid),
                        "context": LAYA_CONTEXT,
                        "vision": False,
                    }
                _note_backend_reachability("laya", True)
            else:
                _note_backend_reachability(
                    "laya", False, f"HTTP {resp.status_code}", logging.INFO)
        except Exception as e:
            _note_backend_reachability("laya", False, e, logging.INFO)

        # HuggingFace cache: TTS, transcription, image_edit, image_gen
        from lib.hf_scanner import scan_hf_cache
        # The scan reads weight files from disk; in a thread it can't stall
        # requests on the serving loop.
        hf_models = await asyncio.to_thread(scan_hf_cache, HF_TASK_BACKENDS.keys())
        for hf_model in hf_models:
            name = hf_model["name"]
            if name not in models:
                models[name] = {
                    "backend": hf_model_backend(hf_model["task"], hf_model["model_type"]),
                    "total_params_b": hf_model["total_params_b"],
                    "active_params_b": hf_model["total_params_b"],
                    "context": 0,
                    "vision": False,
                    "task": hf_model["task"],
                }

    return models


_PREFS_CACHE: dict = {"mtime": 0.0, "data": {}}


def load_mcp_prefs() -> dict[str, str | list[str]]:
    """Load task→model preferences from config file.

    Cached by mtime — re-reads only when the file changes on disk.
    The MCP server is the hot path for Claude Code (every tool call
    runs through pick_model + thinking_enabled), and re-parsing JSON
    on each dispatch is wasted work.
    """
    try:
        mtime = MCP_PREFS_FILE.stat().st_mtime
    except FileNotFoundError:
        if _PREFS_CACHE["mtime"] != 0.0:
            _PREFS_CACHE["mtime"] = 0.0
            _PREFS_CACHE["data"] = {}
        return {}
    if mtime != _PREFS_CACHE["mtime"]:
        try:
            _PREFS_CACHE["data"] = json.loads(MCP_PREFS_FILE.read_text())
        except Exception:
            _PREFS_CACHE["data"] = {}
        _PREFS_CACHE["mtime"] = mtime
    return _PREFS_CACHE["data"]


def thinking_enabled(task: str) -> bool:
    """Check if thinking mode is enabled for a task."""
    prefs = load_mcp_prefs()
    thinking = prefs.get("thinking", {})
    return bool(thinking.get(task, thinking_default(task)))


def _resolve_model(name: str) -> tuple[str, str] | None:
    """Try exact match, then prefix match (e.g. 'qwen3-vl' → 'qwen3-vl:235b').

    Prefers tagged names over base-name aliases so backends get a name
    they recognize (e.g. 'qwen3.5:9b' instead of 'qwen3.5').
    """
    # Exact match on a tagged name
    if name in _models and ":" in name:
        return name, _models[name]["backend"]
    # Prefix match: bare name → tagged variant
    for full_name in _models:
        if full_name == name + ":latest" or full_name.startswith(name + ":"):
            return full_name, _models[full_name]["backend"]
    # Exact match on base-name alias (still valid for HF/MLX models without tags)
    if name in _models:
        return name, _models[name]["backend"]
    return None


def pick_model(task: str, override: str | None = None,
               language: str | None = None) -> tuple[str, str]:
    """Pick best model for a task. Returns (model_name, backend).

    Walks the shared picker (override → task prefs → general prefs)
    and falls back to any task-tagged model, then any LLM, before
    giving up with an actionable error. The MCP server enables
    `fallback_to_general` so tools without explicit prefs still get
    *something* picked rather than 500-ing the caller.
    """
    prefs = load_mcp_prefs()

    # Vision is gated on an actual vision tower, not just a resolvable
    # name: Ollama's `-mlx` tags advertise vision but ship no encoder
    # and silently hallucinate. Skip any candidate that isn't really
    # vision-capable so the picker falls through to one that is.
    is_eligible = None
    if task == "vision":
        is_eligible = lambda name, _backend: _models.get(name, {}).get("vision", False)
    elif task in ("image_gen", "image_edit"):
        is_eligible = image_candidate_eligible(task)
    elif task == "transcription":
        is_eligible = lambda name, _backend: transcription_model_handles(name, language)

    result = pick_model_from_prefs(
        task, _models, prefs,
        override=override,
        fallback_to_general=True,
        is_eligible=is_eligible,
    )
    if result:
        return result

    # An override that failed to resolve must NOT silently fall back to
    # an arbitrary model — the caller asked for a specific one and would
    # rather hear "not found" than get a surprise (e.g. a vision request
    # for an unpulled "qwen3-vl" landing on an image-gen model).
    if override is None:
        # Fall back: models tagged with a specific task, then any LLM —
        # but only ones that pass the task's eligibility gate.
        for name, info in _models.items():
            if info.get("task") == task and (not is_eligible or is_eligible(name, info["backend"])):
                return name, info["backend"]
        for name, info in _models.items():
            # ALWAYS_EXCLUDE names are not general LLMs (embedders,
            # vision towers, abliterated models) — an uncensored model
            # must never serve a general task, even as a last resort.
            if any(p in name.lower() for p in ALWAYS_EXCLUDE):
                continue
            if info["backend"] in LLM_BACKENDS and (not is_eligible or is_eligible(name, info["backend"])):
                return name, info["backend"]

    # Build actionable error message.
    available = [n for n, m in _models.items() if m["backend"] in LLM_BACKENDS]
    parts = [f"No model available for task '{task}'."]
    if override:
        parts.append(f"Requested model '{override}' not found.")
    task_prefs = prefs.get(task, [])
    if task_prefs:
        if isinstance(task_prefs, str):
            task_prefs = [task_prefs]
        parts.append(f"Tried preferences: {', '.join(task_prefs)} — none matched.")
    if available:
        shown = available[:5]
        suffix = f" (+{len(available) - 5} more)" if len(available) > 5 else ""
        parts.append(f"Available models: {', '.join(shown)}{suffix}.")
    else:
        parts.append("No models loaded — is Ollama/MLX running?")
    parts.append("Check ~/.config/local-models/mcp_preferences.json or pull a model with 'ollama pull'.")
    raise ValueError(" ".join(parts))


def resolve_decision_model(override: str | None = None) -> str:
    """Resolve the laya served-model for a decision request — FAIL LOUD.

    Deliberately NOT `pick_model`: that cascades to "any LLM" on a miss,
    which would silently route a caller's state+questions to a chat model.
    A typed-decision model and a chat model are not interchangeable, so
    this resolves against laya-backed registry entries only and raises if
    none matches (service down, model still loading, or a bad override).
    """
    prefs = load_mcp_prefs()
    if override:
        candidates = [override]
    else:
        pref = prefs.get("decision", [])
        candidates = ([pref] if isinstance(pref, str) else list(pref)) or [LAYA_MULTILINGUAL_REPO]

    laya_models = {n for n, m in _models.items() if m.get("backend") == LAYA_BACKEND}
    for c in candidates:
        if c in laya_models:
            return c
        hit = next((n for n in laya_models if n == c or n.startswith(c + ":")), None)
        if hit:
            return hit

    parts = ["No decision (laya) model available."]
    if override:
        parts.append(f"Requested model '{override}' is not a loaded laya model.")
    if laya_models:
        parts.append(f"Loaded laya models: {', '.join(sorted(laya_models))}.")
    else:
        parts.append("The laya decision service is not running or its model is still "
                     f"loading (~24s cold). Checked {LAYA_URL}.")
    raise ValueError(" ".join(parts))


async def decide_request(model: str, state: dict, questions: dict) -> dict:
    """POST a typed-decision request to the laya service. Raises on error."""
    body = {"model": model, "state": state, "questions": questions}
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(f"{LAYA_URL}/decide", json=body, timeout=60)
        except httpx.ConnectError:
            raise RuntimeError(
                f"decision ({model}): cannot connect to {LAYA_URL} — is the laya service running?")
    if resp.status_code != 200:
        detail = resp.json().get("error", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
        raise RuntimeError(f"decision ({model}): {resp.status_code} — {detail}")
    return resp.json()


def _http_error_detail(e: httpx.HTTPStatusError, action: str) -> str:
    body = e.response.text[:500] if e.response.text else "(empty body)"
    return f"{action}: HTTP {e.response.status_code} from {e.request.url} — {body}"


# An 8K-token reply took up to 170s on an M3 Ultra; slower Macs need the headroom.
CHAT_TIMEOUT_S = 600


async def chat_ollama(model: str, messages: list[dict],
                      max_tokens: int = 4096, think: bool = True) -> str:
    # Unless told not to, Ollama's GGUF models drop the start of a prompt that
    # doesn't fit, the instructions included, and answer anyway.
    body = {"model": model, "messages": messages, "stream": False, "truncate": False,
            "options": {"num_predict": max_tokens, **ollama_sampling(model)}}
    if not think:
        body["think"] = False
    try:
        async with httpx.AsyncClient(timeout=CHAT_TIMEOUT_S) as client:
            resp = await client.post(f"{OLLAMA_URL}/api/chat", json=body)
            resp.raise_for_status()
            return ollama_answer(model, resp.json(), max_tokens)
    except httpx.HTTPStatusError as e:
        raise RuntimeError(_http_error_detail(e, f"Ollama chat ({model})")) from e
    except httpx.ConnectError:
        raise RuntimeError(f"Ollama chat ({model}): cannot connect to {OLLAMA_URL} — is Ollama running?")
    except httpx.TimeoutException:
        raise RuntimeError(f"Ollama chat ({model}): request timed out after {CHAT_TIMEOUT_S}s")


async def chat_mlx(model: str, messages: list[dict],
                   max_tokens: int = 4096, think: bool = True) -> str:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "stream": False}
    if not think:
        # Qwen3 family (including 3.6) honors enable_thinking via the chat
        # template. mlx-openai-server forwards chat_template_kwargs to the
        # tokenizer. Non-Qwen MLX models silently ignore this field.
        body["chat_template_kwargs"] = {"enable_thinking": False}
    try:
        async with httpx.AsyncClient(timeout=CHAT_TIMEOUT_S) as client:
            resp = await client.post(f"{MLX_URL}/v1/chat/completions", json=body)
            resp.raise_for_status()
            return mlx_answer(model, resp.json(), max_tokens, think)
    except httpx.HTTPStatusError as e:
        raise RuntimeError(_http_error_detail(e, f"MLX chat ({model})")) from e
    except httpx.ConnectError:
        raise RuntimeError(f"MLX chat ({model}): cannot connect to {MLX_URL} — is mlx-openai-server running?")
    except httpx.TimeoutException:
        raise RuntimeError(f"MLX chat ({model}): request timed out after {CHAT_TIMEOUT_S}s")


async def chat_ds4(model: str, messages: list[dict],
                   max_tokens: int = 4096, think: bool = True) -> str:
    # ds4's own MLX-convention shim (chat_template_kwargs.enable_thinking)
    # is verified broken (2026-07-22) — HTTP 200, but the reasoning migrates
    # into `content` with no think-block markers to strip. That field must
    # never be sent to ds4. ds4 has a NATIVE thinking control instead
    # (verified live 2026-07-23): thinking is default-on; think=False
    # disables it via `"thinking": {"type": "disabled"}`.
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "stream": False}
    if not think:
        body["thinking"] = {"type": "disabled"}
    try:
        # timeout=600: at ~11.5 tok/s a 4096-token generation takes ~356s,
        # and ds4 serializes requests (single live session) — 300s cut off
        # real requests still being worked on. Mirrors the profile server's
        # _chat timeout for the same reason.
        async with httpx.AsyncClient(timeout=600) as client:
            resp = await client.post(f"{DS4_URL}/v1/chat/completions", json=body)
            resp.raise_for_status()
            # ds4's JSON encoder can emit unescaped control characters in
            # long reasoning_content (observed 2026-07-22); strict parsing
            # (resp.json()) intermittently crashes dispatch.
            return ds4_answer(model, json.loads(resp.text, strict=False), max_tokens, think)
    except httpx.HTTPStatusError as e:
        raise RuntimeError(_http_error_detail(e, f"ds4 chat ({model})")) from e
    except httpx.ConnectError:
        raise RuntimeError(f"ds4 chat ({model}): cannot connect to {DS4_URL} — is ds4-server running?")
    except httpx.TimeoutException:
        raise RuntimeError(f"ds4 chat ({model}): request timed out after 600s")


async def chat(model: str, backend: str, messages: list[dict],
               max_tokens: int = 4096, think: bool = True) -> str:
    with _gpu_request(backend, f"chat:{model}"):
        warning = _gpu_contention_warning(backend)
        if backend == "ollama":
            result = await chat_ollama(model, messages, max_tokens, think)
        elif backend == "ds4":
            result = await chat_ds4(model, messages, max_tokens, think)
        else:
            result = await chat_mlx(model, messages, max_tokens, think)
        return warning + result


# ── Tools ────────────────────────────────────────────────────────────

@mcp.tool()
async def local_models_status() -> str:
    """Show available local models and their capabilities.

    Returns the current state of Ollama, MLX, and ds4 backends: which
    models are available, their parameter counts, context lengths, vision
    capability, and backend type.
    """
    global _models
    _models = await discover_models()

    ollama = {k: v for k, v in _models.items() if v["backend"] == "ollama"}
    mlx = {k: v for k, v in _models.items() if v["backend"] == "mlx"}
    ds4 = {k: v for k, v in _models.items() if v["backend"] == "ds4"}

    lines = [f"Models on {_THIS_MAC}:",
             f"Ollama ({OLLAMA_URL}): {len(ollama)} models",
             f"MLX ({MLX_URL}): {len(mlx)} models"]
    if ds4:
        lines.append(f"ds4 ({DS4_URL}): {len(ds4)} models")
    lines.append("")

    for name, info in sorted(_models.items(), key=lambda x: -x[1]["total_params_b"]):
        parts = [f"  {name}"]
        if info["total_params_b"]:
            if info["active_params_b"] != info["total_params_b"]:
                parts.append(f"{info['total_params_b']}B ({info['active_params_b']}B active)")
            else:
                parts.append(f"{info['total_params_b']}B")
        if info["context"]:
            parts.append(f"{info['context']//1024}K ctx")
        if info["vision"]:
            parts.append("vision")
        parts.append(f"[{info['backend']}]")
        lines.append(" | ".join(parts))

    return "\n".join(lines)


@mcp.tool()
async def local_generate(
    prompt: str,
    context_files: list[str] | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
) -> str:
    """Generate code or text using a local model.

    Use for bulk generation, boilerplate, file transformations, and migrations.
    Automatically selects the best model (code-specialist for code, general for text).

    Args:
        prompt: What to generate.
        context_files: Optional list of absolute file paths to include as context.
        model: Optional model name override. Use local_models_status to see available models.
        system_prompt: Optional system prompt.
        max_tokens: Maximum tokens to generate, thinking included (default 8192, or 16384 on Qwen4).
    """
    is_code = any(w in prompt.lower() for w in [
        "code", "function", "class", "implement", "refactor", "convert",
        "generate", "write", "create", "test", "fix",
    ])
    task = "code" if is_code else "general"
    model_name, backend = pick_model(task, model)
    if max_tokens is None:
        max_tokens = default_max_tokens(model_name)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    user_content = prompt
    if context_files:
        err = _validate_paths(context_files, allowed_exts=_TEXT_EXTS)
        if err:
            return err
        file_contents = []
        for fp in context_files:
            try:
                text = Path(fp).read_text(errors="replace")
                file_contents.append(f"--- {fp} ---\n{text}")
            except Exception as e:
                file_contents.append(f"--- {fp} --- (error: {e})")
        user_content = "\n\n".join(file_contents) + "\n\n" + prompt

    messages.append({"role": "user", "content": user_content})

    result = await chat(model_name, backend, messages, max_tokens,
                        think=thinking_enabled(task))
    return f"[{model_name} via {backend}]\n\n{result}"


@mcp.tool()
async def local_decide(
    state: dict,
    questions: dict,
    model: str | None = None,
) -> str:
    """Make fast, calibrated typed decisions over a state — no text generation.

    Backed by laya (the open-weight "System One" / Jev-style model): given a
    state (dict of text fields — an email, ticket, JSON blob, conversation) and
    a set of typed questions, it returns typed answers with calibrated
    probabilities in ~15ms, and cannot hallucinate (outputs are predefined).
    Use it for the control layer of an agent — route, rank, score, retry,
    escalate, or a yes/no gate — instead of asking an LLM to emit a label.

    Each question is `{"type": ..., "instructions": ..., ["criteria": ...]}`:
      - "choice": pick one option. criteria = {option: description}. Returns the
        chosen option, per-option probabilities, and confidence.
      - "score": ordinal rating. criteria = [label0, label1, ...]. Returns the
        expected level, the distribution, and confidence.
      - "noul": calibrated yes/no. No criteria. Returns P(true).

    Args:
        state: Non-empty dict of text fields describing what to decide over.
        questions: Non-empty dict of {name: typed-question-spec} (see above).
        model: Optional laya model override (default: the profile's decision
            pick, laya-multilingual). Never falls back to a chat model.

    Example:
        local_decide(
            {"subject": "Duplicate charge", "body": "billed twice, refund please"},
            {"team": {"type": "choice", "instructions": "route to?",
                      "criteria": {"billing": "refunds", "eng": "bugs"}},
             "urgent": {"type": "noul", "instructions": "time-sensitive?"}})
    """
    if not isinstance(state, dict) or not state:
        return "Error: state must be a non-empty object of text fields."
    if not isinstance(questions, dict) or not questions:
        return "Error: questions must be a non-empty object of typed questions."
    try:
        model_name = resolve_decision_model(model)
    except ValueError as e:
        return f"Error: {e}"
    try:
        with _gpu_request(LAYA_BACKEND, f"decide:{model_name}"):
            result = await decide_request(model_name, state, questions)
    except RuntimeError as e:
        return f"Error: {e}"
    return f"[{model_name} via {LAYA_BACKEND}]\n\n{json.dumps(result, indent=2, default=str)}"


@mcp.tool()
async def local_review(
    code: str | None = None,
    file_paths: list[str] | None = None,
    focus: str | None = None,
    model: str | None = None,
    max_tokens: int = 8192,
) -> str:
    """Get a second opinion on code from a local model.

    Use when you want a different model's perspective on code quality,
    security, performance, or correctness. Different training data
    surfaces different issues.

    Args:
        code: Inline code to review.
        file_paths: Absolute paths to files to review (alternative to code).
        focus: Optional focus area: "security", "performance", "correctness", "style".
        model: Optional model name override.
        max_tokens: Maximum tokens to generate, thinking included (default 8192).
    """
    model_name, backend = pick_model("reasoning", model)

    review_content = code or ""
    if file_paths:
        err = _validate_paths(file_paths, allowed_exts=_TEXT_EXTS)
        if err:
            return err
        parts = []
        for fp in file_paths:
            try:
                text = Path(fp).read_text(errors="replace")
                parts.append(f"--- {fp} ---\n{text}")
            except Exception as e:
                parts.append(f"--- {fp} --- (error: {e})")
        review_content = "\n\n".join(parts)

    if not review_content.strip():
        return "Error: provide either code or file_paths to review."

    focus_instruction = ""
    if focus:
        focus_instruction = f" Focus specifically on {focus} issues."

    messages = [
        {"role": "system",
         "content": f"You are a thorough code reviewer.{focus_instruction} "
                    "Be specific, cite line numbers, and prioritize actionable findings."},
        {"role": "user",
         "content": f"Review this code:\n\n{review_content}"},
    ]

    result = await chat(model_name, backend, messages, max_tokens,
                        think=thinking_enabled("reasoning"))
    return f"[{model_name} via {backend}]\n\n{result}"


@mcp.tool()
async def local_vision(
    image_paths: list[str],
    prompt: str = "Describe what you see in this image.",
    model: str | None = None,
    max_tokens: int = 4096,
) -> str:
    """Analyze images from disk using a local vision model.

    Claude cannot see local files without attachment. This tool reads
    images directly from the filesystem and analyzes them with a local
    vision model (qwen3-vl via Ollama).

    Args:
        image_paths: List of absolute paths to image files (PNG, JPG, etc).
        prompt: What to analyze about the image(s).
        model: Optional model name override. Must be a vision-capable model.
        max_tokens: Maximum tokens to generate, thinking included (default 4096).
    """
    model_name, backend = pick_model("vision", model)
    if not _models.get(model_name, {}).get("vision"):
        return f"Error: {model_name} is not vision-capable. Need a model like qwen3-vl."

    err = _validate_paths(image_paths, allowed_exts=_IMAGE_EXTS)
    if err:
        return err
    images_b64 = []
    for ip in image_paths:
        try:
            data = Path(ip).read_bytes()
            images_b64.append(base64.b64encode(data).decode())
        except Exception as e:
            return f"Error reading {ip}: {e}"

    logging.info("vision %s (%s): %s", model_name, backend, prompt[:50])

    try:
        with _gpu_request(backend, f"vision:{model_name}"):
            warning = _gpu_contention_warning(backend)
            async with httpx.AsyncClient(timeout=300) as client:
                if backend == "ollama":
                    messages = [{"role": "user", "content": prompt,
                                 "images": images_b64}]
                    body = {"model": model_name, "messages": messages, "stream": False,
                            "truncate": False, "options": {"num_predict": max_tokens}}
                    if not thinking_enabled("vision"):
                        body["think"] = False
                    resp = await client.post(f"{OLLAMA_URL}/api/chat", json=body)
                    resp.raise_for_status()
                    result = ollama_answer(model_name, resp.json(), max_tokens)
                else:
                    content = [{"type": "text", "text": prompt}]
                    for b64 in images_b64:
                        content.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        })
                    body = {"model": model_name,
                            "messages": [{"role": "user", "content": content}],
                            "max_tokens": max_tokens, "stream": False}
                    think = thinking_enabled("vision")
                    if not think:
                        body["chat_template_kwargs"] = {"enable_thinking": False}
                    resp = await client.post(
                        f"{MLX_URL}/v1/chat/completions", json=body)
                    resp.raise_for_status()
                    result = mlx_answer(model_name, resp.json(), max_tokens, think)
    except RuntimeError as e:
        return f"Error: {e}"
    except httpx.HTTPStatusError as e:
        return f"Error: {_http_error_detail(e, f'Vision ({model_name} via {backend})')}"
    except httpx.ConnectError:
        url = OLLAMA_URL if backend == "ollama" else MLX_URL
        return f"Error: Vision ({model_name}): cannot connect to {url} — is the backend running?"
    except httpx.TimeoutException:
        return f"Error: Vision ({model_name}): request timed out after 300s"

    return f"{warning}[{model_name} via {backend}]\n\n{result}"


# ── mlx_vlm subprocess dispatch (computer_use / MLX multimodal) ──────
# The one-shot subprocess dispatch lives in lib.mlx_vlm so the MCP server
# (async) and the profile server (sync) share it. Here we just wrap the
# sync core in an executor for the async tool handlers.
from lib import mlx_vlm as _mlx_vlm


async def mlx_vlm_generate(repo: str, image_path: str, system: str,
                           prompt: str, max_tokens: int = 1024,
                           timeout: int = 600) -> str:
    """Async wrapper over lib.mlx_vlm.generate (one-shot subprocess)."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: _mlx_vlm.generate(
        repo, image_path, system, prompt, max_tokens=max_tokens,
        timeout=timeout))


_COMPUTER_USE_SYSTEM = """You are a GUI automation assistant. Given a screenshot and an intent, return a JSON array of actions to accomplish the intent.

Each action is one of:
- {"action": "click", "x": <int>, "y": <int>, "description": "<what you're clicking>"}
- {"action": "type", "text": "<text to type>", "description": "<where you're typing>"}
- {"action": "scroll", "direction": "up"|"down"|"left"|"right", "amount": <int>, "description": "<why>"}
- {"action": "key", "key": "<key combo e.g. cmd+s>", "description": "<why>"}
- {"action": "wait", "seconds": <float>, "description": "<why>"}

Coordinates are absolute pixel positions from the top-left of the screen.
Return ONLY the JSON array. No explanation, no markdown."""


@mcp.tool()
async def local_computer_use(
    intent: str,
    screenshot_path: str,
    model: str | None = None,
) -> str:
    """Analyze a screenshot and return the next GUI action(s) for an intent.

    Reads the screenshot at screenshot_path, sends it to a GUI-aware vision
    model (Holo3 default; UI-TARS, Fara as alternatives), and returns a
    JSON array of actions (click, type, scroll, key, wait). Holo3 returns
    one action per call (observe → act loop); UI-TARS returns multi-step
    plans. Either way the result is wrapped in a JSON array.

    The tool observes — it does NOT execute the actions.

    The caller MUST capture the screenshot. The MCP server runs over the
    tailnet; auto-capturing on every call would let any tailnet peer with
    a valid token harvest screenshots silently.
    """
    if not screenshot_path:
        return ("Error: screenshot_path is required. Capture the screen "
                "yourself (e.g. `screencapture -x /tmp/foo.png`) and pass "
                "the path. Auto-capture was removed to keep silent screen "
                "harvesting off the tool surface.")
    err = _validate_path(screenshot_path, allowed_exts=_IMAGE_EXTS)
    if err:
        return f"Error: {err}"
    img_bytes = Path(screenshot_path).read_bytes()

    model_name, backend = pick_model("computer_use", model)

    img_b64 = base64.b64encode(img_bytes).decode()

    with _gpu_request(backend, f"computer_use:{model_name}"):
        try:
            if backend == "ollama":
                async with httpx.AsyncClient(timeout=300) as client:
                    messages = [
                        {"role": "system", "content": _COMPUTER_USE_SYSTEM},
                        {"role": "user", "content": intent, "images": [img_b64]},
                    ]
                    body = {"model": model_name, "messages": messages,
                            "stream": False, "truncate": False, "think": False}
                    resp = await client.post(
                        f"{OLLAMA_URL}/api/chat", json=body)
                    resp.raise_for_status()
                    result = resp.json()["message"]["content"]
            else:
                # MLX multimodal: dispatch via a one-shot mlx_vlm subprocess
                # rather than the :8000 server, whose VLM generation hangs
                # on the mlx 0.31.2 thread-local-stream bug (mlx-lm #1256).
                repo = _mlx_vlm.repo_for(model_name, MLX_SERVER_CONFIG)
                raw = await mlx_vlm_generate(
                    repo, screenshot_path, _COMPUTER_USE_SYSTEM, intent,
                    max_tokens=1024)
                w_h = _mlx_vlm.image_dimensions(screenshot_path)
                result = _mlx_vlm.normalize_grounding(
                    raw, *(w_h or (None, None)))
        except httpx.HTTPStatusError as e:
            return f"Error: Computer use ({model_name}): HTTP {e.response.status_code} — {e.response.text[:200]}"
        except httpx.ConnectError:
            return f"Error: Computer use ({model_name}): cannot connect to {OLLAMA_URL}"
        except httpx.TimeoutException:
            return f"Error: Computer use ({model_name}): timed out after 300s"
        except (subprocess.TimeoutExpired, RuntimeError) as e:
            return f"Error: Computer use ({model_name}) via mlx_vlm: {str(e)[:300]}"

    try:
        actions = json.loads(result)
        if isinstance(actions, dict):
            actions = [actions]
        result = json.dumps(actions, indent=2)
    except json.JSONDecodeError:
        pass

    warning = _gpu_contention_warning(backend)
    meta = f"[{model_name} via {backend}]"
    if screenshot_path:
        meta += f" screenshot: {screenshot_path}"
    return f"{warning}{meta}\n\n{result}"


# This process's waiters queue here; the flock keeps other processes out.
_MEDIA_JOBS_HERE = asyncio.Lock()
_MEDIA_JOB_LOCK_POLL_S = 0.25


@asynccontextmanager
async def _one_media_job_at_a_time() -> AsyncIterator[None]:
    """Upsampling and drawing hold the GPU together, and callers fan out;
    the flock (lib/media_jobs.py) keeps the Playground's jobs out too.

    Polled, not a blocking flock() on a worker thread: cancelling that
    waiter closed the file on the event-loop thread, and macOS blocks that
    close() until the other process lets go, freezing every tool."""
    async with _MEDIA_JOBS_HERE:
        with open_media_job_lock() as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(_MEDIA_JOB_LOCK_POLL_S)
            yield


async def _until_it_exits(generator_run: asyncio.Future):
    """Await a generator running on a worker thread. Cancelling the call
    doesn't stop it there, so a cancelled call keeps the media lock and its
    files until the generator exits; the next job would otherwise load beside
    it, and what it writes late would be left behind."""
    try:
        return await asyncio.shield(generator_run)
    except asyncio.CancelledError:
        # MCP's cancel is repeated until the call ends, so a bare wait here
        # would be cancelled too.
        with anyio.CancelScope(shield=True):
            await asyncio.wait([generator_run])
        raise


def _image_candidates(task: str, override: str | None) -> list[str]:
    prefs = load_mcp_prefs().get(task) or []
    return ([override] if override else []) + ([prefs] if isinstance(prefs, str) else list(prefs))


def _missing_mflux_error(binary: str) -> str:
    return (f"Error: {binary} is not installed, or this mflux predates it. Install with: "
            f"uv tool install --python 3.12 mflux=={MFLUX_VERSION}")


async def _upsample_image_prompt(image_model: str, prompt: str,
                                 image_b64: str | None = None) -> tuple[str, str]:
    """(caption, upsampler): `prompt` expanded by the vision model into the
    caption `image_model` was trained on. An edit passes its source image."""
    upsampler, backend = pick_model("vision")
    request = upsampler_request(image_model, prompt, backend, upsampler, image_b64)
    base_url = OLLAMA_URL if backend == "ollama" else MLX_URL
    with _gpu_request(backend, f"upsample:{upsampler}"):
        try:
            async with httpx.AsyncClient(timeout=300) as client:
                resp = await client.post(f"{base_url}{request.path}", json=request.body)
                resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise RuntimeError(_http_error_detail(e, f"prompt upsampler ({upsampler})")) from e
        except httpx.HTTPError as e:
            raise RuntimeError(f"prompt upsampler ({upsampler}): {e!r}") from e
    return upsampled_prompt(image_model, backend, resp.json()), upsampler


@mcp.tool()
async def local_image(
    prompt: str,
    output_path: str | None = None,
    model: str | None = None,
    expand_prompt: bool = True,
) -> str:
    """Generate an image using a local model (Flux, Z-Image, etc).

    Creates images locally using a diffusion model. The generated image is saved
    to disk and the path is returned.

    Args:
        prompt: Description of the image to generate.
        output_path: Where to save the image. Defaults to /tmp/local_image_<timestamp>.png.
        model: Optional model override. Defaults to best available image model.
        expand_prompt: First expand the prompt, with the vision model, into the
            detailed caption the image model was trained on. FLUX 3 Klein
            requires it; models that don't ignore it. Pass False when the
            prompt is already such a caption.
    """
    try:
        selected, backend = pick_model("image_gen", model)
    except ValueError:
        binary = uninstalled_mflux_binary("image_gen", _image_candidates("image_gen", model))
        if binary:
            return _missing_mflux_error(binary)
        return "Error: no image generation model available. Need flux2 or similar."
    if not mflux_installed(mflux_binary("image_gen", selected)):
        # Before the upsampler: it loads 18GB, then mflux would fail anyway.
        return _missing_mflux_error(mflux_binary("image_gen", selected))

    if not output_path:
        output_path = default_output_path("local_image")
    err = _prepare_output(output_path)
    if err:
        return f"Error: {err}"

    logging.info("generate image %s (%s): %s", selected, backend, prompt[:50])

    async with _one_media_job_at_a_time():
        caption_note = ""
        if expand_prompt and needs_prompt_upsampling(selected):
            try:
                prompt, upsampler = await _upsample_image_prompt(selected, prompt)
            except (ValueError, RuntimeError) as e:
                return (f"Error: {selected} draws from a detailed caption, and expanding the "
                        f"prompt into one failed: {e}. Pass expand_prompt=False to send the prompt as written.")
            caption_note = f"Prompt expanded by {upsampler}:\n{prompt}\n\n"

        if backend == "mflux":
            with _gpu_request("mlx", f"image:{selected}"), NewVersion(output_path) as new:
                warning = _gpu_contention_warning("mlx")
                loop = asyncio.get_event_loop()
                binary, extra_args = mflux_command(selected)
                try:
                    proc = await _until_it_exits(loop.run_in_executor(None, lambda: subprocess.run(
                        [binary, *extra_args, "--prompt", prompt, "--output", str(new.path)],
                        capture_output=True, text=True, timeout=600,
                        env={**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"},
                    )))
                    if proc.returncode != 0:
                        return f"Error: {binary} failed:\n{proc.stderr[-500:]}"
                except FileNotFoundError:
                    return _missing_mflux_error(binary)
                except subprocess.TimeoutExpired:
                    return "Error: image generation timed out after 10 minutes."
                if not new.path.exists():
                    return f"Error: {binary} exited without drawing an image"
                new.keep()

            size = Path(output_path).stat().st_size
            return f"{warning}[{selected} via mflux]\n\n{caption_note}Image saved to {output_path} ({size} bytes)"

        # Ollama backend
        try:
            with _gpu_request("ollama", f"image:{selected}"):
                warning = _gpu_contention_warning("ollama")
                async with httpx.AsyncClient(timeout=300) as client:
                    resp = await client.post(
                        f"{OLLAMA_URL}/api/generate",
                        json={"model": selected, "prompt": prompt, "stream": False},
                    )
                    resp.raise_for_status()
                    image_b64 = resp.json().get("image", "")
        except httpx.HTTPStatusError as e:
            return f"Error: {_http_error_detail(e, f'Image generation ({selected})')}"
        except httpx.ConnectError:
            return f"Error: Image generation ({selected}): cannot connect to {OLLAMA_URL} — is Ollama running?"
        except httpx.TimeoutException:
            return f"Error: Image generation ({selected}): request timed out after 300s"

        if not image_b64:
            return f"Error: {selected} did not return an image."

        try:
            image_data = base64.b64decode(image_b64)
        except Exception as e:
            return f"Error: Invalid image data from {selected}: {e}"
        Path(output_path).write_bytes(image_data)

        return f"{warning}[{selected} via ollama]\n\nImage saved to {output_path} ({len(image_data)} bytes)"


@mcp.tool()
async def local_image_edit(
    image_path: str,
    prompt: str,
    output_path: str | None = None,
    strength: float = 0.8,
    steps: int | None = None,
    seed: int | None = None,
    model: str | None = None,
    expand_prompt: bool = True,
) -> str:
    """Edit an image using a text prompt (local, on Apple Silicon).

    Takes an existing image and modifies it according to the prompt.
    Good for recoloring, adding/removing elements, style transfer, etc.

    Args:
        image_path: Absolute path to the input image to edit. Images over one
            megapixel are edited at one megapixel, keeping their aspect ratio.
        prompt: Description of the desired changes (e.g. "make the dog white with a red cape").
        output_path: Where to save the result. Defaults to /tmp/local_edit_<timestamp>.png.
        strength: How much to change the image (0.0 = no change, 1.0 = ignore input). Default 0.8.
        steps: Number of diffusion steps. Default: the model's own schedule
            (16 for FLUX 3 Klein, 4 for FLUX.2 klein), which mflux picks.
        seed: Optional random seed for reproducibility.
        model: Optional model override. Defaults to best available image edit model.
        expand_prompt: First expand the request, with the vision model looking at
            the image, into the detailed instruction the edit model was trained
            on. FLUX 3 Klein requires it; models that don't ignore it. Pass False
            when the prompt is already such an instruction.
    """
    try:
        selected, backend = pick_model("image_edit", model)
    except ValueError:
        binary = uninstalled_mflux_binary("image_edit", _image_candidates("image_edit", model))
        if binary:
            return _missing_mflux_error(binary)
        return "Error: no image editing model available."
    if not mflux_installed(mflux_binary("image_edit", selected)):
        # Before the upsampler: it loads 18GB, then mflux would fail anyway.
        return _missing_mflux_error(mflux_binary("image_edit", selected))

    err = _validate_path(image_path, allowed_exts=_IMAGE_EXTS)
    if err:
        return f"Error: {err}"

    if not output_path:
        output_path = default_output_path("local_image_edit")
    err = _prepare_output(output_path)
    if err:
        return f"Error: {err}"

    with tempfile.TemporaryDirectory() as scratch:
        try:
            source = await asyncio.get_running_loop().run_in_executor(
                None, write_edit_source, image_path, scratch)
        except OSError as e:
            return f"Error: can't read {image_path} as an image: {e}"
        return await _edit_image(selected, backend, source, prompt, output_path,
                                 strength, steps, seed, expand_prompt)


async def _edit_image(selected: str, backend: str, source: str, prompt: str, output_path: str,
                      strength: float, steps: int | None, seed: int | None, expand_prompt: bool) -> str:
    logging.info("edit image %s: %s", selected, prompt[:60])

    async with _one_media_job_at_a_time():
        caption_note = ""
        if expand_prompt and needs_prompt_upsampling(selected):
            image_b64 = base64.b64encode(Path(source).read_bytes()).decode()
            try:
                prompt, upsampler = await _upsample_image_prompt(selected, prompt, image_b64)
            except (ValueError, RuntimeError) as e:
                return (f"Error: {selected} edits from a detailed instruction, and expanding the "
                        f"request into one failed: {e}. Pass expand_prompt=False to send the request as written.")
            caption_note = f"Request expanded by {upsampler}:\n{prompt}\n\n"

        with _gpu_request(backend, f"image_edit:{selected}"), NewVersion(output_path) as new:
            warning = _gpu_contention_warning(backend)

            edit = mflux_edit_command(selected)
            cmd = [
                edit.binary, *edit.extra_args,
                edit.image_flag, source,
                "--prompt", prompt,
                "--output", str(new.path),
            ]
            if steps:
                cmd += ["--steps", str(steps)]
            if edit.supports_strength:
                cmd += ["--image-strength", str(strength)]
            if seed is not None:
                cmd.extend(["--seed", str(seed)])

            loop = asyncio.get_event_loop()
            try:
                proc = await _until_it_exits(loop.run_in_executor(None, lambda: subprocess.run(
                    cmd, capture_output=True, text=True, timeout=600,
                    env={**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"},
                )))
                if proc.returncode != 0:
                    return f"Error: {edit.binary} failed:\n{proc.stderr[-500:]}"
            except FileNotFoundError:
                return _missing_mflux_error(edit.binary)
            except subprocess.TimeoutExpired:
                return "Error: image editing timed out after 10 minutes."
            if not new.path.exists():
                return f"Error: {edit.binary} exited without drawing an image"
            new.keep()

        size = Path(output_path).stat().st_size
        return f"{warning}[{selected} via {backend}]\n\n{caption_note}Edited image saved to {output_path} ({size} bytes)"


@mcp.tool()
async def local_video(
    prompt: str,
    image_path: str | None = None,
    output_path: str | None = None,
    model: str | None = None,
    width: int | None = None,
    height: int | None = None,
    num_frames: int | None = None,
    audio_genre: str | None = None,
) -> str:
    """Generate video locally using MLX (Wan2.2, LTX-2).

    Auto-detects mode from parameters:
    - Text prompt only → text-to-video
    - image_path provided → image-to-video (animates the image)
    - audio_genre provided → video with synchronized audio

    Output is an MP4 file saved to disk.

    Args:
        prompt: Description of the video to generate.
        image_path: Optional input image for image-to-video mode.
        output_path: Where to save the video. Defaults to /tmp/local_video_<timestamp>.mp4.
        model: Optional model override. Defaults to best available video model.
        width: Output width in pixels (must be divisible by 64). Default: model's native resolution.
        height: Output height in pixels (must be divisible by 64). Default: model's native resolution.
        num_frames: Number of frames to generate. Default: 65 (~2.7s at 24fps).
        audio_genre: Music genre for audio-synced video (e.g. 'electronic', 'jazz', 'ambient').
            When provided, uses mlx-video-with-audio for synchronized audio generation.
    """
    try:
        selected, backend = pick_model("video", model)
    except ValueError:
        return ("Error: no video model available. Install mlx-video or "
                "mlx-video-with-audio and download a model (e.g. Wan2.2-T2V-14B).")

    if image_path:
        err = _validate_path(image_path, allowed_exts=_IMAGE_EXTS)
        if err:
            return f"Error: {err}"

    if not output_path:
        output_path = default_output_path("local_video")
    err = _prepare_output(output_path)
    if err:
        return f"Error: {err}"

    mode = "audio" if audio_genre else ("i2v" if image_path else "t2v")
    logging.info("generate video %s (%s, %s): %s", selected, backend, mode, prompt[:50])

    async with _one_media_job_at_a_time():
        with _gpu_request("mlx", f"video:{selected}"), NewVersion(output_path) as new:
            warning = _gpu_contention_warning("mlx")
            loop = asyncio.get_event_loop()

            if mode == "audio":
                # mlx-video-with-audio: LTX-2 with synchronized audio
                cmd = [
                    sys.executable, "-m", "mlx_video.generate_av",
                    "--prompt", prompt,
                    "--output-path", str(new.path),
                ]
                if width:
                    cmd.extend(["--width", str(width)])
                if height:
                    cmd.extend(["--height", str(height)])
                if num_frames:
                    cmd.extend(["--num-frames", str(num_frames)])
                timeout = 1200
            elif "ltx" in selected.lower():
                # LTX-2 via mlx-video
                cmd = [
                    sys.executable, "-m", "mlx_video.generate",
                    "--prompt", prompt,
                    "--output-path", str(new.path),
                ]
                if image_path:
                    cmd.extend(["--image", image_path])
                if width:
                    cmd.extend(["--width", str(width)])
                if height:
                    cmd.extend(["--height", str(height)])
                if num_frames:
                    cmd.extend(["--num-frames", str(num_frames)])
                timeout = 900
            else:
                # Wan2.x via mlx-video — generate_wan wants a filesystem path,
                # so resolve the HF repo id to its local snapshot directory.
                snapshot = hf_newest_snapshot(selected)
                if snapshot is None:
                    return (f"Error: video model {selected} is not downloaded locally. "
                            f"Pull it with `hf download {selected}` or from the profiles page.")
                not_ready = check_wan_snapshot_ready(snapshot)
                if not_ready:
                    return (f"Error: video model {selected} is still downloading "
                            f"({not_ready}). Wait for the Downloads panel to hit "
                            f"100% and try again.")
                cmd = [
                    sys.executable, "-m", "mlx_video.generate_wan",
                    "--model-dir", str(snapshot),
                    "--prompt", prompt,
                    "--output-path", str(new.path),
                ]
                if image_path:
                    cmd.extend(["--image", image_path])
                if width:
                    cmd.extend(["--width", str(width)])
                if height:
                    cmd.extend(["--height", str(height)])
                if num_frames:
                    cmd.extend(["--num-frames", str(num_frames)])
                timeout = 900

            try:
                proc = await _until_it_exits(loop.run_in_executor(None, lambda: subprocess.run(
                    cmd, capture_output=True, text=True, timeout=timeout,
                    env={**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"},
                )))
                if proc.returncode != 0:
                    return f"Error: video generation failed:\n{proc.stderr[-500:]}"
            except subprocess.TimeoutExpired:
                return f"Error: video generation timed out after {timeout // 60} minutes."
            if not new.path.exists():
                return "Error: the generator exited without writing a video"
            new.keep()

    size = Path(output_path).stat().st_size
    mb = size / (1024 * 1024)
    return f"{warning}[{selected} via {backend}]\n\nVideo saved to {output_path} ({mb:.1f} MB)"


@mcp.tool()
async def local_transcribe(
    audio_path: str,
    language: str | None = None,
    model: str | None = None,
) -> str:
    """Transcribe speech in an audio file to text.

    Pass `language` whenever you know it. Named as one of the 14 languages
    Cohere Transcribe 2.0 knows (ar, de, el, en, es, fr, it, ja, ko, nl,
    pl, pt, vi, zh), the audio goes to Cohere, which makes about half of
    Whisper's word errors. Any other language, or none, goes to Whisper
    v3, which detects the language itself.

    Args:
        audio_path: Absolute path to an audio file (mp3, wav, m4a, etc).
        language: Language code of the speech (e.g. "en", "es", "ja").
        model: Optional model override (a Whisper model or Cohere Transcribe).
    """
    try:
        selected, backend = pick_model("transcription", model, language=language)
    except ValueError:
        return "Error: no transcription model available."

    err = _validate_path(audio_path, allowed_exts=AUDIO_EXTS)
    if err:
        return f"Error: {err}"

    if is_cohere_transcribe(selected):
        code = cohere_language(language)
        if code is None:
            return (f"Error: {selected} only transcribes speech whose `language` is one of "
                    f"{', '.join(sorted(COHERE_TRANSCRIBE_LANGUAGES))} (got {language!r}). "
                    f"Leave `model` unset and Whisper handles any language.")
        with _gpu_request(backend, f"transcribe:{selected}"):
            warning = _gpu_contention_warning(backend)
            loop = asyncio.get_event_loop()
            try:
                result = await loop.run_in_executor(None, lambda: transcribe_in_process(
                    model=selected, audio_path=audio_path, language=code))
            except Exception as e:
                return f"Error: Transcription ({selected}): {e}"
        return f"{warning}[{selected} via {backend}]\n\n{result}"

    try:
        audio_data = Path(audio_path).read_bytes()
    except Exception as e:
        return f"Error reading {audio_path}: {e}"

    suffix = Path(audio_path).suffix.lstrip(".")
    content_types = {"mp3": "audio/mpeg", "wav": "audio/wav",
                     "m4a": "audio/mp4", "ogg": "audio/ogg",
                     "flac": "audio/flac"}
    ct = content_types.get(suffix, "application/octet-stream")

    url = MLX_URL if backend == "mlx" else OLLAMA_URL
    try:
        with _gpu_request(backend, f"transcribe:{selected}"):
            warning = _gpu_contention_warning(backend)
            async with httpx.AsyncClient(timeout=300) as client:
                files = {"file": (Path(audio_path).name, audio_data, ct)}
                data = {"model": selected}
                if language:
                    data["language"] = language

                resp = await client.post(
                    f"{url}/v1/audio/transcriptions",
                    files=files, data=data,
                )
                resp.raise_for_status()
                result = resp.json().get("text", resp.text)
    except httpx.HTTPStatusError as e:
        return f"Error: {_http_error_detail(e, f'Transcription ({selected})')}"
    except httpx.ConnectError:
        return f"Error: Transcription ({selected}): cannot connect to {url} — is the backend running?"
    except httpx.TimeoutException:
        return f"Error: Transcription ({selected}): request timed out after 300s"

    return f"{warning}[{selected} via {backend}]\n\n{result}"


@mcp.tool()
async def local_speak(
    text: str,
    output_path: str | None = None,
    voice: str = "casual_male",
    model: str | None = None,
    language: str = "en",
    ref_audio: str | None = None,
    ref_text: str | None = None,
) -> str:
    """Generate speech from text using a local TTS model.

    The profile picks the model: Fish Audio Drama 3 (80+ languages, voice
    cloning) on 128GB+ machines, Voxtral (9 languages, 20 preset voices)
    below that. Chatterbox clones voices in 23 languages. Audio is saved
    to disk.

    Args:
        text: Text to speak.
        output_path: Where to save audio. Defaults to /tmp/local_tts_<timestamp>.wav.
        voice: Voice preset. Drama 3: female or male (any name ending in
               _female/_male also works). Voxtral: casual_male, casual_female,
               cheerful_female, neutral_male, neutral_female, fr_male, fr_female,
               es_male, es_female, de_male, de_female, it_male, it_female,
               pt_male, pt_female, nl_male, nl_female, ar_male, hi_male, hi_female.
               Ignored when ref_audio is provided.
        model: Optional model override. Defaults to profile-selected TTS model.
        language: Language code (e.g. "en", "fr", "es", "de"). Default "en".
        ref_audio: Path to a reference clip to clone. Drama 3 clones it; with
                   a profile pick that can't (Voxtral), Chatterbox does.
        ref_text: Transcript of the reference clip. Pass it with ref_audio:
                  without it, Drama 3 first downloads Whisper and transcribes
                  the clip itself.
    """
    requested_model = model
    try:
        model, backend = pick_model("tts", model)
    except ValueError:
        return "Error: no TTS model available: download the profile's TTS pick first."
    if not output_path:
        output_path = default_output_path("local_speak")
    err = _prepare_output(output_path)
    if err:
        return f"Error: {err}"
    if ref_audio:
        err = _validate_path(ref_audio, allowed_exts=AUDIO_EXTS)
        if err:
            return f"Error: {err}"
        try:
            model = tts_model_for_reference_clip(model, named_by_caller=model == requested_model)
        except ValueError as e:
            return f"Error: {e}"
    elif tts_needs_reference_voice(model):
        try:
            ref_audio, ref_text = tts_reference_voice(voice)
        except ValueError as e:
            return f"Error: {e}"

    logging.info("TTS %s: %s", model.split("/")[-1], text[:60])

    with _gpu_request(backend, f"tts:{model.split('/')[-1]}"), NewVersion(output_path) as new:
        warning = _gpu_contention_warning(backend)
        loop = asyncio.get_event_loop()
        try:
            await _until_it_exits(loop.run_in_executor(None, lambda: synthesize_speech(
                text=text, model=model, voice=voice, language=language,
                output_path=str(new.path), ref_audio=ref_audio, ref_text=ref_text)))
        except Exception as e:
            return f"Error generating speech: {e}"
        new.keep()

    size = Path(output_path).stat().st_size
    return f"{warning}[{model.split('/')[-1]} via {backend}]\n\nAudio saved to {output_path} ({size} bytes)"


@mcp.tool()
async def local_translate(
    text: str,
    target_language: str,
    source_language: str | None = None,
    file_paths: list[str] | None = None,
    model: str | None = None,
    max_tokens: int = 8192,
) -> str:
    """Translate text between languages using a local multilingual model.

    Uses models like Cogito (30+ languages) or Qwen3.5 for translation.
    Handles inline text or entire files.

    Args:
        text: Text to translate (or instructions if using file_paths).
        target_language: Target language (e.g. "Spanish", "Japanese", "zh-CN").
        source_language: Optional source language. Auto-detected if omitted.
        file_paths: Optional list of file paths to translate instead of inline text.
        model: Optional model override.
        max_tokens: Maximum tokens to generate, thinking included (default 8192).
    """
    model_name, backend = pick_model("translation", model)

    content = text
    if file_paths:
        err = _validate_paths(file_paths, allowed_exts=_TEXT_EXTS)
        if err:
            return err
        parts = []
        for fp in file_paths:
            try:
                parts.append(f"--- {fp} ---\n{Path(fp).read_text(errors='replace')}")
            except Exception as e:
                parts.append(f"--- {fp} --- (error: {e})")
        content = "\n\n".join(parts)

    source_hint = f" from {source_language}" if source_language else ""
    messages = [
        {"role": "system",
         "content": f"You are a professional translator. Translate{source_hint} "
                    f"to {target_language}. Preserve formatting, code blocks, and "
                    "structure. Output only the translation."},
        {"role": "user", "content": content},
    ]

    result = await chat(model_name, backend, messages, max_tokens,
                        think=thinking_enabled("translation"))
    return f"[{model_name} via {backend}]\n\n{result}"


@mcp.tool()
async def local_candidates(
    prompt: str,
    models: list[str] | None = None,
    system_prompt: str | None = None,
    max_models: int = 3,
    max_tokens: int = 8192,
) -> str:
    """Run the same prompt against multiple local models in parallel.

    Use when you're uncertain between approaches and want diverse
    perspectives. Different model architectures catch different things.

    Args:
        prompt: The question or task.
        models: Optional list of specific model names. Defaults to a diverse set.
        system_prompt: Optional system prompt applied to all models.
        max_models: Maximum number of models to query (default 3).
        max_tokens: Maximum tokens each model generates, thinking included (default 8192).
    """
    if models:
        selected = [(m, _models[m]["backend"]) for m in models if m in _models]
    else:
        # Pick a diverse set across backends
        diverse = ["qwen3.5", "nemotron-super", "qwen-coder", "DeepSeek-R1",
                    "qwen3.5-397b-8bit", "qwen3.5-fast"]
        selected = [(m, _models[m]["backend"]) for m in diverse if m in _models]

    selected = selected[:max_models]
    if not selected:
        return "Error: no models available for candidates."

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    async def query_one(model_name: str, backend: str) -> str:
        try:
            result = await chat(model_name, backend, messages, max_tokens,
                                think=thinking_enabled("reasoning"))
            return f"### {model_name} [{backend}]\n\n{result}"
        except Exception as e:
            return f"### {model_name} [{backend}]\n\nError: {e}"

    results = await asyncio.gather(
        *[query_one(m, b) for m, b in selected]
    )

    header = f"Queried {len(selected)} models: {', '.join(m for m, _ in selected)}"
    return header + "\n\n" + "\n\n---\n\n".join(results)


@mcp.tool()
async def local_summarize(
    file_paths: list[str],
    prompt: str = "Summarize this content concisely, focusing on the key points.",
    model: str | None = None,
    max_tokens: int = 4096,
) -> str:
    """Summarize large files using a local model with long context.

    Use instead of feeding huge files directly to Claude. The local model
    condenses them first so Claude gets a concise overview.

    Args:
        file_paths: Absolute paths to files to summarize.
        prompt: Focus for the summary (e.g. "summarize the architecture",
                "find all TODO items", "list all API endpoints").
        model: Optional model override. Defaults to the longest-context model.
        max_tokens: Maximum tokens for the summary (default 4096).
    """
    model_name, backend = pick_model("long_context", model)

    err = _validate_paths(file_paths, allowed_exts=_TEXT_EXTS)
    if err:
        return err
    contents = []
    for fp in file_paths:
        try:
            text = Path(fp).read_text(errors="replace")
            contents.append(f"--- {fp} ---\n{text}")
        except Exception as e:
            contents.append(f"--- {fp} --- (error: {e})")

    full_text = "\n\n".join(contents)

    messages = [
        {"role": "system",
         "content": "You summarize content precisely and concisely."},
        {"role": "user",
         "content": f"{prompt}\n\n{full_text}"},
    ]

    result = await chat(model_name, backend, messages, max_tokens,
                        think=thinking_enabled("long_context"))
    return f"[{model_name} via {backend}]\n\n{result}"


# ── Embeddings ───────────────────────────────────────────────────────

# HuggingFace embedding models (loaded lazily)
_hf_embed_models: dict = {}
_hf_embed_lock = threading.Lock()

HF_EMBED_MODELS = {
    "bge-m3": "BAAI/bge-m3",
    "e5-small-v2": "intfloat/e5-small-v2",
}

# Ollama embedding models (discovered at startup)
OLLAMA_EMBED_NAMES = ["qwen3-embedding", "mxbai-embed-large",
                      "nomic-embed-text", "snowflake-arctic-embed", "all-minilm"]


def _get_hf_model(name: str):
    """Lazy-load a HuggingFace embedding model."""
    with _hf_embed_lock:
        if name not in _hf_embed_models:
            from sentence_transformers import SentenceTransformer
            _hf_embed_models[name] = SentenceTransformer(HF_EMBED_MODELS[name])
        return _hf_embed_models[name]


async def embed_ollama(model: str, texts: list[str], *, shorten: bool = False) -> list[list[float]]:
    """`shorten` embeds only as much of a long text as the model reads. Two
    texts that differ further on then get the same vector."""
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{OLLAMA_URL}/api/embed",
                json={"model": model, "input": texts, "truncate": shorten},
            )
            resp.raise_for_status()
            return resp.json()["embeddings"]
    except httpx.HTTPStatusError as e:
        raise RuntimeError(_http_error_detail(e, f"Embedding ({model})")) from e
    except httpx.ConnectError:
        raise RuntimeError(f"Embedding ({model}): cannot connect to {OLLAMA_URL} — is Ollama running?")
    except httpx.TimeoutException:
        raise RuntimeError(f"Embedding ({model}): request timed out after 60s")


def embed_hf(model_name: str, texts: list[str]) -> list[list[float]]:
    model = _get_hf_model(model_name)
    embeddings = model.encode(texts, normalize_embeddings=True)
    return [e.tolist() for e in embeddings]


@mcp.tool()
async def local_embed(
    texts: list[str],
    model: str | None = None,
    file_paths: list[str] | None = None,
) -> str:
    """Generate embeddings for text or files using a local embedding model.

    Use for semantic code search, finding similar files, clustering, or RAG.
    Returns cosine-similarity-ready normalized vectors.

    Available models: qwen3-embedding (best quality, 32K context, multilingual),
    bge-m3, nomic-embed-text, snowflake-arctic-embed, all-minilm (fastest), e5-small-v2.

    Args:
        texts: List of text strings to embed.
        model: Embedding model name. Default: qwen3-embedding:8b (Ollama) or bge-m3 (HF).
        file_paths: Optional file paths — contents are read and embedded.
    """
    if file_paths:
        err = _validate_paths(file_paths, allowed_exts=_TEXT_EXTS)
        if err:
            return err
        for fp in file_paths:
            try:
                texts.append(Path(fp).read_text(errors="replace"))
            except Exception as e:
                texts.append(f"Error reading {fp}: {e}")

    if not texts:
        return "Error: provide texts or file_paths to embed."

    # Pick model — HF models are a separate pool, check both
    if model and model in HF_EMBED_MODELS:
        chosen, backend = model, "huggingface"
    elif model and model in _models:
        chosen, backend = model, _models[model]["backend"]
    else:
        try:
            chosen, backend = pick_model("embedding", model)
        except ValueError:
            chosen, backend = "bge-m3", "huggingface"

    if backend == "huggingface" or chosen in HF_EMBED_MODELS:
        import asyncio
        embeddings = await asyncio.to_thread(embed_hf, chosen, texts)
        dim = len(embeddings[0]) if embeddings else 0
        return (
            f"[{chosen} via huggingface · {len(embeddings)} embeddings · {dim}d]\n\n"
            + json.dumps(embeddings)
        )
    else:
        embeddings = await embed_ollama(chosen, texts)
        dim = len(embeddings[0]) if embeddings else 0
        return (
            f"[{chosen} via {backend} · {len(embeddings)} embeddings · {dim}d]\n\n"
            + json.dumps(embeddings)
        )


@mcp.tool()
async def local_similarity_search(
    query: str,
    file_paths: list[str],
    model: str | None = None,
    top_k: int = 5,
) -> str:
    """Find files most semantically similar to a query.

    Embeds the query and all files, then ranks by cosine similarity.
    Use for "which files relate to X?" questions.

    Args:
        query: The search query (e.g. "authentication logic", "database connection handling").
        file_paths: List of absolute file paths to search through.
        model: Embedding model name. Default: best available.
        top_k: Number of top results to return (default 5).
    """
    if not file_paths:
        return "Error: provide file_paths to search."

    # Read files
    err = _validate_paths(file_paths, allowed_exts=_TEXT_EXTS)
    if err:
        return err
    file_texts = []
    valid_paths = []
    for fp in file_paths:
        try:
            text = Path(fp).read_text(errors="replace")
            file_texts.append(text[:8000])  # truncate for embedding context
            valid_paths.append(fp)
        except Exception:
            pass

    if not file_texts:
        return "Error: no readable files."

    all_texts = [query] + file_texts

    if model and model in HF_EMBED_MODELS:
        chosen, backend = model, "huggingface"
    elif model and model in _models:
        chosen, backend = model, _models[model]["backend"]
    else:
        try:
            chosen, backend = pick_model("embedding", model)
        except ValueError:
            chosen, backend = "bge-m3", "huggingface"

    if backend == "huggingface" or chosen in HF_EMBED_MODELS:
        import asyncio
        embeddings = await asyncio.to_thread(embed_hf, chosen, all_texts)
    else:
        embeddings = await embed_ollama(chosen, all_texts, shorten=True)

    # Cosine similarity (embeddings are normalized)
    query_emb = embeddings[0]
    results = []
    for i, (fp, emb) in enumerate(zip(valid_paths, embeddings[1:])):
        sim = sum(a * b for a, b in zip(query_emb, emb))
        results.append((sim, fp))

    results.sort(reverse=True)
    top = results[:top_k]

    lines = [f"[{chosen} · {len(valid_paths)} files searched]\n"]
    for sim, fp in top:
        lines.append(f"  {sim:.3f}  {fp}")

    return "\n".join(lines)


# ── Background dispatch/collect ──────────────────────────────────────

@mcp.tool()
async def local_dispatch(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    context_files: list[str] | None = None,
    task_type: str = "reasoning",
    max_tokens: int | None = None,
) -> str:
    """Start a local model working on a task in the background. Returns immediately.

    Use this to get a parallel second opinion while you continue thinking.
    Call local_collect with the returned job_id when you're ready for the result.

    This is true parallelism: the local model runs on GPU while you run on
    Anthropic's servers. Use it for architecture review, code review,
    alternative approaches — anything where a second perspective helps.

    Args:
        prompt: The task or question for the local model.
        system_prompt: Optional system prompt.
        model: Optional model override. Defaults to best reasoning model.
        context_files: Optional file paths to include as context.
        task_type: Task type for model selection (reasoning, code, general). Default: reasoning.
        max_tokens: Maximum tokens to generate, thinking included (default 8192, or 16384 on Qwen4).
    """
    model_name, backend = pick_model(task_type, model)
    if max_tokens is None:
        max_tokens = default_max_tokens(model_name)
    job_id = uuid.uuid4().hex[:8]

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    user_content = prompt
    if context_files:
        err = _validate_paths(context_files, allowed_exts=_TEXT_EXTS)
        if err:
            return err
        file_parts = []
        for fp in context_files:
            try:
                file_parts.append(f"--- {fp} ---\n{Path(fp).read_text(errors='replace')}")
            except Exception as e:
                file_parts.append(f"--- {fp} --- (error: {e})")
        user_content = "\n\n".join(file_parts) + "\n\n" + prompt

    messages.append({"role": "user", "content": user_content})

    # Evict stale jobs before adding new ones
    now = asyncio.get_event_loop().time()
    stale = [jid for jid, j in _jobs.items()
             if j["status"] != "running" and now - j["created"] > _JOB_TTL]
    for jid in stale:
        del _jobs[jid]

    _jobs[job_id] = {
        "status": "running",
        "model": model_name,
        "backend": backend,
        "result": None,
        "created": now,
    }

    async def _run():
        try:
            result = await chat(model_name, backend, messages, max_tokens,
                                think=thinking_enabled(task_type))
            _jobs[job_id]["result"] = f"[{model_name} via {backend}]\n\n{result}"
            _jobs[job_id]["status"] = "done"
        except Exception as e:
            _jobs[job_id]["result"] = f"Error: {e}"
            _jobs[job_id]["status"] = "failed"

    asyncio.create_task(_run())

    return (
        f"Job dispatched: {job_id}\n"
        f"Model: {model_name} ({backend})\n"
        f"Continue your work, then call local_collect('{job_id}') for the result."
    )


@mcp.tool()
async def local_collect(job_id: str) -> str:
    """Collect the result of a background job started with local_dispatch.

    Args:
        job_id: The job ID returned by local_dispatch.
    """
    if job_id not in _jobs:
        available = [f"{jid} ({j['status']})" for jid, j in _jobs.items()]
        return f"Unknown job ID: {job_id}\nActive jobs: {', '.join(available) or 'none'}"

    job = _jobs[job_id]

    if job["status"] == "running":
        elapsed = asyncio.get_event_loop().time() - job["created"]
        return (
            f"Job {job_id} still running ({elapsed:.0f}s elapsed).\n"
            f"Model: {job['model']} ({job['backend']})\n"
            f"Call local_collect('{job_id}') again shortly."
        )

    result = job["result"]
    del _jobs[job_id]
    return result


# ── Main ─────────────────────────────────────────────────────────────

async def _startup():
    global _models
    activity.init_db()
    _models = await discover_models()
    ollama_count = sum(1 for v in _models.values() if v["backend"] == "ollama")
    mlx_count = sum(1 for v in _models.values() if v["backend"] == "mlx")
    ds4_count = sum(1 for v in _models.values() if v["backend"] == "ds4")
    logging.info("local-models MCP: %d Ollama + %d MLX + %d ds4 models",
                 ollama_count, mlx_count, ds4_count)


def _keep_vanished_backends_one_refresh(
        old: dict, fresh: dict, kept_last_time: set[str]) -> tuple[dict, set[str]]:
    """Carry a backend's last-known models through one refresh it's absent from.

    A backend missing from a whole refresh is usually restarting (Ollama
    Restart, an app self-update). Dropping its models at once makes requests
    silently reroute to unrelated models until the next refresh; kept, they
    fail loudly for the length of the blip. A backend still missing the next
    time is dropped. A model a responding backend no longer lists goes at once.
    Returns the table and the backends kept this time.
    """
    vanished = ({info["backend"] for info in old.values()}
                - {info["backend"] for info in fresh.values()})
    keep = vanished - kept_last_time
    table = dict(fresh)
    for name, info in old.items():
        if info["backend"] in keep:
            table.setdefault(name, info)
    return table, keep


async def _refresh_models_forever(interval_s: float):
    """Rediscover models every interval_s seconds for the server's lifetime.

    Startup discovery alone leaves out any backend that comes up later (at
    boot ds4 starts ~25s after this server) and any model pulled since, until
    something calls local_models_status.
    """
    global _models
    kept: set[str] = set()
    while True:
        await asyncio.sleep(interval_s)
        try:
            fresh = await discover_models()
        except Exception:
            # Retry next interval rather than let one failure end refreshing,
            # which would silently bring back the startup-only behavior.
            logging.exception("Model refresh failed; retrying in %ss", interval_s)
            continue
        fresh, kept = _keep_vanished_backends_one_refresh(_models, fresh, kept)
        if kept:
            logging.warning("No models from %s this refresh; keeping its last-known "
                            "models for one more", sorted(kept))
        added = sorted(fresh.keys() - _models.keys())
        removed = sorted(_models.keys() - fresh.keys())
        if added or removed:
            logging.info("Model table refreshed: added %s, removed %s",
                         added, removed)
        _models = fresh


async def _serve_with_model_refresh(config):
    import uvicorn
    refresher = asyncio.create_task(
        _refresh_models_forever(MODEL_REFRESH_INTERVAL_S))
    try:
        await uvicorn.Server(config).serve()
    finally:
        refresher.cancel()


async def _gpu_status(request):
    """Lightweight endpoint for Playground to poll GPU activity."""
    now = time.time()
    with _gpu_lock:
        data = {
            "ollama": {
                "active": _gpu_active["ollama"],
                "tasks": [
                    {**e, "elapsed_ms": int((now - e["started"]) * 1000)}
                    for e in _gpu_active_details["ollama"]
                ],
            },
            "mlx": {
                "active": _gpu_active["mlx"],
                "tasks": [
                    {**e, "elapsed_ms": int((now - e["started"]) * 1000)}
                    for e in _gpu_active_details["mlx"]
                ],
            },
            "ds4": {
                "active": _gpu_active["ds4"],
                "tasks": [
                    {**e, "elapsed_ms": int((now - e["started"]) * 1000)}
                    for e in _gpu_active_details["ds4"]
                ],
            },
        }
    with _gpu_lock:
        for backend, count in _gpu_active.items():
            data.setdefault(backend, {"active": count})
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            await client.get(f"{MLX_URL}/v1/models")
            data["mlx"]["responsive"] = True
    except Exception:
        data["mlx"]["responsive"] = False
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            await client.get(f"{OLLAMA_URL}/api/tags")
            data["ollama"]["responsive"] = True
    except Exception:
        data["ollama"]["responsive"] = False
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            await client.get(f"{DS4_URL}/v1/models")
            data["ds4"]["responsive"] = True
    except Exception:
        data["ds4"]["responsive"] = False
    return JSONResponse(data)


async def _activity_status(request):
    """Activity dashboard endpoint: current + recent requests + stats."""
    now = time.time()
    period = int(request.query_params.get("period", 86400))
    with _gpu_lock:
        active = []
        for backend in ("ollama", "mlx", "ds4"):
            for e in _gpu_active_details[backend]:
                active.append({
                    "description": e["description"],
                    "backend": backend,
                    "source": e["source"],
                    "started": e["started"],
                    "elapsed_ms": int((now - e["started"]) * 1000),
                })
    db_data = activity.query_activity(period)
    return JSONResponse({
        "active": active,
        "server_uptime_s": int(now - _server_start_time),
        **db_data,
    })


async def _mcp_models(request):
    """Return HF-cache models (TTS, image gen/edit, transcription)."""
    hf_backends = {"mlx-audio", "mflux"}
    names = [name for name, info in _models.items()
             if info.get("backend") in hf_backends]
    return JSONResponse({"models": names})




# Bound the uvicorn graceful-shutdown drain. Default is None (wait forever),
# which never completes for SSE long-polls — the menubar then SIGKILLs after
# 5s and Claude Code exits cleanly when its transport sees the abrupt EOF.
# A finite timeout lets uvicorn close connections itself within a defined
# window and still trip the lifespan shutdown so FastMCP's session_manager
# can clean up at the application layer.
_GRACEFUL_SHUTDOWN_TIMEOUT_S = 3


def _build_uvicorn_config(app, host, port, log_level):
    """Construct the uvicorn Config used by main()."""
    import uvicorn
    return uvicorn.Config(
        app, host=host, port=port, log_level=log_level,
        proxy_headers=True, forwarded_allow_ips="*",
        timeout_graceful_shutdown=_GRACEFUL_SHUTDOWN_TIMEOUT_S,
    )


def _active_profile_picks() -> dict[str, str]:
    """What each job means. Not the preferences file: behind each pick it
    keeps the picks of earlier profiles."""
    try:
        data = json.loads(PROFILES_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return (data.get("profiles", {}).get(data.get("active")) or {}).get("tasks", {})


class _ApiMediaTools:
    """The image and audio tools, for the local API."""

    def _jobs(self, name: object) -> set[str]:
        info = _models.get(name) if isinstance(name, str) else None
        if not info:
            return set()
        if info["backend"] == "mlx":
            # The MLX server answers only to the names in its settings, which
            # carry no task. One found in the Hugging Face cache does.
            return {"transcription"} if "whisper" in name.lower() and not info.get("task") else set()
        # Most image models are listed under one task and do both.
        images = {"image_gen", "image_edit"}
        return images if info.get("task") in images else {info.get("task")} & MEDIA.keys()

    def names(self) -> list[str]:
        return sorted(name for name in _models if self._jobs(name))

    def find(self, job: str, requested: object, language: object) -> Target:
        if requested != job:
            if job not in self._jobs(requested):
                raise ApiError(404, f"There is no model named '{requested}' for {MEDIA[job].path}. Use a name "
                                    f"from /v1/models, or the job '{job}'.", "model_not_found")
            name = str(requested)
            if job == "transcription" and not transcription_model_handles(name, language):
                raise ApiError(400, f"{name} needs the speech's language, as one of: "
                                    f"{', '.join(sorted(COHERE_TRANSCRIBE_LANGUAGES))}. The job "
                                    "'transcription' takes any language, or none.")
            return Target(name, _models[name]["backend"], job)
        try:
            name, backend = pick_model(job, language=language)
        except ValueError as error:
            raise ApiError(503, str(error), "model_unavailable") from error
        if job not in self._jobs(name):
            # Without a pick for the job, pick_model settles for a chat model.
            raise ApiError(503, f"The active profile has no model for the job '{job}'.", "model_unavailable")
        return Target(name, backend, job)

    async def run(self, tool: str, arguments: dict[str, Any], machine: str, app: str) -> str:
        _api_caller.set((machine, app))
        if tool == "local_speak" and tts_needs_reference_voice(arguments["model"]):
            try:
                tts_reference_voice(arguments["voice"])
            except ValueError as error:
                raise ApiError(400, str(error)) from error
        text = await {"local_image": local_image, "local_image_edit": local_image_edit,
                      "local_speak": local_speak, "local_transcribe": local_transcribe}[tool](**arguments)
        if text.startswith("Error"):
            unreachable = "cannot connect to" in text
            raise ApiError(503 if unreachable else 502, text.removeprefix("Error: "),
                           "backend_unreachable" if unreachable else "backend_error")
        return text


def _local_api() -> LocalApi:
    return LocalApi(
        models=lambda: _models, picks=_active_profile_picks,
        track=lambda backend, description, machine, app: _gpu_request(
            backend, description, source="api", machine=machine, app=app),
        track_forwarded=lambda description: _forwarded_request(description, source="api"),
        backends={"ollama": OLLAMA_URL, "mlx": MLX_URL, "ds4": DS4_URL},
        token=MCP_AUTH_TOKEN, route_file=MCP_ROUTE_FILE,
        machine=_THIS_MAC,
        valid_name=_validated_client, media=_ApiMediaTools())


def main():
    asyncio.run(_startup())
    if MCP_AUTH_TOKEN:
        from starlette.routing import Route
        app = mcp.streamable_http_app()
        app.add_middleware(BearerAuthMiddleware)
        # Status routes; only /api/mcp-models skips the token (_AUTH_EXEMPT_PATHS).
        app.routes.append(Route("/gpu", _gpu_status))
        app.routes.append(Route("/activity", _activity_status))
        app.routes.append(Route("/api/mcp-models", _mcp_models))
        app.routes.extend(_local_api().routes())
        remove_abandoned_folders()
        app.routes.append(Route("/forward", ForwardedCalls(
            mcp.run_forwarded, lambda request: _validated_client(request.headers.get("x-sp-client", ""))).handle,
            methods=["POST"]))
        config = _build_uvicorn_config(
            app, mcp.settings.host, mcp.settings.port,
            mcp.settings.log_level.lower())
        anyio.run(_serve_with_model_refresh, config)
    else:
        mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
