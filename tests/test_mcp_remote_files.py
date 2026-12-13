"""A tool call straight from another Mac must never touch this Mac's files.

A laptop on an older Super Puppy calls the desktop's MCP server directly, and
the tools would resolve its file paths on the desktop: they failed, saved
results on the wrong Mac, or read a same-named file without saying so. (A
current one sends its files: test_remote_files.py.) These tests run the real
server and speak to it over HTTP, because what matters is which requests it
recognizes as coming through `tailscale serve`.
"""

import ast
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lib.tool_files import (  # noqa: E402
    TOOL_INPUT_FILES,
    TOOL_OUTPUT_FILE,
    tool_call_uses_files,
)

TOKEN = "remote-files-test-token"
VIA_TAILSCALE = {"X-Forwarded-Host": "desktop.example.ts.net:8100"}
REFUSAL = "can't open your files"


class _Server:
    def __init__(self, port: int):
        self.url = f"http://127.0.0.1:{port}/mcp"

    def _post(self, body: dict, headers: dict) -> tuple[str, str]:
        request = urllib.request.Request(self.url, json.dumps(body).encode(), {
            "Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream", **headers})
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.headers.get("mcp-session-id", ""), response.read().decode()

    def call(self, tool: str, arguments: dict, headers: dict | None = None) -> dict:
        headers = headers or {}
        session, _ = self._post({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                       "clientInfo": {"name": "test", "version": "0"}}}, headers)
        headers = {**headers, "mcp-session-id": session}
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, headers)
        _, reply = self._post({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": tool, "arguments": arguments}}, headers)
        return json.loads(next(line[6:] for line in reply.splitlines()
                               if line.startswith("data: ")))["result"]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    if shutil.which("uv") is None:
        pytest.skip("requires uv")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    tmp = tmp_path_factory.mktemp("mcp")
    nothing = "http://127.0.0.1:1"
    log = open(tmp / "server.log", "w+")
    process = subprocess.Popen(
        ["uv", "run", "--python", "3.12", "mcp/local-models-server.py"], cwd=REPO,
        env={**os.environ, "MCP_AUTH_TOKEN": TOKEN, "MCP_PORT": str(port),
             "SP_CONFIG_DIR": str(tmp), "SP_ACTIVITY_DB": str(tmp / "activity.db"),
             "OLLAMA_URL": nothing, "MLX_URL": nothing, "DS4_URL": nothing,
             "LAYA_URL": nothing},
        stdout=log, stderr=log)
    try:
        deadline = time.time() + 300
        while True:
            with contextlib.suppress(OSError, urllib.error.URLError):
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/mcp-models", timeout=2)
                break
            assert process.poll() is None and time.time() < deadline, (
                (tmp / "server.log").read_text()[-2000:])
            time.sleep(0.2)
        yield _Server(port)
    finally:
        process.terminate()
        process.wait(timeout=15)
        log.close()


@pytest.fixture
def desktop_file():
    """A file that exists on the serving Mac, at a path the tools may read."""
    path = Path("/tmp") / f"sp_remote_files_{os.getpid()}.txt"
    path.write_text("the desktop's own copy")
    yield str(path)
    path.unlink(missing_ok=True)


class TestCallsFromAnotherMac:
    def test_naming_a_file_is_refused_even_if_it_exists_here(self, server, desktop_file):
        result = server.call("local_summarize", {"file_paths": [desktop_file]}, VIA_TAILSCALE)
        assert result["isError"] and REFUSAL in result["content"][0]["text"]

    def test_saving_to_the_default_path_is_refused(self, server):
        result = server.call("local_speak", {"text": "hello"}, VIA_TAILSCALE)
        assert result["isError"] and REFUSAL in result["content"][0]["text"]

    def test_saving_to_a_named_path_is_refused_and_writes_nothing(self, server):
        target = Path("/tmp") / f"sp_remote_out_{os.getpid()}.png"
        result = server.call("local_image", {"prompt": "a dog", "output_path": str(target)},
                             VIA_TAILSCALE)
        assert result["isError"] and REFUSAL in result["content"][0]["text"]
        assert not target.exists()

    def test_either_forwarding_header_marks_a_remote_call(self, server, desktop_file):
        result = server.call("local_summarize", {"file_paths": [desktop_file]},
                             {"X-Forwarded-For": "100.64.0.7"})
        assert result["isError"] and REFUSAL in result["content"][0]["text"]

    def test_tools_without_files_still_run(self, server):
        result = server.call("local_models_status", {}, VIA_TAILSCALE)
        assert not result.get("isError") and "models" in result["content"][0]["text"]

    def test_an_optional_file_argument_left_out_is_fine(self, server):
        result = server.call("local_review", {"code": "x = 1", "file_paths": None},
                             VIA_TAILSCALE)
        assert REFUSAL not in result["content"][0]["text"]


def test_this_mac_can_still_use_files(server, desktop_file):
    result = server.call("local_summarize", {"file_paths": [desktop_file]})
    assert REFUSAL not in result["content"][0]["text"]


NOT_FILES = {
    "audio_genre", "code", "expand_prompt", "focus", "height", "intent", "job_id",
    "language", "max_models", "max_tokens", "model", "models", "num_frames", "prompt",
    "query", "questions", "ref_text", "seed", "source_language", "state", "steps",
    "strength", "system_prompt", "target_language", "task_type", "text", "texts",
    "top_k", "voice", "width",
}


def test_every_argument_of_every_tool_is_classified():
    """A new file argument that isn't in the tables would go back to reading
    and writing the wrong Mac's files, so a new argument has to be sorted into
    the tables or NOT_FILES before this passes."""
    tree = ast.parse((REPO / "mcp/local-models-server.py").read_text())
    tools = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and any(ast.unparse(d).startswith("mcp.tool") for d in node.decorator_list)]
    assert len(tools) >= 18
    inputs, outputs = {}, {}
    for node in tools:
        for arg in node.args.args + node.args.kwonlyargs:
            if arg.arg in NOT_FILES:
                continue
            if arg.arg.startswith("output"):
                outputs[node.name] = arg.arg
            else:
                inputs.setdefault(node.name, []).append(arg.arg)
    assert inputs == {tool: [argument] for tool, (argument, _) in TOOL_INPUT_FILES.items()}
    assert outputs == {tool: argument for tool, (argument, _) in TOOL_OUTPUT_FILE.items()}


@pytest.mark.parametrize("tool, arguments, uses_files", [
    ("local_generate", {"prompt": "hi"}, False),
    ("local_generate", {"prompt": "hi", "context_files": []}, False),
    # Some clients send a list as a JSON string, which FastMCP decodes later.
    ("local_generate", {"prompt": "hi", "context_files": "[]"}, False),
    ("local_generate", {"prompt": "hi", "context_files": "null"}, False),
    ("local_generate", {"prompt": "hi", "context_files": '["/tmp/a.py"]'}, True),
    ("local_generate", {"prompt": "hi", "context_files": ["/tmp/a.py"]}, True),
    ("local_video", {"prompt": "hi"}, True),
    ("local_collect", {"job_id": "abc"}, False),
])
def test_tool_call_uses_files(tool, arguments, uses_files):
    assert tool_call_uses_files(tool, arguments) is uses_files
