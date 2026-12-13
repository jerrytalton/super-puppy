"""Two real MCP servers, one as the desktop and one as a laptop, over stand-in
Ollama, MLX and ds4 backends. The stand-ins copy what the real ones were seen
to do (2026-12-12), including the options they ignore without saying so."""

import contextlib
import json
import os
import select
import socket
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOKEN = "two-macs-test-token"
HEARTBEAT_S, SILENCE_LIMIT_S = 0.3, 1.2

# Stand-ins for mlx-audio, mflux and the models they'd download. Speech is the
# text and then the reference clip, a drawing is the prompt, and a transcript
# is what the recording holds. So a result shows what reached the Mac.
_MEDIA_STAND_INS = """
import time, lib.hf_scanner, lib.models, lib.stt, lib.tts
lib.hf_scanner.scan_hf_cache = lambda *_: [
    dict(name=name, task=task, total_params_b=1, model_type="cohere_asr_v2" if "cohere" in name else "")
    for name, task in MEDIA_MODELS.items()]
def speak(*, text, output_path, voice, ref_audio=None, **_):
    print("voice:", voice, flush=True)
    if text == "break":
        raise RuntimeError("no audio came out")
    if text == "slow":
        time.sleep(2)
    if text == "half":
        open(output_path, "wb").write(b"hal")
        raise RuntimeError("disk full")
    clip = open(ref_audio, "rb").read() if ref_audio else b""
    open(output_path, "wb").write(b"spoken:" + text.encode() + clip)
lib.tts.synthesize_speech = speak
lib.stt.transcribe_in_process = lambda *, model, audio_path, language: (
    f"{language}: " + open(audio_path, encoding="utf-8").read())
lib.models.mflux_installed = lambda _binary: True
DRAW = [sys.executable, "-c", '''
import pathlib, sys, time
given = dict(zip(sys.argv[1::2], sys.argv[2::2]))
if given["--prompt"] == "fail":
    sys.exit("out of paint")
if given["--prompt"] == "slow":
    time.sleep(2)
output = pathlib.Path(given["--output"])
if output.exists():  # mflux never overwrites
    output = output.with_name(output.stem + "_1" + output.suffix)
output.write_bytes(b"drawn:" + given["--prompt"].encode())
if given["--prompt"] == "half":
    sys.exit("crashed after drawing")
''']
lib.models.mflux_command = lambda _model: (DRAW[0], DRAW[1:])
lib.models.mflux_edit_command = lambda _model: type("Edit", (), dict(
    binary=DRAW[0], extra_args=DRAW[1:], image_flag="--image-path", supports_strength=False))()
"""


class Backend:
    """Ollama, MLX and ds4 in one server: they're told apart by port."""

    def __init__(self, kind: str, models: dict[str, list[str]] | list[str]):
        self.kind = kind
        self.models = models
        self.asked: list[tuple[str, dict]] = []
        self.left = threading.Event()
        self.arrived = threading.Event()
        self.reset()
        backend = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def do_GET(self):
                backend.get(self)

            def do_POST(self):
                body = self.rfile.read(int(self.headers["content-length"]))
                if self.path == "/v1/audio/transcriptions":
                    backend.asked.append((self.path, body))
                    backend.send(self, {"text": " whisper heard it"})
                else:
                    backend.post(self, json.loads(body))

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def reset(self) -> None:
        self.asked.clear()
        self.left.clear()
        self.arrived.clear()
        self.message: dict = {"content": "hello there"}
        self.finish = "stop"
        self.tokens = 5
        self.delay_s = 0.0
        self.gap_s = 0.0
        self.break_after: int | None = None
        self.refusal = ""

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def chats(self) -> list[dict]:
        return [body for path, body in self.asked if path == "/v1/chat/completions"]

    def send(self, handler, body: object, status: int = 200) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        handler.send_response(status)
        handler.send_header("content-type", "application/json")
        handler.send_header("content-length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    def get(self, handler) -> None:
        self.send(handler, {
            "/api/version": {"version": "0.40.21"},
            "/api/tags": {"models": [{"name": n, "digest": n, "details": {"parameter_size": "8B"}}
                                     for n in self.models]},
            "/api/ps": {"models": [{"name": n, "context_length": 5000} for n in self.models]},
            "/v1/models": {"data": [{"id": n, "context_length": 131072} for n in self.models]},
        }.get(handler.path, {}))

    def post(self, handler, body: dict) -> None:
        if handler.path == "/api/show":
            caps = self.models[body["name"]]
            self.send(handler, {"capabilities": caps, "details": {}, "model_info": (
                {"x.vision.block_count": 1} if "vision" in caps else {})})
            return
        self.asked.append((handler.path, body))
        if handler.path in ("/api/chat", "/api/embed"):
            texts = ([m["content"] for m in body["messages"]] if "messages" in body else body["input"])
            words = sum(len(t.split()) for t in texts)
            longest, room = ((words, 5000) if handler.path == "/api/chat"
                             else (max(len(t.split()) for t in texts), 3000))
            if longest > room:
                if body.get("truncate") is False:
                    self.send(handler, {"error": f"request ({longest} tokens) exceeds the available "
                                                 f"context size ({room} tokens)"}, 400)
                    return
                # A GGUF model loses the start, and answers as if nothing happened.
                texts = [" ".join(t.split()[-room // 2:]) for t in texts]
            if handler.path == "/api/chat" and body.get("options", {}).get("num_predict") != 1:
                # A tool's chat. It repeats the prompt, which names the files.
                self.arrived.set()
                for _ in range(int(self.delay_s / 0.05)):
                    time.sleep(0.05)
                    if select.select([handler.connection], [], [], 0)[0]:
                        self.left.set()
                        return
                self.send(handler, {"message": {"content": "\n".join(texts)}, "done": True, "done_reason": "stop"})
            else:
                self.send(handler, {"embeddings": [[0.25, float(len(t))] for t in texts],
                                    "prompt_eval_count": words})
            return
        time.sleep(self.delay_s)
        if self.refusal:
            self.send(handler, {"error": {"message": self.refusal}}, 400)
            return
        message = dict(self.message)
        usage = {"prompt_tokens": 7, "completion_tokens": self.tokens, "total_tokens": 7 + self.tokens}
        if not body.get("stream"):
            # ds4 leaves control characters unescaped.
            self.send(handler, json.dumps({
                "id": "c1", "object": "chat.completion", "created": 1, "model": "backend-name",
                "choices": [{"index": 0, "message": {"role": "assistant", **message},
                             "finish_reason": self.finish}], "usage": usage},
                ensure_ascii=False).replace("\\u0007", "\x07").encode())
            return
        self._stream(handler, body, message, usage)

    def _stream(self, handler, body: dict, message: dict, usage: dict) -> None:
        handler.send_response(200)
        handler.send_header("content-type", "text/event-stream")
        handler.send_header("connection", "close")
        handler.end_headers()

        def event(payload: dict) -> None:
            text = json.dumps({"id": "c1", "object": "chat.completion.chunk", "created": 1,
                               "model": "backend-name", **payload}, ensure_ascii=False)
            handler.wfile.write(b"data: " + text.encode() + b"\n\n")
            handler.wfile.flush()

        def choice(delta: dict, finish: str | None = None) -> dict:
            return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        pieces = [{"role": "assistant", "content": ""}]
        for key in ("reasoning_content", "reasoning", "content"):
            pieces += [{key: letter} for letter in message.get(key) or ""]
        if message.get("tool_calls"):
            pieces += [{"tool_calls": [{"index": i, **c}]} for i, c in enumerate(message["tool_calls"])]
        try:
            for sent, delta in enumerate(pieces):
                if sent == self.break_after:
                    handler.wfile.write(b'data: {"error": {"message": "the runner crashed"}}\n\n')
                    return
                event(choice(delta))
                time.sleep(self.gap_s)
            event(choice({}, self.finish))
            if (body.get("stream_options") or {}).get("include_usage"):
                event({"choices": [], "usage": usage})
            handler.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            self.left.set()


def _uv_folders() -> dict[str, str]:
    """uv keeps these under HOME, which the servers don't share with us."""
    def ask(*command: str) -> str:
        return subprocess.run(["uv", *command], capture_output=True, text=True, check=True).stdout.strip()
    return {"UV_CACHE_DIR": ask("cache", "dir"), "UV_PYTHON_INSTALL_DIR": ask("python", "dir")}


class Mac:
    """One Mac's MCP server, with its own settings and activity log."""

    def __init__(self, name: str, folder: Path, ollama: Backend, mlx: Backend, ds4: Backend,
                 picks: dict[str, str], media_models: dict[str, str] | None = None):
        self.name = name
        self.folder = folder
        self.ollama, self.mlx, self.ds4 = ollama, mlx, ds4
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        (folder / "profiles.json").write_text(json.dumps(
            {"active": "test", "profiles": {"test": {"tasks": picks}}}))
        # Real time limits would make these tests take minutes.
        launcher = folder / "launch.py"
        launcher.write_text(
            f"import runpy, socket, sys; sys.path.insert(0, {str(REPO)!r})\n"
            f"import lib.mac_to_mac as m; m.HEARTBEAT_S, m.SILENCE_LIMIT_S = {HEARTBEAT_S}, {SILENCE_LIMIT_S}\n"
            f"socket.gethostname = lambda: {name!r}\n"
            f"MEDIA_MODELS = {media_models or {}!r}\n{_MEDIA_STAND_INS}\n"
            f"runpy.run_path({str(REPO / 'mcp/local-models-server.py')!r}, run_name='__main__')\n")
        # `python -m mlx_video.generate` finds this one first.
        (folder / "mlx_video").mkdir()
        (folder / "mlx_video/__init__.py").touch()
        (folder / "mlx_video/generate.py").write_text(
            "import sys\ngiven = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
            "open(given['--output-path'], 'w').write('filmed:' + given['--prompt'])\n"
            "if given['--prompt'] == 'half':\n"
            "    open(given['--output-path'].replace('.png', '.temp.mp4'), 'w').close()\n"
            "    sys.exit('crashed while filming')\n")
        # The MLX server's settings list models it could download as well.
        here = folder / "models"
        for model, kind in (("small-chat", "qwen3_5"), ("whisper-small", "whisper")):
            (here / model).mkdir(parents=True)
            (here / model / "config.json").write_text(json.dumps({"model_type": kind}))
        settings = folder / ".config/mlx-server/config.yaml"
        settings.parent.mkdir(parents=True)
        settings.write_text(json.dumps({"models": [
            {"served_model_name": "glm-5.2", "model_path": "mlx-community/GLM-5.2-4bit"},
            {"served_model_name": "big-chat", "model_path": "mlx-community/not-downloaded"},
            {"served_model_name": "small-chat", "model_path": str(here / "small-chat")},
            {"served_model_name": "whisper-small", "model_path": str(here / "whisper-small")}]}))
        self._log = open(folder / "server.log", "w+")
        self._process = subprocess.Popen(
            ["uv", "run", "--no-project", "--python", "3.12", "--with-requirements",
             str(REPO / "mcp/local-models-server.py"), "python", str(launcher)], cwd=folder,
            env={**os.environ, "HOME": str(folder), **_uv_folders(),
                 "MCP_AUTH_TOKEN": TOKEN, "MCP_PORT": str(port), "HF_HUB_OFFLINE": "1",
                 "SP_CONFIG_DIR": str(folder), "SP_ACTIVITY_DB": str(folder / "activity.db"),
                 "OLLAMA_URL": ollama.url, "MLX_URL": mlx.url, "DS4_URL": ds4.url,
                 "LAYA_URL": "http://127.0.0.1:1"},
            stdout=self._log, stderr=self._log)

    def wait(self) -> None:
        deadline = time.time() + 300
        while True:
            with contextlib.suppress(OSError, urllib.error.URLError):
                urllib.request.urlopen(f"{self.url}/api/mcp-models", timeout=2)
                return
            assert self._process.poll() is None and time.time() < deadline, self.log()
            time.sleep(0.2)

    def server_pid(self) -> int:
        """uv runs the server as a child of the process we started."""
        port = self.url.rpartition(":")[2]
        return int(subprocess.check_output(
            ["lsof", "-nP", "-t", f"-iTCP@127.0.0.1:{port}", "-sTCP:LISTEN"], text=True).split()[0])

    def forwarded(self) -> int:
        """How many calls other Macs have sent here."""
        return (self.folder / "server.log").read_text().count("POST /forward")

    def log(self) -> str:
        return (self.folder / "server.log").read_text()[-3000:]

    def stop(self) -> None:
        self._process.terminate()
        self._process.wait(timeout=15)
        self._log.close()

    def route(self, **route: str) -> None:
        (self.folder / "mcp_route.json").write_text(json.dumps(route))

    def logged(self) -> list[dict]:
        with contextlib.closing(sqlite3.connect(self.folder / "activity.db")) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute("SELECT * FROM requests ORDER BY id")]

    def reset(self) -> None:
        (self.folder / "mcp_route.json").unlink(missing_ok=True)
        with contextlib.closing(sqlite3.connect(self.folder / "activity.db")) as db:
            db.execute("DELETE FROM requests")
            db.commit()
        for backend in (self.ollama, self.mlx, self.ds4):
            backend.reset()


def wait_for(condition, seconds: float = 5) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


class ToolCaller:
    """An MCP client, such as Claude Code, using one Mac's server."""

    def __init__(self, mac: Mac, **headers: str):
        self._url = f"{mac.url}/mcp"
        self._headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json",
                         "Accept": "application/json, text/event-stream", **headers}
        self._last_id = 1
        session, _ = self._post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"}}})
        self._headers["mcp-session-id"] = session
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _post(self, body: dict) -> tuple[str, str]:
        request = urllib.request.Request(self._url, json.dumps(body).encode(), self._headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.headers.get("mcp-session-id", ""), response.read().decode()

    def call(self, tool: str, **arguments) -> dict:
        self._last_id += 1
        _, reply = self._post({"jsonrpc": "2.0", "id": self._last_id, "method": "tools/call",
                               "params": {"name": tool, "arguments": arguments}})
        message = json.loads(next(line[6:] for line in reply.splitlines() if line.startswith("data: ")))
        return message.get("result") or message["error"]

    def text(self, tool: str, **arguments) -> str:
        """The reply of a call that worked, checked to say the same in both places."""
        result = self.call(tool, **arguments)
        assert not result.get("isError"), result
        text = result["content"][0]["text"]
        assert result["structuredContent"] == {"result": text}
        return text

    def error(self, tool: str, **arguments) -> str:
        result = self.call(tool, **arguments)
        assert result.get("isError"), result
        return result["content"][0]["text"]

    def cancel_last(self) -> None:
        self._post({"jsonrpc": "2.0", "method": "notifications/cancelled",
                    "params": {"requestId": self._last_id}})
