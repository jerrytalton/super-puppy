"""Running an MCP tool call on the desktop, with the caller's files.

The laptop's server sends the call and its input files to POST /forward. The
desktop saves them in a private folder that mirrors the caller's paths, runs
its own tool on them, and sends back the reply and the file the tool wrote.
Either way it's one JSON line, then the files' bytes.
"""

import asyncio
import contextlib
import json
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from starlette.requests import ClientDisconnect, Request

from lib.api_requests import ApiError
from lib.local_api import Caller, Reply, error_response
from lib.mac_to_mac import NotServed, ReplyLost, send_to_mac
from lib.tool_files import TOOL_INPUT_FILES, TOOL_OUTPUT_FILE

MAX_INPUT_BYTES = 1_000_000_000
_CHUNK_BYTES = 1 << 18

# In /tmp, which the tools may always read. The process id tells a running
# server's folders from the ones a killed server left.
_FOLDER_PREFIX = "sp-forwarded-"

# Where a caller's "/" is in a reply. Any call's folder, not only this one's:
# a background job's reply is collected by a later call.
_FOLDER_ROOT = re.compile(rf"(?:/private)?/tmp/{_FOLDER_PREFIX}\d+-\w+/(?:in|out)/")


class _Incoming:
    """Takes a line, then files of known sizes, from bytes as they arrive."""

    def __init__(self, chunks: AsyncIterator[bytes]):
        self._chunks = chunks
        self._waiting = b""

    async def line(self) -> bytes:
        parts = []
        while b"\n" not in self._waiting:
            parts.append(self._waiting)
            self._waiting = await anext(self._chunks)
        end, _, self._waiting = self._waiting.partition(b"\n")
        return b"".join([*parts, end])

    async def copy(self, size: int, to: BinaryIO) -> None:
        while size:
            if not self._waiting:
                self._waiting = await anext(self._chunks)
                continue
            data, self._waiting = self._waiting[:size], self._waiting[size:]
            to.write(data)
            size -= len(data)


async def _file_bytes(path: str, size: int) -> AsyncIterator[bytes]:
    with open(path, "rb") as file:
        while size:
            # On a thread: a file iCloud has offloaded is downloaded first.
            data = await asyncio.to_thread(file.read, min(size, _CHUNK_BYTES))
            if not data:
                raise OSError(f"{path} changed while it was being sent")
            size -= len(data)
            yield data


def input_paths(tool: str, arguments: dict[str, Any]) -> list[str]:
    argument, _ = TOOL_INPUT_FILES.get(tool, ("", ""))
    named = arguments.get(argument)
    return list(dict.fromkeys([named] if isinstance(named, str) else named or [])) if named else []


# ── The laptop's side ────────────────────────────────────────────────


async def call_on_desktop(url: str, headers: dict[str, str], tool: str,
                          arguments: dict[str, Any]) -> dict[str, Any]:
    """The desktop's reply to a tool call, as an MCP CallToolResult in JSON,
    with the file it wrote saved at the caller's path. Paths are absolute and
    already checked. Raises NotServed if the call never started there."""
    files = [(path, os.path.getsize(path)) for path in input_paths(tool, arguments)]
    total = sum(size for _, size in files)
    if total > MAX_INPUT_BYTES:
        raise NotServed(f"the files are over {MAX_INPUT_BYTES // 10**9} GB")
    head = json.dumps({"tool": tool, "arguments": arguments, "files": files}).encode() + b"\n"

    async def body() -> AsyncIterator[bytes]:
        yield head
        for path, size in files:
            async for data in _file_bytes(path, size):
                yield data

    async with send_to_mac(f"{url}/forward", body(), {
            **headers, "content-length": str(len(head) + total)}) as reply:
        if reply.status >= 400:
            error = json.loads(await reply.read())["error"]
            raise ApiError(reply.status, error["message"], error["code"])
        incoming = _Incoming(reply.chunks())
        answer = json.loads(await incoming.line())
        if answer["output"] is not None:
            # Through a link to the file it names, as the tool itself would.
            target = Path(arguments[TOOL_OUTPUT_FILE[tool][0]]).resolve()
            partial = target.with_name(f".{uuid.uuid4().hex}.part")
            try:
                with partial.open("xb") as file:
                    await incoming.copy(answer["output"], file)
                partial.replace(target)
            finally:
                partial.unlink(missing_ok=True)
    return answer["result"]


# ── The desktop's side ───────────────────────────────────────────────


@dataclass
class _Folder:
    """Holds one call's files, each at the caller's path under in/ or out/.
    Apart, so a tool editing a file in place can't report its input as output."""
    path: Path

    def place(self, side: str, caller_path: str) -> Path:
        if not os.path.isabs(caller_path) or os.path.normpath(caller_path) != caller_path:
            raise ApiError(400, f"Not a full path: {caller_path}")
        place = self.path / side / caller_path.lstrip("/")
        place.parent.mkdir(parents=True, exist_ok=True)
        return place


def remove_abandoned_folders() -> None:
    """Delete what servers that were killed left behind. Not what a running
    one is using: the tests start servers too."""
    for folder in Path("/tmp").glob(f"{_FOLDER_PREFIX}*"):
        with contextlib.suppress(ValueError, PermissionError):
            owner = int(folder.name.removeprefix(_FOLDER_PREFIX).partition("-")[0])
            try:
                os.kill(owner, 0)
            except ProcessLookupError:
                shutil.rmtree(folder, ignore_errors=True)


# (tool, arguments, calling Mac) -> the MCP CallToolResult, in JSON
RunTool = Callable[[str, dict[str, Any], str], Awaitable[str]]


class ForwardedCalls:
    """Serves POST /forward."""

    def __init__(self, run_tool: RunTool, machine: Callable[[Request], str]):
        self._run_tool = run_tool
        self._machine = machine

    async def handle(self, request: Request):
        # mkdtemp makes it readable by this user only.
        folder = _Folder(Path(tempfile.mkdtemp(prefix=f"{_FOLDER_PREFIX}{os.getpid()}-", dir="/tmp")))

        def clean_up() -> None:
            shutil.rmtree(folder.path, ignore_errors=True)

        try:
            tool, arguments, output = await self._receive(request, folder)
        except ApiError as error:
            clean_up()
            return error_response(error)
        except BaseException:
            clean_up()
            raise
        machine = self._machine(request)

        async def work(caller: Caller) -> None:
            result = _FOLDER_ROOT.sub("/", await self._run_tool(tool, arguments, machine))
            size = output.stat().st_size if output and output.is_file() else None
            head = b'{"output": %s, "result": %s}\n' % (json.dumps(size).encode(), result.encode())
            await caller.start(200, {}, len(head) + (size or 0))
            await caller.write(head)
            if output and size:
                async for data in _file_bytes(str(output), size):
                    await caller.write(data)

        return Reply(work, stream=False, to_mac=True, headers={}, clean_up=clean_up)

    async def _receive(self, request: Request, folder: _Folder) -> tuple[str, dict[str, Any], Path | None]:
        """The call, its arguments naming this Mac's copies of the files."""
        incoming = _Incoming(request.stream())
        try:
            head = json.loads(await incoming.line())
            tool, arguments = head["tool"], head["arguments"]
            # From this Mac's own table, never the request's word: a path whose
            # file wasn't sent would otherwise be read off this Mac's disk.
            if input_paths(tool, arguments) != [path for path, _ in head["files"]]:
                raise ApiError(400, "The call's files don't match the ones sent.")
            for path, size in head["files"]:
                with folder.place("in", path).open("xb") as file:
                    await incoming.copy(size, file)
        except (StopAsyncIteration, ClientDisconnect) as error:
            raise ApiError(400, "The call was cut off.") from error
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ApiError(400, f"Not a tool call: {error}") from error
        if tool in TOOL_INPUT_FILES:
            argument = TOOL_INPUT_FILES[tool][0]
            named = arguments.get(argument)
            if named:
                arguments[argument] = (str(folder.place("in", named)) if isinstance(named, str)
                                       else [str(folder.place("in", path)) for path in named])
        output = None
        if tool in TOOL_OUTPUT_FILE:
            argument = TOOL_OUTPUT_FILE[tool][0]
            if not isinstance(arguments.get(argument), str):
                raise ApiError(400, f"{tool} was sent without {argument}.")
            output = folder.place("out", arguments[argument])
            arguments[argument] = str(output)
        return tool, arguments, output
