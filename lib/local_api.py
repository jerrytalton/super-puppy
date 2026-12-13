"""The local API: one OpenAI-style address for software on every Mac.

http://127.0.0.1:8100/v1 works the same in Remote and Local. In Remote the
request runs on the desktop, or here when the desktop can't take it. Design:
docs/superpowers/specs/2026-12-12-local-api-design.md
"""

import asyncio
import contextlib
import json
import logging
import shutil
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import anyio
import httpx
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from lib.api_media import MEDIA, Upload, media_reply, prepare_media
from lib.api_requests import (
    JOBS,
    ApiError,
    Chat,
    ChatReply,
    Target,
    embeddings_reply,
    find_model,
    length_check,
    most_tokens,
    prepare_chat,
    prepare_embeddings,
)
from lib.mac_to_mac import (
    FORWARDED_HEADER,
    HEARTBEAT_S,
    STREAM_END,
    LostWhileWorking,
    NotServed,
    RemoteReply,
    ReplyLost,
    reply_head,
    send_to_mac,
)
from lib.private_folders import new_private_folder

# Reading a long prompt takes minutes, and requests queue behind each other.
BACKEND_SILENCE_LIMIT_S = 1800

# Below Ollama's smallest context, so no length check is needed.
_ALWAYS_FITS_TOKENS = 4096

# The desktop turned the request down before doing any work on it.
_COULD_NOT_START = ("model_unavailable", "backend_unreachable")

# Minutes of work, for an image. Not repeated without being asked.
_SLOW_WORK = {media.path for media in MEDIA.values()}

_SERVED_BY = "x-sp-served-by"
_FALLBACK_REASON = "x-sp-fallback-reason"
_MODEL = "x-sp-model"


class _DesktopError(ApiError):
    """An error the desktop made, with the headers it came with."""

    def __init__(self, status: int, message: str, code: str | None, headers: dict[str, str]):
        super().__init__(status, message, code)
        self.headers = headers


class RequestRecord(Protocol):
    input_tokens: int
    output_tokens: int


# (backend, description, machine, app) -> the activity-log entry for a request
Track = Callable[[str, str, str, str], AbstractContextManager[RequestRecord]]


class MediaTools(Protocol):
    """The server's image and audio tools."""

    def find(self, job: str, requested: object, language: object) -> Target:
        """The model for a job, or the one an exact name means."""

    def names(self) -> list[str]: ...

    async def run(self, tool: str, arguments: dict[str, Any], machine: str, app: str) -> str:
        """What the tool says when it worked. Otherwise raises ApiError."""


# (request, route, why it isn't on the desktop) -> the model to use here
Find = Callable[[dict[str, Any], "MacRoute", str], Target]


@dataclass(frozen=True)
class MacRoute:
    """Where the menu bar says requests should run."""
    state: str = "local"  # remote, fallback (wants the desktop, can't), or local
    reason: str = ""
    desktop_name: str = ""
    desktop_url: str = ""
    embedding: str = ""   # the desktop's embedding model

    @property
    def why_not_desktop(self) -> str:
        """Why this Mac does the work when the user chose Remote, or ""."""
        return self.reason if self.state == "fallback" else ""


def read_route(path: Path) -> MacRoute:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return MacRoute()
    return MacRoute(**{key: str(saved.get(key) or "") for key in MacRoute.__dataclass_fields__})


def _error_headers() -> dict[str, str]:
    # OpenAI's clients otherwise send a failed request twice more, each time
    # queueing behind work the backend may still be doing.
    return {"content-type": "application/json", "x-should-retry": "false"}


def error_response(error: ApiError) -> JSONResponse:
    return JSONResponse(error.body(), error.status, headers={"x-should-retry": "false"})


class Caller:
    """The app's side of a reply, kept alive while a model is slow to start."""

    def __init__(self, send: Callable[[dict], Awaitable[None]], stream: bool):
        self._send = send
        self._stream = stream
        self._lock = asyncio.Lock()
        self._started = False

    async def _write(self, data: bytes, more: bool = True) -> None:
        await self._send({"type": "http.response.body", "body": data, "more_body": more})

    async def open(self) -> None:
        pass

    async def _start(self, status: int, headers: dict[str, str], length: int | None) -> None:
        if length is not None:
            headers = {**headers, "content-length": str(length)}
        await self._send({"type": "http.response.start", "status": status,
                          "headers": [(k.encode(), v.encode("ascii", "replace")) for k, v in headers.items()]})

    async def heartbeat(self) -> None:
        if not self._stream:
            return
        async with self._lock:
            if not self._started:
                self._started = True
                await self._start(200, {"content-type": "text/event-stream"}, None)
            await self._write(b": still working\n\n")

    async def start(self, status: int, headers: dict[str, str], length: int | None) -> None:
        async with self._lock:
            # A heartbeat already sent the app its status and headers.
            if not self._started:
                self._started = True
                await self._start(status, headers, length)

    async def write(self, data: bytes) -> None:
        async with self._lock:
            await self._write(data)

    async def finish(self) -> None:
        async with self._lock:
            await self._write(b"", more=False)

    async def fail(self, error: ApiError, headers: dict[str, str]) -> None:
        body = json.dumps(error.body()).encode()
        if not self._started:
            await self.start(error.status, {**_error_headers(), **headers}, len(body))
            await self.write(body)
        else:
            # A stream that merely stops looks complete to OpenAI's clients.
            await self.write(b"data: " + body + b"\n\n" + STREAM_END)
        await self.finish()


class _OtherMac(Caller):
    """A reply to another Mac, in the form lib/mac_to_mac.py reads."""

    async def open(self) -> None:
        await self._send({"type": "http.response.start", "status": 200,
                          "headers": [(b"content-type", b"application/octet-stream")]})
        await self._write(b"\n")

    async def _start(self, status: int, headers: dict[str, str], length: int | None) -> None:
        await self._write(reply_head(status, headers, length))

    async def heartbeat(self) -> None:
        async with self._lock:
            if not self._started:
                await self._write(b"\n")
            elif self._stream:
                await self._write(b": still working\n\n")


async def _caller_left(receive: Callable[[], Awaitable[dict]]) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


class Reply:
    """Owns the work behind a reply, so a caller that leaves ends it. A
    StreamingResponse over a generator misses some of those. `clean_up` runs
    once the work has really stopped, however it ended."""

    def __init__(self, work: Callable[[Caller], Awaitable[None]], stream: bool, to_mac: bool,
                 headers: dict[str, str], clean_up: Callable[[], None] = lambda: None):
        self._work = work
        self._stream = stream
        self._to_mac = to_mac
        self._headers = headers
        self._clean_up = clean_up

    async def _run(self, caller: Caller) -> None:
        try:
            await self._work(caller)
            await caller.finish()
        except ApiError as error:
            logging.warning("api: %d %s", error.status, error)
            await caller.fail(error, error.headers if isinstance(error, _DesktopError) else self._headers)
        except Exception as error:
            logging.exception("api: request failed")
            await caller.fail(ApiError(500, f"{type(error).__name__}: {error}", "internal_error"),
                              self._headers)

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        try:
            await self._serve(receive, send)
        finally:
            self._clean_up()

    async def _serve(self, receive: Callable, send: Callable) -> None:
        caller = (_OtherMac if self._to_mac else Caller)(send, self._stream)
        await caller.open()
        work = asyncio.create_task(self._run(caller))
        left = asyncio.create_task(_caller_left(receive))
        try:
            while not (await asyncio.wait({work, left}, timeout=HEARTBEAT_S,
                                          return_when=asyncio.FIRST_COMPLETED))[0]:
                await caller.heartbeat()
        finally:
            work.cancel()
            left.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.wait({work, left})
        if work.cancelled():
            # Nobody is reading, but the middleware logs a crash when a
            # request ends without any response.
            await caller.start(499, {}, 0)
            await caller.finish()
        else:
            work.result()


async def _form(request: Request) -> dict[str, Any]:
    """A multipart form's fields. `image[]` is how clients name a list."""
    try:
        form = await request.form()
    except HTTPException as error:
        raise ApiError(400, f"The form can't be read: {error.detail}") from error
    body: dict[str, Any] = {}
    for name in form:
        values = [Upload(value.filename or "", await value.read()) if isinstance(value, UploadFile) else value
                  for value in form.getlist(name)]
        body[name.removesuffix("[]")] = values[0] if len(values) == 1 else values
    return body


async def _read_body(request: Request, raw: bytes) -> dict[str, Any]:
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        return await _form(request)
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise ApiError(400, "The request body must be a JSON object.")
    if b"\\u" in raw:
        # JavaScript that cuts a text in the middle of an emoji sends half
        # of one, which can't be passed on. It becomes a question mark.
        body = json.loads(json.dumps(body, ensure_ascii=False).encode("utf-8", "replace"))
    return body


async def _events(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """The chunks of a backend's stream. Split on newlines only: httpx's
    aiter_lines also splits on characters that are legal inside JSON text."""
    waiting = b""
    async for data in response.aiter_bytes():
        *lines, waiting = (waiting + data).split(b"\n")
        for line in lines:
            if line.startswith(b"data:"):
                event = line[5:].strip()
                if event == b"[DONE]":
                    return
                # ds4 can leave control characters unescaped.
                yield json.loads(event, strict=False)


def _backend_error(target: Target, status: int, text: str) -> ApiError:
    try:
        error = json.loads(text, strict=False).get("error")
        message = str(error.get("message") if isinstance(error, dict) else error)
    except (ValueError, AttributeError):
        message = text[:500]
    if "context size" in message or "context length" in message:
        return ApiError(400, f"This is too long for {target.name}: {message}", "context_length_exceeded")
    if status == 404:
        return ApiError(503, f"{target.name} isn't available: {message}", "model_unavailable")
    return ApiError(400 if status < 500 else 502, f"{target.name}: {message}", "backend_error")


class LocalApi:
    def __init__(self, *, models: Callable[[], dict[str, dict]], picks: Callable[[], dict[str, str]],
                 track: Track, track_forwarded: Callable[[str], AbstractContextManager[object]],
                 backends: dict[str, str], token: str, route_file: Path, machine: str,
                 valid_name: Callable[[str], str], media: MediaTools):
        self._models = models
        self._picks = picks
        self._track = track
        self._track_forwarded = track_forwarded
        self._backends = backends
        self._token = token
        self._route_file = route_file
        self._machine = machine
        self._valid_name = valid_name
        self._media = media

    def routes(self) -> list[Route]:
        return [Route("/v1/chat/completions", self._chat, methods=["POST"]),
                Route("/v1/embeddings", self._embeddings, methods=["POST"]),
                Route("/v1/models", self._list_models, methods=["GET"]),
                *(Route(media.path, self._media_endpoint(job), methods=["POST"]) for job, media in MEDIA.items()),
                Route("/v1/{path:path}", self._not_served,
                      methods=["GET", "POST", "DELETE", "PUT", "PATCH"])]

    async def _not_served(self, request: Request) -> JSONResponse:
        return error_response(ApiError(
            404, f"{request.method} {request.url.path} isn't available. Super Puppy serves GET /v1/models, and "
                 f"POST {', '.join(('/v1/chat/completions', '/v1/embeddings', *(m.path for m in MEDIA.values())))}.",
            "not_found"))

    def _route_for(self, request: Request) -> MacRoute:
        return MacRoute() if FORWARDED_HEADER in request.headers else read_route(self._route_file)

    # ── Choosing where a request runs ────────────────────────────────

    async def _chat(self, request: Request):
        return await self._serve(request, self._chat_here, self._find_llm)

    async def _embeddings(self, request: Request):
        return await self._serve(request, self._embeddings_here, self._find_llm)

    def _media_endpoint(self, job: str) -> Callable[[Request], Awaitable[Any]]:
        def find(body: dict[str, Any], _route: MacRoute, _reason: str) -> Target:
            return self._media.find(job, body.get("model") or job, body.get("language"))

        async def endpoint(request: Request):
            return await self._serve(request, self._media_here, find)
        return endpoint

    def _find_llm(self, body: dict[str, Any], route: MacRoute, reason: str) -> Target:
        if reason and body.get("model") == "embedding":
            # Vectors from two models can't be compared, and an app that
            # stores them would mix them in one index.
            return find_model(route.embedding or "embedding", self._models(), {})
        return find_model(body.get("model"), self._models(), self._picks())

    async def _serve(self, request: Request, run_here: Callable[..., Awaitable[None]], find: Find):
        raw = await request.body()
        try:
            body = await _read_body(request, raw)
        except ApiError as error:
            return error_response(error)
        who = (self._valid_name(request.headers.get("x-sp-client", "")) or self._machine,
               self._valid_name(request.headers.get("x-sp-app", "")))
        route = self._route_for(request)
        path = request.url.path
        content_type = request.headers.get("content-type", "application/json")

        async def here(caller: Caller, reason: str = "") -> None:
            target = self._target_here(find, body, route, reason)
            headers = {_SERVED_BY: self._machine}
            if reason:
                logging.warning("api: ran %s here: %s", target.name, reason)
                headers[_FALLBACK_REASON] = reason
            await run_here(caller, body, target, who, headers)

        async def work(caller: Caller) -> None:
            if route.state != "remote":
                await here(caller, route.why_not_desktop)
                return
            reason = await self._run_on_desktop(caller, route, path, (content_type, raw), body, who, find)
            if reason:
                await here(caller, reason)

        return Reply(work, body.get("stream") is True and path.endswith("/completions"),
                     FORWARDED_HEADER in request.headers, {_SERVED_BY: self._machine})

    def _target_here(self, find: Find, body: dict[str, Any], route: MacRoute, reason: str) -> Target:
        try:
            return find(body, route, reason)
        except ApiError as error:
            if not reason or error.status == 400:
                raise
            requested = body.get("model") or "the model it needs"
            wanted = route.embedding or "its embedding model" if requested == "embedding" else requested
            raise ApiError(503, f"{reason}, and {wanted} isn't available on this Mac.",
                           "model_unavailable") from error

    async def _run_on_desktop(self, caller: Caller, route: MacRoute, path: str, sent: tuple[str, bytes],
                              body: dict[str, Any], who: tuple[str, str], find: Find) -> str:
        """Returns why the request should run on this Mac instead, or ""."""
        machine, app = who
        content_type, raw = sent
        headers = {"authorization": f"Bearer {self._token}", "x-sp-client": machine, "content-type": content_type}
        if app:
            headers["x-sp-app"] = app
        with self._track_forwarded(f"{path}:{body.get('model')}"):
            try:
                async with send_to_mac(route.desktop_url + path, raw, headers) as reply:
                    there = {**reply.headers, _SERVED_BY: route.desktop_name}
                    if reply.status >= 400:
                        return await self._desktop_refusal(route, body, reply, there, find)
                    if reply.headers.get("content-type", "").startswith("text/event-stream"):
                        await caller.start(reply.status, there, None)
                        # Only whole events: what arrives can end inside one,
                        # and a heartbeat or an error must not land there.
                        waiting = b""
                        async for chunk in reply.chunks():
                            events, end, waiting = (waiting + chunk).rpartition(b"\n\n")
                            if end:
                                await caller.write(events + end)
                    else:
                        whole = await reply.read()
                        await caller.start(reply.status, there, len(whole))
                        await caller.write(whole)
                    return ""
            except LostWhileWorking as error:
                if path in _SLOW_WORK:
                    raise ApiError(502, f"The connection to {route.desktop_name} broke off while it was working "
                                        f"({error}). It may have finished there, so this wasn't run again.",
                                   "connection_lost") from error
                return f"the connection to {route.desktop_name} broke off ({error})"
            except NotServed as error:
                return f"{route.desktop_name} couldn't take it ({error})"
            except ReplyLost as error:
                raise ApiError(502, f"The connection to {route.desktop_name} broke off during the "
                                    f"reply ({error}).", "connection_lost") from error

    async def _desktop_refusal(self, route: MacRoute, body: dict[str, Any], reply: RemoteReply,
                               headers: dict[str, str], find: Find) -> str:
        error = json.loads(await reply.read())["error"]
        if error["code"] in _COULD_NOT_START:
            return f"{route.desktop_name} couldn't take it: {error['message']}"
        if error["code"] == "model_not_found":
            try:
                find(body, route, "")
                return f"{route.desktop_name} doesn't have {body.get('model')}"
            except ApiError:
                pass
        raise _DesktopError(reply.status, error["message"], error["code"], headers)

    # ── Running it on this Mac ───────────────────────────────────────

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=httpx.Timeout(BACKEND_SILENCE_LIMIT_S, connect=10))

    async def _ask(self, client: httpx.AsyncClient, target: Target, path: str,
                   body: dict[str, Any]) -> dict[str, Any]:
        response = await client.post(self._backends[target.backend] + path, json=body)
        if response.status_code != 200:
            raise _backend_error(target, response.status_code, response.text)
        return json.loads(response.text, strict=False)

    async def _refuse_if_too_long(self, client: httpx.AsyncClient, chat: Chat) -> None:
        check = length_check(chat)
        most = most_tokens(check)
        if most <= _ALWAYS_FITS_TOKENS:
            return
        loaded = (await client.get(f"{self._backends['ollama']}/api/ps")).json().get("models") or []
        room = next((m.get("context_length") or 0 for m in loaded if m.get("name") == chat.target.name), 0)
        if most > room:
            await self._ask(client, chat.target, "/api/chat", check)

    async def _chat_here(self, caller: Caller, body: dict[str, Any], target: Target,
                         who: tuple[str, str], headers: dict[str, str]) -> None:
        chat = prepare_chat(body, target)
        reply = ChatReply(chat)
        with self._track(target.backend, f"api-chat:{target.name}", *who) as record:
            try:
                async with self._client() as client:
                    if target.backend == "ollama":
                        await self._refuse_if_too_long(client, chat)
                    if chat.stream:
                        await self._stream_chat(client, caller, chat, reply, headers)
                    else:
                        answer = reply.whole(await self._ask(client, target, "/v1/chat/completions", chat.body))
                        await _send_json(caller, answer, headers)
            except httpx.HTTPError as error:
                raise _unreachable(target, error) from error
            finally:
                record.input_tokens = reply.usage.get("prompt_tokens") or 0
                record.output_tokens = reply.usage.get("completion_tokens") or 0

    async def _stream_chat(self, client: httpx.AsyncClient, caller: Caller, chat: Chat,
                           reply: ChatReply, headers: dict[str, str]) -> None:
        async def send(chunk: dict[str, Any]) -> None:
            await caller.start(200, {"content-type": "text/event-stream", **headers}, None)
            await caller.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")

        url = self._backends[chat.target.backend] + "/v1/chat/completions"
        async with client.stream("POST", url, json=chat.body) as response:
            if response.status_code != 200:
                raise _backend_error(chat.target, response.status_code, (await response.aread()).decode())
            async for event in _events(response):
                chunk = reply.chunk(event)
                if chunk:
                    await send(chunk)
                if reply.stopped:
                    break
        for chunk in reply.end():
            await send(chunk)
        await caller.write(STREAM_END)

    async def _embeddings_here(self, caller: Caller, body: dict[str, Any], target: Target,
                               who: tuple[str, str], headers: dict[str, str]) -> None:
        wanted = prepare_embeddings(body, target)
        with self._track(target.backend, f"api-embeddings:{target.name}", *who) as record:
            try:
                async with self._client() as client:
                    reply = embeddings_reply(body, target, await self._ask(client, target, "/api/embed", wanted))
            except httpx.HTTPError as error:
                raise _unreachable(target, error) from error
            record.input_tokens = reply["usage"]["prompt_tokens"]
        await _send_json(caller, reply, headers)

    async def _media_here(self, caller: Caller, body: dict[str, Any], target: Target,
                          who: tuple[str, str], headers: dict[str, str]) -> None:
        job = str(target.job)
        call = await asyncio.to_thread(prepare_media, job, body)
        folder = new_private_folder()
        try:
            arguments = {**call.arguments, "model": target.name}
            if call.given:
                argument, name, data = call.given
                (folder / name).write_bytes(data)
                arguments[argument] = str(folder / name)
            if call.result:
                arguments["output_path"] = str(folder / call.result)
            text = await self._media.run(MEDIA[job].tool, arguments, *who)
            result = (folder / call.result).read_bytes() if call.result else b""
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        content_type, reply = media_reply(job, body, target, text, result)
        await caller.start(200, {"content-type": content_type, **headers, _MODEL: target.name}, len(reply))
        await caller.write(reply)

    # ── Listing models ───────────────────────────────────────────────

    def _models_here(self) -> list[dict[str, Any]]:
        table, picks = self._models(), self._picks()
        roots: dict[str, str] = {}
        for name in (*JOBS, *sorted(table)):
            with contextlib.suppress(ApiError):
                target = find_model(name, table, picks)
                if target.job or target.name == name:
                    roots[name] = target.name
        for job in MEDIA:
            with contextlib.suppress(ApiError):
                # With a language, transcription uses the profile's pick.
                roots[job] = self._media.find(job, job, "en").name
        roots |= {name: name for name in self._media.names()}
        return [{"id": name, "object": "model", "created": 0, "owned_by": self._machine, "root": root}
                for name, root in roots.items()]

    async def _list_models(self, request: Request) -> JSONResponse:
        route = self._route_for(request)
        entries = self._models_here()
        if route.state == "remote":
            try:
                async with httpx.AsyncClient(timeout=10) as client:
                    response = await client.get(f"{route.desktop_url}/v1/models", headers={
                        "authorization": f"Bearer {self._token}", FORWARDED_HEADER: "1"})
                    response.raise_for_status()
                there = [{**entry, "owned_by": route.desktop_name} for entry in response.json()["data"]]
                listed = {entry["id"] for entry in there}
                entries = there + [entry for entry in entries if entry["id"] not in listed]
            except httpx.HTTPError as error:
                logging.warning("api: listing only this Mac's models: %s didn't answer (%s)",
                                route.desktop_name, type(error).__name__)
        return JSONResponse({"object": "list", "data": entries})


def _unreachable(target: Target, error: httpx.HTTPError) -> ApiError:
    if isinstance(error, httpx.ConnectError | httpx.ConnectTimeout):
        return ApiError(503, f"{target.backend} isn't running, so {target.name} can't answer.",
                        "backend_unreachable")
    return ApiError(502, f"{target.backend} broke off while {target.name} was answering "
                         f"({type(error).__name__}).", "backend_error")


async def _send_json(caller: Caller, reply: dict[str, Any], headers: dict[str, str]) -> None:
    body = json.dumps(reply).encode()
    await caller.start(200, {"content-type": "application/json", **headers}, len(body))
    await caller.write(body)
