"""Sending a request to another of the user's Macs and reading its reply.

A model can take minutes to produce its first token, so silence can't mean
failure. The other Mac answers 200 at once, then a blank line every 15s, then
one line with the real status and headers, then the body. Going quiet for 45s
means the connection or the Mac is gone.
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx

HEARTBEAT_S = 15
SILENCE_LIMIT_S = 45
CONNECT_LIMIT_S = 5

# Marks a request from another Mac, so it's answered in this form and never
# sent on again.
FORWARDED_HEADER = "x-sp-forwarded"

STREAM_END = b"data: [DONE]\n\n"


class NotServed(Exception):
    """The other Mac never began its reply."""


class LostWhileWorking(NotServed):
    """It took the request and then went away without a reply, so it may have
    done the work."""


class ReplyLost(Exception):
    """The reply began and then broke off."""


def reply_head(status: int, headers: dict[str, str], length: int | None) -> bytes:
    """The line before the body. `length` is None for a stream, which ends
    with STREAM_END instead."""
    return json.dumps({"status": status, "headers": headers, "length": length}).encode() + b"\n"


@dataclass
class RemoteReply:
    status: int
    headers: dict[str, str]
    _length: int | None
    _first: bytes
    _rest: AsyncIterator[bytes]

    async def chunks(self) -> AsyncIterator[bytes]:
        received, ending = 0, b""
        try:
            chunk = self._first
            while True:
                if chunk:
                    received += len(chunk)
                    ending = (ending + chunk)[-len(STREAM_END):]
                    yield chunk
                try:
                    chunk = await anext(self._rest)
                except StopAsyncIteration:
                    break
        except httpx.HTTPError as error:
            raise ReplyLost(type(error).__name__) from error
        # A proxy can end a cut-off reply as if it were whole.
        if ending != STREAM_END if self._length is None else received != self._length:
            raise ReplyLost("it ended early")

    async def read(self) -> bytes:
        return b"".join([chunk async for chunk in self.chunks()])


async def _read_head(response: httpx.Response) -> RemoteReply:
    rest = response.aiter_raw()
    waiting = b""
    async for chunk in rest:
        waiting = (waiting + chunk).lstrip(b"\n")
        line, newline, first = waiting.partition(b"\n")
        if newline:
            head = json.loads(line)
            return RemoteReply(head["status"], head["headers"], head["length"], first, rest)
    raise LostWhileWorking("it closed the connection")


@asynccontextmanager
async def send_to_mac(url: str, body: bytes | AsyncIterator[bytes], headers: dict[str, str]) -> AsyncIterator[RemoteReply]:
    """Raises NotServed unless the other Mac begins a reply."""
    limits = httpx.Timeout(SILENCE_LIMIT_S, connect=CONNECT_LIMIT_S)
    async with httpx.AsyncClient(timeout=limits) as client:
        request = client.build_request("POST", url, content=body, headers={
            "content-type": "application/json", **headers, FORWARDED_HEADER: "1",
            "accept-encoding": "identity"})
        try:
            response = await client.send(request, stream=True)
        except httpx.HTTPError as error:
            raise NotServed(type(error).__name__) from error
        try:
            if response.status_code != 200:
                raise NotServed(f"it answered HTTP {response.status_code}")
            try:
                reply = await _read_head(response)
            except httpx.HTTPError as error:
                raise LostWhileWorking(type(error).__name__) from error
            yield reply
        finally:
            await response.aclose()
