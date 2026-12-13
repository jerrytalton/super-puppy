"""The local API on this Mac's real models, through the real OpenAI client.

tests/test_local_api.py covers the rules over stand-in backends. This proves
the real ones still behave as those stand-ins do, for whatever the active
profile picks. Release-gated, like test_tools_correctness.py.
"""

import contextlib
import json
import os
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from base64 import b64decode, b64encode
from pathlib import Path

import pytest

openai = pytest.importorskip("openai")

pytestmark = pytest.mark.correctness

REPO = Path(__file__).resolve().parent.parent
TOKEN = "local-api-live-token"
SUM = [{"role": "user", "content": "What is 17*3? Reply with the number only."}]


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=3)
    except OSError:
        pytest.skip("Ollama isn't running")
    folder = tmp_path_factory.mktemp("live-api")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with open(folder / "server.log", "w") as log:
        process = subprocess.Popen(
            ["uv", "run", "--python", "3.12", "mcp/local-models-server.py"], cwd=REPO,
            env={**os.environ, "MCP_AUTH_TOKEN": TOKEN, "MCP_PORT": str(port),
                 "SP_ACTIVITY_DB": str(folder / "activity.db")}, stdout=log, stderr=log)
    try:
        deadline = time.time() + 300
        while True:
            with contextlib.suppress(OSError, urllib.error.URLError):
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/mcp-models", timeout=2)
                break
            assert process.poll() is None and time.time() < deadline, (
                (folder / "server.log").read_text()[-2000:])
            time.sleep(0.2)
        yield openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key=TOKEN, timeout=600)
    finally:
        process.terminate()
        process.wait(timeout=15)


def _needs(api, job: str) -> str:
    models = {m.id: m.root for m in api.models.list()}
    if job not in models:
        pytest.skip(f"this Mac's pick for '{job}' isn't available")
    return models[job]


def _red_square() -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\0" + b"\xff\0\0" * 64 for _ in range(64))
    return "data:image/png;base64," + b64encode(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")).decode()


@pytest.mark.parametrize("job", ["code", "general", "reasoning", "long_context", "unfiltered"])
def test_chat_gives_only_the_answer(api, job):
    model = _needs(api, job)
    try:
        reply = api.chat.completions.create(model=job, messages=SUM, max_tokens=4000)
    except openai.InternalServerError as error:
        if error.code == "backend_unreachable":
            pytest.skip(str(error))
        raise
    assert (reply.choices[0].message.content.strip(), reply.model) == ("51", model)
    streamed = "".join(chunk.choices[0].delta.content or "" for chunk in api.chat.completions.create(
        model=job, messages=SUM, max_tokens=4000, stream=True) if chunk.choices)
    assert streamed.strip() == "51"


def test_stop_and_json_and_tools_on_the_code_pick(api):
    _needs(api, "code")
    count = api.chat.completions.create(model="code", stop=["5"], messages=[
        {"role": "user", "content": "Count from 1 to 10, comma separated, nothing else."}])
    assert "4" in count.choices[0].message.content and "5" not in count.choices[0].message.content
    person = api.chat.completions.create(
        model="code", messages=[{"role": "user", "content": "Extract: Ana is 31."}],
        response_format={"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": {
            "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"], "additionalProperties": False}}})
    assert json.loads(person.choices[0].message.content) == {"name": "Ana", "age": 31}
    weather = api.chat.completions.create(
        model="code", messages=[{"role": "user", "content": "What's the weather in Paris?"}],
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])
    call, = weather.choices[0].message.tool_calls
    assert (call.function.name, json.loads(call.function.arguments)) == ("get_weather", {"city": "Paris"})


def test_vision_sees_the_image(api):
    _needs(api, "vision")
    reply = api.chat.completions.create(model="vision", messages=[{"role": "user", "content": [
        {"type": "text", "text": "What color is this? One word."},
        {"type": "image_url", "image_url": {"url": _red_square()}}]}])
    assert "red" in reply.choices[0].message.content.lower()


def test_speech_can_be_heard(api):
    _needs(api, "tts")
    _needs(api, "transcription")
    sound = api.audio.speech.create(model="tts", voice="nova", input="The library closes at nine tonight.")
    heard = api.audio.transcriptions.create(model="transcription", file=("a.mp3", sound.content), language="en")
    assert "library closes at" in heard.text


def test_an_image_is_drawn_and_edited(api):
    _needs(api, "image_gen")
    _needs(api, "image_edit")
    drawn = b64decode(api.images.generate(prompt="a yellow bicycle leaning on a wall").data[0].b64_json)
    edited = api.images.edit(image=("a.png", drawn), prompt="make the bicycle blue").data[0].b64_json
    _needs(api, "vision")
    reply = api.chat.completions.create(model="vision", messages=[{"role": "user", "content": [
        {"type": "text", "text": "What color is the bicycle? One word."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{edited}"}}]}])
    assert "blue" in reply.choices[0].message.content.lower()


def test_embeddings_put_like_with_like(api):
    _needs(api, "embedding")
    cat, kitten, tax = (item.embedding for item in api.embeddings.create(
        model="embedding", input=["a cat", "a kitten", "corporate tax law"]).data)

    def closeness(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))
    assert closeness(cat, kitten) > closeness(cat, tax)
    with pytest.raises(openai.BadRequestError) as error:
        api.embeddings.create(model="embedding", input="word " * 200_000)
    assert error.value.code == "context_length_exceeded"
