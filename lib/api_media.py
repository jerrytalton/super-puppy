"""Images and audio in the local API: what each route accepts, and the MCP
tool that does the work. As with chat, an option that wouldn't be honored is
refused, because an app can't tell that it was ignored."""

import json
import shutil
import time
from base64 import b64encode
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

from lib.api_requests import ApiError, Target
from lib.tool_files import AUDIO_EXTS


@dataclass(frozen=True)
class Upload:
    name: str
    data: bytes = field(repr=False)


@dataclass(frozen=True)
class MediaRoute:
    path: str
    tool: str
    # option -> the values that can be honored, or None for any
    options: dict[str, tuple[str, ...] | None]


_ANY_ROUTE = {"model": None, "user": None, "safety_identifier": None, "stream": ("false",)}
_IMAGES = {
    **_ANY_ROUTE, "prompt": None, "n": ("1",), "quality": ("auto",), "background": ("auto", "opaque"),
    "moderation": ("auto", "low"), "output_format": ("png",), "response_format": ("b64_json",),
    "expand_prompt": ("true", "false"),
}
SPEECH_TYPES = {"mp3": "audio/mpeg", "wav": "audio/wav", "flac": "audio/flac", "opus": "audio/ogg"}

MEDIA = {
    "image_gen": MediaRoute("/v1/images/generations", "local_image",
                            {**_IMAGES, "size": ("auto", "1024x1024")}),
    # An edit keeps the shape of the image it's given.
    "image_edit": MediaRoute("/v1/images/edits", "local_image_edit",
                             {**_IMAGES, "image": None, "size": ("auto",)}),
    "tts": MediaRoute("/v1/audio/speech", "local_speak", {
        **_ANY_ROUTE, "input": None, "voice": None, "response_format": tuple(SPEECH_TYPES),
        "speed": ("1", "1.0"), "stream_format": ("audio",)}),
    "transcription": MediaRoute("/v1/audio/transcriptions", "local_transcribe", {
        **_ANY_ROUTE, "file": None, "language": None, "response_format": ("json", "text"),
        "temperature": ("0", "0.0"), "chunking_strategy": ("auto",)}),
}

# Apps made for OpenAI often offer only these. Every model we ship has the
# casual voices.
_OPENAI_VOICES = {
    **dict.fromkeys(("alloy", "coral", "marin", "nova", "sage", "shimmer"), "casual_female"),
    **dict.fromkeys(("ash", "ballad", "cedar", "echo", "fable", "onyx", "verse"), "casual_male"),
}


@dataclass(frozen=True)
class MediaCall:
    """A request, as a call to an MCP tool."""
    arguments: dict[str, Any]
    given: tuple[str, str, bytes] | None = None  # argument, file name, contents
    result: str = ""                             # the name of the file it writes


def _plain(value: object) -> str:
    """As a form would send it."""
    return str(value).lower() if isinstance(value, bool) else str(value)


def _check_options(route: MediaRoute, body: dict[str, Any]) -> None:
    for option, value in body.items():
        if value is None or value == "":
            continue
        if option not in route.options:
            raise ApiError(400, f"{option} isn't supported by {route.path}. Leave it out.")
        allowed = route.options[option]
        if allowed and _plain(value) not in allowed:
            raise ApiError(400, f"{option} must be {' or '.join(allowed)}, not {value}.")


def _text(body: dict[str, Any], name: str) -> str:
    value = body.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, f"{name} must be text.")
    return value


def _upload(body: dict[str, Any], name: str) -> Upload:
    upload = body.get(name)
    if not isinstance(upload, Upload):
        raise ApiError(400, f"Send one file as '{name}', in a multipart form.")
    return upload


def _check_image(upload: Upload) -> None:
    from PIL import Image
    try:
        with Image.open(BytesIO(upload.data)) as image:
            image.load()
    except (OSError, Image.DecompressionBombError) as error:
        raise ApiError(400, f"{upload.name} can't be read as an image ({type(error).__name__}).") from error


def prepare_media(job: str, body: dict[str, Any]) -> MediaCall:
    _check_options(MEDIA[job], body)
    if job == "transcription":
        audio = _upload(body, "file")
        kind = Path(audio.name).suffix.lower()
        if kind not in AUDIO_EXTS:
            raise ApiError(400, f"The file's name must end in its type ({', '.join(sorted(AUDIO_EXTS))}), "
                                f"and this one is '{audio.name}'.")
        return MediaCall({"language": body.get("language") or None}, ("audio_path", f"audio{kind}", audio.data))
    if job == "tts":
        kind = body.get("response_format") or "mp3"
        if kind != "wav" and shutil.which("ffmpeg") is None:
            raise ApiError(503, f"Making {kind} needs ffmpeg on the Mac that runs this: brew install "
                                "ffmpeg. Or ask for response_format wav.", "model_unavailable")
        voice = body.get("voice") or "casual_male"
        if not isinstance(voice, str):
            raise ApiError(400, "voice must be a name.")
        return MediaCall({"text": _text(body, "input"), "voice": _OPENAI_VOICES.get(voice, voice)},
                         result=f"speech.{kind}")
    arguments = {"prompt": _text(body, "prompt"),
                 "expand_prompt": _plain(body.get("expand_prompt")) != "false"}
    if job == "image_gen":
        return MediaCall(arguments, result="image.png")
    image = _upload(body, "image")
    _check_image(image)
    # Any name will do: the image's type is read from its contents.
    return MediaCall(arguments, ("image_path", "source.png", image.data), "image.png")


def media_reply(job: str, body: dict[str, Any], target: Target, text: str, result: bytes) -> tuple[str, bytes]:
    """The reply's content type and body, from what the tool said and wrote."""
    if job == "tts":
        return SPEECH_TYPES[body.get("response_format") or "mp3"], result
    if job == "transcription":
        transcript = text.partition(f"[{target.name} via {target.backend}]\n\n")[2].strip()
        if body.get("response_format") == "text":
            return "text/plain; charset=utf-8", transcript.encode()
        reply: dict[str, Any] = {"text": transcript}
    else:
        reply = {"created": int(time.time()), "output_format": "png",
                 "data": [{"b64_json": b64encode(result).decode()}]}
    return "application/json", json.dumps({**reply, "model": target.name}).encode()
