"""The files MCP tools read and save: which arguments name them, and saving
one without risking what was there."""

from __future__ import annotations

import shutil
import time
import uuid
from collections.abc import Mapping
from pathlib import Path

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".mp4"}

# tool -> (the argument, what the files hold)
TOOL_INPUT_FILES: dict[str, tuple[str, str]] = {
    "local_generate": ("context_files", "text"),
    "local_review": ("file_paths", "text"),
    "local_vision": ("image_paths", "image"),
    "local_computer_use": ("screenshot_path", "image"),
    "local_image_edit": ("image_path", "image"),
    "local_video": ("image_path", "image"),
    "local_transcribe": ("audio_path", "audio"),
    "local_speak": ("ref_audio", "audio"),
    "local_translate": ("file_paths", "text"),
    "local_summarize": ("file_paths", "text"),
    "local_embed": ("file_paths", "text"),
    "local_similarity_search": ("file_paths", "text"),
    "local_dispatch": ("context_files", "text"),
}

# These save a file on every call: tool -> (the argument, the default's name).
TOOL_OUTPUT_FILE: dict[str, tuple[str, str]] = {
    "local_image": ("output_path", "local_image_{}.png"),
    "local_image_edit": ("output_path", "local_edit_{}.png"),
    "local_video": ("output_path", "local_video_{}.mp4"),
    "local_speak": ("output_path", "local_tts_{}.wav"),
}


def default_output_path(tool: str) -> str:
    # Nanoseconds: with seconds, calls made together overwrote each other.
    return "/tmp/" + TOOL_OUTPUT_FILE[tool][1].format(time.time_ns())


# Some clients send a list as a JSON string, which FastMCP decodes later.
_NO_FILE = (None, "", [], "[]", "null")


def tool_call_uses_files(tool: str, arguments: Mapping[str, object]) -> bool:
    argument, _ = TOOL_INPUT_FILES.get(tool, ("", ""))
    return tool in TOOL_OUTPUT_FILE or arguments.get(argument) not in _NO_FILE


class NewVersion:
    """A file written beside the one it will replace, which a failure, a
    cancel or a lost connection then leaves as it was. mflux needs this too:
    given a file that exists, it saves name_1.png instead."""

    def __init__(self, path: str):
        # Through a link to the file it names, as writing to it would go.
        self._target = Path(path).resolve()
        self.path = self._target.with_name(f".{uuid.uuid4().hex}{self._target.suffix}")

    def __enter__(self) -> NewVersion:
        return self

    def __exit__(self, *_exc: object) -> None:
        # A generator killed partway can leave its own partial files as well.
        for leftover in self.path.parent.glob(f"{self.path.stem}*"):
            leftover.unlink()

    def keep(self) -> None:
        if self._target.exists():
            shutil.copymode(self._target, self.path)
        self.path.replace(self._target)
