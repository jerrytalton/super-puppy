"""Which arguments of the MCP tools name files on the caller's Mac."""

from __future__ import annotations

from collections.abc import Mapping

TOOL_INPUT_FILE_ARGS: dict[str, tuple[str, ...]] = {
    "local_generate": ("context_files",),
    "local_review": ("file_paths",),
    "local_vision": ("image_paths",),
    "local_computer_use": ("screenshot_path",),
    "local_image_edit": ("image_path",),
    "local_video": ("image_path",),
    "local_transcribe": ("audio_path",),
    "local_speak": ("ref_audio",),
    "local_translate": ("file_paths",),
    "local_summarize": ("file_paths",),
    "local_embed": ("file_paths",),
    "local_similarity_search": ("file_paths",),
    "local_dispatch": ("context_files",),
}

# These save a file on every call, at a default path when none is given.
TOOL_OUTPUT_FILE_ARG: dict[str, str] = {
    "local_image": "output_path",
    "local_image_edit": "output_path",
    "local_video": "output_path",
    "local_speak": "output_path",
}


# Some clients send a list as a JSON string, which FastMCP decodes later.
_NO_FILE = (None, "", [], "[]", "null")


def tool_call_uses_files(tool: str, arguments: Mapping[str, object]) -> bool:
    return tool in TOOL_OUTPUT_FILE_ARG or any(
        arguments.get(arg) not in _NO_FILE
        for arg in TOOL_INPUT_FILE_ARGS.get(tool, ()))
