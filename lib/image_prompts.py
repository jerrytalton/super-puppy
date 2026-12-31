"""Prompt upsampling for image models trained on long captions.

FLUX 3 Klein's card says to always expand a request with a prompt upsampler
before generating or editing, and publishes the system prompts its own
upsampler uses; any other LLM can follow them. Ming-Image draws best from a
Figma-style JSON layout written by its published rewriter prompt. The
servers send the request built here to the active profile's vision model,
so an edit's upsampler sees the image it is describing, and run the image
model on the caption it returns.
"""

import json
import re
from functools import cache
from pathlib import Path
from typing import NamedTuple

_TEMPLATES_DIR = Path(__file__).resolve().parent / "image_prompt_templates"

_FLUX3_KLEIN = "flux-3-image-klein"
_MING_IMAGE = "ming-image"

FLUX3_UPSAMPLER_MAX_TOKENS = 3584
MING_REWRITER_MAX_TOKENS = 4096
_MING_CAPTION_KEYS = {"canvas_settings", "layers"}


class UpsamplerRequest(NamedTuple):
    path: str
    body: dict


@cache
def _flux3_system_prompts() -> dict[str, str]:
    return json.loads((_TEMPLATES_DIR / "flux3_system_prompts.json").read_text())


@cache
def _ming_rewriter_prompt() -> str:
    return (_TEMPLATES_DIR / "ming_t2i_rewriter_system_prompt.txt").read_text()


def _family(image_model_id: str) -> str | None:
    m = image_model_id.lower()
    if _FLUX3_KLEIN in m:
        return _FLUX3_KLEIN
    if _MING_IMAGE in m:
        return _MING_IMAGE
    return None


def needs_prompt_upsampling(image_model_id: str) -> bool:
    return _family(image_model_id) is not None


def upsampler_request(image_model_id: str, prompt: str, backend: str,
                      upsampler_model: str, image_b64: str | None = None) -> UpsamplerRequest:
    """The chat request that expands `prompt` for `image_model_id`.

    Passing `image_b64` makes it an edit. FLUX 3 decoding follows its
    upsampler card: greedy, no thinking, presence penalty 1.5 for
    text-to-image and 0 for edits, and an edit's request wrapped in the
    card's three-line scaffold after the image. Ming's rewriter returns one
    JSON object whose aspect_ratio must match the canvas, which is mflux's
    default 1024x1024.
    """
    family = _family(image_model_id)
    if family is None:
        raise ValueError(f"{image_model_id} has no prompt upsampler")
    editing = image_b64 is not None

    if family == _MING_IMAGE:
        if editing:
            raise ValueError(f"{image_model_id} doesn't edit images")
        system_prompt = _ming_rewriter_prompt()
        text = f"{prompt}\n\nCanvas aspect_ratio: 1:1"
        # A Modelfile-baked presence penalty truncates JSON output.
        sampling = {"temperature": 0, "presence_penalty": 0}
        max_tokens = MING_REWRITER_MAX_TOKENS
        wants_json = True
    else:
        system_prompt = _flux3_system_prompts()["i2i" if editing else "t2i"]
        if editing:
            text = ("Reference images follow in order (the first image, the second image, ...).\n"
                    f"User request: {prompt}\n"
                    "Output the caption.")
        else:
            text = prompt
        sampling = {"temperature": 0, "presence_penalty": 0 if editing else 1.5}
        max_tokens = FLUX3_UPSAMPLER_MAX_TOKENS
        wants_json = False

    if backend == "ollama":
        user = {"role": "user", "content": text}
        if editing:
            user["images"] = [image_b64]
        body = {
            "model": upsampler_model, "stream": False, "think": False, "truncate": False,
            # The image model runs next, and on a 32GB Mac it has no room
            # beside an 18GB upsampler left resident.
            "keep_alive": 0,
            "options": {**sampling, "num_predict": max_tokens},
            "messages": [{"role": "system", "content": system_prompt}, user],
        }
        # In JSON mode Qwen4 can repeat one token until Ollama aborts with a 500.
        if wants_json and not upsampler_model.lower().startswith("qwen4"):
            body["format"] = "json"
        return UpsamplerRequest("/api/chat", body)
    if backend == "mlx":
        content: str | list[dict] = text
        if editing:
            content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                       {"type": "text", "text": text}]
        return UpsamplerRequest("/v1/chat/completions", {
            "model": upsampler_model, "stream": False, **sampling,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": content}],
        })
    raise ValueError(f"can't expand an image prompt with {upsampler_model}: its {backend} "
                     "backend has no chat API for it (needs an Ollama or MLX vision model)")


def upsampled_prompt(image_model_id: str, backend: str, response: dict) -> str:
    """The caption from the upsampler's chat response: FLUX 3's prose, or
    Ming's JSON layout re-serialized compactly after checking its schema."""
    if backend == "ollama":
        text = response["message"]["content"]
    else:
        text = response["choices"][0]["message"]["content"]
    caption = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if not caption:
        raise ValueError("the prompt upsampler returned an empty caption")
    if _family(image_model_id) != _MING_IMAGE:
        return caption

    start, end = caption.find("{"), caption.rfind("}")
    try:
        layout = json.loads(caption[start:end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError as e:
        raise ValueError(f"the prompt rewriter returned invalid JSON: {e}") from e
    if not isinstance(layout, dict) or set(layout) != _MING_CAPTION_KEYS:
        raise ValueError("the prompt rewriter didn't return a layout with exactly "
                         f"{sorted(_MING_CAPTION_KEYS)}: {caption[:200]}")
    return json.dumps(layout, ensure_ascii=False)
