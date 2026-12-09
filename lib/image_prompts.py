"""Prompt upsampling for image models trained on long captions.

FLUX 3 Klein's card says to always expand a request with a prompt upsampler
before generating or editing, and publishes the system prompts its own
upsampler uses; any other LLM can follow them. The servers send the request
built here to the active profile's vision model, so an edit's upsampler sees
the image it is describing, and run the image model on the caption it returns.
"""

import json
import re
from functools import cache
from pathlib import Path
from typing import NamedTuple

_TEMPLATES_DIR = Path(__file__).resolve().parent / "image_prompt_templates"

_FLUX3_KLEIN = "flux-3-image-klein"

UPSAMPLER_MAX_TOKENS = 3584


class UpsamplerRequest(NamedTuple):
    path: str
    body: dict


@cache
def _flux3_system_prompts() -> dict[str, str]:
    return json.loads((_TEMPLATES_DIR / "flux3_system_prompts.json").read_text())


def needs_prompt_upsampling(image_model_id: str) -> bool:
    return _FLUX3_KLEIN in image_model_id.lower()


def upsampler_request(image_model_id: str, prompt: str, backend: str,
                      upsampler_model: str, image_b64: str | None = None) -> UpsamplerRequest:
    """The chat request that expands `prompt` for `image_model_id`.

    Passing `image_b64` makes it an edit. Decoding follows the FLUX 3 Klein
    upsampler card: greedy, no thinking, presence penalty 1.5 for
    text-to-image and 0 for edits, and an edit's request wrapped in the
    card's three-line scaffold after the image.
    """
    if not needs_prompt_upsampling(image_model_id):
        raise ValueError(f"{image_model_id} has no prompt upsampler")
    editing = image_b64 is not None
    system_prompt = _flux3_system_prompts()["i2i" if editing else "t2i"]
    if editing:
        text = ("Reference images follow in order (the first image, the second image, ...).\n"
                f"User request: {prompt}\n"
                "Output the caption.")
    else:
        text = prompt
    presence_penalty = 0 if editing else 1.5

    if backend == "ollama":
        user = {"role": "user", "content": text}
        if editing:
            user["images"] = [image_b64]
        return UpsamplerRequest("/api/chat", {
            "model": upsampler_model, "stream": False, "think": False,
            # The image model runs next, and on a 32GB Mac it has no room
            # beside an 18GB upsampler left resident.
            "keep_alive": 0,
            "options": {"temperature": 0, "presence_penalty": presence_penalty,
                        "num_predict": UPSAMPLER_MAX_TOKENS},
            "messages": [{"role": "system", "content": system_prompt}, user],
        })
    if backend == "mlx":
        content: str | list[dict] = text
        if editing:
            content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                       {"type": "text", "text": text}]
        return UpsamplerRequest("/v1/chat/completions", {
            "model": upsampler_model, "stream": False,
            "temperature": 0, "presence_penalty": presence_penalty,
            "max_tokens": UPSAMPLER_MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": content}],
        })
    raise ValueError(f"can't expand an image prompt with {upsampler_model}: its {backend} "
                     "backend has no chat API for it (needs an Ollama or MLX vision model)")


def upsampled_prompt(backend: str, response: dict) -> str:
    """The caption from the upsampler's chat response."""
    if backend == "ollama":
        text = response["message"]["content"]
    else:
        text = response["choices"][0]["message"]["content"]
    caption = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if not caption:
        raise ValueError("the prompt upsampler returned an empty caption")
    return caption
