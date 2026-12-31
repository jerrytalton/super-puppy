"""Prompt upsampling for image models trained on long captions.

FLUX 3 Klein's card says to always run a prompt upsampler and publishes the
system prompts its own upsampler uses; a bare prompt underuses the model.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib.image_prompts import (  # noqa: E402
    needs_prompt_upsampling,
    upsampled_prompt,
    upsampler_request,
)

FLUX3 = "black-forest-labs/flux-3-image-klein"
KLEIN = "black-forest-labs/FLUX.2-klein-4B"
MING = "inclusionAI/Ming-Image-0.2-Design"
MING_CAPTION = {"canvas_settings": {"aspect_ratio": "1:1", "ambient_lighting": "dawn",
                                    "image_style": "photograph"},
                "layers": [{"description": "a red fox", "coordinates": "cx: 0.500, cy: 0.500, w: 0.400, h: 0.400",
                            "hierarchy_and_relation": "foreground", "color_specs": ["#C0502A"]}]}


def test_only_models_whose_card_requires_it_are_upsampled():
    assert needs_prompt_upsampling(FLUX3)
    assert needs_prompt_upsampling(MING)
    assert not needs_prompt_upsampling(KLEIN)
    assert not needs_prompt_upsampling("x/z-image-turbo:bf16")


def test_generation_and_editing_use_bfls_separate_system_prompts():
    gen = upsampler_request(FLUX3, "a fox", "ollama", "qwen3.8:27b").body
    edit = upsampler_request(FLUX3, "make it blue", "ollama", "qwen3.8:27b", image_b64="aW1n").body
    assert gen["messages"][0]["content"].startswith("You are the prompt upsampler of a text-to-image model.")
    assert edit["messages"][0]["content"].startswith("You are the prompt upsampler of an image-editing model.")


def test_ollama_edit_shows_the_upsampler_the_image_in_bfls_scaffold():
    """An upsampler that can't see the image invents what to keep."""
    request = upsampler_request(FLUX3, "make it blue", "ollama", "qwen3.8:27b", image_b64="aW1n")
    user = request.body["messages"][1]
    assert request.path == "/api/chat"
    # Cut to fit, it would lose the system prompt.
    assert request.body["truncate"] is False
    assert user["images"] == ["aW1n"]
    assert user["content"] == ("Reference images follow in order (the first image, the second image, ...).\n"
                               "User request: make it blue\n"
                               "Output the caption.")


def test_ollama_upsampler_is_unloaded_once_it_answers():
    """The image model runs next: on a 32GB Mac an 18GB upsampler left
    resident leaves FLUX 3 no room."""
    body = upsampler_request(FLUX3, "a fox", "ollama", "qwen3.8:27b").body
    assert body["keep_alive"] == 0


def test_decoding_follows_the_card():
    """Greedy, no thinking, presence penalty 1.5 for text-to-image and 0 for
    edits, room for a 3584-token caption."""
    gen = upsampler_request(FLUX3, "a fox", "ollama", "qwen3.8:27b").body
    edit = upsampler_request(FLUX3, "make it blue", "ollama", "qwen3.8:27b", image_b64="aW1n").body
    assert gen["think"] is False
    assert gen["options"] == {"temperature": 0, "presence_penalty": 1.5, "num_predict": 3584}
    assert edit["options"]["presence_penalty"] == 0
    assert gen["messages"][1] == {"role": "user", "content": "a fox"}


def test_mlx_upsampler_gets_an_openai_image_and_no_thinking():
    request = upsampler_request(FLUX3, "make it blue", "mlx", "qwen3.5-small", image_b64="aW1n")
    user = request.body["messages"][1]
    assert request.path == "/v1/chat/completions"
    assert request.body["chat_template_kwargs"] == {"enable_thinking": False}
    assert request.body["temperature"] == 0
    assert user["content"][0] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1n"}}
    assert user["content"][1]["text"].startswith("Reference images follow in order")


def test_backends_without_a_chat_api_for_this_are_refused():
    with pytest.raises(ValueError, match="ds4"):
        upsampler_request(FLUX3, "a fox", "ds4", "glm-5.2")


def test_models_without_an_upsampler_are_refused():
    with pytest.raises(ValueError, match="FLUX.2-klein-4B"):
        upsampler_request(KLEIN, "a fox", "ollama", "qwen3.8:27b")


def test_reply_text_is_the_caption_without_leaked_reasoning():
    reply = {"choices": [{"message": {"content": "<think>plan</think>\n  A red fox in snow.  "}}]}
    assert upsampled_prompt(FLUX3, "mlx", reply) == "A red fox in snow."
    assert upsampled_prompt(FLUX3, "ollama", {"message": {"content": "A red fox."}}) == "A red fox."


def test_an_empty_caption_is_an_error_not_an_empty_prompt():
    with pytest.raises(ValueError, match="empty"):
        upsampled_prompt(FLUX3, "ollama", {"message": {"content": "<think>hmm</think>  "}})


# ── Ming-Image ───────────────────────────────────────────────────────

def test_ming_rewriter_describes_the_canvas_it_will_draw():
    """Ming's README: set the rewriter's aspect_ratio to match the chosen
    size. The servers draw at mflux's default 1024x1024."""
    body = upsampler_request(MING, "a fox", "ollama", "qwen3.8:27b").body
    assert body["messages"][0]["content"].startswith("You are a senior visual designer and image-prompt engineer.")
    assert body["messages"][1]["content"] == "a fox\n\nCanvas aspect_ratio: 1:1"
    assert body["format"] == "json"
    assert body["keep_alive"] == 0
    # A Modelfile-baked presence penalty of 1.5 truncates JSON.
    assert body["options"] == {"temperature": 0, "presence_penalty": 0, "num_predict": 4096}


def test_ming_rewriter_on_qwen4_skips_ollamas_json_mode():
    """In JSON mode Qwen4 repeated one token on a Chinese New Year card
    until Ollama aborted with a 500, every time. Without it, 8 of 8
    layouts were valid; upsampled_prompt still checks each one."""
    assert "format" not in upsampler_request(MING, "a fox", "ollama", "qwen4:35b-a3b-q4_K_M").body


def test_ming_does_not_edit():
    with pytest.raises(ValueError, match="edit"):
        upsampler_request(MING, "make it blue", "ollama", "qwen3.8:27b", image_b64="aW1n")


def test_ming_draws_from_the_rewriters_json():
    reply = {"message": {"content": "Here you go:\n" + json.dumps(MING_CAPTION, indent=2)}}
    assert json.loads(upsampled_prompt(MING, "ollama", reply)) == MING_CAPTION


@pytest.mark.parametrize("content", [
    "A red fox in snow.",
    json.dumps({"layers": []}),
    json.dumps({**MING_CAPTION, "notes": "extra"}),
    "{not json",
])
def test_ming_rejects_anything_but_the_two_key_caption(content):
    """Ming was trained on this schema; free text or a partial object would
    reach it as a malformed prompt."""
    with pytest.raises(ValueError):
        upsampled_prompt(MING, "ollama", {"message": {"content": content}})
