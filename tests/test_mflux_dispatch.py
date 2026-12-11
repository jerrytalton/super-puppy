"""Unit tests for `lib.models.mflux_command` and `mflux_edit_command`.

Pure dispatch table — no subprocess, no network. Catches dispatch bugs
(e.g. "FLUX.2-klein routed to the FLUX.1 generator") at unit-test speed.
Pair this with `test_tools_smoke_laptop.py` for the real invocation check.
"""

from __future__ import annotations

import shutil

import pytest

from lib.models import (
    FLUX3_KLEIN_REPO,
    MFLUX_CACHE_LIMIT_GB,
    _MFLUX_DISPATCH,
    _MFLUX_EDIT_DISPATCH,
    capped_edit_size,
    write_edit_source,
    mflux_command,
    mflux_edit_command,
    mflux_installed_version,
)


DISPATCH_CASES = [
    # (input,                                         binary,                          base-model,           has_model_flag)
    ("black-forest-labs/flux-3-image-klein",          "mflux-generate-flux3",          "flux3-image-klein",   True),
    ("inclusionAI/Ming-Image-0.2-Design",             "mflux-generate-ming",           "ming-image-design",   True),
    ("black-forest-labs/flux-3-image-klein-base",     "mflux-generate-flux3",          "flux3-image-klein-base", True),
    ("black-forest-labs/FLUX.2-klein-9B",             "mflux-generate-flux2",          "flux2-klein-9b",      True),
    ("black-forest-labs/FLUX.2-klein-4B",             "mflux-generate-flux2",          "flux2-klein-4b",      True),
    ("black-forest-labs/FLUX.2-klein-base-9B",        "mflux-generate-flux2",          "flux2-klein-base-9b", True),
    ("black-forest-labs/FLUX.2-klein-base-4B",        "mflux-generate-flux2",          "flux2-klein-base-4b", True),
    ("mlx-community/Z-Image-Turbo",                   "mflux-generate-z-image-turbo",  "z-image-turbo",       True),
    ("x/z-image-turbo:bf16",                          "mflux-generate-z-image-turbo",  "z-image-turbo",       False),
    ("mlx-community/Z-Image",                         "mflux-generate-z-image",        "z-image",             True),
    ("some-org/Qwen-Image-diffusion",                 "mflux-generate-qwen",           "qwen",                True),
    ("black-forest-labs/FLUX.1-dev",                  "mflux-generate",                "dev",                 True),
    ("black-forest-labs/FLUX.1-schnell",              "mflux-generate",                "schnell",             True),
    ("black-forest-labs/FLUX.1-Krea-dev",             "mflux-generate",                "krea-dev",            True),
    ("dev",                                           "mflux-generate",                None,                  True),   # fallback w/ --model
    ("schnell",                                       "mflux-generate",                None,                  True),
    ("some/completely-unknown-model",                 "mflux-generate",                None,                  True),
]


@pytest.mark.parametrize("model_id,binary,base,has_model", DISPATCH_CASES,
                         ids=[c[0] for c in DISPATCH_CASES])
def test_mflux_command(model_id, binary, base, has_model):
    got_binary, args = mflux_command(model_id)
    assert got_binary == binary, f"{model_id!r}: wrong binary"
    if base is not None:
        assert "--base-model" in args, f"{model_id!r}: missing --base-model"
        idx = args.index("--base-model")
        assert args[idx + 1] == base, f"{model_id!r}: wrong base-model"
    else:
        assert "--base-model" not in args, f"{model_id!r}: unexpected --base-model"
    if has_model:
        # Either --model carries the HF path (recognized family + path-ish id),
        # or --model carries the id verbatim (fallback path).
        assert "--model" in args, f"{model_id!r}: missing --model"


def test_mflux_dispatch_binaries_installed():
    """Every binary named in the dispatch table must actually exist on PATH.

    A silent rename in an mflux version bump would break image gen for the
    whole family using that binary; this catches it on the next test run.
    Skips if mflux-generate itself isn't installed (dev-machine-less CI).
    """
    if shutil.which("mflux-generate") is None:
        pytest.skip("mflux not installed on this machine")

    named = {binary for _, binary, _ in _MFLUX_DISPATCH}
    named.add("mflux-generate")  # table-less fallback binary
    missing = sorted(b for b in named if shutil.which(b) is None)
    assert not missing, (
        f"mflux dispatch names binaries not on PATH: {missing}. "
        "Either mflux was upgraded/downgraded, or the dispatch table is stale.")


# ── edit dispatch ────────────────────────────────────────────────────

EDIT_CASES = [
    # (input,                                binary,                      base-model,       image flag,      strength)
    ("black-forest-labs/FLUX.1-Kontext-dev", "mflux-generate-kontext",    "",               "--image-path",  True),
    ("black-forest-labs/flux-3-image-klein-base", "mflux-generate-flux3-edit", "flux3-image-klein-base", "--image-paths", False),
    ("black-forest-labs/flux-3-image-klein", "mflux-generate-flux3-edit", "flux3-image-klein", "--image-paths", False),
    ("black-forest-labs/FLUX.2-klein-9B",    "mflux-generate-flux2-edit", "flux2-klein-9b", "--image-paths", False),
    ("black-forest-labs/FLUX.2-klein-4B",    "mflux-generate-flux2-edit", "flux2-klein-4b", "--image-paths", False),
    ("Qwen/Qwen-Image-Edit-2509",            "mflux-generate-qwen-edit",  "qwen",           "--image-paths", False),
    ("briaai/Fibo-Edit",                     "mflux-generate-fibo-edit",  "fibo-edit",      "--image-paths", False),
]


@pytest.mark.parametrize("model_id,binary,base,image_flag,strength", EDIT_CASES)
def test_mflux_edit_command(model_id, binary, base, image_flag, strength):
    """Editing has its own binaries AND its own argument conventions.

    kontext takes a single --image-path and honours --image-strength; the
    flux2/qwen/fibo edit binaries take a variadic --image-paths and have no
    strength knob. Passing the wrong flag is an immediate argparse failure,
    and passing the wrong binary silently edits with the wrong weights.
    """
    cmd = mflux_edit_command(model_id)
    assert cmd.binary == binary
    assert cmd.image_flag == image_flag
    assert cmd.supports_strength is strength
    if base:
        assert "--base-model" in cmd.extra_args
        assert cmd.extra_args[cmd.extra_args.index("--base-model") + 1] == base
    else:
        assert "--base-model" not in cmd.extra_args
    assert "--model" in cmd.extra_args, "resolved model must reach the binary"


def test_preset_image_picks_and_fallbacks_hit_their_own_dispatch_rows():
    """A mistyped repo id doesn't fail at config time: it falls through to
    the generic FLUX.1 binary (generation) or Kontext (editing) and dies
    loading weights of the wrong family."""
    from lib.models import DEFAULT_PROFILES
    checked = 0
    for tier, prof in DEFAULT_PROFILES["profiles"].items():
        fallbacks = prof.get("fallbacks", {})
        for model_id in [prof["tasks"].get("image_gen"), *fallbacks.get("image_gen", [])]:
            if model_id:
                normalized = model_id.lower().replace("_", "-")
                assert any(needle in normalized for needle, _, _ in _MFLUX_DISPATCH), f"{tier}: {model_id}"
                checked += 1
        for model_id in [prof["tasks"].get("image_edit"), *fallbacks.get("image_edit", [])]:
            if model_id:
                normalized = model_id.lower().replace("_", "-")
                assert any(row[0] in normalized for row in _MFLUX_EDIT_DISPATCH), f"{tier}: {model_id}"
                assert mflux_edit_command(model_id).binary != "mflux-generate-kontext", f"{tier}: {model_id}"
                checked += 1
    assert checked >= 8

def test_edit_dispatch_does_not_reuse_the_generate_table():
    """Regression guard for the bug this replaced.

    mflux_command() maps Kontext to a *generate* binary that has no image
    input at all, so image_edit cannot route through it.
    """
    gen_binary, _ = mflux_command("black-forest-labs/FLUX.1-Kontext-dev")
    edit = mflux_edit_command("black-forest-labs/FLUX.1-Kontext-dev")
    assert gen_binary != edit.binary
    assert edit.binary == "mflux-generate-kontext"


def test_unknown_edit_model_keeps_the_caller_model():
    """An unrecognized id must not be silently swapped for Kontext's own
    weights — it falls back to the kontext binary but carries --model, so a
    genuinely incompatible choice fails loudly in mflux instead."""
    cmd = mflux_edit_command("some-org/mystery-editor")
    assert cmd.extra_args[:2] == ["--model", "some-org/mystery-editor"]
    assert "--base-model" not in cmd.extra_args


@pytest.mark.parametrize("model_id", [c[0] for c in DISPATCH_CASES])
def test_every_generation_caps_the_mlx_cache(model_id):
    """MLX keeps freed buffers cached up to a limit that scales with RAM.
    Uncapped, Ming-Image peaked at 57GB on a 512GB machine against 24GB
    capped, at the same speed, crowding out the chat models kept resident
    beside it."""
    _, args = mflux_command(model_id)
    assert args[args.index("--mlx-cache-limit-gb") + 1] == str(MFLUX_CACHE_LIMIT_GB)


@pytest.mark.parametrize("model_id", [c[0] for c in EDIT_CASES] + ["some-org/mystery-editor"])
def test_every_edit_caps_the_mlx_cache(model_id):
    args = mflux_edit_command(model_id).extra_args
    assert args[args.index("--mlx-cache-limit-gb") + 1] == str(MFLUX_CACHE_LIMIT_GB)


def test_mflux_edit_binaries_installed():
    if shutil.which("mflux-generate") is None:
        pytest.skip("mflux not installed on this machine")
    named = {b for _, b, _, _, _ in _MFLUX_EDIT_DISPATCH}
    missing = sorted(b for b in named if shutil.which(b) is None)
    assert not missing, f"mflux edit dispatch names binaries not on PATH: {missing}"


# ── installed version (the menu bar upgrades a stale mflux) ──────────

UV_TOOL_LIST = """\
mflux v0.18.1
- mflux-completions
- mflux-generate
mflux-extras v2.0.0
- mflux-extras
mlx-openai-server v1.7.0
- mlx-openai-server
"""


@pytest.mark.parametrize("listing,version", [
    (UV_TOOL_LIST, "0.18.1"),
    (UV_TOOL_LIST.replace("mflux v0.18.1", "mflux v0.24.0"), "0.24.0"),
    ("mflux-extras v2.0.0\n- mflux-extras\n", None),
    ("mlx-openai-server v1.7.0\n- mlx-openai-server\n", None),
    ("No tools installed\n", None),
])
def test_mflux_installed_version(listing, version):
    """A misread listing either never upgrades a stale mflux (FLUX 3 and
    Ming need 0.24) or reinstalls it on every 4-minute tick."""
    assert mflux_installed_version(listing) == version


# ── FLUX 3 Klein ─────────────────────────────────────────────────────

def test_flux3_runs_8bit_for_generation_and_editing():
    """8-bit matched bf16 output in the bake-off at a lower peak."""
    for args in (mflux_command(FLUX3_KLEIN_REPO)[1], mflux_edit_command(FLUX3_KLEIN_REPO).extra_args):
        assert args[args.index("-q") + 1] == "8"


def test_ming_runs_8bit_and_saves_flat_rgb():
    """Ming's 34GB text encoder quantizes too (8-bit matched bf16 output).
    Ming draws RGBA; without --flatten-alpha callers get a transparent PNG."""
    args = mflux_command("inclusionAI/Ming-Image-0.2-Design")[1]
    assert args[args.index("-q") + 1] == "8"
    assert args[args.index("--text-encoder-quantize") + 1] == "8"
    assert "--flatten-alpha" in args


def test_older_families_are_not_quantized_on_load():
    for model_id in ("black-forest-labs/FLUX.2-klein-4B", "black-forest-labs/FLUX.2-klein-9B"):
        assert "-q" not in mflux_command(model_id)[1]
        assert "-q" not in mflux_edit_command(model_id).extra_args


@pytest.mark.parametrize("source,capped", [
    ((4032, 3024), (1168, 880)),
    ((8000, 1000), (2896, 352)),
    ((1024, 1024), None),
    ((640, 480), None),
])
def test_capped_edit_size_keeps_aspect_within_one_megapixel(source, capped):
    assert capped_edit_size(*source) == capped
    if capped:
        assert capped[0] * capped[1] <= 1024 * 1024
        assert capped[0] % 16 == 0 and capped[1] % 16 == 0


def test_a_very_wide_strip_keeps_a_side_of_at_least_16():
    """A side that scaled below 16 rounded to 0, and resizing to it raised."""
    width, height = capped_edit_size(100000, 20)
    assert height == 16 and width % 16 == 0


def test_a_palette_image_is_downscaled_smoothly(tmp_path):
    """PIL resizes palette images nearest-neighbour whatever filter is
    asked for, so fine detail in a GIF or screenshot came out aliased."""
    from PIL import Image
    stripes = Image.new("L", (2048, 2048))
    stripes.putdata([255 * (x % 2) for _y in range(2048) for x in range(2048)])
    stripes.convert("P").save(tmp_path / "stripes.png")
    with Image.open(write_edit_source(str(tmp_path / "stripes.png"), str(tmp_path))) as copy:
        grey = copy.convert("L").getpixel((512, 512))
    assert 64 < grey < 192, grey
