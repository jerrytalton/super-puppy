"""Speech synthesis through mlx-audio, shared by the MCP and profile servers."""

import gc
import threading
from pathlib import Path

# Each call loads the whole model (Drama 3 peaks at 28–35GB); two at once
# would need twice that on machines that also keep chat models resident.
_ONE_SYNTHESIS_AT_A_TIME = threading.Lock()


class SpeechGenerationFailed(RuntimeError):
    pass


def synthesize_speech(*, text: str, model: str, voice: str, language: str, output_path: str,
                      ref_audio: str | None = None, ref_text: str | None = None) -> None:
    """Write `text` spoken by `model` to `output_path`; raise SpeechGenerationFailed if it can't."""
    import mlx.core as mx
    from mlx_audio.tts.generate import generate_audio

    out = Path(output_path)
    fmt = out.suffix.lstrip(".") or "wav"
    kwargs = dict(text=text, model=model, voice=voice, lang_code=language,
                  output_path=str(out.parent), file_prefix=out.stem, audio_format=fmt,
                  # Models split long text into chunks (Drama 3 every ~300 bytes);
                  # unjoined, each chunk lands in its own <prefix>_NNN file.
                  join_audio=True, verbose=False, play=False)
    if ref_audio:
        kwargs["ref_audio"] = ref_audio
    if ref_text:
        kwargs["ref_text"] = ref_text
    with _ONE_SYNTHESIS_AT_A_TIME:
        try:
            # generate_audio catches its own exceptions: it prints them and returns False.
            generated = generate_audio(**kwargs)
        finally:
            # The model's freed weights would otherwise stay in MLX's buffer cache.
            gc.collect()
            mx.clear_cache()
    if not generated:
        raise SpeechGenerationFailed(f"{model} generated no audio (its error is in the server log)")
    written = out.parent / f"{out.stem}.{fmt}"
    if written != out:
        written.rename(out)
