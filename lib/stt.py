"""Speech recognition in-process through mlx-audio, for models mlx-openai-server can't serve."""

import gc
import threading

# Each call loads the whole model; one at a time keeps a burst of calls
# from stacking copies of it in memory.
_ONE_TRANSCRIPTION_AT_A_TIME = threading.Lock()


def transcribe_in_process(*, model: str, audio_path: str, language: str) -> str:
    import mlx.core as mx
    from mlx_audio.stt.utils import load_model

    with _ONE_TRANSCRIPTION_AT_A_TIME:
        try:
            return load_model(model).generate(audio_path, language=language).text
        finally:
            # The model's freed weights would otherwise stay in MLX's buffer cache.
            gc.collect()
            mx.clear_cache()
