"""lib/stt.transcribe_in_process over a stand-in for mlx-audio's STT loader."""

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_audio.stt.utils")

import mlx.core as mx  # noqa: E402

from lib.stt import transcribe_in_process  # noqa: E402


class StubSttModel:
    def __init__(self):
        self.languages = []

    def generate(self, audio_path, language=None):
        weights = mx.zeros((64 * 1024 * 1024 // 4,))
        mx.eval(weights)
        del weights
        self.languages.append(language)
        return SimpleNamespace(text=f"heard {audio_path}")


@pytest.fixture
def stub_stt_model(monkeypatch):
    import mlx_audio.stt.utils as stt_utils
    stub = StubSttModel()
    monkeypatch.setattr(stt_utils, "load_model", lambda model_path: stub)
    mx.clear_cache()
    return stub


def test_returns_the_text_in_the_named_language(stub_stt_model):
    text = transcribe_in_process(model="mlx-community/cohere-transcribe-2.0-8bit",
                                 audio_path="/tmp/a.wav", language="de")
    assert text == "heard /tmp/a.wav"
    assert stub_stt_model.languages == ["de"]


def test_model_memory_is_released_after_the_call(stub_stt_model):
    transcribe_in_process(model="mlx-community/cohere-transcribe-2.0-8bit",
                          audio_path="/tmp/a.wav", language="en")
    assert mx.get_cache_memory() == 0
