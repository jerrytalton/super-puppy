"""lib/tts.synthesize_speech, run through mlx-audio's real generate_audio
over a stand-in model (conftest.StubTtsModel): the bugs it guards against
live in what generate_audio writes and returns, which a fake can't show."""

import threading

import pytest

pytest.importorskip("mlx_audio.tts.generate")

import mlx.core as mx  # noqa: E402
import soundfile as sf  # noqa: E402

from lib.tts import SpeechGenerationFailed, synthesize_speech

VOXTRAL = "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit"


def _speak(output_path, text="hello"):
    synthesize_speech(text=text, model=VOXTRAL, voice="casual_male", language="en",
                      output_path=str(output_path))


def test_long_text_keeps_every_chunk(stub_tts_model, tmp_path):
    out = tmp_path / "reply.wav"
    _speak(out)
    assert sf.info(out).duration == pytest.approx(2.0)
    assert [p.name for p in tmp_path.iterdir()] == ["reply.wav"]


def test_output_path_without_extension_is_honored(stub_tts_model, tmp_path):
    out = tmp_path / "reply"
    _speak(out)
    assert sf.info(out).duration == pytest.approx(2.0)
    assert [p.name for p in tmp_path.iterdir()] == ["reply"]


def test_failure_raises_even_when_an_old_file_is_there(stub_tts_model, tmp_path):
    out = tmp_path / "reply.wav"
    out.write_bytes(b"audio from an earlier call")
    stub_tts_model.error = RuntimeError("out of memory")
    with pytest.raises(SpeechGenerationFailed, match="Voxtral"):
        _speak(out)


def test_one_synthesis_at_a_time(stub_tts_model, tmp_path):
    stub_tts_model.delay_s = 0.3
    threads = [threading.Thread(target=_speak, args=(tmp_path / f"{i}.wav",)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert stub_tts_model.max_running == 1


def test_model_memory_is_released_after_the_call(stub_tts_model, tmp_path):
    _speak(tmp_path / "reply.wav")
    assert mx.get_cache_memory() == 0
