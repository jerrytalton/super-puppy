"""Images and audio in the local API, driven by the real OpenAI client against
two real servers. Stand-ins for mlx-audio and mflux make results that show what
they were given (tests/_two_macs.py)."""

import io
import json
import socket
import struct
import threading
import zlib
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

openai = pytest.importorskip("openai")

from lib import api_media  # noqa: E402
from lib.api_requests import ApiError  # noqa: E402
from tests._two_macs import SILENCE_LIMIT_S, TOKEN, Backend, Mac, wait_for  # noqa: E402

PREFS = {"general": ["talker:8b"], "tts": ["acme/chatterbox"], "image_gen": ["acme/painter"],
         "image_edit": ["acme/painter"], "transcription": ["acme/cohere-transcribe", "whisper-small"]}
SPEECH = ("talk.wav", "bonjour é".encode())


@pytest.fixture(scope="module")
def macs(tmp_path_factory):
    nothing = Backend("none", [])
    nothing.close()
    both = []
    for name, media, whisper in (
            ("big-mac", {"acme/chatterbox": "tts", "acme/drama-3": "tts", "acme/painter": "image_gen",
                         "acme/cohere-transcribe": "transcription", "acme/big-only": "image_gen"},
             Backend("mlx", ["whisper-small"])),
            ("little-mac", {"acme/chatterbox": "tts", "acme/painter": "image_gen",
                            "acme/little-only": "image_gen"}, nothing)):
        folder = tmp_path_factory.mktemp(name)
        (folder / "mcp_preferences.json").write_text(json.dumps(PREFS))
        both.append(Mac(name, folder, Backend("ollama", {"talker:8b": ["completion"]}), whisper, nothing, {}, media))
    try:
        for mac in both:
            mac.wait()
        yield both
    finally:
        for mac in both:
            mac.stop()


@pytest.fixture
def desktop(macs):
    macs[0].reset()
    return macs[0]


@pytest.fixture
def laptop(macs, desktop):
    macs[1].reset()
    macs[1].route(state="remote", desktop_name="big-mac", desktop_url=desktop.url)
    return macs[1]


def client_for(mac: Mac, **options) -> "openai.OpenAI":
    return openai.OpenAI(base_url=f"{mac.url}/v1", api_key=TOKEN, timeout=20, **options)


@pytest.fixture(params=["on this Mac", "through the laptop"])
def api(request, desktop, laptop):
    """Every reply must be the same either way."""
    return client_for(desktop if request.param == "on this Mac" else laptop)


def png() -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + b"\xff\0\0" * 64 for _ in range(64))))
            + chunk(b"IEND", b""))


def files_in_use(mac: Mac) -> list[Path]:
    return list(Path("/tmp").glob(f"sp-files-{mac.server_pid()}-*"))


class TestImages:
    @pytest.mark.parametrize("model", [{"model": "image_gen"}, {"model": "acme/painter"}, {}],
                             ids=["job", "exact name", "none"])
    def test_one_is_drawn(self, api, model):
        reply = api.images.generate(prompt="a boat", **model)
        assert b64decode(reply.data[0].b64_json) == b"drawn:a boat"
        assert (reply.model, reply.output_format) == ("acme/painter", "png")

    @pytest.mark.parametrize("as_list", [False, True])
    def test_one_is_edited(self, api, as_list):
        photo = ("my photo.jpg", png())
        reply = api.images.edit(model="image_edit", image=[photo] if as_list else photo, prompt="a red cape",
                                size="auto", n=1)
        assert b64decode(reply.data[0].b64_json) == b"drawn:a red cape"

    def test_a_failed_drawing_is_an_error_and_not_tried_again(self, desktop, laptop):
        with pytest.raises(openai.APIStatusError, match="out of paint") as error:
            client_for(laptop).images.generate(prompt="fail")
        assert (error.value.status_code, error.value.code) == (502, "backend_error")
        assert wait_for(desktop.logged) and len(desktop.logged()) == 1 and not laptop.logged()


class TestSpeech:
    @pytest.mark.parametrize("asked, sent", [({}, "audio/mpeg"), ({"response_format": "wav"}, "audio/wav")])
    def test_the_sound_is_the_reply(self, api, asked, sent):
        reply = api.audio.speech.with_raw_response.create(model="tts", voice="casual_male", input="hi there", **asked)
        assert reply.content == b"spoken:hi there"
        assert reply.headers["content-type"] == sent
        assert reply.headers["x-sp-model"] == "acme/chatterbox"
        assert reply.headers["x-sp-served-by"] == "big-mac"

    @pytest.mark.parametrize("voice, used", [("nova", "casual_female"), ("onyx", "casual_male"), ("pt_male", "pt_male")])
    def test_openais_voices_have_a_match(self, desktop, voice, used):
        client_for(desktop).audio.speech.create(model="tts", voice=voice, input="hi")
        assert desktop.log().rstrip().rpartition("voice: ")[2].startswith(used)

    def test_a_voice_the_model_doesnt_have_is_the_apps_mistake(self, api):
        with pytest.raises(openai.BadRequestError, match="Unknown voice 'gandalf'.*female, male"):
            api.audio.speech.create(model="acme/drama-3", voice="gandalf", input="hi")

    def test_every_openai_voice_works_on_every_shipped_model(self):
        assert set(api_media._OPENAI_VOICES.values()) == {"casual_female", "casual_male"}
        assert len(api_media._OPENAI_VOICES) == 13

    def test_a_mac_without_ffmpeg_lets_the_other_one_do_it(self, monkeypatch):
        monkeypatch.setattr(api_media.shutil, "which", lambda _: None)
        with pytest.raises(ApiError, match="ffmpeg") as error:
            api_media.prepare_media("tts", {"input": "hi"})
        assert error.value.code == "model_unavailable", "the code that makes a laptop run it here"
        assert api_media.prepare_media("tts", {"input": "hi", "response_format": "wav"}).result == "speech.wav"


class TestTranscription:
    def test_a_named_language_goes_to_the_pick(self, api):
        assert api.audio.transcriptions.create(
            model="transcription", file=SPEECH, language="fr").text == "fr: bonjour é"

    def test_without_one_whisper_does_it(self, desktop, api):
        assert api.audio.transcriptions.create(model="transcription", file=SPEECH).text == "whisper heard it"
        assert SPEECH[1] in desktop.mlx.asked[-1][1]

    def test_plain_text(self, api):
        assert api.audio.transcriptions.create(
            model="transcription", file=SPEECH, language="fr", response_format="text") == "fr: bonjour é"

    def test_a_transcript_that_looks_like_an_error_isnt_one(self, desktop):
        words = "Error: [acme/cohere-transcribe via mlx-audio]\n\nis what I said"
        assert client_for(desktop).audio.transcriptions.create(
            model="transcription", file=("a.wav", words.encode()), language="en").text == f"en: {words}"


class TestRefusals:
    @pytest.mark.parametrize("kind, options, says", [
        ("image", {"n": 2}, "n must be 1"), ("image", {"size": "512x512"}, "size must be auto or 1024x1024"),
        ("image", {"response_format": "url"}, "must be b64_json"), ("image", {"quality": "high"}, "quality"),
        ("image", {"prompt": " "}, "prompt must be text"), ("image", {"style": "vivid"}, "style isn't supported"),
        ("edit", {"mask": ("m.png", b"x")}, "mask isn't supported"), ("edit", {"size": "1024x1024"}, "size must be auto"),
        ("edit", {"image": [("a.png", b"x"), ("b.png", b"y")]}, "Send one file as 'image'"),
        ("edit", {"image": ("a.png", b"not an image")}, "a.png can't be read as an image"),
        ("speech", {"speed": 1.5}, "speed"), ("speech", {"instructions": "whisper"}, "instructions isn't supported"),
        ("speech", {"response_format": "pcm"}, "mp3 or wav"), ("speech", {"response_format": "MP3"}, "not MP3"), ("speech", {"voice": {"id": "v1"}}, "voice must be a name"),
        ("text", {"response_format": "srt"}, "must be json or text"), ("text", {"prompt": "names"}, "prompt isn't"),
        ("text", {"file": ("blob", b"x")}, "must end in its type"), ("text", {"stream": True}, "stream must be false"),
        ("text", {"model": "acme/cohere-transcribe"}, "needs the speech's language"),
    ])
    def test_what_wouldnt_be_honored_is_refused(self, desktop, laptop, kind, options, says):
        for mac in (desktop, laptop):
            api = client_for(mac)
            with pytest.raises(openai.BadRequestError, match=says):
                if kind == "image":
                    api.images.generate(**{"prompt": "x", **options})
                elif kind == "edit":
                    api.images.edit(**{"prompt": "x", "image": ("a.png", png()), **options})
                elif kind == "speech":
                    api.audio.speech.create(**{"model": "tts", "voice": "male", "input": "x", **options})
                else:
                    api.audio.transcriptions.create(**{"model": "transcription", "file": SPEECH, **options})
        assert not desktop.logged() and not laptop.logged()

    @pytest.mark.parametrize("model", ["gpt-image-1", "acme/chatterbox", "talker:8b", "painter", "embedding"])
    def test_a_model_for_something_else_is_never_swapped(self, api, model):
        with pytest.raises(openai.NotFoundError, match="or the job 'image_gen'"):
            api.images.generate(model=model, prompt="x")

    def test_a_broken_form_is_an_error_not_a_crash(self, desktop):
        host, port = desktop.url.removeprefix("http://").split(":")
        with socket.create_connection((host, int(port))) as connection:
            connection.sendall(b"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4\r\n"
                               b"Content-Type: multipart/form-data\r\nAuthorization: Bearer " + TOKEN.encode()
                               + b"\r\nConnection: close\r\n\r\nnope")
            reply = connection.makefile("rb").read()
        assert reply.startswith(b"HTTP/1.1 400") and b"The form can't be read" in reply


class TestBetweenMacs:
    def test_the_desktop_does_the_work_and_logs_it_under_the_laptop_and_app(self, desktop, laptop):
        api = client_for(laptop, default_headers={"X-SP-App": "album"})
        api.images.generate(prompt="a boat")
        api.images.edit(image=("a.png", png()), prompt="b")
        api.audio.speech.create(model="tts", voice="male", input="c")
        api.audio.transcriptions.create(model="transcription", file=SPEECH, language="fr")
        assert wait_for(lambda: len(desktop.logged()) == 4)
        assert {(r["machine"], r["app"], r["source"], r["status"]) for r in desktop.logged()} == {
            ("little-mac", "album", "api", "ok")}
        assert [r["tool"] for r in desktop.logged()] == ["image", "image_edit", "tts", "transcribe"]
        assert not laptop.logged()
        assert not files_in_use(desktop) and not files_in_use(laptop)

    def test_with_the_desktop_away_it_runs_here_and_says_so(self, laptop):
        laptop.route(state="remote", desktop_name="big-mac", desktop_url="http://127.0.0.1:1")
        reply = client_for(laptop).images.with_raw_response.edit(image=io.BytesIO(png()), prompt="b")
        assert b64decode(reply.parse().data[0].b64_json) == b"drawn:b"
        assert reply.headers["x-sp-served-by"] == "little-mac"
        assert "big-mac couldn't take it" in reply.headers["x-sp-fallback-reason"]

    def test_work_the_desktop_had_begun_isnt_done_again(self, laptop):
        with socket.create_server(("127.0.0.1", 0)) as listener:
            def desktop() -> None:
                connection, _ = listener.accept()
                with connection:
                    connection.recv(1 << 16)
                    connection.sendall(b"HTTP/1.1 200 OK\r\n\r\n\n\n")
            threading.Thread(target=desktop, daemon=True).start()
            laptop.route(state="remote", desktop_name="big-mac",
                         desktop_url=f"http://127.0.0.1:{listener.getsockname()[1]}")
            with pytest.raises(openai.APIStatusError, match="broke off while it was working") as error:
                client_for(laptop).images.generate(prompt="x")
        assert (error.value.status_code, error.value.code) == (502, "connection_lost")
        assert not laptop.logged()

    def test_what_this_mac_doesnt_have_is_unavailable(self, laptop):
        laptop.route(state="fallback", desktop_name="big-mac", reason="big-mac is asleep")
        with pytest.raises(openai.InternalServerError, match="big-mac is asleep, and acme/big-only isn't") as error:
            client_for(laptop).images.generate(model="acme/big-only", prompt="x")
        assert error.value.code == "model_unavailable"

    def test_a_desktop_whose_backend_is_down_leaves_it_to_this_mac(self, desktop, laptop):
        """The same refusal then comes from here, since nothing serves Whisper here either."""
        desktop.route(state="local")
        laptop.route(state="remote", desktop_name="other-mac", desktop_url=laptop.url)
        with pytest.raises(openai.InternalServerError, match="cannot connect to") as error:
            client_for(laptop).audio.transcriptions.create(model="transcription", file=SPEECH)
        assert error.value.code == "backend_unreachable"
        assert "other-mac couldn't take it" in laptop.log()

    def test_a_model_only_this_mac_has_runs_here(self, laptop):
        reply = client_for(laptop).images.with_raw_response.generate(model="acme/little-only", prompt="x")
        assert reply.headers["x-sp-served-by"] == "little-mac"

    def test_a_drawing_slower_than_the_silence_limit_is_waited_for(self, laptop):
        assert SILENCE_LIMIT_S < 2, "how long the stand-in takes"
        reply = client_for(laptop).images.with_raw_response.generate(prompt="slow")
        assert reply.headers["x-sp-served-by"] == "big-mac"

    def test_an_app_that_leaves_lets_the_next_job_start_once_the_drawing_ends(self, desktop, laptop):
        with ThreadPoolExecutor(1) as pool:
            gone = pool.submit(client_for(laptop, max_retries=0).with_options(timeout=0.8).images.generate, prompt="slow")
            with pytest.raises(openai.APITimeoutError):
                gone.result()
        assert files_in_use(desktop), "mflux can't be stopped, and the next image waits for it"
        client_for(laptop).images.generate(prompt="next")
        assert wait_for(lambda: not files_in_use(desktop))
        assert "Traceback" not in desktop.log() + laptop.log()

    def test_models_lists_what_both_macs_can_do(self, laptop):
        listed = {m.id: (m.root, m.owned_by) for m in client_for(laptop).models.list()}
        assert {listed[job] for job in ("image_gen", "image_edit")} == {("acme/painter", "big-mac")}
        assert listed["transcription"] == ("acme/cohere-transcribe", "big-mac")
        assert listed["tts"] == ("acme/chatterbox", "big-mac")
        assert listed["whisper-small"] == ("whisper-small", "big-mac")
        assert listed["acme/little-only"] == ("acme/little-only", "little-mac")
