"""The local API, driven by the real OpenAI client against two real servers
(tests/_two_macs.py)."""

import contextlib
import json
import shutil
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

openai = pytest.importorskip("openai")

from tests._two_macs import (  # noqa: E402
    HEARTBEAT_S, SILENCE_LIMIT_S, TOKEN, Backend, Mac, wait_for,
)

RED = "data:image/png;base64,iVBORw0KGgo="
WEATHER = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}}]
HI = [{"role": "user", "content": "hi"}]

OLLAMA_MODELS = {
    "thinker:27b": ["completion", "tools", "thinking"],
    "seer:27b": ["completion", "vision", "tools", "thinking"],
    "plain:8b": ["completion"],
    "embedder:8b": ["embedding"],
}
PICKS = {"code": "thinker:27b", "general": "glm-5.2", "reasoning": "thinker:27b",
         "long_context": "gone:70b", "vision": "seer:27b", "embedding": "embedder:8b",
         "unfiltered": "freeform"}


@pytest.fixture(scope="module")
def macs(tmp_path_factory):
    if shutil.which("uv") is None:
        pytest.skip("requires uv")
    no_ds4 = Backend("ds4", [])
    no_ds4.close()
    desktop = Mac("big-mac", tmp_path_factory.mktemp("desktop"), Backend("ollama", OLLAMA_MODELS),
                   Backend("mlx", ["freeform"]), Backend("ds4", ["glm-5.2"]), PICKS)
    laptop = Mac("little-mac", tmp_path_factory.mktemp("laptop"),
                  Backend("ollama", {"thinker:27b": ["completion", "tools", "thinking"],
                                      "plain:8b": ["completion"], "only-here:1b": ["completion"],
                                      "small-embedder:300m": ["embedding"]}),
                  Backend("mlx", []), no_ds4,
                  {"general": "thinker:27b", "code": "plain:8b", "embedding": "small-embedder:300m"})
    try:
        desktop.wait()
        laptop.wait()
        yield desktop, laptop
    finally:
        desktop.stop()
        laptop.stop()


@pytest.fixture
def desktop(macs):
    macs[0].reset()
    return macs[0]


@pytest.fixture
def laptop(macs, desktop):
    """A laptop in Remote, using the desktop."""
    macs[1].reset()
    macs[1].route(state="remote", desktop_name="big-mac", desktop_url=desktop.url,
                  embedding="embedder:8b")
    return macs[1]


def client_for(mac: Mac, **options) -> "openai.OpenAI":
    return openai.OpenAI(base_url=f"{mac.url}/v1", api_key=TOKEN, timeout=20, **options)


def ask(mac: Mac, model: str = "code", *, stream: bool = False, messages=None, **options):
    """(text, finish_reason, model, message or None) for either kind of request."""
    reply = client_for(mac).chat.completions.create(
        model=model, messages=messages or HI, stream=stream, **options)
    if not stream:
        choice = reply.choices[0]
        return choice.message.content, choice.finish_reason, reply.model, choice.message
    text, finish, name = "", None, None
    for chunk in reply:
        name = chunk.model
        if chunk.choices:
            text += chunk.choices[0].delta.content or ""
            finish = chunk.choices[0].finish_reason or finish
    return text, finish, name, None


both_ways = pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])


class TestNamingAModel:
    @both_ways
    def test_a_job_runs_on_the_profiles_pick_and_the_reply_names_it(self, desktop, stream):
        assert ask(desktop, "code", stream=stream)[:3] == ("hello there", "stop", "thinker:27b")
        assert desktop.ollama.chats()[0]["model"] == "thinker:27b"

    @both_ways
    def test_an_exact_name_works(self, desktop, stream):
        assert ask(desktop, "plain:8b", stream=stream)[2] == "plain:8b"

    @pytest.mark.parametrize("name", ["thinker", "nothing:1b", "gone:70b"])
    def test_a_name_that_isnt_exact_is_never_swapped(self, desktop, name):
        with pytest.raises(openai.NotFoundError, match="code, general"):
            ask(desktop, name)
        assert not desktop.ollama.chats()

    @pytest.mark.parametrize("name", ["big-chat", "whisper-small"])
    def test_an_mlx_model_it_would_have_to_download_or_that_cant_chat_is_refused(self, desktop, name):
        with pytest.raises(openai.NotFoundError):
            ask(desktop, name)
        assert not desktop.mlx.chats()
        assert ask(desktop, "small-chat")[2] == "small-chat"
        assert "big-chat" not in {m.id for m in client_for(desktop).models.list()}

    @pytest.mark.parametrize("job", ["long_context", "translation"])
    def test_a_job_without_its_model_is_an_error(self, desktop, job):
        with pytest.raises(openai.InternalServerError) as error:
            ask(desktop, job)
        assert error.value.status_code == 503 and error.value.code == "model_unavailable"

    def test_models_lists_jobs_with_what_they_mean(self, desktop):
        listed = {m.id: m.root for m in client_for(desktop).models.list()}
        assert listed["code"] == "thinker:27b" and listed["plain:8b"] == "plain:8b"
        assert "long_context" not in listed, "its model isn't installed"
        assert "thinker" not in listed, "a shorthand isn't an exact name"


class TestWhatOllamaIsAsked:
    def asked(self, mac: Mac, model: str = "code", **options) -> dict:
        ask(mac, model, **options)
        return mac.ollama.chats()[-1]

    def test_thinking_is_off_unless_asked_for(self, desktop):
        assert self.asked(desktop)["reasoning_effort"] == "none"
        assert self.asked(desktop, reasoning_effort="low")["reasoning_effort"] == "low"
        assert "reasoning_effort" not in self.asked(desktop, "reasoning")
        assert self.asked(desktop, "reasoning", reasoning_effort="none")["reasoning_effort"] == "none"

    def test_a_model_that_cant_think_isnt_asked_to(self, desktop):
        # Ollama answers 400 to any other effort for such a model.
        assert self.asked(desktop, "plain:8b", reasoning_effort="low").get(
            "reasoning_effort", "none") == "none"

    def test_output_is_capped_by_either_name(self, desktop):
        assert self.asked(desktop)["max_tokens"] == 8192
        assert self.asked(desktop, max_tokens=9)["max_tokens"] == 9
        asked = self.asked(desktop, max_completion_tokens=9)
        assert asked["max_tokens"] == 9 and "max_completion_tokens" not in asked

    def test_tool_choice_none_leaves_the_tools_out(self, desktop):
        assert "tools" not in self.asked(desktop, tools=WEATHER, tool_choice="none")
        assert self.asked(desktop, tools=WEATHER)["tools"] == WEATHER


class TestRefusals:
    @pytest.mark.parametrize("model, options, says", [
        ("code", {"n": 2}, "n=1"),
        ("general", {"response_format": {"type": "json_object"}}, "response_format"),
        ("general", {"logprobs": True}, "logprobs"),
        ("code", {"logit_bias": {"5": 1}}, "logit_bias"),
        ("code", {"tools": WEATHER, "tool_choice": {"type": "allowed_tools", "allowed_tools": {
            "mode": "auto", "tools": WEATHER}}}, "allowed_tools"),
        ("code", {"extra_body": {"stream_options": "yes"}}, "stream_options"),
        ("code", {"extra_body": {"response_format": "json"}}, "response_format"),
        ("unfiltered", {"tools": WEATHER}, "tools"),
        ("unfiltered", {"response_format": {"type": "json_object"}}, "response_format"),
        ("unfiltered", {"reasoning_effort": "high"}, "reasoning_effort"),
        ("embedding", {}, "embedding model"),
    ])
    def test_what_a_backend_would_ignore_is_refused_before_it_is_asked(
            self, desktop, model, options, says):
        with pytest.raises(openai.BadRequestError, match=says):
            ask(desktop, model, **options)
        assert not any(b.chats() for b in (desktop.ollama, desktop.mlx, desktop.ds4))

    @pytest.mark.parametrize("url", ["file:///etc/hosts", "/etc/hosts", "http://127.0.0.1:8003/x",
                                     "https://example.com/a.png"])
    def test_an_image_address_is_never_opened(self, desktop, url):
        with pytest.raises(openai.BadRequestError, match="aren't opened"):
            ask(desktop, "vision", messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}}]}])

    @pytest.mark.parametrize("model", ["general", "unfiltered", "code"])
    def test_an_image_is_only_for_a_model_that_sees(self, desktop, model):
        image = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": RED}}]}]
        with pytest.raises(openai.BadRequestError, match="can't read images"):
            ask(desktop, model, messages=image)
        assert ask(desktop, "vision", messages=image)[0] == "hello there"

    def test_the_token_is_required_and_web_pages_get_nothing(self, desktop):
        for key in ("wrong", "ключ"):
            request = urllib.request.Request(f"{desktop.url}/v1/models", headers={
                "Authorization": f"Bearer {key}".encode().decode("latin-1"),
                "Origin": "https://example.com"})
            with pytest.raises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(request, timeout=5)
            assert refused.value.code == 401
            assert "invalid_api_key" in refused.value.read().decode()
            assert not [h for h in refused.value.headers if h.lower().startswith("access-control")]

    def test_a_route_that_isnt_served_says_what_is(self, desktop):
        with pytest.raises(openai.NotFoundError, match="/v1/chat/completions"):
            client_for(desktop).responses.create(model="code", input="hi")


class TestReplies:
    @both_ways
    def test_a_required_tool_that_isnt_called_is_an_error(self, desktop, stream):
        with pytest.raises(openai.APIError, match="without calling get_weather"):
            ask(desktop, stream=stream, tools=WEATHER, tool_choice={
                "type": "function", "function": {"name": "get_weather"}})
        assert len(desktop.ollama.chats()) == 1, "the client must not send it again"

    @both_ways
    def test_a_required_tool_that_is_called_passes(self, desktop, stream):
        desktop.ollama.message = {"content": "", "tool_calls": [{
            "id": "t1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]}
        desktop.ollama.finish = "tool_calls"
        desktop.ds4.message, desktop.ds4.finish = desktop.ollama.message, "tool_calls"
        for model in ("code", "general"):
            assert ask(desktop, model, stream=stream, tools=WEATHER,
                       tool_choice="required")[1] == "tool_calls"

    @both_ways
    def test_parallel_tool_calls_off_gives_one_call(self, desktop, stream):
        # Ollama makes as many as it likes.
        desktop.ollama.finish = "tool_calls"
        desktop.ollama.message = {"content": "", "tool_calls": [
            {"id": f"t{i}", "type": "function", "function": {
                "name": "get_weather", "arguments": json.dumps({"city": city})}}
            for i, city in enumerate(("Paris", "Rome", "Oslo"))]}

        def cities(**options):
            reply = client_for(desktop).chat.completions.create(
                model="code", messages=HI, tools=WEATHER, stream=stream, **options)
            calls = (reply.choices[0].message.tool_calls if not stream else
                     [c for chunk in reply if chunk.choices for c in chunk.choices[0].delta.tool_calls or []])
            return [json.loads(c.function.arguments)["city"] for c in calls]
        assert cities() == ["Paris", "Rome", "Oslo"]
        assert cities(parallel_tool_calls=False) == ["Paris"]

    def test_half_an_emoji_is_no_reason_to_fail(self, desktop):
        # What JavaScript sends after cutting a text in the middle of one.
        request = urllib.request.Request(f"{desktop.url}/v1/chat/completions", (
            b'{"model": "code", "messages": [{"role": "user", "content": "caf\\u00e9 \\ud83d\\ude00 \\ud83d"}]}'),
            {"Authorization": f"Bearer {TOKEN}"})
        assert urllib.request.urlopen(request, timeout=10).status == 200
        assert desktop.ollama.chats()[0]["messages"][0]["content"] == "caf\u00e9 \U0001f600 ?"

    @both_ways
    @pytest.mark.parametrize("stop, text", [("lo th", "hel"), (["zzz", "there"], "hello "),
                                            ("therefore", "hello there"), ("h", "")])
    def test_stop_cuts_the_reply(self, desktop, stream, stop, text):
        # Ollama's MLX-engine models ignore it.
        assert ask(desktop, stream=stream, stop=stop)[:2] == (text, "stop")

    @pytest.mark.parametrize("model", ["general", "vision"])
    def test_stop_never_reaches_a_model_that_is_thinking(self, desktop, model):
        # They apply it to the thinking as well. ds4 then returned the first
        # half of its thoughts as the answer, and Ollama an empty one.
        ask(desktop, model, stop="5", reasoning_effort="high")
        ask(desktop, model, stop="5")
        thinking, answering = (desktop.ds4 if model == "general" else desktop.ollama).chats()
        assert "stop" not in thinking and answering["stop"] == "5"

    def test_a_streamed_reply_that_reached_its_stop_ends_the_work(self, desktop):
        desktop.ollama.message = {"content": "stop here" + "x" * 400}
        desktop.ollama.gap_s = 0.02
        assert ask(desktop, stream=True, stop="here")[0] == "stop "
        assert desktop.ollama.left.wait(5)

    def test_usage_is_streamed_only_when_asked_for(self, desktop):
        def usages(**options):
            return [c.usage for c in client_for(desktop).chat.completions.create(
                model="code", messages=HI, stream=True, **options) if c.usage or not c.choices]
        assert usages() == []
        assert [u.total_tokens for u in usages(stream_options={"include_usage": True})] == [12]

    @both_ways
    def test_mlx_running_out_of_tokens_says_so(self, desktop, stream):
        assert ask(desktop, "unfiltered", stream=stream, max_tokens=5)[1] == "length"
        assert ask(desktop, "unfiltered", stream=stream, max_tokens=6)[1] == "stop"
        assert desktop.mlx.chats()[0]["chat_template_kwargs"] == {"enable_thinking": False}

    @both_ways
    def test_odd_characters_from_ds4_survive(self, desktop, stream):
        # U+2028 is legal in JSON text, and httpx's own line reader splits on it.
        desktop.ds4.message = {"content": "a\x07b c\x85d"}
        assert ask(desktop, "general", stream=stream)[0] == "a\x07b c\x85d"
        assert desktop.ds4.chats()[0]["thinking"] == {"type": "disabled"}

    def test_ds4_reasoning_never_lands_in_the_answer(self, desktop):
        desktop.ds4.message = {"content": "51", "reasoning_content": "17 times 3"}
        message = ask(desktop, "general", reasoning_effort="high")[3]
        assert (message.content, message.reasoning) == ("51", "17 times 3")
        desktop.ds4.message, desktop.ds4.finish = {"content": "17 times"}, "length"
        message = ask(desktop, "general", reasoning_effort="high")[3]
        assert (message.content, message.reasoning) == ("", "17 times")


class TestLongPrompts:
    def test_a_prompt_too_long_is_refused_not_shortened(self, desktop):
        with pytest.raises(openai.BadRequestError, match="6000 tokens") as error:
            ask(desktop, "plain:8b", messages=[{"role": "user", "content": "word " * 6000}])
        assert error.value.code == "context_length_exceeded"
        assert not desktop.ollama.chats()

    @both_ways
    def test_ds4s_own_refusal_gets_the_same_code(self, desktop, stream):
        desktop.ds4.refusal = ("Prompt has 200025 tokens, but the configured context size "
                               "is 131072 tokens")
        with pytest.raises(openai.BadRequestError, match="200025 tokens") as error:
            ask(desktop, "general", stream=stream)
        assert error.value.code == "context_length_exceeded"

    def test_one_that_must_fit_isnt_checked(self, desktop):
        ask(desktop, "plain:8b", messages=[{"role": "user", "content": "word " * 900}])
        assert [path for path, _ in desktop.ollama.asked] == ["/v1/chat/completions"]


class TestEmbeddings:
    @pytest.mark.parametrize("options", [{}, {"encoding_format": "float"}])
    def test_vectors_arrive_in_order(self, desktop, options):
        reply = client_for(desktop).embeddings.create(model="embedding", input=["a", "bcd"], **options)
        assert [item.embedding for item in reply.data] == [[0.25, 1.0], [0.25, 3.0]]
        assert (reply.model, reply.usage.prompt_tokens) == ("embedder:8b", 2)

    @pytest.mark.parametrize("given, says", [
        ("word " * 6000, "6000 tokens"), ([[1, 2, 3]], "check_embedding_ctx_length"), ([], "input")])
    def test_bad_input_is_refused(self, desktop, given, says):
        with pytest.raises(openai.BadRequestError, match=says):
            client_for(desktop).embeddings.create(model="embedding", input=given)

    def test_a_chat_model_is_refused(self, desktop):
        with pytest.raises(openai.BadRequestError, match="isn't an embedding model"):
            client_for(desktop).embeddings.create(model="code", input="a")


class TestSlowAndBroken:
    def test_a_backend_that_breaks_mid_stream_raises(self, desktop):
        desktop.ollama.break_after = 4
        with pytest.raises(openai.APIError, match="runner crashed"):
            ask(desktop, stream=True)
        assert len(desktop.ollama.chats()) == 1

    def test_an_error_after_a_slow_start_still_raises(self, desktop):
        desktop.ollama.delay_s, desktop.ollama.break_after = HEARTBEAT_S * 3, 0
        with pytest.raises(openai.APIError, match="runner crashed"):
            ask(desktop, stream=True)

    def test_an_app_that_stops_reading_ends_the_work(self, desktop):
        desktop.ollama.message, desktop.ollama.gap_s = {"content": "x" * 400}, 0.05
        client = client_for(desktop)
        next(iter(client.chat.completions.create(model="code", messages=HI, stream=True)))
        client.close()
        assert desktop.ollama.left.wait(5)
        assert wait_for(lambda: [r["status"] for r in desktop.logged()] == ["cancelled"]), desktop.log()
        desktop.ollama.gap_s = 0
        ask(desktop)
        assert "Traceback" not in desktop.log(), desktop.log()

    def test_an_app_that_gives_up_waiting_ends_the_work(self, desktop):
        desktop.ollama.delay_s = 3
        with pytest.raises(openai.APITimeoutError):
            client_for(desktop, max_retries=0).with_options(timeout=0.5).chat.completions.create(
                model="code", messages=HI)
        assert wait_for(lambda: [r["status"] for r in desktop.logged()] == ["cancelled"], 2), desktop.log()
        desktop.ollama.delay_s = 0
        ask(desktop)
        assert "Traceback" not in desktop.log(), desktop.log()


class TestLogging:
    def test_tokens_machine_and_app_are_recorded(self, desktop):
        ask(desktop, stream=True, extra_headers={"X-SP-App": "my-app"})
        assert wait_for(desktop.logged)
        row, = desktop.logged()
        assert {k: row[k] for k in ("tool", "model", "source", "status", "machine", "app",
                                    "input_tokens", "output_tokens")} == {
            "tool": "api-chat", "model": "thinker:27b", "source": "api", "status": "ok",
            "machine": "big-mac", "app": "my-app", "input_tokens": 7, "output_tokens": 5}


class _HalfDesktop:
    """A desktop that answers with exactly these bytes, then goes quiet or away."""

    def __init__(self, *answer: bytes, stay: bool):
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}"
        self._answer, self._stay, self._open = answer, stay, []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        with contextlib.suppress(OSError):
            while True:
                connection, _ = self._listener.accept()
                connection.recv(65536)
                for part in self._answer:
                    connection.sendall(part)
                    time.sleep(HEARTBEAT_S * 2 if len(self._answer) > 1 else 0)
                if self._stay:
                    self._open.append(connection)
                else:
                    connection.close()

    def close(self) -> None:
        self._listener.close()
        for connection in self._open:
            connection.close()


FRAMED = b"HTTP/1.1 200 OK\r\nconnection: close\r\n\r\n\n"
HEAD = (b'{"status": 200, "headers": {"content-type": "%s"}, "length": %s}\n')
CHUNK = (b'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m",'
         b'"choices":[{"index":0,"delta":{"content":"half "}}]}\n\n')


END = (b'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m",'
       b'"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')


class TestRemote:
    @both_ways
    def test_the_desktop_answers_as_it_would_directly(self, desktop, laptop, stream):
        direct = ask(desktop, "general", stream=stream)
        assert ask(laptop, "general", stream=stream) == direct
        assert direct[:3] == ("hello there", "stop", "glm-5.2")
        assert not laptop.ollama.chats()
        raw = client_for(laptop).chat.completions.with_raw_response.create(
            model="general", messages=HI, stream=stream)
        assert raw.headers["x-sp-served-by"] == "big-mac"
        assert "x-sp-fallback-reason" not in raw.headers

    def test_the_desktop_logs_it_under_the_laptops_name(self, desktop, laptop):
        ask(laptop, extra_headers={"X-SP-App": "my-app"})
        assert wait_for(desktop.logged)
        assert [(r["machine"], r["app"]) for r in desktop.logged()] == [("little-mac", "my-app")]
        assert laptop.logged() == []

    def test_embeddings_and_errors_travel(self, desktop, laptop):
        assert client_for(laptop).embeddings.create(model="embedding", input="abc").model == "embedder:8b"
        with pytest.raises(openai.BadRequestError, match="n=1") as error:
            ask(laptop, n=2)
        assert error.value.response.headers["x-sp-served-by"] == "big-mac"
        assert not laptop.ollama.chats()

    @both_ways
    def test_a_model_slower_than_the_silence_limit_is_waited_for(self, desktop, laptop, stream):
        desktop.ollama.delay_s = SILENCE_LIMIT_S * 2
        assert ask(laptop, stream=stream)[0] == "hello there"
        assert len(desktop.ollama.chats()) == 1 and not laptop.ollama.chats()

    def test_an_app_that_leaves_stops_the_work_on_the_desktop(self, desktop, laptop):
        desktop.ollama.message, desktop.ollama.gap_s = {"content": "x" * 400}, 0.05
        client = client_for(laptop)
        next(iter(client.chat.completions.create(model="code", messages=HI, stream=True)))
        client.close()
        assert desktop.ollama.left.wait(5)
        assert wait_for(lambda: [r["status"] for r in desktop.logged()] == ["cancelled"])

    def test_both_macs_report_the_work_in_flight(self, desktop, laptop):
        """The menu bar holds off an update while either count is above 0."""
        def busy(mac):
            request = urllib.request.Request(f"{mac.url}/gpu", headers={"Authorization": f"Bearer {TOKEN}"})
            counts = json.load(urllib.request.urlopen(request, timeout=5))
            return {name for name, backend in counts.items() if backend["active"]}
        desktop.ollama.message, desktop.ollama.gap_s = {"content": "x" * 400}, 0.05
        client = client_for(laptop)
        next(iter(client.chat.completions.create(model="code", messages=HI, stream=True)))
        assert (busy(laptop), busy(desktop)) == ({"desktop"}, {"ollama"})
        client.close()
        assert wait_for(lambda: not busy(laptop) and not busy(desktop))

    def test_a_slow_link_that_splits_an_event_does_no_harm(self, laptop):
        """The laptop's own heartbeat used to land between the two halves."""
        middle = len(CHUNK) // 2
        fake = _HalfDesktop(FRAMED + HEAD % (b"text/event-stream", b"null") + CHUNK + CHUNK[:middle],
                            CHUNK[middle:] + END, stay=False)
        laptop.route(state="remote", desktop_name="big-mac", desktop_url=fake.url)
        assert ask(laptop, stream=True)[:2] == ("half half ", "stop")
        fake.close()

    def test_a_forwarded_request_is_never_sent_on(self, desktop, laptop):
        desktop.route(state="remote", desktop_name="big-mac", desktop_url=desktop.url)
        assert ask(laptop)[0] == "hello there"
        assert len(desktop.ollama.chats()) == 1

    def test_models_lists_both_macs(self, laptop):
        listed = {m.id: (m.root, m.owned_by) for m in client_for(laptop).models.list()}
        assert listed["code"] == ("thinker:27b", "big-mac")
        assert listed["only-here:1b"] == ("only-here:1b", "little-mac")
        assert listed["plain:8b"][1] == "big-mac"


class TestRemoteFailures:
    @pytest.fixture
    def broken(self, laptop, request):
        """Point the laptop at a desktop that fails the given way."""
        answer, stay = request.param
        fake = _HalfDesktop(answer, stay=stay)
        laptop.route(state="remote", desktop_name="big-mac", desktop_url=fake.url,
                     embedding="embedder:8b")
        yield laptop
        fake.close()

    never_began = pytest.mark.parametrize("broken", [
        (b"", False), (b"", True), (FRAMED, False), (FRAMED, True),
        (b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n", False),
        (b'HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\n\r\n', False),
    ], indirect=True, ids=["hangs up", "silent", "hangs up after 200", "silent after 200",
                           "older version", "token refused"])

    @never_began
    def test_a_job_runs_here_and_says_so(self, broken):
        raw = client_for(broken).chat.completions.with_raw_response.create(model="general", messages=HI)
        assert raw.parse().model == "thinker:27b", "this Mac's pick, not the desktop's"
        assert raw.headers["x-sp-served-by"] == "little-mac"
        assert raw.headers["x-sp-fallback-reason"].startswith(
            ("big-mac couldn't take it (", "the connection to big-mac broke off ("))

    @pytest.mark.parametrize("broken", [(b"", False)], indirect=True)
    def test_an_exact_name_runs_here_only_if_its_the_same_model(self, broken):
        assert ask(broken, "plain:8b")[2] == "plain:8b"
        with pytest.raises(openai.InternalServerError, match="glm-5.2 isn't available on this Mac") as e:
            ask(broken, "glm-5.2")
        assert e.value.status_code == 503

    @pytest.mark.parametrize("state", ["remote", "fallback"])
    def test_embeddings_never_change_model(self, desktop, laptop, state):
        def embed(desktops_model):
            laptop.route(state=state, reason="big-mac is unreachable", desktop_name="big-mac",
                         desktop_url="http://127.0.0.1:1", embedding=desktops_model)
            return client_for(laptop).embeddings.create(model="embedding", input="a").model
        with pytest.raises(openai.InternalServerError, match="embedder:8b isn't available"):
            embed("embedder:8b")
        with pytest.raises(openai.InternalServerError, match="isn't available"):
            embed("")
        assert embed("small-embedder:300m") == "small-embedder:300m"

    def test_the_menu_bars_reason_is_passed_on(self, laptop):
        laptop.route(state="fallback", reason="big-mac is unreachable", desktop_name="big-mac")
        raw = client_for(laptop).chat.completions.with_raw_response.create(model="code", messages=HI)
        assert raw.headers["x-sp-fallback-reason"] == "big-mac is unreachable"
        laptop.route(state="local")
        raw = client_for(laptop).chat.completions.with_raw_response.create(model="code", messages=HI)
        assert "x-sp-fallback-reason" not in raw.headers

    def test_a_model_only_this_mac_has_runs_here(self, desktop, laptop):
        assert ask(laptop, "only-here:1b")[2] == "only-here:1b"
        with pytest.raises(openai.NotFoundError):
            ask(laptop, "nowhere:1b")

    @pytest.mark.parametrize("broken", [
        (FRAMED + HEAD % (b"text/event-stream", b"null") + CHUNK, False),
        (FRAMED + HEAD % (b"text/event-stream", b"null") + CHUNK, True),
        (FRAMED + HEAD % (b"text/event-stream", b"null") + CHUNK + CHUNK[:50], False),
    ], indirect=True, ids=["hangs up", "silent", "hangs up mid-event"])
    def test_a_stream_that_breaks_off_raises(self, broken):
        with pytest.raises(openai.APIError, match="broke off"):
            ask(broken, stream=True)
        assert not broken.ollama.chats(), "half the reply is out; it must not start over"

    @pytest.mark.parametrize("broken", [
        (FRAMED + HEAD % (b"application/json", b"500") + b'{"half":', False)], indirect=True)
    def test_a_whole_reply_that_breaks_off_is_an_error(self, broken):
        with pytest.raises(openai.InternalServerError, match="broke off") as error:
            ask(broken)
        assert error.value.status_code == 502 and not broken.ollama.chats()
