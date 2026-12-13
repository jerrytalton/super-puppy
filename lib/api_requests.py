"""What the local API (lib/local_api.py) accepts, and how it makes Ollama, ds4
and MLX behave the way an OpenAI client expects.

Each backend ignores some standard options without saying so. The API either
makes the option work or refuses the request: an app that asks for JSON and
gets prose fails somewhere far from the cause.
"""

import base64
import json
import struct
from dataclasses import dataclass, field
from typing import Any

from lib.models import LLM_BACKENDS, ollama_sampling

JOBS = ("code", "general", "reasoning", "long_context", "translation",
        "vision", "embedding", "unfiltered")

# MLX otherwise allows 1,000,000 tokens and ds4 393,216, and both keep
# generating after the caller leaves, blocking everyone else.
DEFAULT_MAX_TOKENS = 8192


class ApiError(Exception):
    def __init__(self, status: int, message: str, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code

    def body(self) -> dict[str, Any]:
        kind = ("authentication_error" if self.status == 401
                else "invalid_request_error" if self.status < 500 else "server_error")
        return {"error": {"message": str(self), "type": kind, "param": None, "code": self.code}}


@dataclass(frozen=True)
class Target:
    """The model a request will run on."""
    name: str
    backend: str
    job: str | None = None
    vision: bool = False
    capabilities: tuple[str, ...] = ()

    def lacks(self, capability: str) -> bool:
        """False when the capabilities aren't known: let the backend judge."""
        return bool(self.capabilities) and capability not in self.capabilities


def _installed_name(name: str, models: dict[str, dict]) -> str | None:
    # An untagged Ollama name in the table is a shorthand for whichever tag
    # was found first, so it isn't an exact name.
    if name in models and (models[name]["backend"] != "ollama" or ":" in name):
        return name if models[name].get("can_chat", True) else None
    if ":" not in name and f"{name}:latest" in models:
        return f"{name}:latest"
    return None


def find_model(requested: object, models: dict[str, dict], picks: dict[str, str]) -> Target:
    """The exact model a request names, or the active profile's pick for a job.
    Never a substitute, unlike the tools' picker."""
    if not isinstance(requested, str) or not requested:
        raise ApiError(400, f"Name a model, or one of these jobs: {', '.join(JOBS)}.")
    job = requested if requested in JOBS else None
    wanted = picks.get(requested) if job else requested
    if job and not wanted:
        raise ApiError(503, f"The active profile has no model for the job '{job}'.",
                       "model_unavailable")
    name = _installed_name(str(wanted), models)
    if name is None and job:
        raise ApiError(503, f"The job '{job}' uses {wanted}, which isn't available right now.",
                       "model_unavailable")
    if name is None or models[name]["backend"] not in LLM_BACKENDS:
        raise ApiError(404, f"There is no chat or embedding model named '{requested}'. Use a name "
                            f"from /v1/models, or one of these jobs: {', '.join(JOBS)}.",
                       "model_not_found")
    info = models[name]
    return Target(name, info["backend"], job, bool(info.get("vision")),
                  tuple(info.get("capabilities") or ()))


@dataclass
class Chat:
    """A chat request, ready for its backend."""
    body: dict[str, Any]
    target: Target
    max_tokens: int
    stream: bool
    wants_usage: bool
    thinks: bool
    stops: list[str] = field(default_factory=list)
    # A tool name, or "" for any tool; None when the model may answer in text.
    required_tool: str | None = None
    one_tool_call: bool = False


def _max_tokens(body: dict[str, Any]) -> int:
    asked = body.get("max_completion_tokens")
    asked = body.get("max_tokens") if asked is None else asked
    if asked is None:
        return DEFAULT_MAX_TOKENS
    if not isinstance(asked, int) or isinstance(asked, bool) or asked < 1:
        raise ApiError(400, "max_tokens must be a whole number above 0.")
    return asked


def _stops(body: dict[str, Any]) -> list[str]:
    stop = body.get("stop")
    stops = [stop] if isinstance(stop, str) else (stop or [])
    if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
        raise ApiError(400, "stop must be text or a list of texts.")
    return [s for s in stops if s]


def _required_tool(body: dict[str, Any]) -> str | None:
    choice = body.get("tool_choice")
    if choice == "required":
        return ""
    if isinstance(choice, dict):
        function = choice.get("function")
        if choice.get("type") != "function" or not isinstance(function, dict) or not function.get("name"):
            raise ApiError(400, f"tool_choice of type '{choice.get('type')}' isn't supported. Use auto, "
                                "none, required, or one function's name, and send only the tools "
                                "the model may call.")
        return str(function["name"])
    return None


def _options(request: dict[str, Any], name: str) -> dict[str, Any]:
    value = request.get(name)
    if value is not None and not isinstance(value, dict):
        raise ApiError(400, f"{name} must be a JSON object.")
    return value or {}


def _parts(message: dict[str, Any]) -> list[Any]:
    content = message.get("content")
    return content if isinstance(content, list) else [{"type": "text", "text": content or ""}]


def _image_url(part: dict[str, Any]) -> str:
    image = part.get("image_url")
    return str((image.get("url") if isinstance(image, dict) else image) or "")


def _check_messages(messages: object, target: Target) -> None:
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        raise ApiError(400, "messages must be a list with at least one message.")
    for message in messages:
        for part in _parts(message):
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "image_url":
                # Anything else would be opened by the Mac running the model:
                # a file on its disk, or an address on its network.
                if not _image_url(part).startswith("data:image/"):
                    raise ApiError(400, "Send images inside the message, as a data:image/... URL. "
                                        "Web addresses and file paths aren't opened.")
                if target.backend != "ollama" or not target.vision:
                    raise ApiError(400, f"{target.name} can't read images. Use the job 'vision'.")
            elif kind != "text":
                raise ApiError(400, f"Message content of type '{kind}' isn't supported. "
                                    "Use text or image_url.")


def length_check(chat: Chat) -> dict[str, Any]:
    """An Ollama /api/chat request with the same prompt, which refuses one too
    long for the model. /v1/chat/completions has no such option, and Ollama's
    GGUF models drop part of the prompt and answer anyway."""
    messages = []
    if chat.body.get("tools"):
        messages.append({"role": "system", "content": json.dumps(chat.body["tools"])})
    for message in chat.body["messages"]:
        parts = _parts(message)
        text = "".join(str(part.get("text") or "") for part in parts if part["type"] == "text")
        if message.get("tool_calls"):
            text += json.dumps(message["tool_calls"])
        images = [_image_url(part).partition("base64,")[2] for part in parts if part["type"] == "image_url"]
        messages.append({"role": message.get("role"), "content": text,
                         **({"images": images} if images else {})})
    return {"model": chat.target.name, "messages": messages, "stream": False, "truncate": False,
            "options": {"num_predict": 1}, **({} if chat.target.lacks("thinking") else {"think": chat.thinks})}


# Generous: the models' own limit for one image.
_IMAGE_TOKENS = 16_384


def most_tokens(check: dict[str, Any]) -> int:
    """More tokens than the prompt can possibly be: no token is under a byte."""
    return sum(len(m["content"].encode("utf-8", "surrogatepass")) + _IMAGE_TOKENS * len(m.get("images", []))
               for m in check["messages"])


def prepare_chat(request: dict[str, Any], target: Target) -> Chat:
    if target.backend == "ollama" and target.lacks("completion"):
        raise ApiError(400, f"{target.name} is an embedding model. Use /v1/embeddings.")
    if (request.get("n") or 1) != 1:
        raise ApiError(400, "Only one answer per request (n=1). Send more requests instead.")
    if request.get("functions") or request.get("function_call"):
        raise ApiError(400, "functions and function_call aren't supported. Use tools and tool_choice.")
    if request.get("logit_bias"):
        raise ApiError(400, "logit_bias isn't supported: the models ignore it.")
    if target.backend != "ollama" and (request.get("logprobs") or request.get("top_logprobs")):
        raise ApiError(400, f"{target.name} doesn't give logprobs. Use an Ollama model from /v1/models.")
    _check_messages(request.get("messages"), target)
    stream_options = _options(request, "stream_options")
    structured = _options(request, "response_format").get("type") not in (None, "text")
    reasoning = request.get("reasoning")
    effort = request.get("reasoning_effort") or (
        reasoning.get("effort") if isinstance(reasoning, dict) else None)
    stream = request.get("stream") is True
    body = {key: value for key, value in request.items()
            if key not in ("max_completion_tokens", "n", "reasoning_effort", "reasoning")}
    if body.get("tool_choice") == "none" or not body.get("tools"):
        body.pop("tools", None)
        body.pop("tool_choice", None)
    chat = Chat(body=body, target=target, max_tokens=_max_tokens(request), stream=stream,
                wants_usage=bool(stream_options.get("include_usage")),
                thinks=effort != "none" if effort else target.job == "reasoning",
                stops=_stops(request), required_tool=_required_tool(body),
                one_tool_call=request.get("parallel_tool_calls") is False)
    body["model"] = target.name
    body["max_tokens"] = chat.max_tokens
    if stream:
        body["stream_options"] = {"include_usage": True}

    if target.backend == "ollama":
        for option, value in ollama_sampling(target.name).items():
            if body.get(option) is None:
                body[option] = value
        if not chat.thinks:
            body["reasoning_effort"] = "none"
        elif effort and not target.lacks("thinking"):
            body["reasoning_effort"] = effort
    elif target.backend == "ds4":
        if structured:
            raise ApiError(400, f"{target.name} ignores response_format. Use another model, such as "
                                "the job 'vision', or ask for JSON in the prompt.")
        if not chat.thinks:
            body["thinking"] = {"type": "disabled"}
    else:
        unsupported = ("tools" if body.get("tools") else "response_format" if structured
                       else "reasoning_effort" if effort and chat.thinks else None)
        if unsupported:
            raise ApiError(400, f"{target.name} runs on the MLX server, which doesn't support "
                                f"{unsupported}. Use an Ollama model from /v1/models.")
        chat.thinks = False
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if chat.thinks:
        # Backends apply it to the thinking too. Ollama then returns an empty
        # answer, and ds4 the cut-off thoughts. ChatReply cuts only the answer.
        body.pop("stop", None)
    return chat


class _StopCutter:
    """Cuts streamed text at the first stop sequence, holding back any ending
    that could be the start of one."""

    def __init__(self, stops: list[str]):
        self._stops = stops
        self._held = ""
        self.cut = False

    def feed(self, text: str) -> str:
        text = self._held + text
        found = [at for stop in self._stops if (at := text.find(stop)) >= 0]
        if found:
            self.cut, self._held = True, ""
            return text[:min(found)]
        held = max((size for stop in self._stops for size in range(1, len(stop))
                    if text.endswith(stop[:size])), default=0)
        self._held = text[len(text) - held:]
        return text[:len(text) - held]

    def rest(self) -> str:
        rest, self._held = self._held, ""
        return rest


class ChatReply:
    """Turns a backend's reply into the standard one, whole or in chunks."""

    def __init__(self, chat: Chat):
        self._chat = chat
        self._stop = _StopCutter(chat.stops)
        self._last: dict[str, Any] | None = None
        self._usage_chunk: dict[str, Any] | None = None
        self._tools_called: set[str] = set()
        self.usage: dict[str, Any] = {}

    @property
    def stopped(self) -> bool:
        """A stop sequence was reached, so the rest isn't needed."""
        return self._stop.cut

    def _normalize(self, message: dict[str, Any]) -> None:
        reasoning = message.pop("reasoning_content", None)
        if reasoning:
            message["reasoning"] = reasoning
        if self._chat.one_tool_call and message.get("tool_calls"):
            # In a stream a call has an index, and its parts share it.
            message["tool_calls"] = [call for at, call in enumerate(message["tool_calls"])
                                     if not call.get("index", at)]
        for call in message.get("tool_calls") or []:
            name = (call.get("function") or {}).get("name")
            if name:
                self._tools_called.add(name)

    def _finish_reason(self, reason: str | None) -> str | None:
        # mlx-openai-server says "stop" even when it ran out of tokens.
        ran_out = (self._chat.target.backend == "mlx"
                   and self.usage.get("completion_tokens", 0) >= self._chat.max_tokens)
        return "length" if reason == "stop" and ran_out else reason

    def _check_required_tool(self) -> None:
        wanted = self._chat.required_tool
        if wanted is None or (wanted in self._tools_called if wanted else self._tools_called):
            return
        raise ApiError(502, f"{self._chat.target.name} answered without calling "
                            f"{wanted or 'a tool'}, which tool_choice required.", "tool_call_missing")

    def whole(self, reply: dict[str, Any]) -> dict[str, Any]:
        choices = reply.get("choices") or []
        if not choices:
            raise ApiError(502, f"{self._chat.target.name} returned no answer.", "backend_error")
        self.usage = reply.get("usage") or {}
        choice = choices[0]
        message = choice.setdefault("message", {})
        self._normalize(message)
        # ds4, cut off mid-thought, puts the reasoning in content.
        if (self._chat.target.backend == "ds4" and self._chat.thinks
                and choice.get("finish_reason") == "length" and not message.get("reasoning")):
            message["reasoning"], message["content"] = message.get("content"), ""
        choice["finish_reason"] = self._finish_reason(choice.get("finish_reason"))
        if self._chat.stops and message.get("content"):
            message["content"] = self._stop.feed(message["content"]) + self._stop.rest()
            if self.stopped:
                choice["finish_reason"] = "stop"
        self._check_required_tool()
        return {**reply, "model": self._chat.target.name, "choices": [choice]}

    def chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        """The chunk to send now, if any. The closing chunks wait for end():
        the right finish_reason depends on the token count that follows them."""
        if chunk.get("error"):
            error = chunk["error"]
            raise ApiError(502, str(error.get("message") if isinstance(error, dict) else error),
                           "backend_error")
        chunk["model"] = self._chat.target.name
        usage = chunk.pop("usage", None)
        if usage:
            self.usage = usage
        choices = chunk.get("choices") or []
        if not choices:
            if usage:
                self._usage_chunk = {**chunk, "choices": [], "usage": usage}
            return None
        choice = choices[0]
        delta = choice.setdefault("delta", {})
        self._normalize(delta)
        if self._chat.stops and delta.get("content"):
            delta["content"] = self._stop.feed(delta["content"])
        if choice.get("finish_reason") or self.stopped:
            self._last = chunk
            return None
        # Held-back text leaves an empty delta, which says nothing.
        return chunk if any(value for value in delta.values()) else None

    def end(self) -> list[dict[str, Any]]:
        if self._last is None:
            raise ApiError(502, f"{self._chat.target.name} stopped before finishing its answer.",
                           "backend_error")
        choice = self._last["choices"][0]
        rest = self._stop.rest()
        if rest:
            choice["delta"]["content"] = (choice["delta"].get("content") or "") + rest
        choice["finish_reason"] = "stop" if self.stopped else self._finish_reason(choice["finish_reason"])
        self._check_required_tool()
        tail = [self._last]
        if self._chat.wants_usage and self._usage_chunk:
            tail.append(self._usage_chunk)
        return tail


def prepare_embeddings(request: dict[str, Any], target: Target) -> dict[str, Any]:
    """The /api/embed body. Ollama's own route, because /v1/embeddings cuts an
    over-long text short even when told not to."""
    if target.backend != "ollama" or target.lacks("embedding"):
        raise ApiError(400, f"{target.name} isn't an embedding model. Use the job 'embedding'.")
    given = request.get("input")
    texts = [given] if isinstance(given, str) else given
    if not isinstance(texts, list) or not texts:
        raise ApiError(400, "input must be text or a list of texts.")
    if not all(isinstance(text, str) for text in texts):
        raise ApiError(400, "input must be text, not token numbers. In LangChain, set "
                            "check_embedding_ctx_length=False on OpenAIEmbeddings.")
    if request.get("encoding_format") not in (None, "float", "base64"):
        raise ApiError(400, "encoding_format must be float or base64.")
    body: dict[str, Any] = {"model": target.name, "input": texts, "truncate": False}
    if request.get("dimensions") is not None:
        body["dimensions"] = request["dimensions"]
    return body


def embeddings_reply(request: dict[str, Any], target: Target, reply: dict[str, Any]) -> dict[str, Any]:
    vectors = reply["embeddings"]
    if request.get("encoding_format") == "base64":
        vectors = [base64.b64encode(struct.pack(f"<{len(v)}f", *v)).decode() for v in vectors]
    tokens = reply.get("prompt_eval_count") or 0
    return {"object": "list", "model": target.name,
            "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}
