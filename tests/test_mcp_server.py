"""Unit tests for MCP server logic: model selection, auth, GPU tracking, jobs.

Tests pure/near-pure functions from mcp/local-models-server.py without
requiring live Ollama/MLX services. Heavy dependencies (mcp, httpx, torch,
starlette) are mocked at import time.
"""

import asyncio
import subprocess
import json
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ── Mock heavy dependencies for the MCP server import ───────────────
# The server imports mcp, httpx, starlette, torch, sentence-transformers at
# the top level. We mock them for the duration of the import only —
# see tests/_stub_helpers.py for why leaving them in sys.modules is harmful.
#
# NB: mlx_audio and yaml are deliberately absent. Both are imported lazily
# inside functions no MCP test exercises, so the server imports fine without
# them, and stubbing them poisons later modules (mlx_audio broke the smoke
# suite's real-deps guard; yaml broke lib.mlx_vlm.repo_for's safe_load).

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests._stub_helpers import StubFastMCP, stubbed_modules  # noqa: E402

_starlette_mock = MagicMock()
_starlette_mock.middleware.base.BaseHTTPMiddleware = type(
    "BaseHTTPMiddleware", (), {})
_starlette_mock.responses.JSONResponse = MagicMock()

_MCP_IMPORT_STUBS = {
    name: (_starlette_mock if name.startswith("starlette") else MagicMock())
    for name in (
        "httpx", "mcp", "mcp.server", "mcp.server.fastmcp",
        "mcp.server.fastmcp.exceptions", "mcp.types",
        "mcp.server.transport_security",
        "starlette", "starlette.middleware", "starlette.middleware.base",
        "starlette.responses",
        # Runs with its real dependencies in test_local_api.py.
        "lib.local_api", "lib.mac_to_mac", "lib.tool_forwarding",
        "torch", "sentence_transformers",
        "anyio",
    )
}

_server_path = Path(__file__).resolve().parent.parent / "mcp"
sys.path.insert(0, str(_server_path))

with stubbed_modules(_MCP_IMPORT_STUBS):
    # Tests that need attribution patch server._current_client or
    # server.mcp.get_context.
    sys.modules["mcp.server.fastmcp"].FastMCP = StubFastMCP
    sys.modules["mcp.server.transport_security"].TransportSecuritySettings = \
        MagicMock()

    # Provide BaseHTTPMiddleware as a real class so the server can subclass it
    sys.modules["starlette.middleware.base"].BaseHTTPMiddleware = type(
        "BaseHTTPMiddleware", (), {"dispatch": lambda self, req, call_next: None})
    sys.modules["starlette.responses"].JSONResponse = MagicMock()

    # Patch os.environ for MCP_AUTH_TOKEN before import — the server reads
    # env vars at module level.
    with patch.dict("os.environ", {
        "MCP_AUTH_TOKEN": "test-token-123",
        "OLLAMA_URL": "http://localhost:11434",
        "MLX_URL": "http://localhost:8000",
    }):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "local_models_server",
            str(_server_path / "local-models-server.py"))
        server = importlib.util.module_from_spec(spec)
        sys.modules["local_models_server"] = server
        spec.loader.exec_module(server)


# ── Fixtures ────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _reset_gpu_state():
    """Reset GPU tracking state between tests."""
    server._gpu_active.update({"ollama": 0, "mlx": 0})
    server._gpu_active_details.update({"ollama": [], "mlx": []})
    server._request_history.clear()
    server._request_stats.clear()
    yield


@pytest.fixture(autouse=True)
def _reset_models():
    """Reset model registry between tests."""
    server._models.clear()
    yield


@pytest.fixture(autouse=True)
def _reset_jobs():
    """Reset job store between tests."""
    server._jobs.clear()
    yield


# ── _resolve_model ──────────────────────────────────────────────────

class TestResolveModel:
    def test_exact_tagged_match(self):
        server._models["qwen3:8b"] = {"backend": "ollama"}
        assert server._resolve_model("qwen3:8b") == ("qwen3:8b", "ollama")

    def test_prefix_latest(self):
        server._models["qwen3:latest"] = {"backend": "ollama"}
        assert server._resolve_model("qwen3") == ("qwen3:latest", "ollama")

    def test_prefix_version(self):
        server._models["qwen3:8b"] = {"backend": "ollama"}
        assert server._resolve_model("qwen3") == ("qwen3:8b", "ollama")

    def test_base_name_alias(self):
        server._models["qwen3.5-fast"] = {"backend": "mlx"}
        assert server._resolve_model("qwen3.5-fast") == ("qwen3.5-fast", "mlx")

    def test_no_match(self):
        server._models["qwen3:8b"] = {"backend": "ollama"}
        assert server._resolve_model("nonexistent") is None

    def test_prefers_tagged_over_base(self):
        server._models["llama3:8b"] = {"backend": "ollama"}
        server._models["llama3"] = {"backend": "mlx"}
        result = server._resolve_model("llama3")
        # Should prefer the tagged version (prefix match) over base alias
        assert result == ("llama3:8b", "ollama")


# ── pick_model ──────────────────────────────────────────────────────

class TestPickModel:
    def test_explicit_override(self):
        server._models["custom:7b"] = {"backend": "ollama"}
        assert server.pick_model("code", "custom:7b") == ("custom:7b", "ollama")

    def test_prefs_single_string(self):
        server._models["deepseek:33b"] = {"backend": "ollama"}
        with patch.object(server, "load_mcp_prefs",
                          return_value={"code": "deepseek"}):
            assert server.pick_model("code") == ("deepseek:33b", "ollama")

    def test_prefs_list(self):
        server._models["qwen3:8b"] = {"backend": "ollama"}
        with patch.object(server, "load_mcp_prefs",
                          return_value={"code": ["missing", "qwen3"]}):
            assert server.pick_model("code") == ("qwen3:8b", "ollama")

    def test_falls_back_to_general(self):
        server._models["llama3:8b"] = {"backend": "ollama"}
        with patch.object(server, "load_mcp_prefs",
                          return_value={"general": "llama3"}):
            assert server.pick_model("code") == ("llama3:8b", "ollama")

    def test_task_tagged_model(self):
        server._models["code-llama:13b"] = {"backend": "ollama", "task": "code"}
        with patch.object(server, "load_mcp_prefs", return_value={}):
            assert server.pick_model("code") == ("code-llama:13b", "ollama")

    def test_any_available_model(self):
        server._models["random:7b"] = {"backend": "mlx"}
        with patch.object(server, "load_mcp_prefs", return_value={}):
            assert server.pick_model("code") == ("random:7b", "mlx")

    def test_no_models_raises(self):
        with patch.object(server, "load_mcp_prefs", return_value={}):
            with pytest.raises(ValueError, match="No model available"):
                server.pick_model("code")

    def test_no_models_error_is_actionable(self):
        """Error message includes what was tried and what's available."""
        # Only non-LLM backend models — pick_model won't fall back to these
        server._models.clear()
        server._models["whisper:v3"] = {"backend": "whisper"}
        with patch.object(server, "load_mcp_prefs",
                          return_value={"code": ["nonexistent-model"]}):
            with pytest.raises(ValueError) as exc_info:
                server.pick_model("code")
            msg = str(exc_info.value)
            assert "code" in msg
            assert "nonexistent-model" in msg  # shows what was tried
            assert "No models loaded" in msg  # no ollama/mlx available
            assert "mcp_preferences.json" in msg  # suggests fix

    def test_vision_skips_non_vision_prefs(self):
        """A vision pref that resolves to a model without a vision tower
        must be skipped, not handed back for the vision tool to reject.
        This is the qwen3.6:27b-mlx-bf16 case: it resolves by name but
        can't see, so the picker must fall through to a working one."""
        server._models["qwen3.6:27b-mlx-bf16"] = {"backend": "ollama", "vision": False}
        server._models["qwen3.6:27b"] = {"backend": "ollama", "vision": True}
        with patch.object(server, "load_mcp_prefs",
                          return_value={"vision": ["qwen3.6:27b-mlx-bf16", "qwen3.6:27b"]}):
            assert server.pick_model("vision") == ("qwen3.6:27b", "ollama")

    def test_vision_no_eligible_model_raises(self):
        """When nothing has a vision tower, raise — never fall back to a
        text model via the any-LLM fallback (that produces hallucinations)."""
        server._models["qwen3.6:27b-mlx-bf16"] = {"backend": "ollama", "vision": False}
        server._models["dolphin3:8b"] = {"backend": "ollama", "vision": False}
        with patch.object(server, "load_mcp_prefs",
                          return_value={"vision": ["qwen3.6:27b-mlx-bf16"]}):
            with pytest.raises(ValueError, match="vision"):
                server.pick_model("vision")

    def test_decision_resolver_returns_laya_model(self):
        server._models["convaiinnovations/laya-multilingual"] = {"backend": "laya", "task": "decision"}
        with patch.object(server, "load_mcp_prefs",
                          return_value={"decision": ["convaiinnovations/laya-multilingual"]}):
            assert server.resolve_decision_model() == "convaiinnovations/laya-multilingual"

    def test_decision_resolver_fails_loud_never_falls_back_to_llm(self):
        """THE red-team #1 guardrail: with laya absent (service down/loading)
        but chat models present, a decision must ERROR — never silently
        route state+questions to glm-5.2/qwen as a chat prompt."""
        server._models["glm-5.2"] = {"backend": "ds4"}
        server._models["qwen3.8:27b-mlx"] = {"backend": "ollama"}
        with patch.object(server, "load_mcp_prefs",
                          return_value={"decision": ["convaiinnovations/laya-multilingual"]}):
            with pytest.raises(ValueError, match="decision"):
                server.resolve_decision_model()

    def test_decision_resolver_bad_override_raises(self):
        server._models["convaiinnovations/laya-multilingual"] = {"backend": "laya"}
        with patch.object(server, "load_mcp_prefs", return_value={}):
            with pytest.raises(ValueError, match="not a loaded laya model"):
                server.resolve_decision_model("glm-5.2")

    def test_decision_resolver_default_when_no_pref(self):
        server._models["convaiinnovations/laya-multilingual"] = {"backend": "laya"}
        with patch.object(server, "load_mcp_prefs", return_value={}):
            assert server.resolve_decision_model() == "convaiinnovations/laya-multilingual"

    def test_any_llm_fallback_never_picks_excluded_models(self):
        """The last-resort any-LLM fallback must skip ALWAYS_EXCLUDE names:
        with only an abliterated model resident, a general request must
        error, not silently serve unaligned output."""
        server._models["qwen3.8-uncensored-8bit"] = {"backend": "mlx"}
        with patch.object(server, "load_mcp_prefs", return_value={}):
            with pytest.raises(ValueError, match="general"):
                server.pick_model("general")

    def test_any_llm_fallback_still_picks_normal_models(self):
        """The exclusion above must not break the fallback for ordinary
        models — a bare registry with one real LLM still serves."""
        server._models["qwen3.8-uncensored-8bit"] = {"backend": "mlx"}
        server._models["qwen3.5:9b"] = {"backend": "ollama"}
        with patch.object(server, "load_mcp_prefs", return_value={}):
            assert server.pick_model("general") == ("qwen3.5:9b", "ollama")

    def test_override_miss_raises_not_silent_fallback(self):
        """An override that doesn't resolve must error, not silently
        substitute an arbitrary model. A vision request for an unpulled
        model used to land on an image-gen model instead."""
        server._models["fallback:7b"] = {"backend": "ollama"}
        with patch.object(server, "load_mcp_prefs", return_value={}):
            with pytest.raises(ValueError) as exc_info:
                server.pick_model("vision", "nonexistent")
        msg = str(exc_info.value)
        assert "nonexistent" in msg
        assert "not found" in msg


# ── ds4 chat dispatch ───────────────────────────────────────────────

class _FakeDs4Response:
    """Mimics httpx.Response for ds4: .text carries raw control chars, so
    strict .json() raises exactly like the real failure mode."""

    status_code = 200

    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass

    def json(self):
        return json.loads(self.text)  # strict — raises on control chars


def _fake_async_client(response_text, captured):
    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            captured["client_kwargs"] = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None):
            captured["url"] = url
            captured["body"] = json
            return _FakeDs4Response(response_text)

    return _FakeAsyncClient


def _reply(chat_fn, model, body, **kwargs):
    # httpx is a MagicMock here; an error raised inside the request block
    # passes the except clauses, which need real exception classes.
    real_errors = {name: type(name, (Exception,), {})
                   for name in ("HTTPError", "HTTPStatusError", "ConnectError", "TimeoutException")}
    with patch.multiple(server.httpx, AsyncClient=_fake_async_client(json.dumps(body), {}), **real_errors):
        return asyncio.run(chat_fn(model, [{"role": "user", "content": "What is 17*23?"}], **kwargs))


class TestVisionReplies:
    """local_vision's MLX path returned Qwen's reasoning with the
    description, and either path returned an empty reply as a result."""

    def _vision(self, tmp_path, monkeypatch, model, backend, reply):
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        monkeypatch.setattr(server, "_models", {model: {"backend": backend, "vision": True}})
        image = tmp_path / "fox.png"
        _png(image)
        with patch.object(server, "pick_model", return_value=(model, backend)), \
             patch.object(server, "thinking_enabled", return_value=True), \
             patch.object(server.httpx, "AsyncClient", _fake_async_client(json.dumps(reply), {})):
            return asyncio.run(server.local_vision([str(image)], "What animal is this?"))

    def test_mlx_reasoning_is_not_the_description(self, tmp_path, monkeypatch):
        reply = {"choices": [{"message": {"content": "Orange fur, pointed ears.\n</think>\n\nA red fox."},
                              "finish_reason": "stop"}],
                 "usage": {"completion_tokens": 30}}
        result = self._vision(tmp_path, monkeypatch, "qwen3.5-small", "mlx", reply)
        assert result.endswith("\n\nA red fox."), result
        assert "pointed ears" not in result

    def test_max_tokens_caps_both_backends(self, tmp_path, monkeypatch):
        """The out-of-budget error says to raise max_tokens; local_vision had
        none, with MLX fixed at 4096 and Ollama uncapped."""
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        image = tmp_path / "fox.png"
        _png(image)
        replies = {"mlx": {"choices": [{"message": {"content": "A red fox."}, "finish_reason": "stop"}],
                           "usage": {"completion_tokens": 5}},
                   "ollama": {"message": {"content": "A red fox."}, "done_reason": "stop"}}
        sent = {}
        for backend, reply in replies.items():
            monkeypatch.setattr(server, "_models", {"qwen3.8:27b": {"backend": backend, "vision": True}})
            for kwargs in ({}, {"max_tokens": 16384}):
                captured = {}
                with patch.object(server, "pick_model", return_value=("qwen3.8:27b", backend)), \
                     patch.object(server, "thinking_enabled", return_value=False), \
                     patch.object(server.httpx, "AsyncClient", _fake_async_client(json.dumps(reply), captured)):
                    result = asyncio.run(server.local_vision([str(image)], "What animal?", **kwargs))
                assert result.endswith("A red fox."), result
                body = captured["body"]
                sent[(backend, kwargs.get("max_tokens"))] = (
                    body.get("max_tokens") if backend == "mlx" else body.get("options", {}).get("num_predict"))
        assert sent == {("mlx", None): 4096, ("mlx", 16384): 16384,
                        ("ollama", None): 4096, ("ollama", 16384): 16384}

    def test_an_empty_reply_is_an_error(self, tmp_path, monkeypatch):
        replies = {"mlx": {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}],
                           "usage": {"completion_tokens": 0}},
                   "ollama": {"message": {"content": ""}, "done_reason": "stop"}}
        for backend, reply in replies.items():
            result = self._vision(tmp_path, monkeypatch, "qwen3.5-small", backend, reply)
            assert result.startswith("Error") and "no answer" in result, (backend, result)


class TestGenerateBudget:
    def test_generate_leaves_room_to_think_and_time_to_finish(self):
        """At 4096 tokens Qwen3.8-27B with thinking on ran out mid-thought on
        medium LiveCodeBench problems; 8192 solved 5 more of 40. Its slowest
        8K reply took 170s on an M3 Ultra, so a 300s timeout cuts slower
        Macs off before the budget does."""
        captured = {}
        body = {"message": {"content": "def f(): pass"}, "done_reason": "stop"}
        with patch.object(server, "pick_model", lambda task, override=None: ("qwen3.8:27b-mlx", "ollama")), \
             patch.object(server.httpx, "AsyncClient", _fake_async_client(json.dumps(body), captured)):
            asyncio.run(server.local_generate("write a function that parses dates"))
        assert captured["body"]["options"]["num_predict"] == 8192
        assert captured["client_kwargs"]["timeout"] == 600


class TestQwen4Budget:
    """Qwen4 can think past 8192 tokens before it answers, which comes back
    as an error with no answer. Other models keep 8192: a Mac running
    Qwen3.8 below 27 tok/s can't finish 16384 tokens inside the timeout."""

    def _budget(self, model, call):
        captured = {}
        body = {"message": {"content": "done"}, "done_reason": "stop"}

        async def run():
            before = set(server._jobs)
            await call()
            for job_id in set(server._jobs) - before:
                while server._jobs[job_id]["status"] == "running":
                    await asyncio.sleep(0.01)

        with patch.object(server, "pick_model", lambda task, override=None: (model, "ollama")), \
             patch.object(server.httpx, "AsyncClient", _fake_async_client(json.dumps(body), captured)):
            asyncio.run(run())
        return captured["body"]["options"]["num_predict"]

    @pytest.mark.parametrize("tool", ["local_generate", "local_dispatch"])
    def test_only_qwen4_gets_the_larger_default(self, tool):
        ask = getattr(server, tool)
        assert self._budget("qwen4:35b-a3b-q4_K_M", lambda: ask("write a parser")) == 16384
        assert self._budget("qwen3.8:27b-mlx", lambda: ask("write a parser")) == 8192
        assert self._budget("qwen4:35b-a3b-q4_K_M", lambda: ask("write a parser", max_tokens=2048)) == 2048


class TestNoAnswerIsAnError:
    """A model that spends its whole token budget thinking returns no
    answer. Returning "" (Ollama, MLX), the raw reasoning (MLX without a
    reasoning parser) or reasoning_content (ds4) hands the caller a wrong
    answer that looks like a right one."""

    def test_ollama_out_of_budget_while_thinking(self):
        body = {"message": {"content": "", "thinking": "Let me work through this"},
                "done_reason": "length", "eval_count": 4096}
        with pytest.raises(RuntimeError, match="all 4096 tokens thinking"):
            _reply(server.chat_ollama, "qwen3.8:27b", body)

    def test_ollama_empty_answer(self):
        body = {"message": {"content": "", "thinking": "hmm"}, "done_reason": "stop"}
        with pytest.raises(RuntimeError, match="no answer"):
            _reply(server.chat_ollama, "qwen3.8:27b", body)

    def test_mlx_answer_follows_leaked_reasoning(self):
        """mlx-openai-server without a reasoning parser returns Qwen's
        reasoning in content; the template opened <think> in the prompt."""
        body = {"choices": [{"message": {"content": "17*23 = 340 + 51 = 391\n</think>\n\n391"},
                             "finish_reason": "stop"}],
                "usage": {"completion_tokens": 62}}
        assert _reply(server.chat_mlx, "qwen3.8-uncensored-8bit", body) == "391"

    def test_mlx_answer_mentioning_think_tags_survives_with_thinking_off(self):
        """With thinking off there is no reasoning to strip; cutting at a
        literal </think> in the answer returned a fragment of it."""
        answer = "Use re.sub(r'<think>.*?</think>', '', s, flags=re.S)"
        body = {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 30}}
        assert _reply(server.chat_mlx, "qwen3.5-small", body, think=False) == answer

    def test_mlx_answer_mentioning_think_tags_survives_after_reasoning(self):
        """The reasoning comes first, so only the first </think> closes it."""
        answer = "Use re.sub(r'<think>.*?</think>', '', s, flags=re.S)"
        body = {"choices": [{"message": {"content": "strip the tags\n</think>\n\n" + answer},
                             "finish_reason": "stop"}],
                "usage": {"completion_tokens": 60}}
        assert _reply(server.chat_mlx, "qwen3.5-small", body) == answer

    def test_mlx_out_of_budget_while_thinking(self):
        """finish_reason says "stop" even at the cap, so the token count
        is the only signal."""
        body = {"choices": [{"message": {"content": "Thinking Process:\n\n1. Analyze"},
                             "finish_reason": "stop"}],
                "usage": {"completion_tokens": 4096}}
        with pytest.raises(RuntimeError, match="all 4096 tokens thinking"):
            _reply(server.chat_mlx, "qwen3.5-small", body)

    def test_mlx_truncated_answer_from_a_model_that_does_not_think(self):
        body = {"choices": [{"message": {"content": "Once upon a time"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 4096}}
        assert _reply(server.chat_mlx, "llama-3b", body) == f"Once upon a time\n\n{TestCutOffAnswersAreMarked.CUT_OFF}"

    def test_mlx_without_thinking(self):
        body = {"choices": [{"message": {"content": "391"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 2}}
        assert _reply(server.chat_mlx, "qwen3.5-small", body, think=False) == "391"

    def test_ds4_out_of_budget_while_thinking(self):
        """Cut off mid-thought, ds4 puts the reasoning in content and
        leaves reasoning_content empty (glm-5.2, verified live)."""
        body = {"choices": [{"message": {"content": "1.  **Identify the core question:**"},
                             "finish_reason": "length"}]}
        with pytest.raises(RuntimeError, match="all 4096 tokens thinking"):
            _reply(server.chat_ds4, "glm-5.2", body)

    def test_ds4_reasoning_without_an_answer(self):
        body = {"choices": [{"message": {"content": "", "reasoning_content": "the answer is 42"},
                             "finish_reason": "stop"}]}
        with pytest.raises(RuntimeError, match="no answer"):
            _reply(server.chat_ds4, "glm-5.2", body)



class TestCutOffAnswersAreMarked:
    """An answer that hit the token cap after the thinking finished is
    returned, but a half-written function returned as if complete is a
    wrong answer that looks like a right one."""

    CUT_OFF = "[Cut off at the 4096-token limit: this answer is incomplete.]"

    def test_ollama(self):
        body = {"message": {"content": "def parse(s):\n    return", "thinking": "plan"},
                "done_reason": "length"}
        assert _reply(server.chat_ollama, "qwen3.8:27b", body) == f"def parse(s):\n    return\n\n{self.CUT_OFF}"

    def test_mlx(self):
        body = {"choices": [{"message": {"content": "plan\n</think>\n\ndef parse(s):"},
                             "finish_reason": "stop"}],
                "usage": {"completion_tokens": 4096}}
        assert _reply(server.chat_mlx, "qwen3.8-uncensored-8bit", body) == f"def parse(s):\n\n{self.CUT_OFF}"

    def test_ds4(self):
        body = {"choices": [{"message": {"content": "The first part of", "reasoning_content": "plan"},
                             "finish_reason": "length"}]}
        assert _reply(server.chat_ds4, "glm-5.2", body) == f"The first part of\n\n{self.CUT_OFF}"


def test_a_task_with_no_thinking_setting_thinks_as_the_profiles_page_shows():
    """A changed pick drops its task's thinking setting. The MCP then
    thought on every task, while the Profiles page and the Playground show
    special tasks as off: changing the vision pick would have turned MCP
    vision thinking on with the page saying off."""
    from lib.models import SPECIAL_TASKS, STANDARD_TASKS, thinking_default
    with patch.object(server, "load_mcp_prefs", return_value={"vision": ["qwen3.8:27b"]}):
        assert {t: server.thinking_enabled(t) for t in [*STANDARD_TASKS, *SPECIAL_TASKS]} == \
               {t: thinking_default(t) for t in [*STANDARD_TASKS, *SPECIAL_TASKS]}
        assert server.thinking_enabled("vision") is False
        assert server.thinking_enabled("code") is True


class TestSecondOpinionBudget:
    """local_review and local_candidates ran at 4096 tokens with thinking
    on, where Qwen3.8-27B ran out on 15 of 40 medium LiveCodeBench
    prompts, and the error's advice, "Raise max_tokens", named a
    parameter neither tool had."""

    def _budget(self, call):
        captured = {}
        body = {"message": {"content": "Looks fine."}, "done_reason": "stop"}
        with patch.object(server, "pick_model", lambda task, override=None: ("qwen3.8:27b", "ollama")), \
             patch.object(server, "_models", {"qwen3.8:27b": {"backend": "ollama"}}), \
             patch.object(server.httpx, "AsyncClient", _fake_async_client(json.dumps(body), captured)):
            result = asyncio.run(call())
        assert "Looks fine." in result, result
        return captured["body"]["options"]["num_predict"]

    def test_review(self):
        assert self._budget(lambda: server.local_review(code="def f(): pass")) == 8192
        assert self._budget(lambda: server.local_review(code="def f(): pass", max_tokens=16384)) == 16384

    def test_candidates(self):
        assert self._budget(lambda: server.local_candidates("which?", models=["qwen3.8:27b"])) == 8192
        assert self._budget(lambda: server.local_candidates(
            "which?", models=["qwen3.8:27b"], max_tokens=16384)) == 16384

    def test_translate(self):
        assert self._budget(lambda: server.local_translate("Bonjour", "English")) == 8192
        assert self._budget(lambda: server.local_translate("Bonjour", "English", max_tokens=16384)) == 16384

    def test_dispatch(self):
        async def dispatch_and_wait(**kwargs):
            before = set(server._jobs)
            await server.local_dispatch("which?", **kwargs)
            (job_id,) = set(server._jobs) - before
            while server._jobs[job_id]["status"] == "running":
                await asyncio.sleep(0.01)
            return server._jobs[job_id]["result"]

        assert self._budget(lambda: dispatch_and_wait()) == 8192
        assert self._budget(lambda: dispatch_and_wait(max_tokens=16384)) == 16384


class TestChatDs4:
    def test_chat_routes_ds4_and_parses_unescaped_control_chars(self):
        """The real 2026-07-22 failure: ds4's encoder emits raw control
        chars inside long reasoning_content; strict JSON parsing (resp.json /
        plain json.loads) raises and crashes dispatch. chat() must route
        backend='ds4' to chat_ds4 (the old else-branch misrouted it to MLX
        :8000) and parse with strict=False."""
        raw = ('{"choices":[{"message":{"content":"OK then",'
               '"reasoning_content":"thinking\x01hard"}}]}')
        captured = {}
        with patch.object(server.httpx, "AsyncClient",
                          _fake_async_client(raw, captured)):
            result = asyncio.run(server.chat(
                "glm-5.2", "ds4",
                [{"role": "user", "content": "hi"}]))
        assert "OK then" in result
        assert captured["url"].endswith(":8002/v1/chat/completions")

    def test_chat_ds4_timeout_is_600_not_300(self):
        """At ~11.5 tok/s a 4096-token generation takes ~356s, and ds4
        serializes requests — 300s cuts off real in-flight requests. Pin the
        timeout the way test_chat_routes_ds4_and_parses_unescaped_control_chars
        pins the URL, so a regression back to 300 fails loudly."""
        raw = '{"choices":[{"message":{"content":"hi"}}]}'
        captured = {}
        with patch.object(server.httpx, "AsyncClient",
                          _fake_async_client(raw, captured)):
            asyncio.run(server.chat_ds4(
                "glm-5.2", [{"role": "user", "content": "hi"}]))
        assert captured["client_kwargs"]["timeout"] == 600

    def test_chat_ds4_never_forwards_mlx_enable_thinking_shim(self):
        """ds4's own MLX-convention shim (chat_template_kwargs.enable_thinking)
        is VERIFIED BROKEN on ds4 (200 OK but reasoning migrates into content,
        no think-block markers to strip). think=False must NOT put that key
        on the wire — it uses ds4's native `thinking` field instead."""
        raw = '{"choices":[{"message":{"content":"hi"}}]}'
        captured = {}
        with patch.object(server.httpx, "AsyncClient",
                          _fake_async_client(raw, captured)):
            asyncio.run(server.chat_ds4(
                "glm-5.2", [{"role": "user", "content": "hi"}], think=False))
        assert "chat_template_kwargs" not in captured["body"]

    def test_chat_ds4_think_false_sends_native_thinking_disabled(self):
        """ds4's native thinking control (verified live 2026-07-23):
        thinking is default-on, and think=False disables it via
        `"thinking": {"type": "disabled"}`."""
        raw = '{"choices":[{"message":{"content":"hi"}}]}'
        captured = {}
        with patch.object(server.httpx, "AsyncClient",
                          _fake_async_client(raw, captured)):
            asyncio.run(server.chat_ds4(
                "glm-5.2", [{"role": "user", "content": "hi"}], think=False))
        assert captured["body"]["thinking"] == {"type": "disabled"}

    def test_chat_ds4_think_true_omits_thinking_key(self):
        """think=True (or the default) must omit the `thinking` key entirely
        so ds4's default (thinking on) applies."""
        raw = '{"choices":[{"message":{"content":"hi"}}]}'
        captured = {}
        with patch.object(server.httpx, "AsyncClient",
                          _fake_async_client(raw, captured)):
            asyncio.run(server.chat_ds4(
                "glm-5.2", [{"role": "user", "content": "hi"}], think=True))
        assert "thinking" not in captured["body"]

    def test_gpu_tracking_accepts_ds4_key(self):
        """_gpu_active is a defaultdict for exactly this reason (a plain
        dict KeyError'd on mlx-audio and broke local_speak) — pin the
        guarantee for the new backend."""
        with server._gpu_request("ds4", "chat:glm-5.2"):
            assert server._gpu_active["ds4"] == 1
        assert server._gpu_active["ds4"] == 0

    def test_pick_model_any_llm_fallback_includes_ds4(self):
        """With no prefs and no task match, pick_model falls back to 'any
        LLM'. The old ('ollama', 'mlx') tuple silently excluded a
        ds4-backed registry — glm-5.2 would be invisible to fallback."""
        server._models["glm-5.2"] = {
            "backend": "ds4", "total_params_b": 740,
            "active_params_b": 32, "context": 131072, "vision": False,
        }
        with patch.object(server, "load_mcp_prefs", return_value={}):
            assert server.pick_model("general") == ("glm-5.2", "ds4")


# ── load_mcp_prefs / thinking_enabled ──────────────────────────────

class TestPrefsAndThinking:
    def test_load_prefs_missing_file(self, tmp_path):
        with patch.object(server, "MCP_PREFS_FILE", tmp_path / "nope.json"):
            assert server.load_mcp_prefs() == {}

    def test_load_prefs_valid(self, tmp_path):
        f = tmp_path / "prefs.json"
        f.write_text('{"code": "qwen3"}')
        with patch.object(server, "MCP_PREFS_FILE", f):
            assert server.load_mcp_prefs() == {"code": "qwen3"}

    def test_load_prefs_invalid_json(self, tmp_path):
        f = tmp_path / "prefs.json"
        f.write_text("{broken")
        with patch.object(server, "MCP_PREFS_FILE", f):
            assert server.load_mcp_prefs() == {}

    def test_thinking_enabled_default(self):
        with patch.object(server, "load_mcp_prefs", return_value={}):
            assert server.thinking_enabled("code") is True

    def test_thinking_disabled(self):
        with patch.object(server, "load_mcp_prefs",
                          return_value={"thinking": {"code": False}}):
            assert server.thinking_enabled("code") is False

    def test_thinking_other_task_default(self):
        with patch.object(server, "load_mcp_prefs",
                          return_value={"thinking": {"code": False}}):
            assert server.thinking_enabled("general") is True


# ── GPU activity tracking ──────────────────────────────────────────

class TestGpuTracking:
    def test_context_manager_increments(self):
        with server._gpu_request("ollama", "test:model"):
            assert server._gpu_active["ollama"] == 1
        assert server._gpu_active["ollama"] == 0

    def test_history_recorded(self):
        with server._gpu_request("mlx", "vision:qwen"):
            pass
        assert len(server._request_history) == 1
        assert server._request_history[0]["backend"] == "mlx"
        assert server._request_history[0]["status"] == "ok"

    def test_error_status_on_exception(self):
        try:
            with server._gpu_request("ollama", "gen:test"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert server._request_history[0]["status"] == "error"

    def test_hf_subprocess_backends_dont_keyerror(self):
        """TTS/image/video use backends beyond ollama+mlx (mlx-audio,
        mflux, mlx-video). Tracking must not KeyError on them — that's
        what broke local_speak with a bare 'mlx-audio' error."""
        for backend in ("mlx-audio", "mflux", "mlx-video"):
            with server._gpu_request(backend, f"tts:{backend}"):
                assert server._gpu_active[backend] == 1
            assert server._gpu_active[backend] == 0


# mlx_vlm dispatch parsing/normalization lives in lib.mlx_vlm and is
# unit-tested in test_core.py::TestMlxVlmDispatch.

    def test_history_ring_buffer(self):
        for i in range(server._REQUEST_HISTORY_MAX + 10):
            with server._gpu_request("ollama", f"test:{i}"):
                pass
        assert len(server._request_history) == server._REQUEST_HISTORY_MAX

    def test_stats_accumulated(self):
        with server._gpu_request("ollama", "vision:model"):
            pass
        with server._gpu_request("ollama", "vision:other"):
            pass
        with server._gpu_request("mlx", "code:thing"):
            pass
        assert server._request_stats["vision"] == 2
        assert server._request_stats["code"] == 1

    def test_contention_warning_none(self):
        assert server._gpu_contention_warning("ollama") == ""

    def test_contention_warning_active(self):
        with server._gpu_request("ollama", "gen:big-model"):
            with server._gpu_request("ollama", "vision:other"):
                warning = server._gpu_contention_warning("ollama")
                assert "1 other request" in warning
                assert "active on ollama" in warning

    def test_contention_warning_plural(self):
        with server._gpu_request("ollama", "a:1"):
            with server._gpu_request("ollama", "b:2"):
                with server._gpu_request("ollama", "c:3"):
                    warning = server._gpu_contention_warning("ollama")
                    assert "2 other requests" in warning

    def test_gpu_tracker_stamps_client_machine(self):
        from lib import activity
        activity.init_db()
        with patch.object(server, "_current_client", return_value="jerry-laptop"):
            with server._gpu_request("ollama", "code:model-x"):
                pass
        row = activity.query_activity(60)["history"][0]
        assert row["machine"] == "jerry-laptop"

    def test_gpu_tracker_stamps_unknown_client_when_unset(self):
        from lib import activity
        activity.init_db()
        row_before = len(activity.query_activity(60)["history"])
        with patch.object(server, "_current_client", return_value=""):
            with server._gpu_request("ollama", "code:model-y"):
                pass
        history = activity.query_activity(60)["history"]
        assert len(history) == row_before + 1
        assert history[0]["machine"] == "unknown-client"


# ── X-SP-Client validation ──────────────────────────────────────────

class TestValidatedClient:
    def test_accepts_good_hostnames(self):
        assert server._validated_client("jerry-laptop") == "jerry-laptop"
        assert server._validated_client("MacBook-Pro.local") == "MacBook-Pro.local"

    def test_rejects_injection_attempt(self):
        assert server._validated_client("<img onerror=x>") == ""

    def test_rejects_too_long(self):
        assert server._validated_client("a" * 65) == ""

    def test_rejects_empty(self):
        assert server._validated_client("") == ""


class TestCurrentClient:
    """_current_client reads X-SP-Client off the current request context.

    These stub the request context to exercise the read/validation logic in
    isolation; the cross-task behavior over the real transport is proven by
    tests/test_mcp_attribution_e2e.py.
    """

    def _ctx_with_headers(self, headers):
        request = MagicMock()
        request.headers = headers
        ctx = MagicMock()
        ctx.request_context.request = request
        return ctx

    def test_reads_valid_header(self):
        ctx = self._ctx_with_headers({"x-sp-client": "jerry-laptop"})
        with patch.object(server.mcp, "get_context", return_value=ctx):
            assert server._current_client() == "jerry-laptop"

    def test_invalid_header_is_empty(self):
        ctx = self._ctx_with_headers({"x-sp-client": "<img onerror=x>"})
        with patch.object(server.mcp, "get_context", return_value=ctx):
            assert server._current_client() == ""

    def test_absent_header_is_empty(self):
        ctx = self._ctx_with_headers({})
        with patch.object(server.mcp, "get_context", return_value=ctx):
            assert server._current_client() == ""

    def test_no_request_is_empty(self):
        ctx = MagicMock()
        ctx.request_context.request = None
        with patch.object(server.mcp, "get_context", return_value=ctx):
            assert server._current_client() == ""

    def test_outside_request_context_is_empty(self):
        ctx = MagicMock()
        type(ctx).request_context = property(
            lambda self: (_ for _ in ()).throw(ValueError("no request")))
        with patch.object(server.mcp, "get_context", return_value=ctx):
            assert server._current_client() == ""


# ── Auth middleware logic ──────────────────────────────────────────

class TestAuthMiddlewareDispatch:
    """Test the REAL BearerAuthMiddleware.dispatch method."""

    @pytest.fixture(autouse=True)
    def _reset_sessions(self):
        with server._session_lock:
            server._authenticated_sessions.clear()
        yield
        with server._session_lock:
            server._authenticated_sessions.clear()

    def _make_request(self, path="/mcp", headers=None, query_params=None):
        req = MagicMock()
        req.url.path = path
        req.headers = headers or {}
        req.query_params = query_params or {}
        return req

    def _make_response(self, headers=None):
        resp = MagicMock()
        resp.headers = headers or {}
        return resp

    def _call(self, path, headers=None, query_params=None, resp_headers=None):
        import asyncio

        middleware = server.BearerAuthMiddleware.__new__(server.BearerAuthMiddleware)
        req = self._make_request(path, headers, query_params)
        resp = self._make_response(resp_headers)

        async def call_next(r):
            return resp
        call_next_mock = MagicMock(side_effect=call_next)

        async def run():
            return await middleware.dispatch(req, call_next_mock)

        result = asyncio.run(run())
        return result, call_next_mock, req

    def test_rejects_missing_token(self):
        result, call_next, _ = self._call("/mcp", headers={})
        call_next.assert_not_called()

    def test_a_non_ascii_token_is_refused_not_an_error(self):
        """hmac.compare_digest raises TypeError on non-ASCII str."""
        result, call_next, _ = self._call(
            "/mcp", headers={"authorization": "Bearer t\u00e9st"})
        call_next.assert_not_called()

    def test_rejects_wrong_token(self):
        result, call_next, _ = self._call("/mcp", headers={"authorization": "Bearer wrong-token"})
        call_next.assert_not_called()

    def test_allows_correct_token(self):
        result, call_next, req = self._call(
            "/mcp", headers={"authorization": f"Bearer {server.MCP_AUTH_TOKEN}"})
        call_next.assert_called_once_with(req)

    def test_the_media_model_list_skips_auth(self):
        """It names only the media models. The menu bar reads it without
        the token, and so do releases before v1.0.21 checking whether the
        desktop is up."""
        result, call_next, req = self._call("/api/mcp-models", headers={})
        call_next.assert_called_once_with(req)

    def test_activity_and_gpu_need_the_token(self):
        """They list recent requests, their errors, the machines that sent
        them and the work in flight, and tailscale serve makes every
        tailnet device a localhost caller."""
        for path in ("/gpu", "/activity"):
            result, call_next, _ = self._call(path, headers={})
            call_next.assert_not_called()
            result, call_next, req = self._call(
                path, headers={"authorization": f"Bearer {server.MCP_AUTH_TOKEN}"})
            call_next.assert_called_once_with(req)

    def test_well_known_skips_auth(self):
        result, call_next, req = self._call(
            "/.well-known/oauth-authorization-server", headers={})
        call_next.assert_called_once_with(req)

    def test_mcp_init_tracks_session(self):
        self._call(
            "/mcp",
            headers={"authorization": f"Bearer {server.MCP_AUTH_TOKEN}"},
            query_params={"session_id": "sess-abc"})
        with server._session_lock:
            assert "sess-abc" in server._authenticated_sessions

    def test_messages_with_valid_session_passes(self):
        with server._session_lock:
            server._authenticated_sessions["sess-ok"] = None
        result, call_next, req = self._call(
            "/messages", headers={}, query_params={"session_id": "sess-ok"})
        call_next.assert_called_once_with(req)

    def test_messages_with_unknown_session_rejects(self):
        result, call_next, _ = self._call(
            "/messages", headers={}, query_params={"session_id": "sess-unknown"})
        call_next.assert_not_called()

    def test_response_header_session_tracked(self):
        self._call(
            "/mcp",
            headers={"authorization": f"Bearer {server.MCP_AUTH_TOKEN}"},
            resp_headers={"mcp-session-id": "from-resp"})
        with server._session_lock:
            assert "from-resp" in server._authenticated_sessions


    def test_session_eviction_is_fifo(self):
        old_max = server._MAX_SESSIONS
        server._MAX_SESSIONS = 3
        try:
            for sid in ["first", "second", "third"]:
                self._call(
                    "/mcp",
                    headers={"authorization": f"Bearer {server.MCP_AUTH_TOKEN}"},
                    query_params={"session_id": sid})
            with server._session_lock:
                assert "first" in server._authenticated_sessions
                assert "second" in server._authenticated_sessions
                assert "third" in server._authenticated_sessions

            self._call(
                "/mcp",
                headers={"authorization": f"Bearer {server.MCP_AUTH_TOKEN}"},
                query_params={"session_id": "fourth"})
            with server._session_lock:
                assert "first" not in server._authenticated_sessions
                assert "second" in server._authenticated_sessions
                assert "fourth" in server._authenticated_sessions
        finally:
            server._MAX_SESSIONS = old_max


class TestPathValidation:
    """Path traversal prevention in MCP tools."""

    def test_home_directory_allowed(self):
        # Create a temp file under $HOME to test
        import tempfile
        home = Path.home()
        with tempfile.NamedTemporaryFile(dir=home, suffix=".txt", delete=False) as f:
            f.write(b"test")
            path = f.name
        try:
            assert server._validate_path(path) is None
        finally:
            Path(path).unlink()

    def test_tmp_directory_allowed(self):
        import tempfile
        with tempfile.NamedTemporaryFile(dir="/tmp", suffix=".txt", delete=False) as f:
            f.write(b"test")
            path = f.name
        try:
            assert server._validate_path(path) is None
        finally:
            Path(path).unlink()

    def test_etc_passwd_rejected(self):
        result = server._validate_path("/etc/passwd")
        assert result is not None
        assert "not allowed" in result

    def test_ssh_keys_rejected(self):
        result = server._validate_path("/root/.ssh/id_rsa")
        assert result is not None
        assert "not allowed" in result

    def test_proc_environ_rejected(self):
        result = server._validate_path("/proc/self/environ")
        assert result is not None
        assert "not allowed" in result

    def test_traversal_via_dotdot_rejected(self):
        # Try to escape from $HOME via ../
        result = server._validate_path(str(Path.home() / ".." / "etc" / "passwd"))
        assert result is not None
        assert "not allowed" in result

    def test_nonexistent_file_rejected_by_default(self):
        result = server._validate_path("/tmp/nonexistent_file_abc123.txt")
        assert result is not None
        assert "not found" in result.lower()

    def test_nonexistent_file_allowed_for_writes(self):
        result = server._validate_path("/tmp/new_output_file.png", must_exist=False)
        assert result is None

    def test_validate_paths_rejects_bad_in_list(self):
        import tempfile
        with tempfile.NamedTemporaryFile(dir="/tmp", suffix=".txt", delete=False) as f:
            f.write(b"test")
            good_path = f.name
        try:
            result = server._validate_paths([good_path, "/etc/passwd"])
            assert result is not None
            assert "not allowed" in result
        finally:
            Path(good_path).unlink()

    def test_extension_allowlist_rejects_id_rsa(self):
        """The extension gate stops prompt-injected calls like
        local_image_edit(image_path='~/.ssh/id_rsa') from passing
        validation just because the file is under $HOME."""
        import tempfile
        with tempfile.NamedTemporaryFile(dir="/tmp", suffix="", delete=False) as f:
            f.write(b"junk")
            sketchy = f.name
        try:
            err = server._validate_path(sketchy, allowed_exts=server._IMAGE_EXTS)
            assert err is not None
            assert "extension" in err.lower()
        finally:
            Path(sketchy).unlink()

    def test_extension_allowlist_accepts_image(self):
        import tempfile
        with tempfile.NamedTemporaryFile(dir="/tmp", suffix=".png", delete=False) as f:
            f.write(b"\x89PNG\r\n\x1a\n")
            good = f.name
        try:
            assert server._validate_path(
                good, allowed_exts=server._IMAGE_EXTS) is None
        finally:
            Path(good).unlink()

    def test_extension_allowlist_case_insensitive(self):
        import tempfile
        with tempfile.NamedTemporaryFile(dir="/tmp", suffix=".PNG", delete=False) as f:
            f.write(b"x")
            good = f.name
        try:
            assert server._validate_path(
                good, allowed_exts=server._IMAGE_EXTS) is None
        finally:
            Path(good).unlink()

    def test_text_exts_rejects_secret_files(self):
        """Tools that ingest arbitrary files (translate, summarize, embed,
        etc.) gate on _TEXT_EXTS so a prompt-injected call can't read e.g.
        ~/.ssh/id_rsa or ~/.aws/credentials and feed contents to the model."""
        import tempfile
        # Files an attacker would target — extensionless or non-text ext.
        targets = [
            ("id_rsa", ""),         # ssh private key (no ext)
            ("credentials", ""),    # .aws/credentials (no ext)
            ("Cookies.binarycookies", ".binarycookies"),
            ("passwd", ""),         # /etc/passwd-style (we have to use $HOME)
        ]
        for name, suffix in targets:
            with tempfile.NamedTemporaryFile(
                    dir="/tmp", prefix=name + "_", suffix=suffix,
                    delete=False) as f:
                f.write(b"secret\n")
                path = f.name
            try:
                err = server._validate_path(
                    path, allowed_exts=server._TEXT_EXTS)
                assert err is not None, f"{name} should have been rejected"
                assert "extension" in err.lower()
            finally:
                Path(path).unlink()

    def test_text_exts_accepts_common_code_and_docs(self):
        """The allowlist must cover everything a developer actually wants
        to summarize/embed, otherwise users will set SP_ALLOW_NO_AUTH-style
        escapes and we lose the gate."""
        import tempfile
        for suffix in (".py", ".md", ".json", ".yaml", ".sql", ".ts",
                       ".rs", ".go", ".log", ".txt"):
            with tempfile.NamedTemporaryFile(
                    dir="/tmp", suffix=suffix, delete=False) as f:
                f.write(b"hello\n")
                path = f.name
            try:
                err = server._validate_path(
                    path, allowed_exts=server._TEXT_EXTS)
                assert err is None, (
                    f"{suffix} should be permitted but got: {err}")
            finally:
                Path(path).unlink()


class TestSpeakReferenceVoice:
    """Drama 3 picks a new random voice per call unless it gets a
    reference clip, so local_speak supplies the preset's clip itself."""

    DRAMA = "mlx-community/fish-audio-drama-3-4bit"

    VOXTRAL = "mlx-community/Voxtral-4B-TTS-2603-mlx-bf16"

    def _speak(self, picked=DRAMA, **kwargs):
        import uuid
        calls = []

        def fake_generate_audio(**gen_kwargs):
            calls.append(gen_kwargs)
            out = Path(gen_kwargs["output_path"]) / f"{gen_kwargs['file_prefix']}.wav"
            out.write_bytes(b"RIFF")
            return True

        fake_module = MagicMock(generate_audio=fake_generate_audio)
        output_path = f"/tmp/sp_test_speak_{uuid.uuid4().hex}.wav"
        try:
            with patch.object(server, "pick_model", return_value=(picked, "mlx-audio")), \
                 patch.dict(sys.modules, {"mlx": MagicMock(), "mlx.core": MagicMock(),
                                          "mlx_audio": MagicMock(),
                                          "mlx_audio.tts": MagicMock(),
                                          "mlx_audio.tts.generate": fake_module}):
                result = asyncio.run(server.local_speak(
                    text="hello", output_path=output_path, **kwargs))
        finally:
            Path(output_path).unlink(missing_ok=True)
        return result, calls

    def test_drama_gets_the_preset_reference_clip(self):
        from lib.models import tts_reference_voice
        result, calls = self._speak(voice="casual_female")
        clip, transcript = tts_reference_voice("female")
        assert "Audio saved" in result
        assert calls[0]["ref_audio"] == clip
        assert calls[0]["ref_text"] == transcript

    def test_caller_reference_clip_wins(self, tmp_path, monkeypatch):
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        own_clip = tmp_path / "mine.wav"
        own_clip.write_bytes(b"RIFF")
        _, calls = self._speak(ref_audio=str(own_clip), ref_text="mine")
        assert calls[0]["ref_audio"] == str(own_clip)
        assert calls[0]["ref_text"] == "mine"

    def _own_clip(self, tmp_path, monkeypatch):
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        clip = tmp_path / "mine.wav"
        clip.write_bytes(b"RIFF")
        return str(clip)

    def test_a_clip_for_a_pick_that_cannot_clone_goes_to_chatterbox(self, tmp_path, monkeypatch):
        """Voxtral (the 32/64GB pick) never reads ref_audio: the caller got
        a preset voice and no warning."""
        clip = self._own_clip(tmp_path, monkeypatch)
        result, calls = self._speak(picked=self.VOXTRAL, ref_audio=clip)
        assert "chatterbox" in result
        assert "chatterbox" in calls[0]["model"]
        assert calls[0]["ref_audio"] == clip

    def test_a_clip_for_a_named_model_that_cannot_clone_is_an_error(self, tmp_path, monkeypatch):
        clip = self._own_clip(tmp_path, monkeypatch)
        result, calls = self._speak(picked=self.VOXTRAL, model=self.VOXTRAL, ref_audio=clip)
        assert result.startswith("Error") and "clone" in result, result
        assert calls == []

    def test_unknown_voice_is_an_error_not_a_random_voice(self):
        result, calls = self._speak(voice="alloy")
        assert result.startswith("Error")
        assert "alloy" in result
        assert calls == []


class TestSpeakOutputFile:
    """Real generate_audio over conftest's stand-in model."""

    @pytest.fixture
    def out(self, tmp_path, monkeypatch):
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        return tmp_path / "reply.wav"

    def _speak(self, out):
        with patch.object(server, "pick_model",
                          return_value=("mlx-community/Voxtral-4B-TTS-2603-mlx-4bit", "mlx-audio")):
            return asyncio.run(server.local_speak(text="hello", output_path=str(out)))

    def test_long_text_keeps_every_chunk(self, stub_tts_model, out):
        import soundfile as sf
        assert "Audio saved" in self._speak(out)
        assert sf.info(out).duration == pytest.approx(2.0)

    def test_failure_is_an_error_not_the_previous_calls_audio(self, stub_tts_model, out):
        out.write_bytes(b"audio from an earlier call")
        stub_tts_model.error = RuntimeError("out of memory")
        assert self._speak(out).startswith("Error")


def _png(path, size=(64, 64)):
    from PIL import Image
    Image.new("RGB", size, "red").save(path)


class _MediaJobHeldElsewhere:
    """Hold the media-job lock from another open file description, as the
    Playground's process would, and report whether a generator started
    before it was released."""

    def __init__(self, run_job):
        self.run_job = run_job
        self.started = threading.Event()

    def generator_started_while_held(self):
        import fcntl
        from lib.models import CONFIG_DIR
        with open(CONFIG_DIR / "media_job.lock", "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            worker = threading.Thread(target=self.run_job)
            worker.start()
            started_early = self.started.wait(timeout=0.3)
        worker.join(timeout=10)
        assert self.started.is_set(), "the job never ran after the lock was released"
        return started_early


def _phone_jpeg(path, stored_size, orientation):
    """A JPEG whose EXIF Orientation tag rotates it for display, as phone cameras write them."""
    from PIL import Image
    exif = Image.Exif()
    exif[0x0112] = orientation
    Image.new("RGB", stored_size, "red").save(path, exif=exif)


def _image_mflux_received(cmd):
    """The size mflux edits at: it turns the image by its EXIF Orientation
    tag, so a copy that kept the tag would be turned twice."""
    from PIL import Image, ImageOps
    flag = next(f for f in ("--image-paths", "--image-path") if f in cmd)
    with Image.open(cmd[cmd.index(flag) + 1]) as image:
        return ImageOps.exif_transpose(image).size


class TestImageSteps:
    """mflux 0.24 runs each model at its own schedule when --steps is
    absent (klein 4, FLUX 3 16, Ming 12). A fixed default overrode it:
    klein generated at 20 steps, five times its distilled schedule."""

    FLUX3 = "black-forest-labs/flux-3-image-klein"
    KLEIN = "black-forest-labs/FLUX.2-klein-4B"

    def _run(self, tool, model, tmp_path, monkeypatch, **kwargs):
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        commands = []

        def fake_mflux(cmd, **kw):
            commands.append(cmd)
            Path(cmd[cmd.index("--output") + 1]).write_bytes(b"PNG")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        out = tmp_path / "out.png"
        with patch.object(server, "pick_model", return_value=(model, "mflux")), \
             patch.object(server.subprocess, "run", fake_mflux):
            if tool == "edit":
                src = tmp_path / "in.png"
                _png(src)
                result = asyncio.run(server.local_image_edit(
                    image_path=str(src), prompt="make it red", output_path=str(out),
                    expand_prompt=False, **kwargs))
            else:
                result = asyncio.run(server.local_image(
                    prompt="a fox", output_path=str(out), expand_prompt=False, **kwargs))
        assert not result.startswith("Error"), result
        cmd = commands[-1]
        return int(cmd[cmd.index("--steps") + 1]) if "--steps" in cmd else None

    def test_generation_leaves_steps_to_mflux(self, tmp_path, monkeypatch):
        assert self._run("gen", self.FLUX3, tmp_path, monkeypatch) is None
        assert self._run("gen", self.KLEIN, tmp_path, monkeypatch) is None

    def test_edit_leaves_steps_to_mflux_unless_asked(self, tmp_path, monkeypatch):
        assert self._run("edit", self.FLUX3, tmp_path, monkeypatch) is None
        assert self._run("edit", self.KLEIN, tmp_path, monkeypatch) is None
        assert self._run("edit", self.FLUX3, tmp_path, monkeypatch, steps=8) == 8

    def _edit(self, tmp_path, monkeypatch, write_source):
        """Run an edit; return the size of the image mflux was handed and its command."""
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        received = []

        def fake_mflux(cmd, **kw):
            received.append((_image_mflux_received(cmd), cmd))
            Path(cmd[cmd.index("--output") + 1]).write_bytes(b"PNG")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        src = write_source(tmp_path)
        with patch.object(server, "pick_model", return_value=(self.FLUX3, "mflux")), \
             patch.object(server.subprocess, "run", fake_mflux):
            result = asyncio.run(server.local_image_edit(
                image_path=str(src), prompt="make it red", output_path=str(tmp_path / "out.png"),
                expand_prompt=False))
        assert not result.startswith("Error"), result
        return received[-1]

    def test_a_large_photo_is_edited_at_one_megapixel(self, tmp_path, monkeypatch):
        """A 12MP phone photo took FLUX 3 507s to edit on an M3 Ultra. mflux
        feeds a single-reference FLUX 3 edit its source at up to 4MP whatever
        --width/--height say, so the source itself has to arrive at 1MP."""
        def photo(size):
            return lambda tmp: (_png(tmp / "photo.png", size), tmp / "photo.png")[1]
        large, cmd = self._edit(tmp_path, monkeypatch, photo((4032, 3024)))
        assert large == (1168, 880)
        assert "--width" not in cmd and "--height" not in cmd
        assert self._edit(tmp_path, monkeypatch, photo((640, 480)))[0] == (640, 480)

    def test_a_portrait_phone_photo_is_edited_upright(self, tmp_path, monkeypatch):
        """Phones store portrait photos landscape with an EXIF Orientation
        tag; mflux rotates by it, so a size read from the stored pixels
        put portrait photos on a landscape canvas."""
        def portrait(tmp):
            _phone_jpeg(tmp / "portrait.jpg", (4032, 3024), orientation=6)
            return tmp / "portrait.jpg"
        assert self._edit(tmp_path, monkeypatch, portrait)[0] == (880, 1168)

    def test_the_source_copy_is_written_off_the_event_loop(self, tmp_path, monkeypatch):
        """Decoding and resizing a 12MP photo on the event-loop thread
        stalled every other tool call for that long."""
        threads = []
        real_write = server.write_edit_source

        def recording_write(source, dest_dir):
            threads.append(threading.current_thread())
            return real_write(source, dest_dir)

        monkeypatch.setattr(server, "write_edit_source", recording_write)
        self._edit(tmp_path, monkeypatch, lambda tmp: (_png(tmp / "in.png"), tmp / "in.png")[1])
        assert threads and threads[0] is not threading.main_thread()

    def test_image_and_video_jobs_wait_for_one_running_in_another_process(self, tmp_path, monkeypatch):
        """The lock was an asyncio.Lock, so a Playground image run could
        start beside an MCP one (on 32GB, two FLUX 3 runs beside the
        upsampler don't fit), and local_video took no lock at all."""
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        src = tmp_path / "in.png"
        _png(src)
        jobs = {
            "image": (self.KLEIN, lambda: server.local_image(
                prompt="a fox", output_path=str(tmp_path / "gen.png"), expand_prompt=False)),
            "edit": (self.KLEIN, lambda: server.local_image_edit(
                image_path=str(src), prompt="red", output_path=str(tmp_path / "edit.png"),
                expand_prompt=False)),
            "video": ("AITRADER/Wan2.2-T2V-A14B-mlx-bf16", lambda: server.local_video(
                prompt="a fox", output_path=str(tmp_path / "fox.mp4"))),
        }
        for name, (model, call) in jobs.items():
            held = _MediaJobHeldElsewhere(lambda: asyncio.run(call()))

            def fake_generator(cmd, **kw):
                held.started.set()
                out = next(cmd[i + 1] for i, a in enumerate(cmd) if a in ("--output", "--output-path"))
                Path(out).write_bytes(b"out")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with patch.object(server, "pick_model", return_value=(model, "mflux")), \
                 patch.object(server.subprocess, "run", fake_generator):
                assert not held.generator_started_while_held(), name

    def test_cancelling_a_queued_job_does_not_stall_the_server(self):
        """The waiter blocked in flock() on a thread-pool thread; cancelling
        it closed the lock file on the event-loop thread, and macOS blocks
        that close() until the other process lets go. Every MCP tool froze
        for the rest of the other job (Esc in Claude Code is enough)."""
        import sys
        from lib.media_jobs import MEDIA_JOB_LOCK_FILE
        holder = subprocess.Popen(
            [sys.executable, "-c",
             "import fcntl, sys, time\n"
             "lock = open(sys.argv[1], 'a'); fcntl.flock(lock, fcntl.LOCK_EX)\n"
             "print('held', flush=True); time.sleep(3)",
             str(MEDIA_JOB_LOCK_FILE)], stdout=subprocess.PIPE, text=True)
        try:
            assert holder.stdout.readline().strip() == "held"

            async def queued_job():
                async with server._one_media_job_at_a_time():
                    raise AssertionError("got the lock while another process held it")

            async def cancel_while_queued():
                waiter = asyncio.create_task(queued_job())
                await asyncio.sleep(0.3)
                waiter.cancel()
                started = time.monotonic()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
                return time.monotonic() - started

            assert asyncio.run(cancel_while_queued()) < 1.0
        finally:
            holder.kill()
            holder.wait()

    def test_a_cancelled_job_holds_the_lock_until_its_generator_exits(self, tmp_path, monkeypatch):
        """Cancelling the call doesn't stop mflux in its thread; releasing
        the lock then let the next job load a model beside it."""
        import fcntl
        from lib.media_jobs import MEDIA_JOB_LOCK_FILE
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        running, finish = threading.Event(), threading.Event()

        def slow_mflux(cmd, **kw):
            running.set()
            finish.wait(timeout=10)
            Path(cmd[cmd.index("--output") + 1]).write_bytes(b"PNG")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        def lock_is_free():
            with open(MEDIA_JOB_LOCK_FILE, "a") as probe:
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return True
                except BlockingIOError:
                    return False

        async def cancel_mid_job():
            job = asyncio.create_task(server.local_image(
                prompt="a fox", output_path=str(tmp_path / "fox.png"), expand_prompt=False))
            while not running.is_set():
                await asyncio.sleep(0.05)
            job.cancel()
            await asyncio.sleep(0.3)
            held_after_cancel = not lock_is_free()
            finish.set()
            with pytest.raises(asyncio.CancelledError):
                await job
            return held_after_cancel

        with patch.object(server, "pick_model", return_value=(self.KLEIN, "mflux")), \
             patch.object(server.subprocess, "run", slow_mflux):
            assert asyncio.run(cancel_mid_job())
        assert lock_is_free()

    def test_a_model_whose_mflux_binary_is_missing_falls_back(self, tmp_path, monkeypatch):
        """A machine whose mflux upgrade failed still downloads FLUX 3, and
        picking it meant every image call failed while klein would run."""
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        for name in ("mflux-generate-flux2", "mflux-generate-flux2-edit"):
            (bin_dir / name).write_text("#!/bin/sh\n")
            (bin_dir / name).chmod(0o755)
        monkeypatch.setenv("PATH", str(bin_dir))
        monkeypatch.setattr(server, "_models", {
            name: {"backend": "mflux", "task": task}
            for name in (self.FLUX3, self.KLEIN) for task in ("image_gen",)})
        monkeypatch.setattr(server, "load_mcp_prefs", lambda: {
            "image_gen": [self.FLUX3, self.KLEIN], "image_edit": [self.FLUX3, self.KLEIN]})
        assert server.pick_model("image_gen") == (self.KLEIN, "mflux")
        assert server.pick_model("image_edit") == (self.KLEIN, "mflux")

    def test_with_no_mflux_the_image_tools_say_to_install_it(self, tmp_path, monkeypatch):
        """The pickers skip models whose mflux binary is missing, so with no
        mflux at all nothing is eligible; "no model available" sent users
        looking for weights they already had."""
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.setattr(server, "_models", {
            name: {"backend": "mflux", "task": "image_gen"} for name in (self.FLUX3, self.KLEIN)})
        monkeypatch.setattr(server, "load_mcp_prefs", lambda: {
            "image_gen": [self.FLUX3, self.KLEIN], "image_edit": [self.FLUX3, self.KLEIN]})
        src = tmp_path / "in.png"
        _png(src)
        results = [asyncio.run(server.local_image(prompt="a fox", expand_prompt=False)),
                   asyncio.run(server.local_image_edit(image_path=str(src), prompt="red",
                                                       expand_prompt=False))]
        for result, binary in zip(results, ("mflux-generate-flux3", "mflux-generate-flux3-edit")):
            assert f"{binary} is not installed" in result, result
            assert f"mflux=={server.MFLUX_VERSION}" in result, result

    def test_a_named_model_without_its_binary_fails_before_upsampling(self, tmp_path, monkeypatch):
        """An explicit model skips the pickers' binary gate; it ran the 18GB
        upsampler and only then failed on the missing mflux tool."""
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        monkeypatch.setenv("PATH", str(tmp_path))
        src = tmp_path / "in.png"
        _png(src)
        upsampled = []

        async def fake_upsampler(*args):
            upsampled.append(args)
            return "A detailed caption.", "qwen3.8:27b"

        with patch.object(server, "pick_model", return_value=(self.FLUX3, "mflux")), \
             patch.object(server, "_upsample_image_prompt", fake_upsampler):
            results = [asyncio.run(server.local_image(prompt="a fox", model=self.FLUX3)),
                       asyncio.run(server.local_image_edit(image_path=str(src), prompt="red", model=self.FLUX3))]
        for result, binary in zip(results, ("mflux-generate-flux3", "mflux-generate-flux3-edit")):
            assert f"{binary} is not installed" in result, result
        assert upsampled == []

    def test_a_missing_mflux_binary_says_how_to_install_it(self, tmp_path, monkeypatch):
        """A machine whose mflux upgrade failed has FLUX 3 weights but no
        mflux-generate-flux3; a bare errno tells the user nothing."""
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        src = tmp_path / "in.png"
        _png(src)
        missing = FileNotFoundError(2, "No such file or directory", "mflux-generate-flux3")
        with patch.object(server, "pick_model", return_value=(self.FLUX3, "mflux")), \
             patch.object(server.subprocess, "run", side_effect=missing):
            results = [asyncio.run(server.local_image(prompt="a fox", expand_prompt=False)),
                       asyncio.run(server.local_image_edit(image_path=str(src), prompt="red",
                                                           expand_prompt=False))]
        for result in results:
            assert result.startswith("Error") and f"mflux=={server.MFLUX_VERSION}" in result, result

    def test_a_failed_edit_names_the_binary_that_failed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        src = tmp_path / "in.png"
        _png(src)
        failed = subprocess.CompletedProcess([], 1, stdout="", stderr="out of memory")
        with patch.object(server, "pick_model", return_value=(self.KLEIN, "mflux")), \
             patch.object(server.subprocess, "run", return_value=failed):
            result = asyncio.run(server.local_image_edit(image_path=str(src), prompt="make it red"))
        assert result.startswith("Error: mflux-generate-flux2-edit failed")


class TestImageCallsRunOneAtATime:
    """On a 32GB Mac two FLUX 3 runs (9GB each) beside an 18GB upsampler
    don't fit, and Claude fans out parallel calls."""

    def test_parallel_image_calls_never_overlap(self, tmp_path, monkeypatch):
        import threading
        import time as _time
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        running, most = [0], [0]
        guard = threading.Lock()

        def slow_mflux(cmd, **kw):
            with guard:
                running[0] += 1
                most[0] = max(most[0], running[0])
            _time.sleep(0.2)
            Path(cmd[cmd.index("--output") + 1]).write_bytes(b"PNG")
            with guard:
                running[0] -= 1
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        src = tmp_path / "in.png"
        _png(src)

        async def both():
            return await asyncio.gather(
                server.local_image(prompt="a fox", output_path=str(tmp_path / "a.png"), expand_prompt=False),
                server.local_image_edit(image_path=str(src), prompt="red",
                                        output_path=str(tmp_path / "b.png"), expand_prompt=False),
                server.local_image(prompt="a cat", output_path=str(tmp_path / "c.png"), expand_prompt=False))

        with patch.object(server, "pick_model", return_value=("black-forest-labs/flux-3-image-klein", "mflux")), \
             patch.object(server.subprocess, "run", slow_mflux):
            results = asyncio.run(both())
        assert all(not r.startswith("Error") for r in results), results
        assert most[0] == 1


class TestImagePromptUpsampling:
    """FLUX 3 Klein was trained on long captions; its card says to always
    expand the request with a prompt upsampler first."""

    FLUX3 = "black-forest-labs/flux-3-image-klein"
    KLEIN = "black-forest-labs/FLUX.2-klein-4B"
    VISION = "qwen3.8:27b"

    def _run(self, tool, model, tmp_path, monkeypatch, caption="A detailed caption.", **kwargs):
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        posted, commands = [], []

        class FakeUpsampler:
            def __init__(self, *args, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, json):
                posted.append((url, json))
                return MagicMock(status_code=200, json=lambda: {"message": {"content": caption}})

        def fake_mflux(cmd, **kw):
            commands.append(cmd)
            Path(cmd[cmd.index("--output") + 1]).write_bytes(b"PNG")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        def fake_pick(task, override=None):
            return (self.VISION, "ollama") if task == "vision" else (model, "mflux")

        out = tmp_path / "out.png"
        with patch.object(server, "pick_model", side_effect=fake_pick), \
             patch.object(server.subprocess, "run", fake_mflux), \
             patch.object(server.httpx, "AsyncClient", FakeUpsampler):
            if tool == "edit":
                src = tmp_path / "in.png"
                _png(src)
                result = asyncio.run(server.local_image_edit(
                    image_path=str(src), prompt="make it blue", output_path=str(out), **kwargs))
            else:
                result = asyncio.run(server.local_image(
                    prompt="a fox", output_path=str(out), **kwargs))
        sent_prompts = [cmd[cmd.index("--prompt") + 1] for cmd in commands]
        return result, posted, sent_prompts

    def test_flux3_generates_from_the_upsamplers_caption(self, tmp_path, monkeypatch):
        result, posted, sent = self._run("gen", self.FLUX3, tmp_path, monkeypatch)
        assert sent == ["A detailed caption."]
        url, body = posted[0]
        assert url.endswith("/api/chat") and body["model"] == self.VISION
        assert "A detailed caption." in result

    def test_flux3_edit_upsampler_sees_the_source_image(self, tmp_path, monkeypatch):
        import base64
        result, posted, sent = self._run("edit", self.FLUX3, tmp_path, monkeypatch)
        assert sent == ["A detailed caption."]
        source = (tmp_path / "in.png").read_bytes()
        assert posted[0][1]["messages"][1]["images"] == [base64.b64encode(source).decode()]

    def test_ming_generates_from_the_rewriters_json(self, tmp_path, monkeypatch):
        caption = {"canvas_settings": {"aspect_ratio": "1:1", "ambient_lighting": "dawn",
                                       "image_style": "photograph"}, "layers": []}
        _, posted, sent = self._run("gen", "inclusionAI/Ming-Image-0.2-Design", tmp_path,
                                    monkeypatch, caption=json.dumps(caption))
        assert json.loads(sent[0]) == caption
        assert posted[0][1]["format"] == "json"

    def test_expand_prompt_false_sends_the_prompt_as_written(self, tmp_path, monkeypatch):
        _, posted, sent = self._run("gen", self.FLUX3, tmp_path, monkeypatch, expand_prompt=False)
        assert sent == ["a fox"] and posted == []

    def test_models_without_an_upsampler_get_the_prompt_as_written(self, tmp_path, monkeypatch):
        _, posted, sent = self._run("gen", self.KLEIN, tmp_path, monkeypatch)
        assert sent == ["a fox"] and posted == []

    def test_failed_upsampling_is_an_error_and_generates_nothing(self, tmp_path, monkeypatch):
        """Falling back to the bare prompt would quietly underuse the model."""
        for tool in ("gen", "edit"):
            result, _, sent = self._run(tool, self.FLUX3, tmp_path, monkeypatch, caption="  ")
            assert result.startswith("Error") and "expand_prompt=False" in result
            assert sent == []


class TestTranscribeRouting:
    """Cohere Transcribe only serves calls that name a language it knows;
    audio in any other language comes back as text in the wrong script, so
    everything else must reach Whisper, which detects the language itself."""

    COHERE = "mlx-community/cohere-transcribe-2.0-8bit"
    MODELS = {
        COHERE: {"backend": "mlx-audio", "task": "transcription", "total_params_b": 2,
                 "active_params_b": 2, "context": 0, "vision": False},
        "whisper-v3-turbo": {"backend": "mlx", "task": "transcription", "total_params_b": 0.8,
                             "active_params_b": 0.8, "context": 0, "vision": False},
    }

    def _transcribe(self, tmp_path, monkeypatch, **kwargs):
        monkeypatch.setattr(server, "_ALLOWED_ROOTS", (*server._ALLOWED_ROOTS, tmp_path.resolve()))
        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"RIFF")
        sent_to_whisper = []

        class FakeWhisperServer:
            def __init__(self, *args, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, files, data):
                sent_to_whisper.append(data)
                return MagicMock(status_code=200, json=lambda: {"text": "whisper heard it"})

        with patch.object(server, "_models", self.MODELS), \
             patch.object(server, "load_mcp_prefs",
                          return_value={"transcription": [self.COHERE, "whisper-v3-turbo"]}), \
             patch.object(server, "transcribe_in_process",
                          side_effect=lambda **kw: f"cohere heard it in {kw['language']}"), \
             patch.object(server.httpx, "AsyncClient", FakeWhisperServer):
            result = asyncio.run(server.local_transcribe(audio_path=str(audio), **kwargs))
        return result, sent_to_whisper

    def test_a_named_language_cohere_knows_goes_to_cohere(self, tmp_path, monkeypatch):
        result, _ = self._transcribe(tmp_path, monkeypatch, language="pt-BR")
        assert "cohere heard it in pt" in result

    def test_no_language_goes_to_whisper(self, tmp_path, monkeypatch):
        result, sent = self._transcribe(tmp_path, monkeypatch)
        assert "whisper heard it" in result
        assert "language" not in sent[0]

    def test_a_language_cohere_doesnt_know_goes_to_whisper(self, tmp_path, monkeypatch):
        result, sent = self._transcribe(tmp_path, monkeypatch, language="hi")
        assert "whisper heard it" in result
        assert sent[0]["language"] == "hi"

    def test_asking_cohere_for_a_language_it_doesnt_know_is_an_error(self, tmp_path, monkeypatch):
        result, sent = self._transcribe(tmp_path, monkeypatch, language="hi", model=self.COHERE)
        assert result.startswith("Error")
        assert "hi" in result and "en" in result
        assert sent == []


class TestComputerUseScreenshotRequired:
    """local_computer_use must NOT auto-capture the screen. Auto-capture
    on the tailnet means one stolen token = silent screen harvesting."""

    def test_silent_screencapture_helper_removed(self):
        """_take_screenshot was the silent-capture helper.  Make sure it's
        gone — its presence (even unused) is a footgun."""
        assert not hasattr(server, "_take_screenshot"), (
            "Silent screen capture must not be reachable from MCP code.")

    def test_empty_screenshot_path_rejected(self):
        """The runtime guard catches empty strings even though the type
        annotation already forbids missing args at the schema level."""
        import asyncio
        result = asyncio.run(server.local_computer_use(
            intent="click submit", screenshot_path=""))
        assert "screenshot_path is required" in result.lower()

    def test_screenshot_path_extension_gated(self):
        """Even when the file exists and is under $HOME, a non-image
        extension is rejected — same threat as the text-tool case."""
        import asyncio
        import tempfile
        with tempfile.NamedTemporaryFile(
                dir="/tmp", suffix=".txt", delete=False) as f:
            f.write(b"not really an image")
            sketchy = f.name
        try:
            result = asyncio.run(server.local_computer_use(
                intent="click submit", screenshot_path=sketchy))
            assert "extension" in result.lower(), (
                f"expected extension rejection, got: {result!r}")
        finally:
            Path(sketchy).unlink()


class TestConfigurablePathRestrictions:
    """MCP_ALLOWED_PATHS in network.conf restricts file access."""

    def test_custom_allowed_roots(self, tmp_path):
        project_dir = tmp_path / "projects"
        project_dir.mkdir()
        test_file = project_dir / "test.txt"
        test_file.write_text("hello")

        old_roots = server._ALLOWED_ROOTS
        server._ALLOWED_ROOTS = (project_dir, Path("/tmp"), Path("/private/tmp"))
        try:
            assert server._validate_path(str(test_file)) is None
            result = server._validate_path(str(Path.home() / ".ssh" / "id_rsa"))
            assert result is not None
            assert "not allowed" in result
        finally:
            server._ALLOWED_ROOTS = old_roots

    def test_tmp_always_included(self, tmp_path):
        project_dir = tmp_path / "projects"
        project_dir.mkdir()

        old_roots = server._ALLOWED_ROOTS
        server._ALLOWED_ROOTS = (project_dir, Path("/tmp"), Path("/private/tmp"))
        try:
            result = server._validate_path("/tmp/some_file.txt", must_exist=False)
            assert result is None
        finally:
            server._ALLOWED_ROOTS = old_roots

    def test_load_allowed_roots_from_config(self, tmp_path):
        conf_file = tmp_path / "network.conf"
        conf_file.write_text('MCP_ALLOWED_PATHS="/Users/test/projects:/Users/test/data"\n')
        with patch.object(server, "NETWORK_CONF", conf_file):
            roots = server._load_allowed_roots()
        root_strs = [str(r) for r in roots]
        assert "/Users/test/projects" in root_strs
        assert "/Users/test/data" in root_strs
        assert str(Path("/tmp")) in root_strs

    def test_load_allowed_roots_defaults_without_config(self, tmp_path):
        conf_file = tmp_path / "nonexistent.conf"
        with patch.object(server, "NETWORK_CONF", conf_file):
            roots = server._load_allowed_roots()
        assert Path.home() in roots
        assert Path("/tmp") in roots


class TestUvicornGracefulShutdown:
    """The MCP server runs under uvicorn. On SIGTERM, uvicorn's default is to
    wait forever for in-flight requests — which never completes for the SSE
    long-poll Claude Code holds open. The menubar then SIGKILLs after 5s,
    yanking the SSE stream mid-byte. Claude's transport hits the unhandled
    error path and the CLI exits cleanly without an error.

    Setting timeout_graceful_shutdown bounds the drain window so uvicorn
    closes the connection itself (still abrupt from the wire's perspective,
    but with a defined boundary) and runs the lifespan shutdown — which
    triggers FastMCP's session_manager.__aexit__ for any application-level
    session cleanup.
    """

    def test_build_uvicorn_config_sets_graceful_shutdown_timeout(self):
        captured = {}

        def fake_config(*args, **kwargs):
            captured.update(kwargs)
            return MagicMock()

        fake_uvicorn = MagicMock()
        fake_uvicorn.Config = fake_config
        with patch.dict(sys.modules, {"uvicorn": fake_uvicorn}):
            server._build_uvicorn_config(MagicMock(), "127.0.0.1", 8100, "info")

        assert "timeout_graceful_shutdown" in captured, \
            "uvicorn.Config must be built with a finite graceful-shutdown timeout"
        timeout = captured["timeout_graceful_shutdown"]
        assert isinstance(timeout, (int, float)) and 1 <= timeout <= 10, \
            f"timeout_graceful_shutdown should be 1..10s, got {timeout}"

    def test_main_wires_through_build_uvicorn_config(self):
        """main() must use the helper — otherwise the timeout drifts away
        the next time someone edits the inline uvicorn.Config call."""
        import inspect
        src = inspect.getsource(server.main)
        assert "_build_uvicorn_config" in src, \
            "main() must call _build_uvicorn_config so the graceful-shutdown " \
            "timeout stays wired in"


class TestGpuStatusShape:
    """app/menubar.py::gpu_active_counts consumes {backend: {"active": int}} —
    guard the real endpoint's shape so a server-side change can't silently
    break the warm-ping busy gate."""

    def test_gpu_status_shape_matches_menubar_probe(self):
        import asyncio
        with patch.object(server, "JSONResponse", side_effect=lambda d: d):
            data = asyncio.run(server._gpu_status(None))
        for backend in ("ollama", "mlx", "ds4"):
            assert isinstance(data[backend]["active"], int)


# ── ds4 discovery ───────────────────────────────────────────────────

def _fake_discovery_client(ds4_up, ds4_context_length=None):
    """AsyncClient stub: Ollama and MLX unreachable; ds4 configurable.
    Exercises the real discover_models control flow, not a mock of it."""
    class _Resp:
        status_code = 200
        def json(self):
            if ds4_context_length is None:
                return {}
            return {"data": [{"id": "glm-5.2",
                               "context_length": ds4_context_length}]}

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            if url.startswith(server.DS4_URL):
                if ds4_up:
                    return _Resp()
                raise ConnectionError("ds4 down")
            raise ConnectionError("backend down")

        async def post(self, url, **kwargs):
            raise ConnectionError("backend down")

    return _Client


class TestDs4Discovery:
    def _discover(self, ds4_up, tmp_path, ds4_context_length=None):
        # MLX_SERVER_CONFIG must point away from the real user yaml: an
        # unmigrated ~/.config/mlx-server/config.yaml still lists glm-5.2
        # as an MLX served-name and would leak into the registry.
        from unittest.mock import MagicMock
        from pathlib import Path
        import lib.hf_scanner as hf_scanner
        with patch.object(server.httpx, "AsyncClient",
                          _fake_discovery_client(ds4_up, ds4_context_length)), \
             patch.object(server, "MLX_SERVER_CONFIG",
                          Path(tmp_path) / "absent.yaml"), \
             patch.object(hf_scanner, "scan_hf_cache",
                          MagicMock(return_value=[])):
            return asyncio.run(server.discover_models())

    def test_ds4_up_inserts_glm52_with_hardcoded_metadata(self, tmp_path):
        """ds4's /v1/models returns no params/vision metadata (this stub
        returns no body at all, exercising the DS4_CONTEXT fallback).
        Without the hardcoded params/vision, TASK_FILTERS min_active_b
        (reasoning: 10) and min_ctx (long_context: 64000) silently drop
        glm-5.2 from every task list."""
        models = self._discover(True, tmp_path)
        assert models["glm-5.2"] == {
            "backend": "ds4",
            "total_params_b": 740,
            "active_params_b": 32,
            "context": 131072,
            "vision": False,
        }

    def test_ds4_up_prefers_live_context_length(self, tmp_path):
        """A --ctx launch-flag drift must surface through discovery, not
        hide behind the DS4_CONTEXT constant."""
        models = self._discover(True, tmp_path, ds4_context_length=65536)
        assert models["glm-5.2"]["context"] == 65536

    def test_ds4_down_means_glm52_absent(self, tmp_path):
        """Same semantics as MLX-down today: unreachable backend, no model."""
        models = self._discover(False, tmp_path)
        assert "glm-5.2" not in models


class TestDs4YamlGate:
    """I2: mirrors app/profile-server.py's
    test_ds4_down_but_installed_keeps_glm52_absent. If a user's MLX yaml
    still lists glm-5.2 (unmigrated, or manually re-added per the rollback
    doc) and ds4 is provisioned but down, the MCP layer must not register
    it as an MLX-backed model — that would invite a stale 418GB cold load
    on a machine where ds4 is supposed to own the name."""

    def _discover(self, tmp_path, ds4_installed_value):
        from unittest.mock import MagicMock
        from pathlib import Path
        import lib.hf_scanner as hf_scanner

        yaml_path = Path(tmp_path) / "config.yaml"
        yaml_path.write_text(
            "models:\n"
            "  - model_path: mlx-community/GLM-5.2-4bit\n"
            "    model_type: lm\n"
            "    served_model_name: glm-5.2\n"
            "    context_length: 131072\n"
            "    on_demand: true\n")
        with patch.object(server.httpx, "AsyncClient",
                          _fake_discovery_client(False)), \
             patch.object(server, "MLX_SERVER_CONFIG", yaml_path), \
             patch.object(server, "ds4_installed",
                          return_value=ds4_installed_value), \
             patch.object(hf_scanner, "scan_hf_cache",
                          MagicMock(return_value=[])):
            return asyncio.run(server.discover_models())

    def test_ds4_down_but_installed_keeps_glm52_absent(self, tmp_path):
        models = self._discover(tmp_path, ds4_installed_value=True)
        assert "glm-5.2" not in models

    def test_ds4_not_installed_allows_mlx_glm52_fallback(self, tmp_path):
        models = self._discover(tmp_path, ds4_installed_value=False)
        assert "glm-5.2" in models
        assert models["glm-5.2"]["backend"] == "mlx"


# ── Model table refresh ─────────────────────────────────────────────

class _FakeBackends:
    """httpx.AsyncClient stand-in over mutable backend state, so the real
    discover_models control flow runs against backends that change."""

    def __init__(self):
        self.ds4_up = False
        self.ollama_tags = []  # [(name, digest)]
        self.ollama_version = "0.40.21"
        self.show_fails = set()
        self.show_status = {}  # name -> HTTP status for /api/show
        self.show_calls = []
        self.size_labels = {}  # name -> /api/tags parameter_size (default "8B")
        self.parameter_counts = {}  # name -> /api/show general.parameter_count

    def client_class(self):
        backends = self

        class _Resp:
            def __init__(self, body, status_code=200):
                self._body = body
                self.status_code = status_code

            def json(self):
                return self._body

        class _Client:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def get(self, url, **kwargs):
                if url == f"{server.OLLAMA_URL}/api/version":
                    return _Resp({"version": backends.ollama_version})
                if url == f"{server.OLLAMA_URL}/api/tags":
                    return _Resp({"models": [
                        {"name": name, "digest": digest,
                         "details": {"parameter_size": backends.size_labels.get(name, "8B")}}
                        for name, digest in backends.ollama_tags]})
                if url.startswith(server.DS4_URL) and backends.ds4_up:
                    return _Resp({"data": [{"id": "glm-5.2"}]})
                raise ConnectionError(f"{url} down")

            async def post(self, url, json=None, **kwargs):
                backends.show_calls.append(json["name"])
                if json["name"] in backends.show_fails:
                    raise TimeoutError("show timed out")
                status = backends.show_status.get(json["name"], 200)
                if status != 200:
                    return _Resp({"error": "model not found"}, status)
                model_info = {"llama.context_length": 8192}
                if json["name"] in backends.parameter_counts:
                    model_info["general.parameter_count"] = backends.parameter_counts[json["name"]]
                return _Resp({"model_info": model_info, "details": {"family": "llama"}})

        return _Client


@pytest.fixture
def fake_backends(monkeypatch, tmp_path):
    import lib.hf_scanner as hf_scanner
    backends = _FakeBackends()
    # raising=False: httpx is a MagicMock here, and earlier patch.object
    # cleanups can leave AsyncClient deleted from it.
    monkeypatch.setattr(server.httpx, "AsyncClient", backends.client_class(),
                        raising=False)
    monkeypatch.setattr(server, "MLX_SERVER_CONFIG", tmp_path / "absent.yaml")
    monkeypatch.setattr(hf_scanner, "scan_hf_cache", lambda *a, **kw: [])
    monkeypatch.setattr(server, "_ollama_show_cache", {})
    monkeypatch.setattr(server, "_backend_reachable", {})
    monkeypatch.setattr(server, "_models", {})
    return backends


class TestModelRefresh:
    def test_backend_that_comes_up_while_serving_becomes_routable(
            self, fake_backends, monkeypatch):
        """Discovery used to run only at startup and in local_models_status.
        At boot the MCP server starts ~25s before ds4, so glm-5.2 stayed
        missing (requests fell back to other models) until someone happened
        to call local_models_status. Driven through main() so the refresher
        has to be wired into the real serving path."""
        monkeypatch.setattr(server, "MODEL_REFRESH_INTERVAL_S", 0.01)
        monkeypatch.setattr(server.activity, "init_db", lambda: None)
        monkeypatch.setattr(server.anyio, "run",
                            lambda fn, *args: asyncio.run(fn(*args)),
                            raising=False)
        startup_table = {}

        class _UvicornServer:
            def __init__(self, config):
                pass

            async def serve(self):
                startup_table.update(server._models)
                fake_backends.ds4_up = True
                for _ in range(300):
                    await asyncio.sleep(0.01)
                    if server._resolve_model("glm-5.2"):
                        return

        monkeypatch.setitem(sys.modules, "uvicorn", MagicMock(
            Server=_UvicornServer, Config=MagicMock()))
        monkeypatch.setitem(sys.modules, "starlette.routing", MagicMock())
        server.main()
        assert "glm-5.2" not in startup_table
        assert server._resolve_model("glm-5.2") == ("glm-5.2", "ds4")

    def test_refresh_survives_a_failed_discovery(self, monkeypatch):
        """One exception must not end refreshing for the server's lifetime,
        which would silently bring back the startup-only behavior."""
        attempts = []

        async def flaky_discovery():
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("discovery blew up")
            return {"glm-5.2": {"backend": "ds4"}}

        monkeypatch.setattr(server, "discover_models", flaky_discovery)
        monkeypatch.setattr(server, "_models", {})

        async def run_until_refreshed():
            refresher = asyncio.create_task(
                server._refresh_models_forever(interval_s=0.01))
            for _ in range(300):
                await asyncio.sleep(0.01)
                if server._resolve_model("glm-5.2"):
                    break
            refresher.cancel()

        asyncio.run(run_until_refreshed())
        assert server._resolve_model("glm-5.2") == ("glm-5.2", "ds4")

    def test_tag_without_a_size_label_uses_the_exact_count(self, fake_backends):
        """/api/tags leaves parameter_size empty for Ollama's safetensors
        (MLX-engine) tags, so qwen3.8:27b-mlx, the code pick, was listed as
        0B and ranked last among fallbacks."""
        fake_backends.ollama_tags = [("qwen3.8:27b-mlx", "sha-a")]
        fake_backends.size_labels = {"qwen3.8:27b-mlx": ""}
        fake_backends.parameter_counts = {"qwen3.8:27b-mlx": 27_781_081_984}
        models = asyncio.run(server.discover_models())
        assert models["qwen3.8:27b-mlx"]["total_params_b"] == 28

    def test_unchanged_ollama_tags_are_not_shown_again(self, fake_backends):
        """Ollama logs every /api/show. Re-showing every installed tag on
        each refresh would add one log line per tag every 30s."""
        fake_backends.ollama_tags = [("qwen3:8b", "sha-a"), ("gemma4:31b", "sha-b")]
        asyncio.run(server.discover_models())
        asyncio.run(server.discover_models())
        assert sorted(fake_backends.show_calls) == ["gemma4:31b", "qwen3:8b"]

        fake_backends.ollama_tags = [("qwen3:8b", "sha-c"), ("gemma4:31b", "sha-b")]
        models = asyncio.run(server.discover_models())
        assert fake_backends.show_calls.count("qwen3:8b") == 2
        assert models["qwen3:8b"]["context"] == 8192

    def test_failed_show_is_retried_not_cached(self, fake_backends):
        """A show that failed leaves a degraded entry (no context, no
        vision). Caching it would keep the model degraded until restart."""
        fake_backends.ollama_tags = [("qwen3:8b", "sha-a")]
        fake_backends.show_fails = {"qwen3:8b"}
        assert asyncio.run(server.discover_models())["qwen3:8b"]["context"] == 0

        fake_backends.show_fails = set()
        assert asyncio.run(server.discover_models())["qwen3:8b"]["context"] == 8192

    def test_non_200_show_is_not_cached(self, fake_backends):
        """A 404/500 from /api/show is as degraded as a timeout."""
        fake_backends.ollama_tags = [("qwen3:8b", "sha-a")]
        fake_backends.show_status = {"qwen3:8b": 500}
        assert asyncio.run(server.discover_models())["qwen3:8b"]["context"] == 0

        fake_backends.show_status = {}
        assert asyncio.run(server.discover_models())["qwen3:8b"]["context"] == 8192

    def test_ollama_upgrade_shows_every_tag_again(self, fake_backends):
        """What /api/show reports (projector_info, which decides vision)
        depends on the Ollama version, and the fleet is being pushed to
        upgrade. Cached facts from the old server must not outlive it."""
        fake_backends.ollama_tags = [("qwen3:8b", "sha-a")]
        asyncio.run(server.discover_models())
        fake_backends.ollama_version = "0.40.22"
        asyncio.run(server.discover_models())
        assert fake_backends.show_calls == ["qwen3:8b", "qwen3:8b"]

    def test_unreachable_backend_is_logged_once_not_every_refresh(
            self, fake_backends, caplog):
        """Machines without ds4 (every tier below 512gb) would otherwise log
        'ds4 discovery skipped' every 30s, forever."""
        import logging as _logging
        with caplog.at_level(_logging.INFO):
            for _ in range(3):
                asyncio.run(server.discover_models())
            fake_backends.ds4_up = True
            asyncio.run(server.discover_models())
        ds4_lines = [r.getMessage() for r in caplog.records
                     if r.getMessage().startswith("ds4 ")]
        assert len(ds4_lines) == 2, ds4_lines
        assert "unreachable" in ds4_lines[0]
        assert "reachable again" in ds4_lines[1]


class TestVanishedBackendGrace:
    """A backend missing from one whole refresh is usually restarting (Ollama
    Restart, an app self-update). Dropping its models at once made requests
    silently reroute (code -> an unrelated MLX model) for up to 30s."""

    OLD = {"qwen3:8b": {"backend": "ollama"}, "glm-5.2": {"backend": "ds4"}}

    def test_backend_missing_once_keeps_its_models(self):
        table, kept = server._keep_vanished_backends_one_refresh(
            self.OLD, {"glm-5.2": {"backend": "ds4"}}, set())
        assert "qwen3:8b" in table
        assert kept == {"ollama"}

    def test_backend_missing_twice_drops_its_models(self):
        table, kept = server._keep_vanished_backends_one_refresh(
            self.OLD, {"glm-5.2": {"backend": "ds4"}}, {"ollama"})
        assert "qwen3:8b" not in table
        assert kept == set()

    def test_model_a_responding_backend_stopped_listing_is_dropped(self):
        old = {**self.OLD, "gemma4:31b": {"backend": "ollama"}}
        table, kept = server._keep_vanished_backends_one_refresh(
            old, dict(self.OLD), set())
        assert "gemma4:31b" not in table
        assert kept == set()


def test_unchanged_npz_weights_are_not_reread(tmp_path):
    """The model refresh rescans the HF cache every 30s, and counting a
    whisper .npz reads all 3GB of it. An unchanged file must be counted
    once; a changed one must be counted again."""
    np = pytest.importorskip("numpy")
    import os
    from lib.hf_scanner import _count_npz_params
    weights = tmp_path / "weights.npz"
    np.savez(weights, a=np.zeros(10), b=np.zeros((3, 4)))
    assert _count_npz_params(tmp_path)[0] == 22

    os.chmod(weights, 0)
    try:
        assert _count_npz_params(tmp_path)[0] == 22
    finally:
        os.chmod(weights, 0o644)

    np.savez(weights, a=np.zeros(100))
    assert _count_npz_params(tmp_path)[0] == 100
