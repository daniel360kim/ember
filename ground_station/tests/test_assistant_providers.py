"""Provider abstraction tests — pure config/conversion logic, no network."""

from types import SimpleNamespace

import pytest

from ember_gs.assistant import providers
from ember_gs.assistant.providers import (
    AnthropicProvider,
    OpenAIProvider,
    ProviderError,
    _ToolCallAccum,
    config_error,
    convert_tools_to_openai,
    create_provider,
    read_config,
)
from ember_gs.assistant.tools import TOOLS


def _clean_env(monkeypatch):
    for key in ("ASSISTANT_PROVIDER", "ASSISTANT_MODEL", "ASSISTANT_BASE_URL",
                "ASSISTANT_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)


# -- selection from env -------------------------------------------------------

def test_default_provider_is_anthropic(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    cfg = read_config()
    assert cfg.provider == "anthropic"
    assert cfg.model == providers.DEFAULT_ANTHROPIC_MODEL
    assert isinstance(create_provider(cfg), AnthropicProvider)


def test_anthropic_model_override(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("ASSISTANT_MODEL", "claude-haiku-4-5")
    assert read_config().model == "claude-haiku-4-5"


def test_anthropic_missing_key_names_variable(monkeypatch):
    _clean_env(monkeypatch)
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        read_config()
    assert "ANTHROPIC_API_KEY" in config_error()


def test_openai_selection_and_required_vars(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ASSISTANT_PROVIDER", "openai")
    with pytest.raises(ProviderError, match="ASSISTANT_MODEL"):
        read_config()
    monkeypatch.setenv("ASSISTANT_MODEL", "gpt-4.1")
    with pytest.raises(ProviderError, match="ASSISTANT_API_KEY"):
        read_config()
    monkeypatch.setenv("ASSISTANT_API_KEY", "sk-or-test")
    cfg = read_config()
    assert cfg.provider == "openai" and cfg.model == "gpt-4.1"
    assert cfg.base_url is None
    monkeypatch.setenv("ASSISTANT_BASE_URL", "https://openrouter.ai/api/v1")
    assert read_config().base_url == "https://openrouter.ai/api/v1"
    assert isinstance(create_provider(read_config()), OpenAIProvider)
    assert config_error() is None


def test_unknown_provider_rejected(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("ASSISTANT_PROVIDER", "gemini")
    with pytest.raises(ProviderError, match="ASSISTANT_PROVIDER"):
        read_config()


# -- tool schema conversion --------------------------------------------------

def test_openai_tool_conversion_round_trip():
    converted = convert_tools_to_openai(TOOLS)
    assert len(converted) == len(TOOLS)
    for src, dst in zip(TOOLS, converted):
        assert dst["type"] == "function"
        fn = dst["function"]
        assert fn["name"] == src["name"]
        assert fn["description"] == src["description"]
        assert fn["parameters"] == src["input_schema"]
        assert fn["parameters"]["additionalProperties"] is False
        # No Anthropic-specific fields leak into the OpenAI shape.
        assert "input_schema" not in fn and "strict" not in dst
        assert set(dst.keys()) == {"type", "function"}
        assert set(fn.keys()) == {"name", "description", "parameters"}


# -- streamed tool_calls accumulation ------------------------------------------

def _delta(index, id=None, name=None, arguments=None):
    return SimpleNamespace(
        index=index, id=id,
        function=SimpleNamespace(name=name, arguments=arguments))


def test_tool_call_accumulation_index_based():
    accum = _ToolCallAccum()
    # Two parallel calls, arguments split across several chunks.
    accum.feed([_delta(0, id="call_a", name="get_telemetry", arguments="")])
    accum.feed([_delta(1, id="call_b", name="run_self_test", arguments='{"test')])
    accum.feed([_delta(0, arguments="{}")])
    accum.feed([_delta(1, arguments='_id": 3}')])
    calls = accum.finish()
    assert calls == [("call_a", "get_telemetry", {}),
                     ("call_b", "run_self_test", {"test_id": 3})]
    raw = accum.raw_calls()
    assert raw[0]["type"] == "function"
    assert raw[1]["function"]["arguments"] == '{"test_id": 3}'


def test_tool_call_accumulation_handles_missing_ids_and_bad_json():
    accum = _ToolCallAccum()
    accum.feed([_delta(0, name="ping", arguments="not-json")])
    calls = accum.finish()
    assert calls == [("call_0", "ping", {})]


# -- tool result message shapes -------------------------------------------------

def test_tool_result_message_shapes():
    a = AnthropicProvider(providers.ProviderConfig("anthropic", "m"))
    msgs = a.tool_result_messages([("tu_1", "ping", "ack: OK", False),
                                   ("tu_2", "ping", "error: x", True)])
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    blocks = msgs[0]["content"]
    assert blocks[0] == {"type": "tool_result", "tool_use_id": "tu_1",
                         "content": "ack: OK"}
    assert blocks[1]["is_error"] is True

    o = OpenAIProvider(providers.ProviderConfig("openai", "m", api_key="k"))
    msgs = o.tool_result_messages([("call_1", "ping", "ack: OK", False)])
    assert msgs == [{"role": "tool", "tool_call_id": "call_1", "content": "ack: OK"}]
