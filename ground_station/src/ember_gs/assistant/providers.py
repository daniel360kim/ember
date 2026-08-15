"""LLM provider abstraction for the embedded assistant.

Two implementations behind one tiny interface:

* ``AnthropicProvider`` — the default; streams from the Anthropic API with
  adaptive thinking (summarized) and a cached system prompt.
* ``OpenAIProvider`` — any OpenAI-compatible chat-completions endpoint
  (OpenRouter, llama.cpp server, vLLM, …) selected via ``.env``.

Configuration (loaded from the environment; ``core/dotenv.py`` reads .env):

    ASSISTANT_PROVIDER  "anthropic" (default) | "openai"
    ASSISTANT_MODEL     model id (default "claude-opus-5" for anthropic;
                        REQUIRED for openai)
    ASSISTANT_BASE_URL  openai only — endpoint base, e.g.
                        https://openrouter.ai/api/v1 (default: OpenAI itself)
    ASSISTANT_API_KEY   openai only (anthropic uses ANTHROPIC_API_KEY)

Providers normalize SDK errors into ``ProviderError`` whose message names the
exact .env variable to fix, so the chat panel can surface actionable text.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5"
MAX_TOKENS = 8000


class ProviderError(RuntimeError):
    """Configuration or API failure, with a user-actionable message."""


class TurnCancelled(Exception):
    """The operator pressed Stop mid-stream."""


@dataclass
class TurnResult:
    assistant_message: Any                      # provider-native, for history
    tool_calls: list[tuple[str, str, dict]]     # (id, name, input)
    stop_reason: str                            # "end_turn" | "tool_use" | "refusal" | ...
    input_tokens: int = 0
    output_tokens: int = 0
    text: str = ""                              # accumulated assistant text


@dataclass
class ProviderConfig:
    provider: str
    model: str
    base_url: str | None = None
    api_key: str | None = None

    @property
    def label(self) -> str:
        return f"{self.provider} · {self.model}"


def read_config(env: dict | None = None) -> ProviderConfig:
    """Resolve provider settings from the environment. Raises ProviderError
    with the exact .env variable to set when the config is incomplete."""
    e = os.environ if env is None else env
    provider = (e.get("ASSISTANT_PROVIDER") or "anthropic").strip().lower()
    if provider == "anthropic":
        model = (e.get("ASSISTANT_MODEL") or DEFAULT_ANTHROPIC_MODEL).strip()
        if not e.get("ANTHROPIC_API_KEY"):
            raise ProviderError(
                "ANTHROPIC_API_KEY is not set — add it to ground_station/.env "
                "(or export it) and restart.")
        return ProviderConfig("anthropic", model)
    if provider == "openai":
        model = (e.get("ASSISTANT_MODEL") or "").strip()
        if not model:
            raise ProviderError(
                "ASSISTANT_MODEL is not set — required when "
                "ASSISTANT_PROVIDER=openai (e.g. ASSISTANT_MODEL=gpt-4.1).")
        api_key = (e.get("ASSISTANT_API_KEY") or "").strip()
        if not api_key:
            raise ProviderError(
                "ASSISTANT_API_KEY is not set — required when "
                "ASSISTANT_PROVIDER=openai (the key for your endpoint).")
        base_url = (e.get("ASSISTANT_BASE_URL") or "").strip() or None
        return ProviderConfig("openai", model, base_url=base_url, api_key=api_key)
    raise ProviderError(
        f"ASSISTANT_PROVIDER={provider!r} is not supported — set it to "
        "'anthropic' or 'openai' in ground_station/.env.")


def config_error(env: dict | None = None) -> str | None:
    """Return the setup problem as text, or None if the config looks valid."""
    try:
        read_config(env)
        return None
    except ProviderError as exc:
        return str(exc)


def create_provider(config: ProviderConfig | None = None) -> "Provider":
    cfg = config or read_config()
    if cfg.provider == "anthropic":
        return AnthropicProvider(cfg)
    return OpenAIProvider(cfg)


# ---------------------------------------------------------------------------


class Provider:
    """One streamed model turn + provider-specific message plumbing."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @property
    def label(self) -> str:
        return self.config.label

    def user_message(self, text: str) -> dict:
        return {"role": "user", "content": text}

    def stream_turn(self, system: str, messages: list, tools: list[dict],
                    on_text: Callable[[str], None],
                    on_thinking: Callable[[str], None],
                    should_stop: Callable[[], bool] = lambda: False) -> TurnResult:
        raise NotImplementedError

    def tool_result_messages(self, results: list[tuple[str, str, str, bool]]) -> list:
        """(tool_use_id, name, result_text, is_error) -> history messages."""
        raise NotImplementedError


class AnthropicProvider(Provider):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError:
                raise ProviderError(
                    "The 'anthropic' package is not installed (uv sync).") from None
            self._client = anthropic.Anthropic()
        return self._client

    def stream_turn(self, system, messages, tools, on_text, on_thinking,
                    should_stop=lambda: False) -> TurnResult:
        import anthropic

        client = self._get_client()
        text_parts: list[str] = []
        try:
            with client.messages.stream(
                model=self.config.model,
                max_tokens=MAX_TOKENS,
                system=[{"type": "text", "text": system,
                         "cache_control": {"type": "ephemeral"}}],
                thinking={"type": "adaptive", "display": "summarized"},
                tools=tools,
                messages=messages,
            ) as stream:
                for event in stream:
                    if should_stop():
                        stream.close()
                        raise TurnCancelled()
                    if event.type == "content_block_delta":
                        if event.delta.type == "text_delta":
                            text_parts.append(event.delta.text)
                            on_text(event.delta.text)
                        elif event.delta.type == "thinking_delta":
                            if event.delta.thinking:
                                on_thinking(event.delta.thinking)
                response = stream.get_final_message()
        except TurnCancelled:
            raise
        except anthropic.AuthenticationError:
            raise ProviderError(
                "Anthropic authentication failed — check ANTHROPIC_API_KEY in "
                "ground_station/.env and restart.") from None
        except anthropic.NotFoundError:
            raise ProviderError(
                f"Model {self.config.model!r} not found — check ASSISTANT_MODEL "
                "in ground_station/.env.") from None
        except anthropic.RateLimitError:
            raise ProviderError("Rate limited by the API — wait a moment and retry.") from None
        except anthropic.APIConnectionError:
            raise ProviderError("Cannot reach the Anthropic API — check your network.") from None
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"API error {exc.status_code}: {exc.message}") from None

        tool_calls = [(b.id, b.name, dict(b.input))
                      for b in response.content if b.type == "tool_use"]
        return TurnResult(
            assistant_message={"role": "assistant", "content": response.content},
            tool_calls=tool_calls,
            stop_reason=response.stop_reason or "end_turn",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            text="".join(text_parts),
        )

    def tool_result_messages(self, results):
        blocks = []
        for tool_use_id, _name, text, is_error in results:
            block = {"type": "tool_result", "tool_use_id": tool_use_id, "content": text}
            if is_error:
                block["is_error"] = True
            blocks.append(block)
        return [{"role": "user", "content": blocks}]


# ---------------------------------------------------------------------------


def convert_tools_to_openai(tools: list[dict]) -> list[dict]:
    """Anthropic-shape tool schemas -> OpenAI function tools."""
    out = []
    for t in tools:
        out.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        })
    return out


@dataclass
class _ToolCallAccum:
    """Accumulates streamed OpenAI tool_calls deltas (index-keyed)."""

    calls: dict[int, dict] = field(default_factory=dict)

    def feed(self, delta_tool_calls) -> None:
        for tc in delta_tool_calls or []:
            slot = self.calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
            if getattr(tc, "id", None):
                slot["id"] = tc.id
            fn = getattr(tc, "function", None)
            if fn is not None:
                if getattr(fn, "name", None):
                    slot["name"] += fn.name
                if getattr(fn, "arguments", None):
                    slot["arguments"] += fn.arguments

    def finish(self) -> list[tuple[str, str, dict]]:
        result = []
        for idx in sorted(self.calls):
            slot = self.calls[idx]
            call_id = slot["id"] or f"call_{idx}"
            try:
                args = json.loads(slot["arguments"]) if slot["arguments"].strip() else {}
            except json.JSONDecodeError:
                args = {}
            result.append((call_id, slot["name"], args))
        return result

    def raw_calls(self) -> list[dict]:
        """OpenAI-shape tool_calls entries for the assistant history message."""
        out = []
        for idx in sorted(self.calls):
            slot = self.calls[idx]
            out.append({
                "id": slot["id"] or f"call_{idx}",
                "type": "function",
                "function": {"name": slot["name"],
                             "arguments": slot["arguments"] or "{}"},
            })
        return out


class OpenAIProvider(Provider):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import openai
            except ImportError:
                raise ProviderError(
                    "The 'openai' package is not installed (uv sync).") from None
            kwargs: dict = {"api_key": self.config.api_key}
            if self.config.base_url:
                kwargs["base_url"] = self.config.base_url
            self._client = openai.OpenAI(**kwargs)
        return self._client

    def _create_stream(self, client, messages, tools, with_usage: bool):
        kwargs: dict = dict(
            model=self.config.model,
            messages=messages,
            tools=tools,
            max_tokens=MAX_TOKENS,
            stream=True,
        )
        if with_usage:
            kwargs["stream_options"] = {"include_usage": True}
        return client.chat.completions.create(**kwargs)

    def stream_turn(self, system, messages, tools, on_text, on_thinking,
                    should_stop=lambda: False) -> TurnResult:
        import openai

        client = self._get_client()
        oa_messages = [{"role": "system", "content": system}] + list(messages)
        oa_tools = convert_tools_to_openai(tools)
        try:
            try:
                stream = self._create_stream(client, oa_messages, oa_tools, True)
            except openai.BadRequestError as exc:
                # Some OpenAI-compatible servers reject stream_options.
                if "stream_options" not in str(exc):
                    raise
                stream = self._create_stream(client, oa_messages, oa_tools, False)

            text_parts: list[str] = []
            accum = _ToolCallAccum()
            finish_reason = None
            in_tok = out_tok = 0
            for chunk in stream:
                if should_stop():
                    stream.close()
                    raise TurnCancelled()
                if getattr(chunk, "usage", None):
                    in_tok = chunk.usage.prompt_tokens or 0
                    out_tok = chunk.usage.completion_tokens or 0
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                delta = choice.delta
                if delta is None:
                    continue
                if delta.content:
                    text_parts.append(delta.content)
                    on_text(delta.content)
                reasoning = getattr(delta, "reasoning_content", None) or \
                    getattr(delta, "reasoning", None)
                if isinstance(reasoning, str) and reasoning:
                    on_thinking(reasoning)
                accum.feed(getattr(delta, "tool_calls", None))
        except TurnCancelled:
            raise
        except openai.AuthenticationError:
            raise ProviderError(
                "Endpoint authentication failed — check ASSISTANT_API_KEY in "
                "ground_station/.env.") from None
        except openai.NotFoundError:
            raise ProviderError(
                f"Model or endpoint not found — check ASSISTANT_MODEL "
                f"({self.config.model!r}) and ASSISTANT_BASE_URL in "
                "ground_station/.env.") from None
        except openai.RateLimitError:
            raise ProviderError("Rate limited by the endpoint — wait and retry.") from None
        except openai.APIConnectionError:
            raise ProviderError(
                "Cannot reach the endpoint — check ASSISTANT_BASE_URL and your "
                "network.") from None
        except openai.APIStatusError as exc:
            raise ProviderError(f"API error {exc.status_code}: {exc.message}") from None

        tool_calls = accum.finish()
        text = "".join(text_parts)
        assistant_message: dict = {"role": "assistant", "content": text or None}
        raw_calls = accum.raw_calls()
        if raw_calls:
            assistant_message["tool_calls"] = raw_calls
        stop_reason = "tool_use" if tool_calls else \
            ("end_turn" if finish_reason in (None, "stop") else finish_reason)
        return TurnResult(
            assistant_message=assistant_message,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            input_tokens=in_tok,
            output_tokens=out_tok,
            text=text,
        )

    def tool_result_messages(self, results):
        return [{"role": "tool", "tool_call_id": tool_use_id, "content": text}
                for tool_use_id, _name, text, _is_error in results]
