"""The language models behind the assistant.

``anthropic`` (the default) is the API of Claude, ``openai`` is any endpoint that speaks chat completions, such as
OpenRouter or a local server. The environment, or ``ground_station/.env``, says which::

    ASSISTANT_PROVIDER   anthropic (default) or openai
    ASSISTANT_MODEL      default claude-opus-5-6; has to be given for openai
    ANTHROPIC_API_KEY    for anthropic, unless `ant auth login` has been used
    ASSISTANT_BASE_URL   openai only, for example https://openrouter.ai/api/v1
    ASSISTANT_API_KEY    openai only

Errors become a ``ProviderError`` that says what to change.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import httpx2     # comes with both SDKs, which let its errors through while an answer arrives

DEFAULT_MODEL = "claude-opus-5-6"
MAX_TOKENS = 32_000
SILENCE = 180.0             # s without a word of the service after which it is given up; a local model may read for minutes
_HERE = "in ground_station/.env and start the ground station again"


_SILENT = f"The service of the assistant has said nothing for {SILENCE / 60:.0f} minutes. Try again."
_BROKE_OFF = "The connection to the service of the assistant broke off in the middle of the answer. Try again."


class ProviderError(RuntimeError):
    """Something to set up, or a failure of the service, in words for the operator."""


class Stopped(Exception):
    """The operator has pressed Stop."""


@dataclass
class Call:
    id: str
    name: str
    input: dict | None      # None: what the model wrote is not valid


@dataclass
class Turn:
    message: Any            # as this provider wants it back
    calls: list[Call] = field(default_factory=list)
    refused: bool = False
    cut_off: bool = False   # it ran into its limit; calls in it are incomplete and left out


@dataclass(frozen=True)
class Config:
    provider: str
    model: str
    base_url: str | None = None
    api_key: str | None = None


def read_config(env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env

    def value(name: str) -> str | None:
        return (env.get(name) or "").strip() or None

    provider = (value("ASSISTANT_PROVIDER") or "anthropic").lower()
    if provider == "anthropic":
        return Config(provider, value("ASSISTANT_MODEL") or DEFAULT_MODEL, api_key=value("ANTHROPIC_API_KEY"))
    if provider == "openai":
        for name, what in (("ASSISTANT_MODEL", "the name of the model"), ("ASSISTANT_API_KEY", "the key of your endpoint")):
            if value(name) is None:
                raise ProviderError(f"Set {name}, {what}, {_HERE}.")
        return Config(provider, value("ASSISTANT_MODEL"), value("ASSISTANT_BASE_URL"), value("ASSISTANT_API_KEY"))
    raise ProviderError(f"ASSISTANT_PROVIDER is {provider!r}. Set it to anthropic or openai {_HERE}.")


def create_provider(config: Config) -> Provider:
    return AnthropicProvider(config) if config.provider == "anthropic" else OpenAIProvider(config)


class Provider:
    def __init__(self, config: Config) -> None:
        self.config = config

    def turn(self, system: str, messages: list, tools: list[dict], say: Callable[[str, str], None], stopped: Callable[[], bool]) -> Turn:
        """One answer of the model. ``say(kind, text)`` gets it piece by piece, with ``assistant`` or ``thinking`` as the kind."""
        raise NotImplementedError

    def results(self, results: list[tuple[Call, str, bool]]) -> list:
        """What the tools said, and whether they failed, as messages."""
        raise NotImplementedError


class AnthropicProvider(Provider):
    def __init__(self, config: Config) -> None:
        super().__init__(config)
        import anthropic

        self._client = anthropic.Anthropic(api_key=config.api_key, timeout=anthropic.Timeout(SILENCE, connect=15.0))
        if not (self._client.api_key or self._client.auth_token or self._client.credentials):
            raise ProviderError(f"Run `ant auth login`, or set ANTHROPIC_API_KEY {_HERE}.")

    def turn(self, system, messages, tools, say, stopped):
        import anthropic

        more: dict[str, Any] = {}
        if self.config.model.startswith(("claude-opus-5", "claude-sonnet-5-", "claude-fable-5")):
            # When its safety checks decline a request by mistake, another model answers it.
            more = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            with self._client.beta.messages.stream(
                model=self.config.model, max_tokens=MAX_TOKENS, system=system, tools=tools, messages=messages, cache_control={"type": "ephemeral"},
                thinking={"type": "adaptive", "display": "summarized"}, output_config={"effort": "medium"}, **more,
            ) as stream:
                for event in stream:
                    if stopped():
                        raise Stopped
                    if event.type == "content_block_delta" and event.delta.type == "text_delta":
                        say("assistant", event.delta.text)
                    elif event.type == "content_block_delta" and event.delta.type == "thinking_delta" and event.delta.thinking:
                        say("thinking", event.delta.thinking)
                answer = stream.get_final_message()
        except anthropic.AuthenticationError:
            raise ProviderError(f"The key was not accepted. Check ANTHROPIC_API_KEY {_HERE}.") from None
        except anthropic.PermissionDeniedError as e:
            raise ProviderError(f"This key may not do that: {_said(e)}") from None
        except anthropic.NotFoundError:
            raise ProviderError(f"There is no model {self.config.model!r}. Check ASSISTANT_MODEL {_HERE}.") from None
        except anthropic.RateLimitError:
            raise ProviderError("Too many requests, or the credit is used up. Wait a moment and try again.") from None
        except anthropic.APITimeoutError:
            raise ProviderError(_SILENT) from None
        except anthropic.APIConnectionError:
            raise ProviderError("The service of the assistant cannot be reached. Is this computer online?") from None
        except anthropic.OverloadedError:
            raise ProviderError("The service of the assistant is overloaded. Wait a moment and try again.") from None
        except anthropic.APIError as e:
            raise ProviderError(f"The service of the assistant reports an error: {_said(e)}") from None
        except httpx2.TimeoutException:
            raise ProviderError(_SILENT) from None
        except httpx2.HTTPError:
            raise ProviderError(_BROKE_OFF) from None
        # Only with this reason are the calls complete.
        calls = [Call(block.id, block.name, block.input if isinstance(block.input, dict) else None) for block in answer.content
                 if block.type == "tool_use"] if answer.stop_reason == "tool_use" else []
        return Turn({"role": "assistant", "content": answer.content}, calls, answer.stop_reason == "refusal",
                    answer.stop_reason in ("max_tokens", "model_context_window_exceeded", "schema_enforcement_failed"))

    def results(self, results):
        return [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": failed} for call, text, failed in results]}]


class OpenAIProvider(Provider):
    def __init__(self, config: Config) -> None:
        super().__init__(config)
        import openai

        self._client = openai.OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=openai.Timeout(SILENCE, connect=15.0))

    def turn(self, system, messages, tools, say, stopped):
        import openai

        functions = [{"type": "function", "function": {"name": tool["name"], "description": tool["description"], "parameters": tool["input_schema"]}} for tool in tools]
        text, reason = "", None
        pieces: dict[int, dict[str, str]] = {}
        try:
            stream = self._client.chat.completions.create(
                model=self.config.model, messages=[{"role": "system", "content": system}, *messages], tools=functions, stream=True)
            for chunk in stream:
                if stopped():
                    stream.close()
                    raise Stopped
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                reason = choice.finish_reason or reason
                if choice.delta is None:
                    continue
                thought = getattr(choice.delta, "reasoning_content", None) or getattr(choice.delta, "reasoning", None)
                if isinstance(thought, str) and thought:
                    say("thinking", thought)
                if choice.delta.content:
                    text += choice.delta.content
                    say("assistant", choice.delta.content)
                for piece in choice.delta.tool_calls or []:
                    call = pieces.setdefault(piece.index, {"id": "", "name": "", "arguments": ""})
                    call["id"] = piece.id or call["id"]
                    if piece.function is not None:
                        call["name"] += piece.function.name or ""
                        call["arguments"] += piece.function.arguments or ""
        except openai.AuthenticationError:
            raise ProviderError(f"The key was not accepted. Check ASSISTANT_API_KEY {_HERE}.") from None
        except openai.NotFoundError:
            raise ProviderError(f"There is no model {self.config.model!r}, or no such address. Check ASSISTANT_MODEL and ASSISTANT_BASE_URL {_HERE}.") from None
        except openai.RateLimitError:
            raise ProviderError("Too many requests, or the credit is used up. Wait a moment and try again.") from None
        except openai.APITimeoutError:
            raise ProviderError(_SILENT) from None
        except openai.APIConnectionError:
            raise ProviderError(f"The endpoint cannot be reached. Is this computer online? Otherwise check ASSISTANT_BASE_URL {_HERE}.") from None
        except openai.APIError as e:
            raise ProviderError(f"The endpoint reports an error: {_said(e)}") from None
        except httpx2.TimeoutException:
            raise ProviderError(_SILENT) from None
        except httpx2.HTTPError:
            raise ProviderError(_BROKE_OFF) from None
        cut_off = reason == "length"
        raw = [] if cut_off else [{**pieces[k], "id": pieces[k]["id"] or f"call_{k}"} for k in sorted(pieces)]
        message: dict[str, Any] = {"role": "assistant", "content": text or None}
        if raw:
            message["tool_calls"] = [{"id": call["id"], "type": "function", "function": {"name": call["name"], "arguments": call["arguments"] or "{}"}} for call in raw]
        elif not text:
            message["content"] = ""     # some endpoints refuse a message with nothing in it
        return Turn(message, [Call(call["id"], call["name"], _object(call["arguments"])) for call in raw], reason == "content_filter", cut_off)

    def results(self, results):
        return [{"role": "tool", "tool_call_id": call.id, "content": f"Failed: {text}" if failed else text} for call, text, failed in results]


def _said(e: Any) -> str:
    """What the service itself says, without the JSON around it."""
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        body = inner.get("message") if isinstance(inner, dict) else inner
    said = " ".join((body if isinstance(body, str) and body.strip() else e.message).split())[:300].rstrip(".")
    code = getattr(e, "status_code", None)
    return f"{said}{f' (HTTP {code})' if code and code != 200 else ''}."


def _object(text: str) -> dict | None:
    try:
        value = json.loads(text) if text.strip() else {}
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
