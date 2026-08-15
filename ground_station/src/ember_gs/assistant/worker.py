"""AgentWorker: runs the provider-agnostic tool-use loop on a background thread.

Manual agentic loop with streaming (the tool calls must marshal onto the Qt
main thread, and we stream text deltas into the chat panel as they arrive).
The conversation history lives here in the provider's native message format;
one worker per chat session. The provider (Anthropic / OpenAI-compatible) is
picked from the environment on first use — see ``providers.py``.
"""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from .prompt import build_system_prompt
from .providers import Provider, ProviderError, TurnCancelled, create_provider
from .tools import TOOLS, ToolExecutor

MAX_TOOL_TURNS = 25


class AgentWorker(QThread):
    text_delta = Signal(str)              # streaming assistant text
    thinking_delta = Signal(str)          # streaming summarized thinking
    tool_started = Signal(str, str)       # name, compact input repr
    tool_finished = Signal(str, str, bool)  # name, result text, is_error
    usage_update = Signal(int, int)       # input tokens, output tokens (per request)
    turn_done = Signal()
    stopped = Signal()                    # operator pressed Stop mid-turn
    error = Signal(str)

    def __init__(self, executor: ToolExecutor) -> None:
        super().__init__()
        self._executor = executor
        self._system = build_system_prompt()
        self._messages: list = []           # provider-native history
        self._plain: list[dict] = []        # text-only mirror for persistence
        self._pending_user: str | None = None
        self._stop = False
        self._provider: Provider | None = None

    # -- API (main thread) ----------------------------------------------------

    def ask(self, text: str) -> None:
        """Queue one user message and start the thread for this turn."""
        self._pending_user = text
        self.start()

    def cancel(self) -> None:
        self._stop = True

    def reset_conversation(self) -> None:
        self._messages = []
        self._plain = []

    def seed_history(self, plain_messages: list[dict]) -> None:
        """Restore a prior (text-only) conversation as model context."""
        clean = [{"role": m["role"], "content": m["content"]}
                 for m in plain_messages
                 if m.get("role") in ("user", "assistant") and m.get("content")]
        self._messages = list(clean)
        self._plain = list(clean)

    def plain_history(self) -> list[dict]:
        return list(self._plain)

    def provider_label(self) -> str:
        return self._provider.label if self._provider is not None else ""

    # -- thread body ------------------------------------------------------------

    def _get_provider(self) -> Provider:
        if self._provider is None:
            self._provider = create_provider()
        return self._provider

    def run(self) -> None:  # pragma: no cover - exercised against live APIs
        self._stop = False
        user_text = self._pending_user or ""
        self._pending_user = None

        try:
            provider = self._get_provider()
        except ProviderError as e:
            self.error.emit(str(e))
            return

        turn_start = len(self._messages)  # rollback point if the turn is stopped
        self._messages.append(provider.user_message(user_text))
        self._plain.append({"role": "user", "content": user_text})
        turn_text: list[str] = []

        def on_text(t: str) -> None:
            turn_text.append(t)
            self.text_delta.emit(t)

        try:
            for _ in range(MAX_TOOL_TURNS):
                if self._stop:
                    raise TurnCancelled()
                result = provider.stream_turn(
                    self._system, self._messages, TOOLS,
                    on_text=on_text,
                    on_thinking=self.thinking_delta.emit,
                    should_stop=lambda: self._stop,
                )
                self._messages.append(result.assistant_message)
                self.usage_update.emit(result.input_tokens, result.output_tokens)

                if result.stop_reason == "refusal":
                    self.error.emit("The model declined this request (safety refusal).")
                    return
                if not result.tool_calls:
                    break

                results: list[tuple[str, str, str, bool]] = []
                for call_id, name, inp in result.tool_calls:
                    if self._stop:
                        raise TurnCancelled()
                    self.tool_started.emit(name, _compact(inp))
                    try:
                        out = self._executor.execute(name, inp)
                        is_error = False
                    except Exception as e:
                        out = f"error: {e}"
                        is_error = True
                    results.append((call_id, name, out, is_error))
                    self.tool_finished.emit(name, out, is_error)
                self._messages.extend(provider.tool_result_messages(results))
            if turn_text:
                self._plain.append({"role": "assistant", "content": "".join(turn_text)})
            self.turn_done.emit()
        except TurnCancelled:
            # Roll the provider-native history back to before this turn: a
            # half-finished turn (dangling tool_use, partial assistant text)
            # would poison the next request. Keep the readable text in the
            # plain mirror so the transcript still shows what happened.
            del self._messages[turn_start:]
            if turn_text:
                self._plain.append({"role": "assistant",
                                    "content": "".join(turn_text) + " (stopped)"})
            self.stopped.emit()
        except ProviderError as e:
            self.error.emit(str(e))
        except Exception as e:  # never crash the GUI thread pool
            self.error.emit(f"assistant error: {e}")


def _compact(inp: dict) -> str:
    if not inp:
        return ""
    return ", ".join(f"{k}={v}" for k, v in inp.items())
