"""AgentWorker: runs the Claude tool-use loop on a background thread.

Manual agentic loop with streaming (the tool calls must marshal onto the Qt
main thread, and we stream text deltas into the chat panel as they arrive).
The conversation history lives here; one worker per chat session.
"""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from .prompt import build_system_prompt
from .tools import TOOLS, ToolExecutor

MODEL = "claude-opus-5"
MAX_TOKENS = 8000
MAX_TOOL_TURNS = 25


class AgentWorker(QThread):
    text_delta = Signal(str)          # streaming assistant text
    tool_started = Signal(str, str)   # name, compact input repr
    tool_finished = Signal(str, str)  # name, result text
    turn_done = Signal()
    error = Signal(str)

    def __init__(self, executor: ToolExecutor) -> None:
        super().__init__()
        self._executor = executor
        self._system = build_system_prompt()
        self._messages: list = []
        self._pending_user: str | None = None
        self._stop = False
        self._client = None

    # -- API (main thread) ----------------------------------------------------

    def ask(self, text: str) -> None:
        """Queue one user message and start the thread for this turn."""
        self._pending_user = text
        self.start()

    def cancel(self) -> None:
        self._stop = True

    def reset_conversation(self) -> None:
        self._messages = []

    # -- thread body ------------------------------------------------------------

    def _get_client(self):
        if self._client is None:
            import anthropic  # deferred: app must start even without the package/key
            self._client = anthropic.Anthropic()
        return self._client

    def run(self) -> None:  # pragma: no cover - exercised against the live API
        self._stop = False
        try:
            import anthropic
        except ImportError:
            self.error.emit("The 'anthropic' package is not installed (uv sync).")
            return

        user_text = self._pending_user or ""
        self._pending_user = None
        self._messages.append({"role": "user", "content": user_text})

        try:
            client = self._get_client()
            for _ in range(MAX_TOOL_TURNS):
                if self._stop:
                    self.error.emit("stopped")
                    return
                with client.messages.stream(
                    model=MODEL,
                    max_tokens=MAX_TOKENS,
                    system=[{"type": "text", "text": self._system,
                             "cache_control": {"type": "ephemeral"}}],
                    tools=TOOLS,
                    messages=self._messages,
                ) as stream:
                    for text in stream.text_stream:
                        if self._stop:
                            break
                        self.text_delta.emit(text)
                    response = stream.get_final_message()

                self._messages.append({"role": "assistant", "content": response.content})

                if response.stop_reason == "refusal":
                    self.error.emit("The model declined this request (safety refusal).")
                    return
                if response.stop_reason != "tool_use":
                    break

                results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    inp = dict(block.input)
                    self.tool_started.emit(block.name, _compact(inp))
                    try:
                        out = self._executor.execute(block.name, inp)
                        results.append({"type": "tool_result", "tool_use_id": block.id,
                                        "content": out})
                    except Exception as e:
                        out = f"error: {e}"
                        results.append({"type": "tool_result", "tool_use_id": block.id,
                                        "content": out, "is_error": True})
                    self.tool_finished.emit(block.name, out)
                self._messages.append({"role": "user", "content": results})
            self.turn_done.emit()
        except anthropic.AuthenticationError:
            self._messages.pop()  # drop the unanswered user turn
            self.error.emit("Authentication failed - set ANTHROPIC_API_KEY and restart.")
        except anthropic.RateLimitError:
            self.error.emit("Rate limited by the API - wait a moment and retry.")
        except anthropic.APIConnectionError:
            self.error.emit("Cannot reach the Anthropic API - check your network.")
        except anthropic.APIStatusError as e:
            self.error.emit(f"API error {e.status_code}: {e.message}")
        except Exception as e:  # never crash the GUI thread pool
            self.error.emit(f"assistant error: {e}")


def _compact(inp: dict) -> str:
    if not inp:
        return ""
    return ", ".join(f"{k}={v}" for k, v in inp.items())
