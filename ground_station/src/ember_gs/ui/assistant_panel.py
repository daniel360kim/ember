"""Assistant panel: chat with an embedded LLM agent that can operate the
ground station through tools (telemetry reads, commands, self tests, logs,
recording). Stateful actions (arm / deploy test) always route through the
operator's typed confirmation dialog - the agent cannot bypass it.

UX: Markdown rendering, collapsible tool-call and thinking rows, quick-action
chips, conversation persistence across restarts, automatic live-telemetry
context injection, bottom-sticky autoscroll, token/provider footer, clean
mid-stream Stop and one-click Regenerate. Provider (Anthropic default, or any
OpenAI-compatible endpoint) is configured in .env — see assistant/providers.py.
"""

from __future__ import annotations

import html

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ember_gs.assistant import history as history_store
from ember_gs.assistant import providers
from ember_gs.assistant.context import AssistantContext
from ember_gs.assistant.tools import MainThreadBridge, ToolExecutor
from ember_gs.assistant.worker import AgentWorker

from . import theme
from .markdown import md_to_html

QUICK_ACTIONS = (
    ("Health check", "Run a vehicle health check."),
    ("Safe tests", "Run all safe tests and summarize the results."),
    ("Explain telemetry", "Explain the current telemetry."),
    ("Flight prep", "Walk me through the pre-flight checklist."),
)

_STREAM_RENDER_MS = 120  # markdown re-render cadence while streaming


class _ClickHeader(QLabel):
    clicked = Signal()

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self.clicked.emit()
        super().mousePressEvent(event)


class _CollapsibleRow(QWidget):
    """Compact clickable header + hidden expandable body (tool / thinking)."""

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(1)
        self.header = _ClickHeader()
        self.header.setFont(theme.mono_font(px=11))
        self.header.setWordWrap(True)
        self.header.clicked.connect(self._toggle)
        lay.addWidget(self.header)
        self.body = QLabel()
        self.body.setFont(theme.mono_font(px=11))
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.setStyleSheet(
            f"color: {theme.TEXT_DIM}; background: {theme.BG};"
            f" border: 1px solid {theme.BORDER_SOFT}; border-radius: 4px;"
            f" padding: 4px 6px; margin-left: 14px;")
        self.body.hide()
        lay.addWidget(self.body)
        self._expanded = False

    def _toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = expanded
        self.body.setVisible(expanded and bool(self.body.text()))
        self._refresh_header()

    def _arrow(self) -> str:
        return "▾" if self._expanded else "▸"

    def _refresh_header(self) -> None:  # overridden
        pass


class _ToolRow(_CollapsibleRow):
    def __init__(self, name: str, args: str) -> None:
        super().__init__()
        self._name = name
        self._args = args
        self._state = "running"   # running | done | error
        self._refresh_header()

    def set_result(self, result: str, error: bool) -> None:
        self._state = "error" if error else "done"
        short = result if len(result) <= 2000 else result[:2000] + " …"
        self.body.setText(short)
        if error:
            self.set_expanded(True)
        self._refresh_header()

    def _refresh_header(self) -> None:
        color = {"running": theme.WARN, "done": theme.TEXT_DIM,
                 "error": theme.DANGER}[self._state]
        args = html.escape(self._args)
        arg_html = f'(<span style="color:{theme.TEXT_DIM}">{args}</span>)' if args else "()"
        suffix = {"running": " …", "done": "", "error": " ✕"}[self._state]
        self.header.setText(
            f'<span style="color:{color}">{self._arrow()} ⚙ '
            f'<b>{html.escape(self._name)}</b>{arg_html}{suffix}</span>')


class _ThinkingRow(_CollapsibleRow):
    def __init__(self) -> None:
        super().__init__()
        self._text = ""
        self._refresh_header()

    def append(self, text: str) -> None:
        self._text += text
        self.body.setText(self._text)
        if self._expanded:
            self.body.show()

    def text(self) -> str:
        return self._text

    def _refresh_header(self) -> None:
        self.header.setText(
            f'<span style="color:{theme.TEXT_DIM}">{self._arrow()} thinking…</span>')


class _AssistantRow(QWidget):
    """Streaming assistant message rendered as Markdown."""

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(2)
        head = QLabel(f'<b style="color:{theme.ACCENT}">ASSISTANT</b>')
        head.setFont(theme.sans_font(px=11))
        lay.addWidget(head)
        self.body = QLabel()
        self.body.setFont(theme.sans_font(px=13))
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.setStyleSheet(f"color: {theme.TEXT}; background: transparent;")
        lay.addWidget(self.body)
        self._md = ""
        self._dirty = False

    def append_delta(self, text: str) -> None:
        self._md += text
        self._dirty = True

    def render(self) -> None:
        if self._dirty:
            self._dirty = False
            self.body.setText(md_to_html(self._md))

    def set_markdown(self, md: str) -> None:
        self._md = md
        self._dirty = True
        self.render()

    def markdown(self) -> str:
        return self._md

    def mark_stopped(self) -> None:
        self._md += "\n\n*(stopped)*"
        self._dirty = True
        self.render()


class AssistantPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._context = AssistantContext(win)
        self._bridge = MainThreadBridge()
        self._executor = ToolExecutor(win, self._context, self._bridge)
        self._worker: AgentWorker | None = None
        self._streaming = False
        self._stick_bottom = True
        self._transcript: list[dict] = []
        self._last_user_text: str | None = None
        self._tok_in = 0
        self._tok_out = 0
        self._active_assistant: _AssistantRow | None = None
        self._active_thinking: _ThinkingRow | None = None
        self._provider_label = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(6)

        # -- header: provider/model or setup notice --------------------------
        self.header = QLabel()
        self.header.setFont(theme.mono_font(px=11))
        self.header.setWordWrap(True)
        layout.addWidget(self.header)

        # -- transcript --------------------------------------------------------
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet(
            f"QScrollArea {{ background: {theme.CARD}; border: 1px solid {theme.BORDER};"
            f" border-radius: 8px; }}")
        inner = QWidget()
        inner.setStyleSheet(f"background: {theme.CARD};")
        self._rows = QVBoxLayout(inner)
        self._rows.setContentsMargins(10, 8, 10, 8)
        self._rows.setSpacing(4)
        self._rows.addStretch(1)
        self.scroll.setWidget(inner)
        layout.addWidget(self.scroll, 1)
        bar = self.scroll.verticalScrollBar()
        bar.rangeChanged.connect(self._on_range_changed)
        bar.valueChanged.connect(self._on_scrolled)

        # -- quick-action chips ----------------------------------------------
        chips = QHBoxLayout()
        chips.setSpacing(6)
        self._chip_buttons: list[QPushButton] = []
        for label, prompt_text in QUICK_ACTIONS:
            chip = QPushButton(label)
            chip.setFont(theme.sans_font(px=11))
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setStyleSheet(
                f"QPushButton {{ background: {theme.SURFACE}; color: {theme.ACCENT};"
                f" border: 1px solid {theme.BORDER}; border-radius: 10px;"
                f" padding: 3px 10px; }}"
                f"QPushButton:hover {{ border-color: {theme.ACCENT}; }}"
                f"QPushButton:disabled {{ color: {theme.TEXT_DISABLED}; }}")
            chip.clicked.connect(lambda _=False, p=prompt_text: self._send_text(p))
            chips.addWidget(chip)
            self._chip_buttons.append(chip)
        chips.addStretch(1)
        layout.addLayout(chips)

        # -- input + buttons ---------------------------------------------------
        row = QHBoxLayout()
        row.setSpacing(8)
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText(
            "Ask about the vehicle, run tests, tune PID…  (Enter to send, Shift+Enter for newline)")
        self.input.setFixedHeight(56)
        self.input.setFont(theme.sans_font(px=13))
        self.input.installEventFilter(self)
        row.addWidget(self.input, 1)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.send_btn = QPushButton("Send")
        self.send_btn.setProperty("variant", "primary")
        self.send_btn.clicked.connect(self._send)
        grid.addWidget(self.send_btn, 0, 0)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        grid.addWidget(self.stop_btn, 0, 1)
        self.regen_btn = QPushButton("Regen")
        self.regen_btn.setToolTip("Re-send the last user message")
        self.regen_btn.setEnabled(False)
        self.regen_btn.clicked.connect(self._regenerate)
        grid.addWidget(self.regen_btn, 1, 0)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self._clear)
        grid.addWidget(self.clear_btn, 1, 1)
        row.addLayout(grid)
        layout.addLayout(row)

        # -- footer: provider/model + session token usage ---------------------
        self.footer = QLabel()
        self.footer.setFont(theme.mono_font(px=10))
        self.footer.setStyleSheet(f"color: {theme.TEXT_DIM}; background: transparent;")
        layout.addWidget(self.footer)

        self._render_timer = QTimer(self)
        self._render_timer.setInterval(_STREAM_RENDER_MS)
        self._render_timer.timeout.connect(self._render_active)

        self._refresh_header()
        self._refresh_footer()
        self._restore_history()
        if not self._transcript:
            self._add_system(
                "Embedded assistant ready. It can read telemetry, run self tests, "
                "watch for drift, record telemetry, download logs and more. Arming "
                "and deploy tests always require your typed confirmation.")

    # -- events -----------------------------------------------------------------

    def eventFilter(self, obj, event):  # noqa: N802 (Qt naming)
        from PySide6.QtCore import QEvent

        if obj is self.input and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and \
                    not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self._send()
                return True
        return super().eventFilter(obj, event)

    def _refresh_header(self) -> None:
        err = providers.config_error()
        if err:
            self.header.setText(
                f'<span style="color:{theme.WARN}">⚠ {html.escape(err)}</span>')
            self._provider_label = "unconfigured"
        else:
            cfg = providers.read_config()
            self._provider_label = cfg.label
            self.header.setText(
                f'<span style="color:{theme.TEXT_DIM}">provider: '
                f'<b>{html.escape(cfg.label)}</b></span>')

    def _refresh_footer(self) -> None:
        self.footer.setText(
            f"{self._provider_label} · session tokens: in {self._tok_in:,} / "
            f"out {self._tok_out:,}")

    # -- autoscroll ----------------------------------------------------------------

    def _on_scrolled(self, value: int) -> None:
        bar = self.scroll.verticalScrollBar()
        self._stick_bottom = value >= bar.maximum() - 30

    def _on_range_changed(self, _lo: int, hi: int) -> None:
        if self._stick_bottom:
            self.scroll.verticalScrollBar().setValue(hi)

    # -- transcript rows -------------------------------------------------------------

    def _add_row(self, widget: QWidget) -> None:
        self._rows.insertWidget(self._rows.count() - 1, widget)

    def _add_user(self, text: str) -> None:
        head = QLabel(f'<b style="color:{theme.TEXT}">YOU</b>')
        head.setFont(theme.sans_font(px=11))
        body = QLabel(html.escape(text))
        body.setFont(theme.sans_font(px=13))
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.setStyleSheet(f"color: {theme.TEXT}; background: transparent;")
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(head)
        lay.addWidget(body)
        self._add_row(wrap)

    def _add_system(self, text: str) -> None:
        lbl = QLabel(html.escape(text))
        lbl.setFont(theme.sans_font(px=12))
        lbl.setWordWrap(True)
        lbl.setStyleSheet(f"color: {theme.TEXT_DIM}; background: transparent;")
        self._add_row(lbl)

    def _add_error(self, text: str) -> None:
        lbl = QLabel(html.escape(text))
        lbl.setFont(theme.sans_font(px=12))
        lbl.setWordWrap(True)
        lbl.setStyleSheet(f"color: {theme.DANGER}; background: transparent;")
        self._add_row(lbl)

    # -- chat flow -----------------------------------------------------------------

    def _send(self) -> None:
        text = self.input.toPlainText().strip()
        if not text:
            return
        self.input.clear()
        self._send_text(text)

    def _send_text(self, text: str) -> None:
        if self._streaming:
            return
        err = providers.config_error()
        if err:
            self._refresh_header()
            self._add_error(err)
            return

        self._add_user(text)
        self._transcript.append({"kind": "user", "text": text})
        self._last_user_text = text

        self._ensure_worker()
        self._streaming = True
        self._active_assistant = None
        self._active_thinking = None
        self._set_busy(True)
        self._render_timer.start()
        # Automatic live-context suffix (app-generated; the prompt explains it).
        self._worker.ask(f"{text}\n[live: {self._context.live_line()}]")

    def _ensure_worker(self) -> AgentWorker:
        if self._worker is None:
            self._worker = AgentWorker(self._executor)
            self._worker.text_delta.connect(self._on_delta)
            self._worker.thinking_delta.connect(self._on_thinking)
            self._worker.tool_started.connect(self._on_tool_started)
            self._worker.tool_finished.connect(self._on_tool_finished)
            self._worker.usage_update.connect(self._on_usage)
            self._worker.turn_done.connect(self._on_done)
            self._worker.stopped.connect(self._on_stopped)
            self._worker.error.connect(self._on_error)
        return self._worker

    def _set_busy(self, busy: bool) -> None:
        self.send_btn.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)
        self.regen_btn.setEnabled(not busy and self._last_user_text is not None)
        for chip in self._chip_buttons:
            chip.setEnabled(not busy)

    def _stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.stop_btn.setEnabled(False)

    def _regenerate(self) -> None:
        if self._last_user_text and not self._streaming:
            self._send_text(self._last_user_text)

    def _clear(self) -> None:
        if self._streaming:
            return
        if self._worker is not None:
            self._worker.reset_conversation()
        self._transcript = []
        self._last_user_text = None
        self._tok_in = self._tok_out = 0
        history_store.clear_history()
        while self._rows.count() > 1:  # keep the trailing stretch
            item = self._rows.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._refresh_footer()
        self._add_system("Conversation cleared.")

    # -- worker signals ---------------------------------------------------------------

    def _ensure_assistant_row(self) -> _AssistantRow:
        if self._active_assistant is None:
            self._active_assistant = _AssistantRow()
            self._add_row(self._active_assistant)
        return self._active_assistant

    def _on_delta(self, text: str) -> None:
        self._ensure_assistant_row().append_delta(text)

    def _on_thinking(self, text: str) -> None:
        if self._active_thinking is None:
            self._active_thinking = _ThinkingRow()
            self._add_row(self._active_thinking)
        self._active_thinking.append(text)

    def _on_tool_started(self, name: str, args: str) -> None:
        self._finish_assistant_row()
        self._finish_thinking_row()
        self._active_tool = _ToolRow(name, args)
        self._transcript.append({"kind": "tool", "name": name, "args": args,
                                 "result": "", "error": False})
        self._add_row(self._active_tool)

    def _on_tool_finished(self, name: str, result: str, is_error: bool) -> None:
        if getattr(self, "_active_tool", None) is not None:
            self._active_tool.set_result(result, is_error)
            self._active_tool = None
        if self._transcript and self._transcript[-1].get("kind") == "tool":
            self._transcript[-1]["result"] = result
            self._transcript[-1]["error"] = is_error

    def _on_usage(self, tok_in: int, tok_out: int) -> None:
        self._tok_in += tok_in
        self._tok_out += tok_out
        if self._worker is not None and self._worker.provider_label():
            self._provider_label = self._worker.provider_label()
        self._refresh_footer()

    def _finish_assistant_row(self) -> None:
        row = self._active_assistant
        if row is not None:
            row.render()
            if row.markdown().strip():
                self._transcript.append({"kind": "assistant", "text": row.markdown()})
        self._active_assistant = None

    def _finish_thinking_row(self) -> None:
        think = self._active_thinking
        if think is not None and think.text().strip():
            self._transcript.append({"kind": "thinking", "text": think.text()})
        self._active_thinking = None

    def _on_done(self) -> None:
        self._finish_turn()

    def _on_stopped(self) -> None:
        if self._active_assistant is not None:
            self._active_assistant.mark_stopped()
        else:
            self._add_system("(stopped)")
        self._finish_turn()

    def _on_error(self, msg: str) -> None:
        self._add_error(msg)
        self._finish_turn()

    def _finish_turn(self) -> None:
        self._render_timer.stop()
        self._finish_assistant_row()
        self._finish_thinking_row()
        self._active_tool = None
        self._streaming = False
        self._set_busy(False)
        self._refresh_header()
        self._save_history()

    def _render_active(self) -> None:
        if self._active_assistant is not None:
            self._active_assistant.render()

    # -- persistence -------------------------------------------------------------------

    def _save_history(self) -> None:
        messages = self._worker.plain_history() if self._worker is not None else []
        history_store.save_history(self._transcript, messages)

    def _restore_history(self) -> None:
        transcript, messages = history_store.load_history()
        if not transcript and not messages:
            return
        self._transcript = transcript
        for entry in transcript:
            kind = entry.get("kind")
            if kind == "user":
                self._add_user(entry.get("text", ""))
                self._last_user_text = entry.get("text") or self._last_user_text
            elif kind == "assistant":
                row = _AssistantRow()
                row.set_markdown(entry.get("text", ""))
                self._add_row(row)
            elif kind == "tool":
                tool = _ToolRow(entry.get("name", "?"), entry.get("args", ""))
                tool.set_result(entry.get("result", ""), bool(entry.get("error")))
                tool.set_expanded(False)
                self._add_row(tool)
            elif kind == "thinking":
                think = _ThinkingRow()
                think.append(entry.get("text", ""))
                self._add_row(think)
        if messages:
            self._ensure_worker().seed_history(messages)
        self._add_system("Previous conversation restored.")
        self._set_busy(False)

    # -- demo injection (used by the --screenshot-assistant dev flag) ------------------

    def demo_populate(self) -> None:  # pragma: no cover - screenshot helper
        self._add_user("Run a vehicle health check.")
        think = _ThinkingRow()
        think.append("Checking telemetry freshness, then link counters, then the "
                     "sensor self tests 0-4.")
        self._add_row(think)
        for name, args, result, expanded in (
            ("get_telemetry", "", "flight state: IDLE  flags: SD_OK\naltitude AGL: 0.2 m\n"
             "gyro (dps): x=+0.1 y=-0.2 z=+0.0\nrails: batt=8.21V 6V=6.02V 5V=5.01V", True),
            ("get_link_status", "", "connected; frames received: 4821; last frame 0.1s "
             "ago; crc errors: 0; version errors: 0", False),
            ("run_self_test", "test_id=0", "test 0: PASS - baro 101325 Pa", False),
        ):
            row = _ToolRow(name, args)
            row.set_result(result, False)
            row.set_expanded(expanded)
            self._add_row(row)
        reply = _AssistantRow()
        reply.set_markdown(
            "## Health check: PASS\n\n"
            "- **Telemetry** fresh (0.1 s), state `IDLE`, disarmed\n"
            "- **Link** clean — 0 CRC / version errors over 4,821 frames\n"
            "- **Sensors** baro self-test passed; rails nominal (batt **8.21 V**)\n\n"
            "The vehicle looks ready for ground testing. Want me to run the "
            "remaining safe tests (1-7) or watch `alt` for baro drift?")
        self._add_row(reply)
        self._tok_in, self._tok_out = 18342, 412
        self._refresh_footer()
