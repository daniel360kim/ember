"""Assistant panel: chat with an embedded Claude agent that can operate the
ground station through tools (telemetry reads, commands, self tests). Stateful
actions (arm / deploy test) always route through the operator's typed
confirmation dialog - the agent cannot bypass it.
"""

from __future__ import annotations

import html
import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ember_gs.assistant.context import AssistantContext
from ember_gs.assistant.tools import MainThreadBridge, ToolExecutor
from ember_gs.assistant.worker import AgentWorker

from . import theme


class AssistantPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._context = AssistantContext(win)
        self._bridge = MainThreadBridge()
        self._executor = ToolExecutor(win, self._context, self._bridge)
        self._worker: AgentWorker | None = None
        self._streaming = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(8)

        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(False)
        self.view.setFont(theme.sans_font(px=13))
        self.view.setStyleSheet(
            f"QTextBrowser {{ background: {theme.CARD}; border: 1px solid {theme.BORDER};"
            f" border-radius: 8px; padding: 8px; }}")
        layout.addWidget(self.view, 1)

        self.notice = QLabel()
        self.notice.setWordWrap(True)
        self.notice.setFont(theme.sans_font(px=11))
        self.notice.setStyleSheet(f"color: {theme.WARN}; background: transparent;")
        layout.addWidget(self.notice)
        self._refresh_notice()

        row = QHBoxLayout()
        row.setSpacing(8)
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText(
            "Ask about the vehicle, run tests, tune PID…  (Enter to send, Shift+Enter for newline)")
        self.input.setFixedHeight(56)
        self.input.setFont(theme.sans_font(px=13))
        self.input.installEventFilter(self)
        row.addWidget(self.input, 1)

        col = QVBoxLayout()
        col.setSpacing(6)
        self.send_btn = QPushButton("Send")
        self.send_btn.setProperty("variant", "primary")
        self.send_btn.clicked.connect(self._send)
        col.addWidget(self.send_btn)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        col.addWidget(self.stop_btn)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self._clear)
        col.addWidget(self.clear_btn)
        row.addLayout(col)
        layout.addLayout(row)

        self._append_system(
            "Embedded assistant ready. It can read telemetry, run self tests, jog the "
            "gimbal, tune PID and more. Arming and deploy tests always require your "
            "typed confirmation.")

    # -- events -----------------------------------------------------------------

    def eventFilter(self, obj, event):  # noqa: N802 (Qt naming)
        from PySide6.QtCore import QEvent

        if obj is self.input and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and \
                    not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self._send()
                return True
        return super().eventFilter(obj, event)

    def _refresh_notice(self) -> None:
        if os.environ.get("ANTHROPIC_API_KEY"):
            self.notice.hide()
        else:
            self.notice.setText(
                "ANTHROPIC_API_KEY is not set. Copy ground_station/.env.example to "
                ".env and add your key (or export it), then restart. Usage is billed "
                "to your key.")
            self.notice.show()

    # -- chat flow -----------------------------------------------------------------

    def _send(self) -> None:
        if self._streaming:
            return
        text = self.input.toPlainText().strip()
        if not text:
            return
        self.input.clear()
        self._append_user(text)

        if self._worker is None:
            self._worker = AgentWorker(self._executor)
            self._worker.text_delta.connect(self._on_delta)
            self._worker.tool_started.connect(self._on_tool_started)
            self._worker.tool_finished.connect(self._on_tool_finished)
            self._worker.turn_done.connect(self._on_done)
            self._worker.error.connect(self._on_error)

        self._streaming = True
        self._assistant_block_open = False
        self.send_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._worker.ask(text)

    def _stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def _clear(self) -> None:
        if self._worker is not None:
            self._worker.reset_conversation()
        self.view.clear()
        self._append_system("Conversation cleared.")

    # -- worker signals ---------------------------------------------------------------

    def _on_delta(self, text: str) -> None:
        if not self._assistant_block_open:
            self._append_html(
                f'<div style="color:{theme.ACCENT}; margin-top:8px;"><b>ASSISTANT</b></div>')
            self._assistant_block_open = True
        cursor = self.view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        self.view.setTextCursor(cursor)
        self.view.ensureCursorVisible()

    def _on_tool_started(self, name: str, inp: str) -> None:
        self._assistant_block_open = False
        arg = f" <span style='color:{theme.TEXT_DIM}'>{html.escape(inp)}</span>" if inp else ""
        self._append_html(
            f'<div style="color:{theme.WARN}; margin-top:4px;">'
            f'&#9881; <b>{html.escape(name)}</b>{arg}</div>')

    def _on_tool_finished(self, name: str, result: str) -> None:
        short = result if len(result) <= 400 else result[:400] + " …"
        self._append_html(
            f'<div style="color:{theme.TEXT_DIM}; margin-left:14px; white-space:pre-wrap;">'
            f'{html.escape(short)}</div>')

    def _on_done(self) -> None:
        self._finish()

    def _on_error(self, msg: str) -> None:
        self._append_html(
            f'<div style="color:{theme.DANGER}; margin-top:6px;">{html.escape(msg)}</div>')
        self._finish()

    def _finish(self) -> None:
        self._streaming = False
        self._assistant_block_open = False
        self.send_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._refresh_notice()

    # -- rendering ---------------------------------------------------------------------

    def _append_user(self, text: str) -> None:
        self._append_html(
            f'<div style="color:{theme.TEXT}; margin-top:10px;"><b>YOU</b></div>'
            f'<div style="color:{theme.TEXT}; white-space:pre-wrap;">{html.escape(text)}</div>')

    def _append_system(self, text: str) -> None:
        self._append_html(
            f'<div style="color:{theme.TEXT_DIM}; margin-top:4px;">{html.escape(text)}</div>')

    def _append_html(self, fragment: str) -> None:
        cursor = self.view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.view.setTextCursor(cursor)
        self.view.insertHtml(fragment + "<br>")
        self.view.ensureCursorVisible()
