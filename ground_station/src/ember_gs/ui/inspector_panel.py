"""Raw packet inspector: table of recent frames, error counters, filter."""

from __future__ import annotations

import time
from collections import deque

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m

MAX_ROWS = 500


def _type_name(t: int) -> str:
    try:
        return m.MsgType(t).name
    except ValueError:
        return f"0x{t:02X}"


class InspectorPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._paused = False
        self._entries: deque = deque(maxlen=MAX_ROWS)  # (t, dir, type, len, hex)
        self._dirty = False

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Filter:"))
        self.filter = QComboBox()
        self.filter.addItem("all", None)
        for t in m.MsgType:
            self.filter.addItem(t.name, int(t))
        self.filter.currentIndexChanged.connect(lambda _: self._rebuild())
        top.addWidget(self.filter)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._set_paused)
        top.addWidget(self.pause_btn)

        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self._clear)
        top.addWidget(clear_btn)

        self.err_lbl = QLabel("crc 0  ver 0  len 0")
        top.addStretch(1)
        top.addWidget(self.err_lbl)
        layout.addLayout(top)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["time", "dir", "type", "len", "payload hex"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table)

        win.connection_listeners.append(self._wire)
        self._wire()

        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()

    def _wire(self) -> None:
        link = self._win.link
        if link is not None:
            link.frame_received.connect(lambda raw, msg: self._add("rx", raw))
            link.sent.connect(lambda raw, msg: self._add("tx", raw))

    def _add(self, direction: str, raw: bytes) -> None:
        if self._paused:
            return
        # raw = sync(2) len type ver payload crc(2)
        msg_type = raw[3] if len(raw) > 3 else 0
        payload = raw[5:-2]
        self._entries.append((time.strftime("%H:%M:%S"), direction, msg_type,
                              len(payload), payload.hex(" ")))
        self._dirty = True

    def _set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.pause_btn.setText("Resume" if paused else "Pause")

    def _clear(self) -> None:
        self._entries.clear()
        self._rebuild()

    def _refresh(self) -> None:
        link = self._win.link
        if link is not None:
            p = link.parser
            self.err_lbl.setText(
                f"crc {p.crc_errors}  ver {p.version_errors}  len {p.length_errors}")
        if self._dirty:
            self._dirty = False
            self._rebuild()

    def _rebuild(self) -> None:
        want = self.filter.currentData()
        rows = [e for e in self._entries if want is None or e[2] == want]
        rows = rows[-200:]  # keep the view light
        self.table.setRowCount(len(rows))
        for r, (ts, direction, msg_type, ln, hexstr) in enumerate(rows):
            for c, text in enumerate((ts, direction, _type_name(msg_type), str(ln), hexstr)):
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.scrollToBottom()
