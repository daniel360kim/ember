"""Raw packet inspector: table of recent frames, error counters, filter."""

from __future__ import annotations

import time
from collections import deque

from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m

from . import theme
from .widgets import Chip, section_label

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
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(section_label("Filter"))
        self.filter = QComboBox()
        self.filter.addItem("all", None)
        for t in m.MsgType:
            self.filter.addItem(t.name, int(t))
        self.filter.currentIndexChanged.connect(lambda _: self._rebuild())
        self.filter.setFixedWidth(160)
        top.addWidget(self.filter)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._set_paused)
        top.addWidget(self.pause_btn)

        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self._clear)
        top.addWidget(clear_btn)
        top.addStretch(1)

        self.crc_chip = Chip("CRC 0")
        self.ver_chip = Chip("VER 0")
        self.len_chip = Chip("LEN 0")
        for chip in (self.crc_chip, self.ver_chip, self.len_chip):
            top.addWidget(chip)
        layout.addLayout(top)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["TIME", "DIR", "TYPE", "LEN", "PAYLOAD"])
        header = self.table.horizontalHeader()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        for col, width in enumerate((80, 44, 130, 48)):
            self.table.setColumnWidth(col, width)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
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
            self.crc_chip.setText(f"CRC {p.crc_errors}")
            self.crc_chip.set_colors(
                theme.DANGER if p.crc_errors else theme.TEXT_DIM,
                theme.DANGER_DIM if p.crc_errors else theme.SURFACE)
            self.ver_chip.setText(f"VER {p.version_errors}")
            self.ver_chip.set_colors(
                theme.WARN if p.version_errors else theme.TEXT_DIM, theme.SURFACE)
            self.len_chip.setText(f"LEN {p.length_errors}")
            self.len_chip.set_colors(
                theme.WARN if p.length_errors else theme.TEXT_DIM, theme.SURFACE)
        if self._dirty:
            self._dirty = False
            self._rebuild()

    def _rebuild(self) -> None:
        want = self.filter.currentData()
        rows = [e for e in self._entries if want is None or e[2] == want]
        rows = rows[-200:]  # keep the view light
        self.table.setRowCount(len(rows))
        dim = QColor(theme.TEXT_DIM)
        accent = QColor(theme.ACCENT)
        for r, (ts, direction, msg_type, ln, hexstr) in enumerate(rows):
            up = direction == "tx"
            arrow = QTableWidgetItem("↑" if up else "↓")
            arrow.setForeground(accent if up else dim)
            type_item = QTableWidgetItem(_type_name(msg_type))
            type_item.setForeground(QColor(theme.TEXT))
            ts_item = QTableWidgetItem(ts)
            ts_item.setForeground(dim)
            hex_item = QTableWidgetItem(hexstr)
            hex_item.setForeground(dim)
            len_item = QTableWidgetItem(str(ln))
            len_item.setForeground(dim)
            for c, item in enumerate((ts_item, arrow, type_item, len_item, hex_item)):
                self.table.setItem(r, c, item)
        self.table.scrollToBottom()
