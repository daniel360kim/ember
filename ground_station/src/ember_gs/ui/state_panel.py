"""Flight state panel: big state label, armed badge, altitude, link stats."""

from __future__ import annotations

import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from ember_proto import messages as m

STATE_COLORS = {
    m.FlightState.IDLE: "#607d8b",
    m.FlightState.ARMED: "#e65100",
    m.FlightState.BOOST: "#c62828",
    m.FlightState.COAST: "#6a1b9a",
    m.FlightState.APOGEE: "#1565c0",
    m.FlightState.DESCENT: "#00838f",
    m.FlightState.LANDED: "#2e7d32",
    m.FlightState.ERROR: "#b71c1c",
}


class StatePanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win

        self.state_label = QLabel("—")
        self.state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.state_label.setStyleSheet(
            "font-size: 32px; font-weight: bold; color: white; "
            "background: #607d8b; border-radius: 6px; padding: 12px;")

        self.armed_badge = QLabel("DISARMED")
        self.armed_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._set_armed(False)

        grid = QGridLayout()
        self.alt_label = QLabel("—")
        self.alt_max_label = QLabel("—")
        self.rate_label = QLabel("0.0")
        self.crc_label = QLabel("0")
        self.age_label = QLabel("—")
        for row, (name, widget) in enumerate([
                ("Altitude [m]", self.alt_label),
                ("Max alt [m]", self.alt_max_label),
                ("Frames/s", self.rate_label),
                ("CRC errors", self.crc_label),
                ("Last frame", self.age_label)]):
            grid.addWidget(QLabel(name), row, 0)
            widget.setStyleSheet("font-weight: bold;")
            grid.addWidget(widget, row, 1)

        layout = QVBoxLayout(self)
        layout.addWidget(self.state_label)
        layout.addWidget(self.armed_badge)
        layout.addLayout(grid)
        layout.addStretch(1)

        win.bus.telem_fast.connect(self._on_fast)
        win.bus.telem_status.connect(self._on_status)

        self._frame_count_prev = 0
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._update_stats)
        self._timer.start()

    def _on_fast(self, t: m.TelemFast) -> None:
        try:
            state = m.FlightState(t.state)
            self.state_label.setText(state.name)
            self.state_label.setStyleSheet(
                "font-size: 32px; font-weight: bold; color: white; "
                f"background: {STATE_COLORS[state]}; border-radius: 6px; padding: 12px;")
        except ValueError:
            self.state_label.setText(f"?{t.state}")
        self._set_armed(bool(t.flags & m.FLAG_ARMED))
        self.alt_label.setText(f"{t.alt_dm / 10.0:.1f}")

    def _on_status(self, s: m.TelemStatus) -> None:
        self.alt_max_label.setText(f"{s.alt_max_dm / 10.0:.1f}")

    def _set_armed(self, armed: bool) -> None:
        self.armed_badge.setText("ARMED" if armed else "DISARMED")
        self.armed_badge.setStyleSheet(
            "font-size: 18px; font-weight: bold; padding: 6px; border-radius: 4px; "
            + ("color: white; background: #c62828;" if armed
               else "color: white; background: #455a64;"))

    def _update_stats(self) -> None:
        link = self._win.link
        if link is None:
            self.rate_label.setText("0.0")
            self.age_label.setText("—")
            return
        count = link.frames_received
        self.rate_label.setText(f"{max(0, count - self._frame_count_prev):d}")
        self._frame_count_prev = count
        self.crc_label.setText(str(link.parser.crc_errors))
        if link.last_frame_time:
            self.age_label.setText(f"{time.monotonic() - link.last_frame_time:.1f} s ago")
