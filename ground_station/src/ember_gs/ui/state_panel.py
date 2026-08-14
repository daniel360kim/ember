"""Mission panel: flight-state hero, armed badge, key stat tiles."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ember_proto import messages as m

from . import theme
from .widgets import Chip, StatTile, hairline


def _state_color(name: str) -> str:
    return theme.STATE_COLORS.get(name, theme.TEXT_DIM)


class StatePanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        # -- state hero ----------------------------------------------------
        head = QHBoxLayout()
        head.setSpacing(8)
        self.state_label = QLabel("STANDBY")
        self.state_label.setFont(theme.mono_font(px=30, weight=600))
        self._paint_state("STANDBY", theme.TEXT_DISABLED)
        head.addWidget(self.state_label)
        head.addStretch(1)
        self.armed_badge = Chip("DISARMED")
        self.armed_badge.setFont(theme.mono_font(px=11, weight=600))
        self._set_armed(False)
        head.addWidget(self.armed_badge, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(head)

        layout.addWidget(hairline())

        # -- stat tiles ----------------------------------------------------
        self.alt_tile = StatTile("Altitude", value_px=32)
        self.max_tile = StatTile("Max alt", value_px=16)
        self.vz_tile = StatTile("Vz", value_px=16)
        self.batt_tile = StatTile("Batt", value_px=16)

        layout.addWidget(self.alt_tile)
        layout.addWidget(hairline())

        row = QHBoxLayout()
        row.setSpacing(16)
        for i, tile in enumerate((self.max_tile, self.vz_tile, self.batt_tile)):
            if i:
                row.addWidget(hairline(vertical=True))
            row.addWidget(tile, 1)
        layout.addLayout(row)
        layout.addStretch(1)

        # Telemetry arrives at up to 50 Hz; setText/styling that often floods
        # the event loop. Handlers only stash the latest message; a 10 Hz
        # timer renders it (skipping identical values).
        self._latest_fast: m.TelemFast | None = None
        self._latest_status: m.TelemStatus | None = None
        self._rendered_fast: tuple | None = None
        self._rendered_status: tuple | None = None
        win.bus.telem_fast.connect(self._on_fast)
        win.bus.telem_status.connect(self._on_status)
        self._render_timer = QTimer(self)
        self._render_timer.setInterval(100)
        self._render_timer.timeout.connect(self._render)
        self._render_timer.start()

    # ------------------------------------------------------------------

    def _paint_state(self, text: str, color: str) -> None:
        self.state_label.setText(text)
        self.state_label.setStyleSheet(
            f"color: {color}; background: {theme.with_alpha(color, '22')}; "
            "border-radius: 6px; padding: 4px 12px;")

    def _on_fast(self, t: m.TelemFast) -> None:
        self._latest_fast = t

    def _on_status(self, s: m.TelemStatus) -> None:
        self._latest_status = s

    def _render(self) -> None:
        t = self._latest_fast
        if t is not None:
            key = (t.state, bool(t.flags & m.FLAG_ARMED), t.alt_dm)
            if key != self._rendered_fast:
                self._rendered_fast = key
                try:
                    name = m.FlightState(t.state).name
                    self._paint_state(name, _state_color(name))
                except ValueError:
                    self._paint_state(f"?{t.state}", theme.DANGER)
                self._set_armed(bool(t.flags & m.FLAG_ARMED))
                self.alt_tile.set_value(f"{t.alt_dm / 10.0:.1f} m")
        s = self._latest_status
        if s is not None:
            key = (s.alt_max_dm, s.vz_cms, s.vbatt_mV)
            if key != self._rendered_status:
                self._rendered_status = key
                self.max_tile.set_value(f"{s.alt_max_dm / 10.0:.1f} m")
                self.vz_tile.set_value(f"{s.vz_cms / 100.0:+.1f} m/s")
                v = s.vbatt_mV / 1000.0
                color = (theme.DANGER if v < 6.6
                         else theme.WARN if v < 7.0 else theme.TEXT)
                self.batt_tile.set_value(f"{v:.2f} V", color=color)

    def _set_armed(self, armed: bool) -> None:
        if armed:
            self.armed_badge.setText("ARMED")
            self.armed_badge.set_colors("#2C0B0B", theme.DANGER)
        else:
            self.armed_badge.setText("DISARMED")
            self.armed_badge.set_colors(theme.TEXT_DIM, theme.SURFACE)
