"""Live telemetry plots: 2-column grid of small-multiple cards (pyqtgraph)."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m

from . import theme
from .widgets import section_label

WINDOW_S = 60.0
MAX_POINTS = 6000  # ring capacity; ~100 Hz * 60 s


class _Series:
    """Fixed-capacity (t, value) ring buffer."""

    def __init__(self) -> None:
        self.t: deque[float] = deque(maxlen=MAX_POINTS)
        self.v: deque[float] = deque(maxlen=MAX_POINTS)

    def add(self, t: float, v: float) -> None:
        self.t.append(t)
        self.v.append(v)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.fromiter(self.t, float, len(self.t)), np.fromiter(self.v, float, len(self.v))


def quat_to_euler_deg(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    """ZYX Euler (roll, pitch, yaw) in degrees from a unit quaternion."""
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    s = 2 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, s)))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return tuple(math.degrees(a) for a in (roll, pitch, yaw))


class _PlotCard(QFrame):
    """Card: uppercase title, per-trace mono readouts, plot below."""

    def __init__(self, title: str, series: list[tuple[str, str]], units: str = "") -> None:
        # series: (name, color) in fixed categorical order.
        super().__init__()
        self.setObjectName("plotCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 8)
        layout.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(section_label(title + (f" · {units}" if units else "")))
        head.addStretch(1)
        self._readouts: dict[str, QLabel] = {}
        for name, color in series:
            lbl = QLabel(f"{name} —")
            lbl.setFont(theme.mono_font(px=11, weight=500))
            lbl.setStyleSheet(f"color: {color}; background: transparent;")
            head.addWidget(lbl)
            self._readouts[name] = lbl
        layout.addLayout(head)

        self.plot = pg.PlotWidget(background=theme.CARD)
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()
        p = self.plot.getPlotItem()
        p.showGrid(x=True, y=True, alpha=0.15)
        p.hideAxis("top")
        p.hideAxis("right")
        tick_font = theme.mono_font(px=10)
        for side in ("left", "bottom"):
            ax = p.getAxis(side)
            ax.setStyle(tickFont=tick_font, tickLength=0)
            ax.setTextPen(pg.mkPen(theme.TEXT_DIM))
            ax.setPen(pg.mkPen(theme.BORDER))
        self.plot.setMinimumHeight(140)
        layout.addWidget(self.plot, 1)

        self.curves = [
            p.plot(pen=pg.mkPen(color, width=1.5)) for _name, color in series
        ]
        self._names = [name for name, _ in series]

    def set_readout(self, name: str, text: str) -> None:
        self._readouts[name].setText(f"{name} {text}")


class PlotsPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._paused = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 16)
        layout.setSpacing(12)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.pause_btn = QPushButton("❚❚  Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._set_paused)
        top.addWidget(self.pause_btn)
        top.addStretch(1)
        win_lbl = section_label("Window · s")
        top.addWidget(win_lbl)
        self.window_spin = QSpinBox()
        self.window_spin.setRange(5, 600)
        self.window_spin.setValue(int(WINDOW_S))
        self.window_spin.setFont(theme.mono_font(px=12))
        self.window_spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.window_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.window_spin.setFixedWidth(64)
        top.addWidget(self.window_spin)
        layout.addLayout(top)

        c = theme.SERIES
        self.alt_card = _PlotCard("Altitude", [("ALT", c[0]), ("VZ", c[1])], "m · m/s")
        self.att_card = _PlotCard(
            "Attitude", [("ROLL", c[0]), ("PITCH", c[1]), ("YAW", c[2])], "deg")
        self.gyro_card = _PlotCard("Gyro", [("X", c[0]), ("Y", c[1]), ("Z", c[2])], "dps")
        self.gimbal_card = _PlotCard("Gimbal", [("X", c[0]), ("Y", c[1])], "deg")
        self.rails_card = _PlotCard(
            "Rails", [("VBATT", c[0]), ("6V", c[1]), ("5V", c[2]), ("3V3", c[3])], "V")

        grid = QGridLayout()
        grid.setSpacing(12)
        grid.addWidget(self.alt_card, 0, 0)
        grid.addWidget(self.att_card, 0, 1)
        grid.addWidget(self.gyro_card, 1, 0)
        grid.addWidget(self.gimbal_card, 1, 1)
        grid.addWidget(self.rails_card, 2, 0, 1, 2)
        for col in range(2):
            grid.setColumnStretch(col, 1)
        for row in range(3):
            grid.setRowStretch(row, 1)
        layout.addLayout(grid, 1)

        # Series storage
        self.alt = _Series()
        self.vz = _Series()
        self.roll = _Series()
        self.pitch = _Series()
        self.yaw = _Series()
        self.gyro = [_Series(), _Series(), _Series()]
        self.gx = _Series()
        self.gy = _Series()
        self.rails = [_Series(), _Series(), _Series(), _Series()]

        win.bus.telem_fast.connect(self._on_fast)
        win.bus.telem_status.connect(self._on_status)

        self._timer = QTimer(self)
        self._timer.setInterval(66)  # ~15 fps redraw
        self._timer.timeout.connect(self._redraw)
        self._timer.start()

    def _set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.pause_btn.setText("▶  Resume" if paused else "❚❚  Pause")

    def _on_fast(self, t: m.TelemFast) -> None:
        if self._paused:
            return
        ts = t.t_ms / 1000.0
        self.alt.add(ts, t.alt_dm / 10.0)
        w, x, y, z = t.quat
        r, p, yw = quat_to_euler_deg(w, x, y, z)
        self.roll.add(ts, r)
        self.pitch.add(ts, p)
        self.yaw.add(ts, yw)
        for i in range(3):
            self.gyro[i].add(ts, t.gyro[i] * m.GYRO_LSB_DPS)
        self.gx.add(ts, t.gimbal_x / 100.0)
        self.gy.add(ts, t.gimbal_y / 100.0)

    def _on_status(self, s: m.TelemStatus) -> None:
        if self._paused:
            return
        ts = s.t_ms / 1000.0
        self.vz.add(ts, s.vz_cms / 100.0)
        for series, mv in zip(self.rails, (s.vbatt_mV, s.v6_mV, s.v5_mV, s.v3_mV)):
            series.add(ts, mv / 1000.0)

    @staticmethod
    def _windowed(series: _Series, t_max: float, window: float,
                  max_pts: int = 1200) -> tuple[np.ndarray, np.ndarray]:
        t, v = series.arrays()
        if len(t) == 0:
            return t, v
        keep = t >= (t_max - window)
        t, v = t[keep], v[keep]
        if len(t) > max_pts:  # stride downsample for draw speed
            stride = len(t) // max_pts + 1
            t, v = t[::stride], v[::stride]
        return t, v

    @staticmethod
    def _last(series: _Series, fmt: str) -> str:
        return fmt.format(series.v[-1]) if series.v else "—"

    def _redraw(self) -> None:
        if self._paused:
            return
        all_t = self.alt.t or self.vz.t
        if not all_t:
            return
        t_max = all_t[-1]
        window = float(self.window_spin.value())

        def upd(curve, series):
            curve.setData(*self._windowed(series, t_max, window))

        upd(self.alt_card.curves[0], self.alt)
        upd(self.alt_card.curves[1], self.vz)
        for curve, s in zip(self.att_card.curves, (self.roll, self.pitch, self.yaw)):
            upd(curve, s)
        for curve, s in zip(self.gyro_card.curves, self.gyro):
            upd(curve, s)
        upd(self.gimbal_card.curves[0], self.gx)
        upd(self.gimbal_card.curves[1], self.gy)
        for curve, s in zip(self.rails_card.curves, self.rails):
            upd(curve, s)

        self.alt_card.set_readout("ALT", self._last(self.alt, "{:.1f}"))
        self.alt_card.set_readout("VZ", self._last(self.vz, "{:+.1f}"))
        for name, s in zip(("ROLL", "PITCH", "YAW"), (self.roll, self.pitch, self.yaw)):
            self.att_card.set_readout(name, self._last(s, "{:+.1f}"))
        for name, s in zip(("X", "Y", "Z"), self.gyro):
            self.gyro_card.set_readout(name, self._last(s, "{:+.1f}"))
        self.gimbal_card.set_readout("X", self._last(self.gx, "{:+.2f}"))
        self.gimbal_card.set_readout("Y", self._last(self.gy, "{:+.2f}"))
        for name, s in zip(("VBATT", "6V", "5V", "3V3"), self.rails):
            self.rails_card.set_readout(name, self._last(s, "{:.2f}"))
