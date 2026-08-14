"""Live telemetry plots (pyqtgraph): rolling time windows with downsampling."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QSpinBox, QLabel, QVBoxLayout, QWidget

from ember_proto import messages as m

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


class PlotsPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._paused = False

        pg.setConfigOptions(antialias=False)
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._set_paused)
        top.addWidget(self.pause_btn)
        top.addWidget(QLabel("Window [s]:"))
        self.window_spin = QSpinBox()
        self.window_spin.setRange(5, 600)
        self.window_spin.setValue(int(WINDOW_S))
        top.addWidget(self.window_spin)
        top.addStretch(1)
        layout.addLayout(top)

        self.glw = pg.GraphicsLayoutWidget()
        layout.addWidget(self.glw)

        def plot(row, title, labels, units=""):
            p = self.glw.addPlot(row=row, col=0, title=title)
            p.showGrid(x=True, y=True, alpha=0.2)
            p.addLegend(offset=(4, 4))
            if units:
                p.setLabel("left", units)
            colors = ["#4fc3f7", "#ffb74d", "#aed581", "#f06292"]
            curves = [p.plot(pen=pg.mkPen(colors[i], width=1.5), name=lbl)
                      for i, lbl in enumerate(labels)]
            return p, curves

        self._plots = []
        p, self.alt_curves = plot(0, "Altitude / vz", ["alt [m]", "vz [m/s]"])
        self._plots.append(p)
        p, self.att_curves = plot(1, "Attitude (Euler)", ["roll", "pitch", "yaw"], "deg")
        self._plots.append(p)
        p, self.gyro_curves = plot(2, "Gyro", ["x", "y", "z"], "dps")
        self._plots.append(p)
        p, self.gimbal_curves = plot(3, "Gimbal", ["x", "y"], "deg")
        self._plots.append(p)
        p, self.batt_curves = plot(4, "Rails", ["vbatt", "6V", "5V", "3.3V"], "V")
        self._plots.append(p)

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
        self.pause_btn.setText("Resume" if paused else "Pause")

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

        upd(self.alt_curves[0], self.alt)
        upd(self.alt_curves[1], self.vz)
        for curve, s in zip(self.att_curves, (self.roll, self.pitch, self.yaw)):
            upd(curve, s)
        for curve, s in zip(self.gyro_curves, self.gyro):
            upd(curve, s)
        upd(self.gimbal_curves[0], self.gx)
        upd(self.gimbal_curves[1], self.gy)
        for curve, s in zip(self.batt_curves, self.rails):
            upd(curve, s)
