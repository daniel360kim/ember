"""Dockable telemetry chart cards.

The central area is a nested QMainWindow whose only content is QDockWidgets —
one per chart — so every card can be dragged, split, tabbed, floated or
closed. A "Charts ▾" header button lists them all with show/hide checkboxes.
Layout persists via QSettings (its own version key, independent of the outer
window's dock state).
"""

from __future__ import annotations

import math
import time
from collections import deque

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (
    QDockWidget,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m
from ember_gs.core.attitude import quat_to_euler_deg

from . import theme
from .widgets import section_label

WINDOW_S = 60.0
MAX_POINTS = 6000  # ring capacity; ~100 Hz * 60 s

# Bump when the default chart layout changes so stale saved layouts are
# discarded instead of scrambling the new arrangement.
CHARTS_STATE_VERSION = 3


class Series:
    """Fixed-capacity (t, value) ring buffer."""

    def __init__(self) -> None:
        self.t: deque[float] = deque(maxlen=MAX_POINTS)
        self.v: deque[float] = deque(maxlen=MAX_POINTS)

    def add(self, t: float, v: float) -> None:
        self.t.append(t)
        self.v.append(v)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.fromiter(self.t, float, len(self.t)), np.fromiter(self.v, float, len(self.v))


class ChartCard(QFrame):
    """Card: units label, per-trace mono readouts, plot below.

    The chart's name lives on its QDockWidget title bar, so the card header
    only carries the units and the live readouts."""

    def __init__(self, series: list[tuple[str, str]], units: str = "") -> None:
        # series: (name, color) in fixed categorical order.
        super().__init__()
        self.setObjectName("plotCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(4)

        head = QHBoxLayout()
        head.setSpacing(10)
        if units:
            head.addWidget(section_label(units))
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
        self.plot.setMinimumHeight(110)
        layout.addWidget(self.plot, 1)

        self.curves = [
            p.plot(pen=pg.mkPen(color, width=1.5)) for _name, color in series
        ]
        for curve in self.curves:
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
        # X range is driven explicitly on each redraw tick (autorange on every
        # setData is the main paint-churn source); Y stays auto.
        vb = p.getViewBox()
        vb.disableAutoRange(axis=pg.ViewBox.XAxis)
        vb.enableAutoRange(y=True)

    def set_readout(self, name: str, text: str) -> None:
        self._readouts[name].setText(f"{name} {text}")


def _windowed(series: Series, t_max: float, window: float,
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


def _last(series: Series, fmt: str) -> str:
    return fmt.format(series.v[-1]) if series.v else "—"


class ChartsArea(QWidget):
    """Header row (pause / window / Charts menu) over a dock-only QMainWindow."""

    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._paused = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(8)

        # -- header row -----------------------------------------------------
        top = QHBoxLayout()
        top.setSpacing(8)
        self.pause_btn = QPushButton("❚❚  Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._set_paused)
        top.addWidget(self.pause_btn)
        top.addStretch(1)
        top.addWidget(section_label("Window · s"))
        self.window_spin = QSpinBox()
        self.window_spin.setRange(5, 600)
        self.window_spin.setValue(int(WINDOW_S))
        self.window_spin.setFont(theme.mono_font(px=12))
        self.window_spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.window_spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.window_spin.setFixedWidth(64)
        top.addWidget(self.window_spin)
        self.charts_btn = QToolButton()
        self.charts_btn.setText("Charts ▾")
        self.charts_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.charts_btn.setStyleSheet(
            f"QToolButton {{ background: {theme.CARD}; border: 1px solid {theme.BORDER};"
            f" border-radius: 6px; padding: 5px 12px; color: {theme.TEXT}; }}"
            f"QToolButton:hover {{ background: #1B2230; }}"
            f"QToolButton::menu-indicator {{ image: none; }}")
        self.charts_menu = QMenu(self.charts_btn)
        self.charts_btn.setMenu(self.charts_menu)
        top.addWidget(self.charts_btn)
        layout.addLayout(top)

        # -- inner dock host --------------------------------------------------
        self.inner = QMainWindow()
        self.inner.setWindowFlags(Qt.WindowType.Widget)
        self.inner.setDockNestingEnabled(True)
        self.inner.setDockOptions(
            QMainWindow.DockOption.AllowNestedDocks
            | QMainWindow.DockOption.AllowTabbedDocks
            | QMainWindow.DockOption.AnimatedDocks)
        layout.addWidget(self.inner, 1)

        self._docks: dict[str, QDockWidget] = {}
        self._cmd_xy = (0.0, 0.0)
        self._build_docks()
        self._default_layout()
        for dock in self._docks.values():
            self.charts_menu.addAction(dock.toggleViewAction())

        # -- data -------------------------------------------------------------
        self.alt = Series()
        self.vz = Series()
        self.roll = Series()
        self.pitch = Series()
        self.yaw = Series()
        self.gyro = [Series(), Series(), Series()]
        self.accel = [Series(), Series(), Series()]
        self.accel_mag = Series()
        self.gx = Series()
        self.gy = Series()
        self.rails = [Series(), Series(), Series(), Series()]

        win.bus.telem_fast.connect(self._on_fast)
        win.bus.telem_status.connect(self._on_status)
        win.bus.telem_imu.connect(self._on_imu)

        # Card spec: (card, [(curve, series), ...], [(readout name, series, fmt), ...])
        self._card_specs = [
            (self.alt_card,
             [(self.alt_card.curves[0], self.alt), (self.alt_card.curves[1], self.vz)],
             [("ALT", self.alt, "{:.1f}"), ("VZ", self.vz, "{:+.1f}")]),
            (self.att_card,
             list(zip(self.att_card.curves, (self.roll, self.pitch, self.yaw))),
             [(n, s, "{:+.1f}") for n, s in
              zip(("ROLL", "PITCH", "YAW"), (self.roll, self.pitch, self.yaw))]),
            (self.gyro_card,
             list(zip(self.gyro_card.curves, self.gyro)),
             [(n, s, "{:+.1f}") for n, s in zip(("X", "Y", "Z"), self.gyro)]),
            (self.accel_card,
             list(zip(self.accel_card.curves, [*self.accel, self.accel_mag])),
             [(n, s, "{:+.2f}") for n, s in zip(("X", "Y", "Z"), self.accel)]
             + [("|A|", self.accel_mag, "{:.2f}")]),
            (self.gimbal_card,
             [(self.gimbal_card.curves[0], self.gx), (self.gimbal_card.curves[1], self.gy)],
             [("X", self.gx, "{:+.2f}"), ("Y", self.gy, "{:+.2f}")]),
            (self.rails_card,
             list(zip(self.rails_card.curves, self.rails)),
             [(n, s, "{:.2f}") for n, s in
              zip(("VBATT", "6V", "5V", "3V3"), self.rails)]),
        ]

        # Round-robin: one visible card per 16 ms tick. With ~4 cards visible
        # each still refreshes at ~15 fps, but a single event-loop iteration
        # only ever pays for one plot's paint pass instead of all of them —
        # that is what keeps the loop responsive.
        self._skip_next = False
        self._rr = 0
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._redraw)
        self._timer.start()

    # -- dock construction -----------------------------------------------------

    def add_dock(self, key: str, title: str, widget: QWidget) -> QDockWidget:
        dock = QDockWidget(title.upper(), self.inner)
        dock.setObjectName(f"chart_{key}")
        dock.setFont(theme.sans_font(px=10, weight=600, spacing_pct=8.0))
        widget.setFont(theme.sans_font(px=13))
        dock.setWidget(widget)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.inner.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self._docks[key] = dock
        return dock

    def _build_docks(self) -> None:
        c = theme.SERIES
        self.alt_card = ChartCard([("ALT", c[0]), ("VZ", c[1])], "m · m/s")
        self.att_card = ChartCard(
            [("ROLL", c[0]), ("PITCH", c[1]), ("YAW", c[2])], "deg")
        self.gyro_card = ChartCard([("X", c[0]), ("Y", c[1]), ("Z", c[2])], "dps")
        self.accel_card = ChartCard(
            [("X", c[0]), ("Y", c[1]), ("Z", c[2]), ("|A|", c[3])], "g")
        self.gimbal_card = ChartCard([("X", c[0]), ("Y", c[1])], "deg")
        self.rails_card = ChartCard(
            [("VBATT", c[0]), ("6V", c[1]), ("5V", c[2]), ("3V3", c[3])], "V")

        self._build_view_docks()
        self.add_dock("alt", "Altitude", self.alt_card)
        self.add_dock("att", "Attitude", self.att_card)
        self.add_dock("gyro", "Gyro", self.gyro_card)
        self.add_dock("accel", "Accel", self.accel_card)
        self.add_dock("gimbal", "Gimbal X/Y", self.gimbal_card)
        self.add_dock("rails", "Rails", self.rails_card)

    def _build_view_docks(self) -> None:
        """Non-chart docks (3D orientation, gimbal scope)."""
        from .gimbal_scope import GimbalScope
        from .orientation_panel import OrientationView

        self.orientation = OrientationView(self._win)
        self.add_dock("orient", "Orientation", self.orientation)
        self.scope = GimbalScope(interactive=False)
        self.add_dock("scope", "Gimbal", self.scope)
        self._win.connection_listeners.append(self._wire_link)

    def _wire_link(self) -> None:
        # A new (or dropped) connection invalidates the last commanded target:
        # the marker must not carry over from the previous session.
        self._cmd_xy = (0.0, 0.0)
        self.scope.clear_command()
        link = self._win.link
        if link is not None:
            link.sent.connect(self._on_sent)

    def _on_sent(self, _raw: bytes, msg: object) -> None:
        """Track commanded gimbal targets (jog / servo test) for the scope."""
        cx, cy = self._cmd_xy
        if isinstance(msg, m.CmdGimbalJog):
            cx, cy = msg.x_cdeg / 100.0, msg.y_cdeg / 100.0
        elif isinstance(msg, m.CmdServoTest) and msg.servo in (1, 2):
            angle = max(-500, min(500, msg.angle_cdeg)) / 100.0
            if msg.servo == 1:
                cx = angle
            else:
                cy = angle
        else:
            return
        self._cmd_xy = (cx, cy)
        self.scope.set_command(cx, cy)

    # -- layout persistence ------------------------------------------------------

    def _default_layout(self) -> None:
        d = self._docks
        v, h = Qt.Orientation.Vertical, Qt.Orientation.Horizontal
        col1 = [d[k] for k in ("orient", "alt", "accel") if k in d]
        col2 = [d[k] for k in ("scope", "att", "gyro") if k in d]
        tabs = [(d[a], d[b]) for a, b in (("gyro", "gimbal"), ("accel", "rails"))
                if a in d and b in d]
        # Two columns via dock splitting.
        self.inner.splitDockWidget(col1[0], col2[0], h)
        for top, below in zip(col1, col1[1:]):
            self.inner.splitDockWidget(top, below, v)
        for top, below in zip(col2, col2[1:]):
            self.inner.splitDockWidget(top, below, v)
        for base, extra in tabs:
            self.inner.tabifyDockWidget(base, extra)
            base.raise_()
        # Orientation gets the tall top-left slot.
        self.inner.resizeDocks(col1, [340, 220, 220], v)
        self.inner.resizeDocks(col2, [260, 260, 260], v)
        self.inner.resizeDocks([col1[0], col2[0]], [1, 1], h)

    def restore_layout(self) -> None:
        settings = QSettings("ember", "ground_station")
        state = settings.value("chartsState")
        if state is not None:
            self.inner.restoreState(state, CHARTS_STATE_VERSION)

    def save_layout(self) -> None:
        settings = QSettings("ember", "ground_station")
        settings.setValue("chartsState", self.inner.saveState(CHARTS_STATE_VERSION))

    # -- data intake ---------------------------------------------------------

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
        self.scope.set_actual(t.gimbal_x / 100.0, t.gimbal_y / 100.0)

    def _on_imu(self, t: m.TelemImu) -> None:
        if self._paused:
            return
        ts = t.t_ms / 1000.0
        gx, gy, gz = t.accel_g
        for series, g in zip(self.accel, (gx, gy, gz)):
            series.add(ts, g)
        self.accel_mag.add(ts, math.sqrt(gx * gx + gy * gy + gz * gz))

    def _on_status(self, s: m.TelemStatus) -> None:
        if self._paused:
            return
        ts = s.t_ms / 1000.0
        self.vz.add(ts, s.vz_cms / 100.0)
        for series, mv in zip(self.rails, (s.vbatt_mV, s.v6_mV, s.v5_mV, s.v3_mV)):
            series.add(ts, mv / 1000.0)

    # -- redraw ----------------------------------------------------------------

    def _redraw(self) -> None:
        if self._paused:
            return
        if self._skip_next:  # previous tick ran long — let the loop breathe
            self._skip_next = False
            return
        all_t = self.alt.t or self.vz.t or self.accel_mag.t
        if not all_t:
            return
        started = time.perf_counter()
        t_max = all_t[-1]
        window = float(self.window_spin.value())

        # Hidden / closed / behind-a-tab cards get no paint work at all.
        visible = [spec for spec in self._card_specs
                   if not spec[0].visibleRegion().isEmpty()]
        if not visible:
            return
        card, curves, readouts = visible[self._rr % len(visible)]
        self._rr += 1
        card.plot.setXRange(t_max - window, t_max, padding=0)
        for curve, series in curves:
            curve.setData(*_windowed(series, t_max, window))
        for name, series, fmt in readouts:
            card.set_readout(name, _last(series, fmt))

        if time.perf_counter() - started > 0.030:
            self._skip_next = True
