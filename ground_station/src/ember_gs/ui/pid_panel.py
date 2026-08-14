"""PID tuning panel: read gains, edit, apply with readback verification."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m

from . import theme
from .widgets import SegmentedControl, StatusDot, section_label, set_variant


class PidPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._awaiting_verify = False
        self._last_read: tuple[float, float, float] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        axis_row = QHBoxLayout()
        axis_row.addWidget(section_label("Axis"))
        axis_row.addSpacing(8)
        self.axis = SegmentedControl(["X", "Y"])
        self.axis.changed.connect(lambda _i: self._mark_dirty())
        axis_row.addWidget(self.axis)
        axis_row.addStretch(1)
        self.dirty_dot = StatusDot(8)
        self.dirty_dot.set_color("transparent")
        self.dirty_dot.setToolTip("Unsaved changes (differs from last readback)")
        axis_row.addWidget(self.dirty_dot)
        layout.addLayout(axis_row)

        gains_row = QHBoxLayout()
        gains_row.setSpacing(12)
        self.spins: dict[str, QDoubleSpinBox] = {}
        for name in ("kp", "ki", "kd"):
            col = QVBoxLayout()
            col.setSpacing(2)
            col.addWidget(section_label(name))
            spin = QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(0.0, 1000.0)
            spin.setSingleStep(0.05)
            spin.setFont(theme.mono_font(px=13))
            spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            spin.valueChanged.connect(lambda _v: self._mark_dirty())
            self.spins[name] = spin
            col.addWidget(spin)
            gains_row.addLayout(col, 1)
        layout.addLayout(gains_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)
        self.read_btn = QPushButton("Read")
        self.read_btn.clicked.connect(self._read)
        self.apply_btn = QPushButton("Apply")
        set_variant(self.apply_btn, "primary")
        self.apply_btn.clicked.connect(self._apply)
        btn_row.addWidget(self.read_btn)
        btn_row.addWidget(self.apply_btn)
        layout.addLayout(btn_row)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setFont(theme.mono_font(px=11))
        self.status.setStyleSheet(f"color: {theme.TEXT_DIM};")
        layout.addWidget(self.status)
        layout.addStretch(1)

        win.bus.pid_gains.connect(self._on_gains)
        win.connection_listeners.append(self._wire)
        self._wire()

    def _wire(self) -> None:
        enabled = self._win.commander is not None
        self.read_btn.setEnabled(enabled)
        self.apply_btn.setEnabled(enabled)

    def _axis_idx(self) -> int:
        return self.axis.current_index()

    def _values(self) -> tuple[float, float, float]:
        return tuple(self.spins[n].value() for n in ("kp", "ki", "kd"))

    def _mark_dirty(self) -> None:
        dirty = (self._last_read is not None
                 and any(abs(a - b) >= 1e-4
                         for a, b in zip(self._values(), self._last_read)))
        self.dirty_dot.set_color(theme.WARN if dirty else "transparent")

    def _read(self) -> None:
        cmdr = self._win.commander
        if cmdr is None:
            return
        self._awaiting_verify = False
        cmdr.pid_get(self._axis_idx())
        self.status.setText("reading…")
        self.status.setStyleSheet(f"color: {theme.TEXT_DIM};")

    def _apply(self) -> None:
        cmdr = self._win.commander
        if cmdr is None:
            return
        kp, ki, kd = self._values()
        cmdr.pid_set(self._axis_idx(), kp, ki, kd)
        self._awaiting_verify = True
        cmdr.pid_get(self._axis_idx())  # readback verify
        self.status.setText("applying…")
        self.status.setStyleSheet(f"color: {theme.TEXT_DIM};")

    def _on_gains(self, g: m.PidGains) -> None:
        if g.axis != self._axis_idx():
            return
        if self._awaiting_verify:
            self._awaiting_verify = False
            sent = self._values()
            got = (g.kp, g.ki, g.kd)
            if all(abs(a - b) < 1e-4 for a, b in zip(sent, got)):
                self._last_read = got
                self._mark_dirty()
                self.status.setText("applied and verified")
                self.status.setStyleSheet(f"color: {theme.OK};")
            else:
                self.status.setText(f"VERIFY FAILED: board has {got}")
                self.status.setStyleSheet(f"color: {theme.DANGER}; font-weight: bold;")
            return
        self._last_read = (g.kp, g.ki, g.kd)
        self.spins["kp"].setValue(g.kp)
        self.spins["ki"].setValue(g.ki)
        self.spins["kd"].setValue(g.kd)
        self._mark_dirty()
        self.status.setText(f"read axis {g.axis}")
        self.status.setStyleSheet(f"color: {theme.OK};")
