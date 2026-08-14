"""PID tuning panel: read gains, edit, apply with readback verification."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m


class PidPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._awaiting_verify = False

        layout = QVBoxLayout(self)
        grid = QGridLayout()

        grid.addWidget(QLabel("Axis:"), 0, 0)
        self.axis = QComboBox()
        self.axis.addItems(["X (0)", "Y (1)"])
        grid.addWidget(self.axis, 0, 1)

        self.spins: dict[str, QDoubleSpinBox] = {}
        for row, name in enumerate(("kp", "ki", "kd"), start=1):
            grid.addWidget(QLabel(name), row, 0)
            spin = QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(0.0, 1000.0)
            spin.setSingleStep(0.05)
            self.spins[name] = spin
            grid.addWidget(spin, row, 1)

        self.read_btn = QPushButton("Read")
        self.read_btn.clicked.connect(self._read)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.clicked.connect(self._apply)
        grid.addWidget(self.read_btn, 4, 0)
        grid.addWidget(self.apply_btn, 4, 1)
        layout.addLayout(grid)

        self.status = QLabel("")
        self.status.setWordWrap(True)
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
        return self.axis.currentIndex()

    def _read(self) -> None:
        cmdr = self._win.commander
        if cmdr is None:
            return
        self._awaiting_verify = False
        cmdr.pid_get(self._axis_idx())
        self.status.setText("reading...")
        self.status.setStyleSheet("")

    def _apply(self) -> None:
        cmdr = self._win.commander
        if cmdr is None:
            return
        kp, ki, kd = (self.spins[n].value() for n in ("kp", "ki", "kd"))
        cmdr.pid_set(self._axis_idx(), kp, ki, kd)
        self._awaiting_verify = True
        cmdr.pid_get(self._axis_idx())  # readback verify
        self.status.setText("applying...")
        self.status.setStyleSheet("")

    def _on_gains(self, g: m.PidGains) -> None:
        if g.axis != self._axis_idx():
            return
        if self._awaiting_verify:
            self._awaiting_verify = False
            sent = tuple(self.spins[n].value() for n in ("kp", "ki", "kd"))
            got = (g.kp, g.ki, g.kd)
            if all(abs(a - b) < 1e-4 for a, b in zip(sent, got)):
                self.status.setText("applied and verified")
                self.status.setStyleSheet("color: green;")
            else:
                self.status.setText(f"VERIFY FAILED: board has {got}")
                self.status.setStyleSheet("color: red; font-weight: bold;")
            return
        self.spins["kp"].setValue(g.kp)
        self.spins["ki"].setValue(g.ki)
        self.spins["kd"].setValue(g.kd)
        self.status.setText(f"read axis {g.axis}")
        self.status.setStyleSheet("color: green;")
