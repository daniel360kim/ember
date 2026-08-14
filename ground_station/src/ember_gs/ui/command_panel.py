"""Command console: ping, status, arm/disarm, deploy test, telemetry rate."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QGridLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m

from .dialogs import TypedConfirmDialog


class CommandPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win

        layout = QVBoxLayout(self)
        grid = QGridLayout()

        self.ping_btn = QPushButton("Ping")
        self.ping_btn.clicked.connect(self._ping)
        self.rtt_label = QLabel("RTT: —")
        grid.addWidget(self.ping_btn, 0, 0)
        grid.addWidget(self.rtt_label, 0, 1)

        self.status_btn = QPushButton("Request Status")
        self.status_btn.clicked.connect(lambda: self._cmd("status_req"))
        grid.addWidget(self.status_btn, 1, 0, 1, 2)

        self.arm_btn = QPushButton("ARM")
        self.arm_btn.setStyleSheet(
            "background: #c62828; color: white; font-weight: bold; padding: 8px;")
        self.arm_btn.clicked.connect(self._arm)
        grid.addWidget(self.arm_btn, 2, 0)

        self.disarm_btn = QPushButton("DISARM")
        self.disarm_btn.setStyleSheet("font-weight: bold; padding: 8px;")
        self.disarm_btn.clicked.connect(lambda: self._cmd("disarm"))
        grid.addWidget(self.disarm_btn, 2, 1)

        self.deploy_btn = QPushButton("Deploy Test")
        self.deploy_btn.setStyleSheet("background: #e65100; color: white; padding: 6px;")
        self.deploy_btn.clicked.connect(self._deploy_test)
        grid.addWidget(self.deploy_btn, 3, 0, 1, 2)

        grid.addWidget(QLabel("Telemetry rate [Hz]:"), 4, 0)
        self.rate_spin = QSpinBox()
        self.rate_spin.setRange(1, 50)
        self.rate_spin.setValue(10)
        grid.addWidget(self.rate_spin, 4, 1)
        self.rate_btn = QPushButton("Set Rate")
        self.rate_btn.clicked.connect(
            lambda: self._cmd("telem_rate", self.rate_spin.value()))
        grid.addWidget(self.rate_btn, 5, 0, 1, 2)

        layout.addLayout(grid)
        self.ack_label = QLabel("")
        self.ack_label.setWordWrap(True)
        layout.addWidget(self.ack_label)
        layout.addStretch(1)

        win.connection_listeners.append(self._wire_commander)
        self._wire_commander()

    # ------------------------------------------------------------------

    def _wire_commander(self) -> None:
        cmdr = self._win.commander
        enabled = cmdr is not None
        for b in (self.ping_btn, self.status_btn, self.arm_btn, self.disarm_btn,
                  self.deploy_btn, self.rate_btn):
            b.setEnabled(enabled)
        if cmdr is not None:
            cmdr.ping_rtt.connect(lambda s: self.rtt_label.setText(f"RTT: {s * 1000:.1f} ms"))
            cmdr.ack_received.connect(self._on_ack)
            cmdr.command_timeout.connect(self._on_timeout)

    def _cmd(self, name: str, *args) -> None:
        cmdr = self._win.commander
        if cmdr is not None:
            getattr(cmdr, name)(*args)

    def _ping(self) -> None:
        self._cmd("ping")

    def _arm(self) -> None:
        cmdr = self._win.commander
        if cmdr is None:
            return
        ok = TypedConfirmDialog.confirm(
            self, "Arm vehicle",
            "Arming makes the vehicle LIVE: the deployment servo will actuate on "
            "flight events and the flight state machine can enter BOOST. "
            "Ensure the pad area is clear before arming.",
            "ARM")
        if ok:
            cmdr.arm(confirmed=True)

    def _deploy_test(self) -> None:
        cmdr = self._win.commander
        if cmdr is None:
            return
        ok = TypedConfirmDialog.confirm(
            self, "Deploy test",
            "This actuates the parachute deployment servo NOW. Keep hands and "
            "the recovery bay clear. Only allowed on the ground while disarmed.",
            "DEPLOY")
        if ok:
            cmdr.deploy_test(confirmed=True)

    def _on_ack(self, cmd: int, status: int) -> None:
        try:
            cmd_name = m.MsgType(cmd).name
        except ValueError:
            cmd_name = f"0x{cmd:02X}"
        try:
            status_name = m.AckStatus(status).name
        except ValueError:
            status_name = str(status)
        color = "green" if status == int(m.AckStatus.OK) else "red"
        self.ack_label.setText(f"{cmd_name}: {status_name}")
        self.ack_label.setStyleSheet(f"color: {color};")

    def _on_timeout(self, cmd: int) -> None:
        try:
            cmd_name = m.MsgType(cmd).name
        except ValueError:
            cmd_name = f"0x{cmd:02X}"
        self.ack_label.setText(f"{cmd_name}: TIMEOUT (no ack)")
        self.ack_label.setStyleSheet("color: red;")
