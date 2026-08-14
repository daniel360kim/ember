"""Command console: ping, status, telemetry rate, and the danger zone."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m

from . import theme
from .dialogs import TypedConfirmDialog
from .widgets import hairline, section_label, set_variant


class CommandPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        # -- primary actions ----------------------------------------------
        ping_row = QHBoxLayout()
        ping_row.setSpacing(8)
        self.ping_btn = QPushButton("Ping")
        self.ping_btn.clicked.connect(self._ping)
        ping_row.addWidget(self.ping_btn, 1)
        self.rtt_label = QLabel("— ms")
        self.rtt_label.setFont(theme.mono_font(px=12))
        self.rtt_label.setStyleSheet(f"color: {theme.TEXT_DIM};")
        self.rtt_label.setAlignment(Qt.AlignmentFlag.AlignRight
                                    | Qt.AlignmentFlag.AlignVCenter)
        ping_row.addWidget(self.rtt_label)
        layout.addLayout(ping_row)

        self.status_btn = QPushButton("Request Status")
        self.status_btn.clicked.connect(lambda: self._cmd("status_req"))
        layout.addWidget(self.status_btn)

        rate_head = QHBoxLayout()
        rate_head.addWidget(section_label("Telemetry rate"))
        rate_head.addStretch(1)
        self.rate_val = QLabel("10 Hz")
        self.rate_val.setFont(theme.mono_font(px=12))
        self.rate_val.setStyleSheet(f"color: {theme.TEXT_DIM};")
        rate_head.addWidget(self.rate_val)
        layout.addLayout(rate_head)
        self.rate_slider = QSlider(Qt.Orientation.Horizontal)
        self.rate_slider.setRange(1, 50)
        self.rate_slider.setValue(10)
        self.rate_slider.valueChanged.connect(
            lambda v: self.rate_val.setText(f"{v} Hz"))
        self.rate_slider.sliderReleased.connect(
            lambda: self._cmd("telem_rate", self.rate_slider.value()))
        layout.addWidget(self.rate_slider)

        layout.addSpacing(4)
        layout.addWidget(hairline())

        # -- danger zone ---------------------------------------------------
        layout.addWidget(section_label("Danger zone"))
        zone = QFrame()
        zone.setObjectName("dangerZone")
        zl = QVBoxLayout(zone)
        zl.setContentsMargins(12, 12, 12, 12)
        zl.setSpacing(8)

        arm_row = QHBoxLayout()
        arm_row.setSpacing(8)
        self.arm_btn = QPushButton("ARM")
        set_variant(self.arm_btn, "danger")
        self.arm_btn.clicked.connect(self._arm)
        arm_row.addWidget(self.arm_btn, 1)
        self.disarm_btn = QPushButton("DISARM")
        self.disarm_btn.clicked.connect(lambda: self._cmd("disarm"))
        arm_row.addWidget(self.disarm_btn, 1)
        zl.addLayout(arm_row)

        self.deploy_btn = QPushButton("DEPLOY TEST")
        set_variant(self.deploy_btn, "dangerOutline")
        self.deploy_btn.clicked.connect(self._deploy_test)
        zl.addWidget(self.deploy_btn)
        layout.addWidget(zone)

        self.ack_label = QLabel("")
        self.ack_label.setWordWrap(True)
        self.ack_label.setFont(theme.mono_font(px=11))
        layout.addWidget(self.ack_label)
        layout.addStretch(1)

        win.connection_listeners.append(self._wire_commander)
        self._wire_commander()

    # ------------------------------------------------------------------

    def _wire_commander(self) -> None:
        cmdr = self._win.commander
        enabled = cmdr is not None
        for b in (self.ping_btn, self.status_btn, self.arm_btn, self.disarm_btn,
                  self.deploy_btn):
            b.setEnabled(enabled)
        self.rate_slider.setEnabled(enabled)
        if cmdr is not None:
            cmdr.ping_rtt.connect(
                lambda s: self.rtt_label.setText(f"{s * 1000:.1f} ms"))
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
        color = theme.OK if status == int(m.AckStatus.OK) else theme.DANGER
        self.ack_label.setText(f"{cmd_name}: {status_name}")
        self.ack_label.setStyleSheet(f"color: {color};")

    def _on_timeout(self, cmd: int) -> None:
        try:
            cmd_name = m.MsgType(cmd).name
        except ValueError:
            cmd_name = f"0x{cmd:02X}"
        self.ack_label.setText(f"{cmd_name}: TIMEOUT (no ack)")
        self.ack_label.setStyleSheet(f"color: {theme.DANGER};")
