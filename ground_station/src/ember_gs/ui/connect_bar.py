"""Header bar: wordmark, connection control cluster, link status."""

from __future__ import annotations

import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QToolBar,
    QWidget,
)

from ember_gs.core.transport import SerialTransport, TransportError, list_serial_ports

from . import theme
from .widgets import SegmentedControl, StatusDot, set_variant

BAUD_RATES = ["9600", "57600", "115200", "230400", "460800", "921600"]
MODES = ["SERIAL", "SIM", "REPLAY"]


class ConnectBar(QToolBar):
    def __init__(self, win) -> None:
        super().__init__("Connection", win)
        self.setObjectName("connect_bar")
        self.setMovable(False)
        self.setFloatable(False)
        self._win = win
        self._connected = False
        self._pulse = False
        self._rate_prev = 0

        body = QWidget()
        row = QHBoxLayout(body)
        row.setContentsMargins(16, 6, 16, 6)
        row.setSpacing(12)

        # -- wordmark ------------------------------------------------------
        mark = QLabel("EMBER")
        mark.setObjectName("wordmark")
        mark.setFont(theme.sans_font(px=15, weight=600, spacing_pct=14.0))
        sub = QLabel("GROUND STATION")
        sub.setObjectName("wordmarkDim")
        sub.setFont(theme.sans_font(px=11, weight=500, spacing_pct=10.0))
        sub.setStyleSheet(f"color: {theme.TEXT_DIM};")
        row.addWidget(mark)
        row.addWidget(sub)
        row.addStretch(1)

        # -- connection cluster (center) -----------------------------------
        self.mode = SegmentedControl(MODES)
        self.mode.changed.connect(self._mode_changed)
        row.addWidget(self.mode)

        self.port = QComboBox()
        self.port.setMinimumWidth(230)
        self.port.setToolTip("Serial port")
        row.addWidget(self.port)

        self.refresh_btn = QPushButton("Rescan")
        self.refresh_btn.setFixedWidth(76)
        self.refresh_btn.setToolTip("Rescan serial ports")
        self.refresh_btn.clicked.connect(self.refresh_ports)
        row.addWidget(self.refresh_btn)

        self.baud = QComboBox()
        self.baud.addItems(BAUD_RATES)
        self.baud.setCurrentText("115200")
        self.baud.setToolTip("Baud rate")
        self.baud.setFixedWidth(96)
        row.addWidget(self.baud)

        self.connect_btn = QPushButton("Connect")
        set_variant(self.connect_btn, "primary")
        self.connect_btn.setFixedWidth(110)
        self.connect_btn.clicked.connect(self._toggle)
        row.addWidget(self.connect_btn)

        row.addStretch(1)

        # -- link status (right) -------------------------------------------
        self.dot = StatusDot(10)
        row.addWidget(self.dot)
        self.link_lbl = QLabel("OFFLINE")
        self.link_lbl.setFont(theme.sans_font(px=11, weight=600, spacing_pct=6.0))
        self.link_lbl.setStyleSheet(f"color: {theme.TEXT_DIM};")
        row.addWidget(self.link_lbl)
        self.stats_lbl = QLabel("0 fps · crc 0")
        self.stats_lbl.setFont(theme.mono_font(px=11))
        self.stats_lbl.setStyleSheet(f"color: {theme.TEXT_DIM};")
        row.addWidget(self.stats_lbl)

        self.addWidget(body)
        self.refresh_ports()
        self._mode_changed(0)

        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._update_status)
        self._timer.start()

    # ------------------------------------------------------------------

    def refresh_ports(self) -> None:
        current = self.port.currentText()
        self.port.clear()
        for device, desc in list_serial_ports():
            self.port.addItem(f"{device}  ({desc})" if desc else device, device)
        idx = self.port.findText(current)
        if idx >= 0:
            self.port.setCurrentIndex(idx)

    def _mode_changed(self, idx: int) -> None:
        serial_mode = idx == 0
        self.port.setVisible(serial_mode)
        self.refresh_btn.setVisible(serial_mode)
        self.baud.setVisible(serial_mode)

    def _toggle(self) -> None:
        if self._connected:
            self._win.disconnect_transport()
            self._set_connected(False)
            return
        mode = MODES[self.mode.current_index()]
        try:
            if mode == "SERIAL":
                device = self.port.currentData()
                if not device:
                    QMessageBox.warning(self, "Connect", "No serial port selected.")
                    return
                baud = int(self.baud.currentText())

                def factory(device=device, baud=baud):
                    return SerialTransport(device, baudrate=baud)

                self._win.connect_transport(factory(), factory=factory)
            elif mode == "SIM":
                from ember_gs.core.sim_transport import SimTransport

                self._win.connect_transport(SimTransport())
            else:  # Replay
                path, _ = QFileDialog.getOpenFileName(
                    self, "Open recording", "", "Ember recordings (*.embr)")
                if not path:
                    return
                from ember_gs.core.replay_transport import ReplayTransport

                self._win.connect_transport(ReplayTransport(path))
        except (TransportError, OSError) as e:
            QMessageBox.critical(self, "Connect failed", str(e))
            return
        self._set_connected(True)

    def _set_connected(self, connected: bool) -> None:
        self._connected = connected
        self.connect_btn.setText("Disconnect" if connected else "Connect")
        set_variant(self.connect_btn, "danger" if connected else "primary")
        self.mode.setEnabled(not connected)
        self._update_status()

    def _update_status(self) -> None:
        link = self._win.link
        if not self._connected or link is None:
            self.dot.set_color(theme.TEXT_DISABLED)
            self.link_lbl.setText("OFFLINE")
            self.link_lbl.setStyleSheet(f"color: {theme.TEXT_DIM};")
            self.stats_lbl.setText("0 fps · crc 0")
            return
        count = link.frames_received
        fps = max(0, count - self._rate_prev) * 2  # 500 ms tick
        self._rate_prev = count
        self.stats_lbl.setText(f"{fps} fps · crc {link.parser.crc_errors}")

        age = time.monotonic() - link.last_frame_time if link.last_frame_time else 1e9
        if age < 1.0:
            self._pulse = not self._pulse
            self.dot.set_color(theme.OK if self._pulse else "#2A9A6A")
            self.link_lbl.setText("LINK UP")
            self.link_lbl.setStyleSheet(f"color: {theme.OK};")
        elif age < 5.0:
            self.dot.set_color(theme.WARN)
            self.link_lbl.setText("STALE")
            self.link_lbl.setStyleSheet(f"color: {theme.WARN};")
        else:
            self.dot.set_color(theme.DANGER)
            self.link_lbl.setText("NO DATA")
            self.link_lbl.setStyleSheet(f"color: {theme.DANGER};")
