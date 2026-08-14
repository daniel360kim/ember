"""Connection toolbar: mode selector, port picker, connect/disconnect."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QToolBar,
)

from ember_gs.core.transport import SerialTransport, TransportError, list_serial_ports

BAUD_RATES = ["9600", "57600", "115200", "230400", "460800", "921600"]


class ConnectBar(QToolBar):
    def __init__(self, win) -> None:
        super().__init__("Connection", win)
        self.setObjectName("connect_bar")
        self._win = win

        self.mode = QComboBox()
        self.mode.addItems(["Serial", "Simulator", "Replay"])
        self.mode.currentTextChanged.connect(self._mode_changed)
        self.addWidget(QLabel(" Mode: "))
        self.addWidget(self.mode)

        self.port = QComboBox()
        self.port.setMinimumWidth(220)
        self.addWidget(QLabel(" Port: "))
        self.addWidget(self.port)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh_ports)
        self.addWidget(self.refresh_btn)

        self.baud = QComboBox()
        self.baud.addItems(BAUD_RATES)
        self.baud.setCurrentText("115200")
        self.addWidget(QLabel(" Baud: "))
        self.addWidget(self.baud)

        self.connect_btn = QPushButton("Connect")
        self.connect_btn.clicked.connect(self._toggle)
        self.addWidget(self.connect_btn)

        self.indicator = QLabel("  ● offline")
        self.indicator.setStyleSheet("color: gray;")
        self.addWidget(self.indicator)

        self._connected = False
        self.refresh_ports()

        # Poll link state for the indicator.
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._update_indicator)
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

    def _mode_changed(self, mode: str) -> None:
        serial_mode = mode == "Serial"
        self.port.setEnabled(serial_mode)
        self.refresh_btn.setEnabled(serial_mode)
        self.baud.setEnabled(serial_mode)

    def _toggle(self) -> None:
        if self._connected:
            self._win.disconnect_transport()
            self._set_connected(False)
            return
        mode = self.mode.currentText()
        try:
            if mode == "Serial":
                device = self.port.currentData()
                if not device:
                    QMessageBox.warning(self, "Connect", "No serial port selected.")
                    return
                baud = int(self.baud.currentText())

                def factory(device=device, baud=baud):
                    return SerialTransport(device, baudrate=baud)

                self._win.connect_transport(factory(), factory=factory)
            elif mode == "Simulator":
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
        self.mode.setEnabled(not connected)
        self._update_indicator()

    def _update_indicator(self) -> None:
        link = self._win.link
        if not self._connected or link is None:
            self.indicator.setText("  ● offline")
            self.indicator.setStyleSheet("color: gray;")
            return
        import time

        age = time.monotonic() - link.last_frame_time if link.last_frame_time else 1e9
        if age < 2.0:
            self.indicator.setText("  ● link up")
            self.indicator.setStyleSheet("color: green;")
        else:
            self.indicator.setText("  ● no data")
            self.indicator.setStyleSheet("color: orange;")
