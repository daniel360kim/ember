"""Ground tools: servo test, gimbal jog, altitude zero, telemetry recording."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m
from ember_gs.core.recorder import Recorder, default_recording_path

from . import theme
from .gimbal_scope import GimbalScope
from .widgets import Chip, hairline, section_label


class ToolsPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._armed = False
        self.recorder = Recorder()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        # --- Servo test ---
        layout.addWidget(section_label("Servo test · disarmed only"))
        sg = QGridLayout()
        sg.setHorizontalSpacing(8)
        sg.setVerticalSpacing(6)
        self.servo_sel = QComboBox()
        self.servo_sel.addItems(["0 · deploy", "1 · gimbal X", "2 · gimbal Y"])
        self.servo_sel.currentIndexChanged.connect(self._servo_sel_changed)
        sg.addWidget(self.servo_sel, 0, 0)
        self.servo_angle_lbl = QLabel("90.00°")
        self.servo_angle_lbl.setFont(theme.mono_font(px=12))
        self.servo_angle_lbl.setStyleSheet(f"color: {theme.TEXT_DIM};")
        self.servo_angle_lbl.setAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
        sg.addWidget(self.servo_angle_lbl, 0, 1)
        self.servo_slider = QSlider(Qt.Orientation.Horizontal)
        # deploy: raw servo degrees 0-180 (sent as centidegrees);
        # gimbal: deflection clamped +/-5 deg by firmware.
        self.servo_slider.setRange(0, 18000)
        self.servo_slider.setValue(9000)
        self.servo_slider.valueChanged.connect(
            lambda v: self.servo_angle_lbl.setText(f"{v / 100:.2f}°"))
        sg.addWidget(self.servo_slider, 1, 0)
        self.servo_send = QPushButton("Send")
        self.servo_send.clicked.connect(self._servo_test)
        sg.addWidget(self.servo_send, 1, 1)
        sg.setColumnStretch(0, 1)
        layout.addLayout(sg)

        layout.addWidget(hairline())

        # --- Gimbal jog ---
        layout.addWidget(section_label("Gimbal jog · disarmed only"))
        # Scope input: click/drag jogs live, release inside the deadzone (or
        # double-click) re-centers. Sliders below remain the fine control.
        self.scope = GimbalScope(interactive=True)
        self.scope.setFixedHeight(190)
        self.scope.jog.connect(self._scope_jog_live)
        self.scope.jog_final.connect(self._scope_jog)
        layout.addWidget(self.scope)
        jg = QGridLayout()
        jg.setHorizontalSpacing(8)
        jg.setVerticalSpacing(6)
        self.jog_x = QSlider(Qt.Orientation.Horizontal)
        self.jog_y = QSlider(Qt.Orientation.Horizontal)
        for i, (name, slider) in enumerate((("X", self.jog_x), ("Y", self.jog_y))):
            slider.setRange(-500, 500)  # firmware clamps gimbal to +/-5 deg
            slider.setValue(0)
            slider.sliderReleased.connect(self._jog)
            lbl = QLabel(name)
            lbl.setFont(theme.mono_font(px=11, weight=500))
            lbl.setStyleSheet(f"color: {theme.SERIES[i]};")
            jg.addWidget(lbl, i, 0)
            jg.addWidget(slider, i, 1)
        self.center_btn = QPushButton("Center")
        self.center_btn.clicked.connect(self._center)
        jg.addWidget(self.center_btn, 0, 2, 2, 1)
        self.jog_lbl = QLabel("x +0.00° · y +0.00°")
        self.jog_lbl.setFont(theme.mono_font(px=11))
        self.jog_lbl.setStyleSheet(f"color: {theme.TEXT_DIM};")
        jg.addWidget(self.jog_lbl, 2, 1)
        jg.setColumnStretch(1, 1)
        layout.addLayout(jg)

        layout.addWidget(hairline())

        # --- Altitude ---
        layout.addWidget(section_label("Altitude"))
        self.alt_zero_btn = QPushButton("Zero Altitude")
        self.alt_zero_btn.clicked.connect(self._alt_zero)
        layout.addWidget(self.alt_zero_btn)

        layout.addWidget(hairline())

        # --- Recording ---
        layout.addWidget(section_label("Recording"))
        rec_row = QHBoxLayout()
        rec_row.setSpacing(8)
        self.record_btn = QPushButton("Record telemetry")
        self.record_btn.setCheckable(True)
        self.record_btn.toggled.connect(self._toggle_record)
        rec_row.addWidget(self.record_btn)
        self.record_chip = Chip("● REC")
        self.record_chip.set_colors("#2C0B0B", theme.DANGER)
        self.record_chip.hide()
        rec_row.addWidget(self.record_chip)
        rec_row.addStretch(1)
        layout.addLayout(rec_row)
        self.record_lbl = QLabel("")
        self.record_lbl.setFont(theme.mono_font(px=11))
        self.record_lbl.setStyleSheet(f"color: {theme.TEXT_DIM};")
        self.record_lbl.setWordWrap(True)
        layout.addWidget(self.record_lbl)
        layout.addStretch(1)

        win.bus.telem_fast.connect(self._on_fast)
        win.connection_listeners.append(self._wire)
        self._wire()

    # ------------------------------------------------------------------

    def _wire(self) -> None:
        link = self._win.link
        if link is not None:
            link.frame_received.connect(self.recorder.on_frame)
        self._update_enables()

    def _on_fast(self, t: m.TelemFast) -> None:
        self.scope.set_actual(t.gimbal_x / 100.0, t.gimbal_y / 100.0)
        # Ground-test commands are only accepted while IDLE (disarmed).
        armed = bool(t.flags & m.FLAG_ARMED) or t.state != int(m.FlightState.IDLE)
        if armed != self._armed:
            self._armed = armed
            self._update_enables()

    def _update_enables(self) -> None:
        connected = self._win.commander is not None
        ground_ok = connected and not self._armed
        self.servo_send.setEnabled(ground_ok)
        self.scope.set_input_enabled(ground_ok)
        self.jog_x.setEnabled(ground_ok)
        self.jog_y.setEnabled(ground_ok)
        self.center_btn.setEnabled(ground_ok)
        self.alt_zero_btn.setEnabled(connected)
        self.record_btn.setEnabled(connected or self.recorder.active)

    def _servo_sel_changed(self, idx: int) -> None:
        if idx == 0:  # deploy: raw 0-180 deg
            self.servo_slider.setRange(0, 18000)
            self.servo_slider.setValue(9000)
        else:  # gimbal deflection: firmware clamps to +/-500 cdeg
            self.servo_slider.setRange(-500, 500)
            self.servo_slider.setValue(0)

    def _servo_test(self) -> None:
        cmdr = self._win.commander
        if cmdr is None or self._armed:
            return
        cmdr.servo_test(self.servo_sel.currentIndex(), self.servo_slider.value())

    def _scope_jog_live(self, x_deg: float, y_deg: float) -> None:
        """High-rate drag updates: fire-and-forget, no ack tracking, so a
        fast drag can't queue retries behind stale pending commands."""
        self.jog_x.setValue(int(round(x_deg * 100)))
        self.jog_y.setValue(int(round(y_deg * 100)))
        cmdr = self._win.commander
        if cmdr is None or self._armed:
            return
        x, y = self.jog_x.value(), self.jog_y.value()
        self.jog_lbl.setText(f"x {x / 100:+.2f}° · y {y / 100:+.2f}°")
        from ember_proto import messages as m
        cmdr.send_untracked(m.CmdGimbalJog(x_cdeg=x, y_cdeg=y))

    def _scope_jog(self, x_deg: float, y_deg: float) -> None:
        self.jog_x.setValue(int(round(x_deg * 100)))
        self.jog_y.setValue(int(round(y_deg * 100)))
        self._jog()

    def _center(self) -> None:
        self.jog_x.setValue(0)
        self.jog_y.setValue(0)
        self._jog()

    def _jog(self) -> None:
        cmdr = self._win.commander
        if cmdr is None or self._armed:
            return
        x, y = self.jog_x.value(), self.jog_y.value()
        self.jog_lbl.setText(f"x {x / 100:+.2f}° · y {y / 100:+.2f}°")
        cmdr.gimbal_jog(x, y)

    def _alt_zero(self) -> None:
        cmdr = self._win.commander
        if cmdr is not None:
            cmdr.alt_zero()

    def _toggle_record(self, on: bool) -> None:
        if on:
            suggested = str(default_recording_path())
            path, _ = QFileDialog.getSaveFileName(
                self, "Record telemetry", suggested, "Ember recordings (*.embr)")
            if not path:
                self.record_btn.setChecked(False)
                return
            self.recorder.start(path)
            self.record_btn.setText("Stop recording")
            self.record_chip.show()
            self.record_lbl.setText(path)
        else:
            self.recorder.stop()
            self.record_btn.setText("Record telemetry")
            self.record_chip.hide()
            n = self.recorder.frames_written
            self.record_lbl.setText(f"stopped · {n} frames")
