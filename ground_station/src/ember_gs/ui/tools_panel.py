"""Ground tools: servo test, gimbal jog, altitude zero, telemetry recording."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m
from ember_gs.core.recorder import Recorder, default_recording_path


class ToolsPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._armed = False
        self.recorder = Recorder()

        layout = QVBoxLayout(self)

        # --- Servo test ---
        servo_box = QGroupBox("Servo test (disarmed only)")
        sg = QGridLayout(servo_box)
        self.servo_sel = QComboBox()
        self.servo_sel.addItems(["0: deploy", "1: gimbal X", "2: gimbal Y"])
        self.servo_sel.currentIndexChanged.connect(self._servo_sel_changed)
        sg.addWidget(QLabel("Servo:"), 0, 0)
        sg.addWidget(self.servo_sel, 0, 1)
        self.servo_slider = QSlider(Qt.Orientation.Horizontal)
        # deploy: raw servo degrees 0-180 (sent as centidegrees);
        # gimbal: deflection clamped +/-5 deg by firmware.
        self.servo_slider.setRange(0, 18000)
        self.servo_slider.setValue(9000)
        self.servo_angle_lbl = QLabel("90.00 deg")
        self.servo_slider.valueChanged.connect(
            lambda v: self.servo_angle_lbl.setText(f"{v / 100:.2f} deg"))
        sg.addWidget(self.servo_slider, 1, 0, 1, 2)
        sg.addWidget(self.servo_angle_lbl, 2, 0)
        self.servo_send = QPushButton("Send")
        self.servo_send.clicked.connect(self._servo_test)
        sg.addWidget(self.servo_send, 2, 1)
        layout.addWidget(servo_box)

        # --- Gimbal jog ---
        jog_box = QGroupBox("Gimbal jog (disarmed only)")
        jg = QGridLayout(jog_box)
        self.jog_x = QSlider(Qt.Orientation.Horizontal)
        self.jog_y = QSlider(Qt.Orientation.Horizontal)
        for i, (name, slider) in enumerate((("X", self.jog_x), ("Y", self.jog_y))):
            slider.setRange(-500, 500)  # firmware clamps gimbal to +/-5 deg
            slider.setValue(0)
            slider.sliderReleased.connect(self._jog)
            jg.addWidget(QLabel(name), i, 0)
            jg.addWidget(slider, i, 1)
        self.jog_lbl = QLabel("x 0.00, y 0.00 deg")
        jg.addWidget(self.jog_lbl, 2, 1)
        layout.addWidget(jog_box)

        # --- Misc ---
        misc = QGridLayout()
        self.alt_zero_btn = QPushButton("Zero Altitude")
        self.alt_zero_btn.clicked.connect(self._alt_zero)
        misc.addWidget(self.alt_zero_btn, 0, 0)

        self.record_btn = QPushButton("Record telemetry")
        self.record_btn.setCheckable(True)
        self.record_btn.toggled.connect(self._toggle_record)
        misc.addWidget(self.record_btn, 0, 1)
        self.record_lbl = QLabel("")
        misc.addWidget(self.record_lbl, 1, 0, 1, 2)
        layout.addLayout(misc)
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
        # Ground-test commands are only accepted while IDLE (disarmed).
        armed = bool(t.flags & m.FLAG_ARMED) or t.state != int(m.FlightState.IDLE)
        if armed != self._armed:
            self._armed = armed
            self._update_enables()

    def _update_enables(self) -> None:
        connected = self._win.commander is not None
        ground_ok = connected and not self._armed
        self.servo_send.setEnabled(ground_ok)
        self.jog_x.setEnabled(ground_ok)
        self.jog_y.setEnabled(ground_ok)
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

    def _jog(self) -> None:
        cmdr = self._win.commander
        if cmdr is None or self._armed:
            return
        x, y = self.jog_x.value(), self.jog_y.value()
        self.jog_lbl.setText(f"x {x / 100:.2f}, y {y / 100:.2f} deg")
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
            self.record_lbl.setText(f"recording to {path}")
        else:
            self.recorder.stop()
            self.record_btn.setText("Record telemetry")
            n = self.recorder.frames_written
            self.record_lbl.setText(f"stopped ({n} frames)")
