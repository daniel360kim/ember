"""Tool definitions + executor for the embedded assistant.

The agent loop runs on a worker thread; every *command* is marshaled onto the
Qt main thread through MainThreadBridge (queued signal + Event) because
Commander and the confirm dialogs are main-thread objects. Reads come straight
from AssistantContext, which is lock-protected.

Safety: ARM and DEPLOY_TEST tools do not fire the command themselves — they
open the same typed-confirmation dialog the human uses. The operator types
ARM/DEPLOY (or cancels); the tool reports what happened. The agent has no path
around that gate.
"""

from __future__ import annotations

import threading
import time

from PySide6.QtCore import QObject, Signal, Slot

from ember_proto import messages as m

from .context import AssistantContext

ACK_STATUS = {0: "OK", 1: "BAD_MAGIC", 2: "WRONG_STATE", 3: "BAD_PARAM",
              4: "UNKNOWN_CMD", 5: "BUSY", 6: "NOT_SUPPORTED"}
VERDICT = {0: "PASS", 1: "FAIL", 2: "SKIP", 3: "RUNNING"}
SAFE_TEST_NAMES = {0: "baro read", 1: "imu read", 2: "sd card", 3: "radio init",
                   4: "rails", 5: "baro interrupt", 6: "imu interrupt", 7: "sd bench"}


def summarize_samples(values: list[float]) -> tuple[float, float, float]:
    """(min, max, mean) of watch_telemetry samples. Raises on empty input."""
    if not values:
        raise ValueError("no samples collected")
    return min(values), max(values), sum(values) / len(values)


def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props,
            "required": required, "additionalProperties": False}


TOOLS: list[dict] = [
    {"name": "get_telemetry", "strict": True,
     "description": "Read the current vehicle telemetry snapshot: flight state, flags, "
                    "altitude, attitude quaternion and tilt, gyro, gimbal deflection, "
                    "accelerometer, rail voltages, temperature, loop health. Call this "
                    "whenever the user asks about the vehicle's current state, or before "
                    "deciding whether a command is appropriate.",
     "input_schema": _obj({}, [])},
    {"name": "get_link_status", "strict": True,
     "description": "Read the telemetry link health: connection, frames received, time "
                    "since last frame, CRC/version/length error counters.",
     "input_schema": _obj({}, [])},
    {"name": "ping", "strict": True,
     "description": "Send a PING to the flight computer and report the round-trip result. "
                    "Use to check the command path is alive.",
     "input_schema": _obj({}, [])},
    {"name": "run_self_test", "strict": True,
     "description": "Run one firmware built-in self test and wait for its verdict. Test ids: "
                    "0 baro read, 1 imu read, 2 sd card, 3 radio init, 4 rails, "
                    "5 baro interrupt, 6 imu interrupt, 7 sd bench, 8 gimbal sweep (moves "
                    "hardware, ~4s), 9 buzzer, 10 led cycle. Actuator tests (8-10) are "
                    "refused by the firmware unless the vehicle is IDLE. Only one test can "
                    "run at a time.",
     "input_schema": _obj({"test_id": {"type": "integer", "enum": list(range(11))}},
                          ["test_id"])},
    {"name": "gimbal_jog", "strict": True,
     "description": "Command a TVC gimbal deflection (ground test; firmware refuses unless "
                    "IDLE/disarmed). Deflections in degrees, clamped to +/-5 by the "
                    "firmware. Use (0, 0) to center.",
     "input_schema": _obj({"x_deg": {"type": "number"}, "y_deg": {"type": "number"}},
                          ["x_deg", "y_deg"])},
    {"name": "servo_test", "strict": True,
     "description": "Move one servo for a ground test (IDLE only). servo 0 = deploy servo, "
                    "angle in raw servo degrees 0-180; servo 1/2 = gimbal X/Y, angle is "
                    "gimbal deflection in degrees (+/-5). Moving the deploy servo can "
                    "release the parachute mechanism - warn the user first.",
     "input_schema": _obj({"servo": {"type": "integer", "enum": [0, 1, 2]},
                           "angle_deg": {"type": "number"}}, ["servo", "angle_deg"])},
    {"name": "set_pid_gains", "strict": True,
     "description": "Set the TVC attitude PID gains for one axis (0 = gimbal X, 1 = gimbal "
                    "Y) and verify via readback.",
     "input_schema": _obj({"axis": {"type": "integer", "enum": [0, 1]},
                           "kp": {"type": "number"}, "ki": {"type": "number"},
                           "kd": {"type": "number"}}, ["axis", "kp", "ki", "kd"])},
    {"name": "get_pid_gains", "strict": True,
     "description": "Read the current TVC PID gains for one axis (0 = X, 1 = Y).",
     "input_schema": _obj({"axis": {"type": "integer", "enum": [0, 1]}}, ["axis"])},
    {"name": "alt_zero", "strict": True,
     "description": "Re-zero the barometric altitude reference and refresh the gyro bias "
                    "calibration (vehicle must be still and disarmed).",
     "input_schema": _obj({}, [])},
    {"name": "set_telemetry_rate", "strict": True,
     "description": "Set the radio telemetry rate in Hz (1-50).",
     "input_schema": _obj({"hz": {"type": "integer"}}, ["hz"])},
    {"name": "list_sd_logs", "strict": True,
     "description": "Request the SD flight-log file list (USB link only) and return it.",
     "input_schema": _obj({}, [])},
    {"name": "disarm", "strict": True,
     "description": "Send DISARM. Always allowed; safe. Use immediately if the user asks "
                    "to make the vehicle safe.",
     "input_schema": _obj({}, [])},
    {"name": "request_arm", "strict": True,
     "description": "Request ARMING the vehicle. This opens the operator's typed "
                    "confirmation dialog - the human must type ARM to proceed; you cannot "
                    "arm the vehicle yourself. Arming makes the deploy servo live and "
                    "starts launch detection. Only request this when the user explicitly "
                    "asked to arm.",
     "input_schema": _obj({}, [])},
    {"name": "run_all_safe_tests", "strict": True,
     "description": "Run the sensor/storage/comms self tests (ids 0-7: baro read, imu "
                    "read, sd card, radio init, rails, baro interrupt, imu interrupt, "
                    "sd bench) sequentially and return a verdict table. No actuators "
                    "move. Use for a quick vehicle health check; takes ~15-30 s.",
     "input_schema": _obj({}, [])},
    {"name": "get_recent_errors", "strict": True,
     "description": "Report recent problems: link error counters (CRC/version/length) "
                    "plus any non-OK command acks (NACKs) seen in the last 10 minutes. "
                    "Use when the user asks 'is anything wrong?' or a command failed.",
     "input_schema": _obj({}, [])},
    {"name": "start_recording", "strict": True,
     "description": "Start recording live telemetry to a timestamped .embr file (same "
                    "as the Tools panel record button; file lands in the working "
                    "directory). Returns the file path. No-op message if already "
                    "recording.",
     "input_schema": _obj({}, [])},
    {"name": "stop_recording", "strict": True,
     "description": "Stop the telemetry recording and return the file path and frame "
                    "count. No-op message if not recording.",
     "input_schema": _obj({}, [])},
    {"name": "download_log", "strict": True,
     "description": "Download one SD flight log by index (USB link only; run "
                    "list_sd_logs first to see indices). Waits for completion and CRC "
                    "verification (can take a while for big logs), then returns summary "
                    "statistics from the decoded records: record count, duration, max "
                    "altitude, max |accel|, max gyro rate, flight states seen, CRC "
                    "status. Falls back to raw size + CRC if records don't decode.",
     "input_schema": _obj({"index": {"type": "integer"}}, ["index"])},
    {"name": "get_app_status", "strict": True,
     "description": "Read the ground-station app's own status: connection description, "
                    "armed state, telemetry recording state, which chart docks are "
                    "visible, and protocol version-error count. Use when the question "
                    "is about the app rather than the vehicle.",
     "input_schema": _obj({}, [])},
    {"name": "set_chart_visibility", "strict": True,
     "description": "Show or hide one of the dockable chart cards in the main window. "
                    "Charts: alt (altitude), att (attitude), gyro, accel, gimbal, "
                    "rails (voltages), orient (3D orientation), scope (gimbal scope).",
     "input_schema": _obj({"chart": {"type": "string",
                                     "enum": ["alt", "att", "gyro", "accel", "gimbal",
                                              "rails", "orient", "scope"]},
                           "visible": {"type": "boolean"}}, ["chart", "visible"])},
    {"name": "watch_telemetry", "strict": True,
     "description": "Sample one telemetry field at ~2 Hz for N seconds (1-30) and "
                    "return min/max/mean plus first/last values. Fields: alt (m AGL), "
                    "tilt (deg from vertical), gyro_mag (dps), accel_mag (g), vbatt "
                    "(V). Use to answer drift/stability questions ('is the baro "
                    "drifting?', 'is it holding still?').",
     "input_schema": _obj({"field": {"type": "string",
                                     "enum": ["alt", "tilt", "gyro_mag",
                                              "accel_mag", "vbatt"]},
                           "seconds": {"type": "integer"}}, ["field", "seconds"])},
    {"name": "request_deploy_test", "strict": True,
     "description": "Request a parachute deploy-servo test cycle (release, auto-restow "
                    "after 3 s). Opens the operator's typed confirmation dialog - the "
                    "human must type DEPLOY. Firmware refuses unless IDLE. Only request "
                    "when the user explicitly asked.",
     "input_schema": _obj({}, [])},
]


class MainThreadBridge(QObject):
    """Runs callables on the Qt main thread from the worker thread."""

    _run = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._run.connect(self._execute)  # queued: bridge lives on main thread

    @Slot(object)
    def _execute(self, job) -> None:
        fn, box, event = job
        try:
            box["result"] = fn()
        except Exception as e:  # surfaced as a tool error, never crashes the UI
            box["error"] = str(e)
        event.set()

    def call(self, fn, timeout: float = 90.0):
        box: dict = {}
        event = threading.Event()
        self._run.emit((fn, box, event))
        if not event.wait(timeout):
            raise TimeoutError("main thread did not respond (UI busy?)")
        if "error" in box:
            raise RuntimeError(box["error"])
        return box.get("result")


class ToolExecutor:
    """Executes tool calls; constructed on the main thread, called from worker."""

    def __init__(self, win, context: AssistantContext, bridge: MainThreadBridge) -> None:
        self._win = win
        self._ctx = context
        self._bridge = bridge

    # -- helpers -------------------------------------------------------------

    def _commander(self):
        cmd = self._win.commander
        if cmd is None:
            raise RuntimeError("not connected - connect to the vehicle first")
        return cmd

    def _send_and_wait_ack(self, send_fn, cmd_type: int, timeout: float = 2.5) -> str:
        t0 = time.monotonic()
        self._bridge.call(send_fn)
        deadline = t0 + timeout
        while time.monotonic() < deadline:
            for a in self._ctx.recent_acks(since=t0):
                if a.cmd == cmd_type:
                    status = ACK_STATUS.get(a.status, str(a.status))
                    rtt = (a.t - t0) * 1000.0
                    return f"ack: {status} (rtt {rtt:.0f} ms)"
            time.sleep(0.02)
        return "no ack received within timeout (link down, or command lost)"

    # -- dispatch -------------------------------------------------------------

    def execute(self, name: str, inp: dict) -> str:
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return f"error: unknown tool {name}"
        return fn(**inp)

    # -- read tools ------------------------------------------------------------

    def _t_get_telemetry(self) -> str:
        return self._ctx.telemetry_text()

    def _t_get_link_status(self) -> str:
        return self._ctx.link_text()

    # -- command tools -----------------------------------------------------------

    def _t_ping(self) -> str:
        c = self._commander()
        return self._send_and_wait_ack(c.ping, int(m.MsgType.CMD_PING))

    def _t_disarm(self) -> str:
        c = self._commander()
        return self._send_and_wait_ack(c.disarm, int(m.MsgType.CMD_DISARM))

    def _t_alt_zero(self) -> str:
        c = self._commander()
        return self._send_and_wait_ack(c.alt_zero, int(m.MsgType.CMD_ALT_ZERO))

    def _t_set_telemetry_rate(self, hz: int) -> str:
        if not 1 <= hz <= 50:
            return "error: hz must be 1-50"
        c = self._commander()
        return self._send_and_wait_ack(lambda: c.telem_rate(hz), int(m.MsgType.CMD_TELEM_RATE))

    def _t_gimbal_jog(self, x_deg: float, y_deg: float) -> str:
        c = self._commander()
        x, y = int(round(x_deg * 100)), int(round(y_deg * 100))
        x = max(-500, min(500, x))
        y = max(-500, min(500, y))
        return self._send_and_wait_ack(lambda: c.gimbal_jog(x, y),
                                       int(m.MsgType.CMD_GIMBAL_JOG))

    def _t_servo_test(self, servo: int, angle_deg: float) -> str:
        c = self._commander()
        cdeg = int(round(angle_deg * 100))
        return self._send_and_wait_ack(lambda: c.servo_test(servo, cdeg),
                                       int(m.MsgType.CMD_SERVO_TEST))

    def _t_set_pid_gains(self, axis: int, kp: float, ki: float, kd: float) -> str:
        c = self._commander()
        r = self._send_and_wait_ack(lambda: c.pid_set(axis, kp, ki, kd),
                                    int(m.MsgType.CMD_PID_SET))
        readback = self._t_get_pid_gains(axis)
        return f"set {r}; {readback}"

    def _t_get_pid_gains(self, axis: int) -> str:
        c = self._commander()
        result: dict = {}
        got = threading.Event()

        def on_gains(g):
            if g.axis == axis:
                result["g"] = g
                got.set()

        self._bridge.call(lambda: self._win.bus.pid_gains.connect(on_gains))
        try:
            self._bridge.call(lambda: c.pid_get(axis))
            if got.wait(2.5) and "g" in result:
                g = result["g"]
                return f"axis {axis}: kp={g.kp:.4f} ki={g.ki:.4f} kd={g.kd:.4f}"
            return "no PID_GAINS reply within timeout"
        finally:
            self._bridge.call(lambda: self._win.bus.pid_gains.disconnect(on_gains))

    def _t_run_self_test(self, test_id: int) -> str:
        c = self._commander()
        t0 = time.monotonic()
        ack = self._send_and_wait_ack(lambda: c.test_run(test_id),
                                      int(m.MsgType.CMD_TEST_RUN))
        if "OK" not in ack:
            return f"test not started - {ack}"
        deadline = t0 + 12.0  # gimbal sweep takes ~4 s; leave margin
        while time.monotonic() < deadline:
            finals = [t for t in self._ctx.recent_tests(since=t0)
                      if t.test_id == test_id and t.verdict != 3]
            if finals:
                t = finals[-1]
                return f"test {test_id}: {VERDICT.get(t.verdict, t.verdict)} - {t.detail}"
            time.sleep(0.05)
        return f"test {test_id} started but no final verdict within 12 s"

    def _t_list_sd_logs(self) -> str:
        c = self._commander()
        ack = self._send_and_wait_ack(c.log_list, int(m.MsgType.CMD_LOG_LIST), timeout=3.0)
        time.sleep(0.3)  # let LOG_INFO frames land
        return f"{ack}\n{self._ctx.log_files_text()}"

    def _t_run_all_safe_tests(self) -> str:
        lines = ["Safe test sweep (ids 0-7, no actuators):"]
        passed = failed = 0
        for tid in sorted(SAFE_TEST_NAMES):
            res = self._t_run_self_test(tid)
            if ": PASS" in res:
                passed += 1
            elif ": SKIP" not in res:
                failed += 1
            lines.append(f"  [{tid}] {SAFE_TEST_NAMES[tid]:<14} {res}")
        lines.append(f"verdict: {passed} passed, {failed} failed/no-verdict, "
                     f"{len(SAFE_TEST_NAMES) - passed - failed} skipped")
        return "\n".join(lines)

    def _t_get_recent_errors(self) -> str:
        lines = [f"link: {self._ctx.link_text()}"]
        bad = [a for a in self._ctx.recent_acks(since=time.monotonic() - 600)
               if a.status != 0]
        if bad:
            lines.append("non-OK acks in the last 10 min:")
            now = time.monotonic()
            for a in bad[-15:]:
                lines.append(f"  {now - a.t:5.0f}s ago  cmd 0x{a.cmd:02X} -> "
                             f"{ACK_STATUS.get(a.status, a.status)}")
        else:
            lines.append("no NACKs in the last 10 minutes")
        return "\n".join(lines)

    def _t_start_recording(self) -> str:
        from ember_gs.core.recorder import default_recording_path

        def job():
            panel = self._win.tools_panel
            rec = panel.recorder
            if rec.active:
                return f"already recording to {rec.path}"
            path = default_recording_path().resolve()
            rec.start(path)
            panel.record_btn.blockSignals(True)
            panel.record_btn.setChecked(True)
            panel.record_btn.blockSignals(False)
            panel.record_btn.setText("Stop recording")
            panel.record_chip.show()
            panel.record_lbl.setText(str(path))
            connected = self._win.link is not None
            note = "" if connected else " (note: not connected — no frames will land)"
            return f"recording started: {path}{note}"

        return self._bridge.call(job)

    def _t_stop_recording(self) -> str:
        def job():
            panel = self._win.tools_panel
            rec = panel.recorder
            if not rec.active:
                return "not recording"
            path, frames = rec.path, rec.frames_written
            rec.stop()
            panel.record_btn.blockSignals(True)
            panel.record_btn.setChecked(False)
            panel.record_btn.blockSignals(False)
            panel.record_btn.setText("Record telemetry")
            panel.record_chip.hide()
            panel.record_lbl.setText(f"stopped · {frames} frames")
            return f"recording stopped: {path} ({frames} frames)"

        return self._bridge.call(job)

    def _t_download_log(self, index: int) -> str:
        from ember_gs.core.log_store import RAW_GYRO_LSB_DPS, LogStore

        c = self._commander()
        store = LogStore()
        info = self._ctx.log_info_for(index)
        if info is not None:
            store.on_log_info(info)
        dl = store.start_download(index)
        done = threading.Event()

        def on_chunk(chunk):
            store.on_log_chunk(chunk)

        def on_end(end):
            store.on_log_end(end)
            if end.index == index:
                done.set()

        self._bridge.call(lambda: (self._win.bus.log_chunk.connect(on_chunk),
                                   self._win.bus.log_end.connect(on_end)))
        try:
            self._bridge.call(lambda: c.log_read(index))
            if not done.wait(180.0):
                got = dl.bytes_received
                return (f"log {index}: no LOG_END within 180 s "
                        f"({got} bytes received) — USB link only, and large logs "
                        "can be slow; check list_sd_logs output")
        finally:
            self._bridge.call(lambda: (self._win.bus.log_chunk.disconnect(on_chunk),
                                       self._win.bus.log_end.disconnect(on_end)))

        if dl.gaps:
            return (f"log {index}: download INCOMPLETE — missing chunks "
                    f"{dl.gaps[:10]} ({dl.bytes_received} bytes received)")
        data = dl.assemble()
        crc = "OK" if dl.crc_ok else "MISMATCH"
        try:
            recs = dl.decode()
        except Exception:
            recs = None
        if recs is None or len(recs) == 0:
            return f"log {index}: {len(data)} bytes, CRC {crc}; no records decoded"

        import numpy as np
        dur = float(recs["t_us"][-1] - recs["t_us"][0]) / 1e6
        max_alt = float(recs["alt_cm"].max()) / 100.0
        accel = recs["raw_accel"].astype(np.float64) * 0.488e-3
        max_acc = float(np.sqrt((accel ** 2).sum(axis=1)).max())
        gyro = recs["raw_gyro"].astype(np.float64) * RAW_GYRO_LSB_DPS
        max_gyro = float(np.sqrt((gyro ** 2).sum(axis=1)).max())
        state_names = []
        for sid in sorted(set(int(v) for v in recs["state"])):
            state_names.append(m.FlightState(sid).name if sid < 8 else str(sid))
        return (f"log {index}: {len(data)} bytes, CRC {crc}\n"
                f"  records: {len(recs)}  duration: {dur:.1f} s\n"
                f"  max altitude: {max_alt:.1f} m  max |accel|: {max_acc:.2f} g  "
                f"max gyro: {max_gyro:.0f} dps\n"
                f"  states seen: {', '.join(state_names)}")

    def _t_get_app_status(self) -> str:
        def job():
            win = self._win
            conn = win._status_conn.text()
            recorder = win.tools_panel.recorder
            rec = (f"recording to {recorder.path} ({recorder.frames_written} frames)"
                   if recorder.active else "not recording")
            visible = [k for k, d in win.charts._docks.items() if d.isVisible()]
            hidden = [k for k in win.charts._docks if k not in visible]
            verr = win.link.parser.version_errors if win.link is not None else 0
            return conn, rec, visible, hidden, verr

        conn, rec, visible, hidden, verr = self._bridge.call(job)
        armed = self._ctx.armed()
        armed_txt = "unknown (no telemetry)" if armed is None else \
            ("ARMED" if armed else "disarmed")
        return (f"connection: {conn}\n"
                f"vehicle: {armed_txt}\n"
                f"recording: {rec}\n"
                f"charts visible: {', '.join(visible) or 'none'}"
                + (f"  hidden: {', '.join(hidden)}" if hidden else "") + "\n"
                f"protocol version errors: {verr}")

    def _t_set_chart_visibility(self, chart: str, visible: bool) -> str:
        def job():
            docks = self._win.charts._docks
            if chart not in docks:
                return f"error: unknown chart {chart!r} (have {sorted(docks)})"
            docks[chart].setVisible(visible)
            return f"chart {chart!r} is now {'visible' if visible else 'hidden'}"

        return self._bridge.call(job)

    def _t_watch_telemetry(self, field: str, seconds: int) -> str:
        if not 1 <= seconds <= 30:
            return "error: seconds must be 1-30"
        if field not in self._ctx.SAMPLE_FIELDS:
            return f"error: field must be one of {self._ctx.SAMPLE_FIELDS}"
        values: list[float] = []
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            v = self._ctx.sample(field)
            if v is not None:
                values.append(v)
            time.sleep(0.5)
        if not values:
            return f"no {field} samples — link down or telemetry missing"
        lo, hi, mean = summarize_samples(values)
        return (f"{field} over {seconds} s ({len(values)} samples @ ~2 Hz): "
                f"min={lo:.3f} max={hi:.3f} mean={mean:.3f} "
                f"first={values[0]:.3f} last={values[-1]:.3f} "
                f"drift={values[-1] - values[0]:+.3f}")

    # -- human-gated tools -------------------------------------------------------

    def _t_request_arm(self) -> str:
        confirmed = self._bridge.call(lambda: self._win.confirm_and_arm(), timeout=120.0)
        if not confirmed:
            return "operator DECLINED the arm confirmation - vehicle remains disarmed"
        t0 = time.monotonic() - 0.5
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            for a in self._ctx.recent_acks(since=t0):
                if a.cmd == int(m.MsgType.CMD_ARM):
                    return f"operator confirmed; ARM ack: {ACK_STATUS.get(a.status, a.status)}"
            time.sleep(0.02)
        return "operator confirmed and ARM was sent, but no ack yet"

    def _t_request_deploy_test(self) -> str:
        confirmed = self._bridge.call(lambda: self._win.confirm_and_deploy_test(),
                                      timeout=120.0)
        if not confirmed:
            return "operator DECLINED the deploy confirmation - no deploy commanded"
        t0 = time.monotonic() - 0.5
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            for a in self._ctx.recent_acks(since=t0):
                if a.cmd == int(m.MsgType.CMD_DEPLOY_TEST):
                    return f"operator confirmed; DEPLOY_TEST ack: {ACK_STATUS.get(a.status, a.status)}"
            time.sleep(0.02)
        return "operator confirmed and DEPLOY_TEST was sent, but no ack yet"
