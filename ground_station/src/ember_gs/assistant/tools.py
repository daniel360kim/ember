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
