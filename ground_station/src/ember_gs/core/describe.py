"""Frames in words, for the list on the Link page."""

from __future__ import annotations

from ember_proto import messages as m

from .board import PHASES
from .selftests import title_of

_SERVOS = ("parachute", "J6", "J7")
_FLAGS = ((m.FLAG_ARMED, "armed"), (m.FLAG_DEPLOYED, "released"), (m.FLAG_TVC_ACTIVE, "steering"), (m.FLAG_SENSOR_ERR, "sensor error"), (m.FLAG_SD_OK, "SD card"))


def name_of(kind: int) -> str:
    try:
        return m.MsgType(kind).name
    except ValueError:
        return f"0x{kind:02X}"


def describe(kind: int, payload: bytes) -> str:
    msg = m.try_decode(kind, payload)
    match msg:
        case None:
            return "Not understood"
        case m.TelemFast():
            phase = PHASES[msg.state] if msg.state < 8 else msg.state
            return f"{phase}, {msg.alt_dm / 10:.1f} m, nozzle {msg.gimbal_x / 100:.2f}° {msg.gimbal_y / 100:.2f}°, gyro {' '.join(f'{v * m.GYRO_LSB_DPS:.1f}' for v in msg.gyro)} deg/s, {_flags(msg.flags)}, t {msg.t_ms} ms"
        case m.TelemImu():
            return f"{' '.join(f'{v:.3f}' for v in msg.accel_g)} g, t {msg.t_ms} ms"
        case m.TelemStatus():
            return (f"battery {msg.vbatt_mV / 1000:.2f} V, rails {msg.v6_mV / 1000:.2f} {msg.v5_mV / 1000:.2f} {msg.v3_mV / 1000:.2f} V, {msg.temp_cC / 100:.1f} °C, "
                    f"climb {msg.vz_cms / 100:.1f} m/s, loop {msg.loop_us_max} us, log {('idle', 'on', 'no card')[min(msg.log_state, 2)]}, {_flags(msg.flags)}")
        case m.TelemServo():
            return ", ".join(f"{name} {angle / 100:.2f}°{' held' if msg.held >> k & 1 else ''}" for k, (name, angle) in enumerate(zip(_SERVOS, msg.angle_cdeg)))
        case m.Ack():
            try:
                status = m.AckStatus(msg.status).name
            except ValueError:
                status = str(msg.status)
            return f"{name_of(msg.cmd).removeprefix('CMD_')}: {status}"
        case m.TestResult():
            verdict = m.TestVerdict(msg.verdict).name if msg.verdict < 4 else msg.verdict
            return f"{title_of(msg.test_id)}: {verdict} {msg.detail}"
        case m.CmdTestRun():
            return title_of(msg.test_id)
        case m.CmdGimbalJog():
            return f"nozzle to {msg.x_cdeg / 100:.2f}° {msg.y_cdeg / 100:.2f}°"
        case m.CmdServoRaw():
            return f"{_servo(msg.servo)} to {msg.angle_cdeg / 100:.2f}°"
        case m.CmdServoTest():
            return f"{_servo(msg.servo)}: {'servo' if msg.servo == m.SERVO_DEPLOY else 'nozzle'} to {msg.angle_cdeg / 100:.2f}°"
        case m.CmdCalGet():
            return _servo(msg.servo)
        case m.CmdCalSet() | m.CalData():
            limits = f"limits {msg.low_cdeg / 100:g}° to {msg.high_cdeg / 100:g}°{_stored(msg)}"
            if msg.servo == m.SERVO_DEPLOY:
                return f"parachute: stowed {msg.a:g}°, released {msg.b:g}°, {limits}"
            return f"{_servo(msg.servo)}: center {msg.a:g}°, ratio {msg.b:g}, direction {msg.c:+g}, {limits}"
        case m.CmdMountSet() | m.MountData():
            kind = "polar" if msg.kind == m.MOUNT_POLAR else "X/Y"
            return f"{kind}, limit {msg.limit_deg:g}°, turns {msg.turn_dps:g}°/s{_stored(msg)}"
        case m.CmdPidGet():
            return "XY"[msg.axis] if msg.axis < 2 else str(msg.axis)
        case m.CmdPidSet() | m.PidGains():
            return f"{'XY'[msg.axis] if msg.axis < 2 else msg.axis}: kp {msg.kp:g}, ki {msg.ki:g}, kd {msg.kd:g}"
        case m.CmdTelemRate():
            return f"{msg.hz} times a second over the radio"
        case m.LogInfo():
            return f"log {msg.index}: {msg.name}, {msg.size_bytes} bytes"
        case m.LogChunk():
            return f"log {msg.index}, piece {msg.seq}, {len(msg.data)} bytes"
        case m.CmdArm() | m.CmdDeployTest():
            return "with its magic number"
    return ", ".join(f"{field} {value:g}" if isinstance(value, float) else f"{field} {value}" for field, value in vars(msg).items()) or "–"


def _flags(flags: int) -> str:
    return ", ".join(name for bit, name in _FLAGS if flags & bit) or "no flags"


def _servo(number: int) -> str:
    return _SERVOS[number] if number < len(_SERVOS) else f"servo {number}"


def _stored(msg: object) -> str:
    """The board says whether it keeps the numbers; what is sent to it does not."""
    return "" if not hasattr(msg, "flags") else ", stored" if msg.flags & m.STORED else ", not stored"
