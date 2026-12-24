"""AssistantContext: a thread-safe snapshot of everything the agent may read.

Lives on the main thread and subscribes to the MessageBus; the agent worker
thread reads it under a lock. This keeps all *read* tools instantaneous and
lock-based instead of marshaling every read across threads.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from PySide6.QtCore import QObject

from ember_proto import messages as m


@dataclass
class AckRecord:
    t: float
    cmd: int
    status: int


@dataclass
class TestRecord:
    t: float
    test_id: int
    verdict: int
    detail: str


@dataclass
class _State:
    fast: m.TelemFast | None = None
    status: m.TelemStatus | None = None
    imu: m.TelemImu | None = None
    fast_at: float = 0.0
    status_at: float = 0.0
    frames_received: int = 0
    acks: deque = field(default_factory=lambda: deque(maxlen=50))
    tests: deque = field(default_factory=lambda: deque(maxlen=50))
    log_infos: list = field(default_factory=list)
    connected_to: str = ""


class AssistantContext(QObject):
    """Subscribe once per connection; snapshot() is safe from any thread."""

    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._lock = threading.Lock()
        self._s = _State()
        bus = win.bus
        bus.telem_fast.connect(self._on_fast)
        bus.telem_status.connect(self._on_status)
        bus.telem_imu.connect(self._on_imu)
        bus.ack.connect(self._on_ack)
        bus.test_result.connect(self._on_test)
        bus.log_info.connect(self._on_log_info)
        win.connection_listeners.append(self._on_connection)

    # -- bus slots (main thread) ---------------------------------------------

    def _on_fast(self, t) -> None:
        with self._lock:
            self._s.fast = t
            self._s.fast_at = time.monotonic()

    def _on_status(self, s) -> None:
        with self._lock:
            self._s.status = s
            self._s.status_at = time.monotonic()

    def _on_imu(self, t) -> None:
        with self._lock:
            self._s.imu = t

    def _on_ack(self, a) -> None:
        with self._lock:
            self._s.acks.append(AckRecord(time.monotonic(), a.cmd, a.status))

    def _on_test(self, r) -> None:
        detail = r.detail.split(b"\x00")[0].decode(errors="replace") if isinstance(
            r.detail, (bytes, bytearray)) else str(r.detail).rstrip("\x00")
        with self._lock:
            self._s.tests.append(TestRecord(time.monotonic(), r.test_id, r.verdict, detail))

    def _on_log_info(self, info) -> None:
        with self._lock:
            self._s.log_infos = [x for x in self._s.log_infos if x.index != info.index]
            self._s.log_infos.append(info)

    def _on_connection(self) -> None:
        link = self._win.link
        with self._lock:
            self._s.connected_to = "" if link is None else "connected"

    # -- agent-facing reads (any thread) ---------------------------------------

    def telemetry_text(self) -> str:
        """Human/agent-readable snapshot of current vehicle state."""
        with self._lock:
            s = self._s
            if s.fast is None:
                return "No telemetry received yet (link down or vehicle off)."
            age = time.monotonic() - s.fast_at
            f = s.fast
            qx, qy, qz = (v / 32767.0 for v in f.q_xyz)
            w = math.sqrt(max(0.0, 1 - qx * qx - qy * qy - qz * qz))
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (qx * qx + qy * qy)))))
            state_name = m.FlightState(f.state).name if f.state < 8 else str(f.state)
            flags = []
            for bit, name in ((1, "ARMED"), (2, "DEPLOYED"), (4, "SD_OK"), (8, "LOW_BATT"),
                              (16, "SENSOR_ERR"), (32, "TVC_ACTIVE")):
                if f.flags & bit:
                    flags.append(name)
            lines = [
                f"telemetry age: {age:.1f}s (stale!)" if age > 1.5 else f"telemetry age: {age:.2f}s",
                f"flight state: {state_name}  flags: {' '.join(flags) or 'none'}",
                f"altitude AGL: {f.alt_dm / 10.0:.1f} m",
                f"attitude quat (w,x,y,z): ({w:.3f}, {qx:.3f}, {qy:.3f}, {qz:.3f})"
                f"  tilt from vertical: {tilt:.1f} deg",
                f"gyro (dps): x={f.gyro[0] * m.GYRO_LSB_DPS:+.1f}"
                f" y={f.gyro[1] * m.GYRO_LSB_DPS:+.1f}"
                f" z={f.gyro[2] * m.GYRO_LSB_DPS:+.1f}",
                f"gimbal (deg): x={f.gimbal_x / 100.0:+.2f} y={f.gimbal_y / 100.0:+.2f}",
                f"vehicle time: {f.t_ms} ms since boot",
            ]
            if s.imu is not None:
                ax, ay, az = (v * 0.488e-3 for v in s.imu.accel)
                mag = math.sqrt(ax * ax + ay * ay + az * az)
                lines.append(f"accel (g): x={ax:+.3f} y={ay:+.3f} z={az:+.3f}  |a|={mag:.3f}")
            if s.status is not None:
                st = s.status
                lines.append(
                    f"rails: batt={st.vbatt_mV / 1000:.2f}V 6V={st.v6_mV / 1000:.2f}V"
                    f" 5V={st.v5_mV / 1000:.2f}V 3V3={st.v3_mV / 1000:.2f}V"
                    f"  temp={st.temp_cC / 100:.1f}C vz={st.vz_cms / 100:+.2f}m/s"
                    f" maxAlt={st.alt_max_dm / 10:.1f}m loopMax={st.loop_us_max}us"
                    f" log={'logging' if st.log_state == 1 else ('idle' if st.log_state == 0 else 'error')}"
                )
            return "\n".join(lines)

    def link_text(self) -> str:
        link = self._win.link
        if link is None:
            return "Not connected to any transport."
        p = link.parser
        age = time.monotonic() - link.last_frame_time if link.last_frame_time else float("inf")
        return (f"connected; frames received: {link.frames_received}; "
                f"last frame {age:.1f}s ago; crc errors: {p.crc_errors}; "
                f"version errors: {p.version_errors}; length errors: {p.length_errors}")

    SAMPLE_FIELDS = ("alt", "tilt", "gyro_mag", "accel_mag", "vbatt")

    def sample(self, field: str) -> float | None:
        """One numeric telemetry sample for watch_telemetry (None if absent)."""
        with self._lock:
            s = self._s
            if field == "alt":
                return s.fast.alt_dm / 10.0 if s.fast else None
            if field == "tilt":
                if s.fast is None:
                    return None
                qx, qy = s.fast.q_xyz[0] / 32767.0, s.fast.q_xyz[1] / 32767.0
                return math.degrees(math.acos(
                    max(-1.0, min(1.0, 1 - 2 * (qx * qx + qy * qy)))))
            if field == "gyro_mag":
                if s.fast is None:
                    return None
                gx, gy, gz = (v * m.GYRO_LSB_DPS for v in s.fast.gyro)
                return math.sqrt(gx * gx + gy * gy + gz * gz)
            if field == "accel_mag":
                if s.imu is None:
                    return None
                ax, ay, az = (v * 0.488e-3 for v in s.imu.accel)
                return math.sqrt(ax * ax + ay * ay + az * az)
            if field == "vbatt":
                return s.status.vbatt_mV / 1000.0 if s.status else None
        return None

    def armed(self) -> bool | None:
        with self._lock:
            f = self._s.fast
        return None if f is None else bool(f.flags & 1)

    def live_line(self) -> str:
        """Compact one-line vehicle snapshot for automatic context injection."""
        link = self._win.link
        link_ok = link is not None and link.last_frame_time and \
            (time.monotonic() - link.last_frame_time) < 1.5
        with self._lock:
            f = self._s.fast
        if f is None:
            return f"link={'ok' if link_ok else 'down'} no-telemetry"
        state = m.FlightState(f.state).name if f.state < 8 else str(f.state)
        armed = "armed" if f.flags & 1 else "disarmed"
        return (f"state={state} alt={f.alt_dm / 10.0:.1f}m {armed} "
                f"link={'ok' if link_ok else 'down'}")

    def log_info_for(self, index: int):
        with self._lock:
            for info in self._s.log_infos:
                if info.index == index:
                    return info
        return None

    def recent_acks(self, since: float) -> list[AckRecord]:
        with self._lock:
            return [a for a in self._s.acks if a.t >= since]

    def recent_tests(self, since: float) -> list[TestRecord]:
        with self._lock:
            return [t for t in self._s.tests if t.t >= since]

    def log_files_text(self) -> str:
        with self._lock:
            infos = list(self._s.log_infos)
        if not infos:
            return ("No log listing cached. Send the log_list command first "
                    "(USB connection only).")
        rows = [f"  index {i.index}: {i.name.split(chr(0))[0] if isinstance(i.name, str) else i.name} "
                f"({i.size_bytes} bytes)" for i in sorted(infos, key=lambda x: x.index)]
        return "SD log files:\n" + "\n".join(rows)
