"""Toy flight model for the simulator transport. Pure Python, no Qt.

1-D vertical physics plus a plausible wobbling attitude, gimbal response and
battery sag. Drives the full flight-state machine:

    IDLE -> ARMED -> BOOST (3.4 s) -> COAST -> APOGEE -> DESCENT -> LANDED

Launch happens automatically 5 s after arming (or immediately via
``trigger_launch()`` — a sim-only hook, not a wire command).
"""

from __future__ import annotations

import math
import random
import zlib
from dataclasses import dataclass

from ember_proto import messages as m

G = 9.81
BOOST_S = 3.4
BOOST_ACCEL = 55.0  # m/s^2 net, minus gravity applied separately
AUTO_LAUNCH_S = 5.0
CHUTE_TERMINAL_V = -6.5  # m/s descending under canopy


@dataclass
class SimLogFile:
    index: int
    name: str
    data: bytes

    @property
    def crc32(self) -> int:
        return zlib.crc32(self.data) & 0xFFFFFFFF


def _make_log_data(rng: random.Random, n_records: int) -> bytes:
    """Generate valid 44-byte SD log records (see ember_gs.core.log_store)."""
    import struct

    out = bytearray()
    for seq in range(n_records):
        out += struct.pack(
            "<HHI3h3h3hfhihhhBB",
            0x4C45, seq & 0xFFFF, seq * 5000,
            *(rng.randint(-2000, 2000) for _ in range(3)),   # raw accel
            *(rng.randint(-500, 500) for _ in range(3)),     # raw gyro
            *(rng.randint(-3000, 3000) for _ in range(3)),   # q_xyz
            101_325.0 - seq * 2.0,                            # press_pa
            2200, seq * 12,                                   # temp_cC, alt_cm
            rng.randint(-300, 300), rng.randint(-300, 300),   # gimbal cmd x/y
            rng.randint(-500, 500),                           # vz_cms
            2, 0x05)                                          # state, flags
    return bytes(out)


def _make_logs() -> list[SimLogFile]:
    rng = random.Random(42)
    logs = []
    for i, (name, n_records) in enumerate(
            [("flight001.bin", 34), ("flight002.bin", 118), ("flight003.bin", 19)]):
        logs.append(SimLogFile(i, name, _make_log_data(rng, n_records)))
    return logs


# Firmware's built-in self tests, mirroring docs/protocol.md:
# (id, name, sim run verdict, sim run detail, duration_s)
# duration_s == 0.0 -> instant test (single final TEST_RESULT);
# duration_s > 0.0  -> phased test: verdict RUNNING first, final after the delay.
TESTS = [
    (0, "baro read", m.TestVerdict.PASS, "BMP388 998.2 hPa ok", 0.0),
    (1, "imu read", m.TestVerdict.PASS, "LSM6DSR whoami ok", 0.0),
    (2, "sd card", m.TestVerdict.PASS, "write 4kB ok", 0.0),
    (3, "radio init", m.TestVerdict.FAIL, "no ack from relay", 0.0),
    (4, "rails", m.TestVerdict.PASS, "all rails nominal", 0.0),
    (5, "baro interrupt", m.TestVerdict.PASS, "drdy 50/50 in 620ms", 0.7),
    (6, "imu interrupt", m.TestVerdict.PASS, "int1 104/104 ok", 0.7),
    (7, "sd bench", m.TestVerdict.PASS, "write 2.1 MB/s", 1.8),
    (8, "gimbal sweep", m.TestVerdict.PASS, "sweep +/-5deg ok", 4.0),
    (9, "buzzer", m.TestVerdict.PASS, "3 tones played", 1.2),
    (10, "led cycle", m.TestVerdict.PASS, "rgb cycle ok", 1.5),
]

# Actuator tests move hardware: firmware NACKs them kWrongState unless IDLE.
ACTUATOR_TEST_IDS = frozenset({8, 9, 10})


class SimFlightModel:
    """Steps physics and answers commands with proper Ack semantics."""

    def __init__(self, seed: int = 1) -> None:
        self._rng = random.Random(seed)
        self.t = 0.0
        self.state = m.FlightState.IDLE
        self.armed_at = None
        self.launched_at = None
        self.alt = 0.0  # m AGL
        self.vz = 0.0
        self.alt_max = 0.0
        self.alt_offset = 0.0
        self.deployed = False
        self.gimbal_x = 0.0  # deg, actual
        self.gimbal_y = 0.0
        self.gimbal_cmd_x = 0.0  # deg, commanded (jog when idle, TVC in boost)
        self.gimbal_cmd_y = 0.0
        self.pid = {0: [4.0, 0.5, 1.25], 1: [4.0, 0.5, 1.25]}
        self.telem_hz = 10
        self.logs = _make_logs()
        self._launch_requested = False
        self._test_busy_until = 0.0  # model time until which a self test runs

    # -- sim-only controls ----------------------------------------------------

    def trigger_launch(self) -> None:
        self._launch_requested = True

    # -- physics --------------------------------------------------------------

    def step(self, dt: float) -> None:
        self.t += dt
        s = self.state

        if s == m.FlightState.ARMED:
            auto = self.armed_at is not None and (self.t - self.armed_at) >= AUTO_LAUNCH_S
            if auto or self._launch_requested:
                self._launch_requested = False
                self.state = m.FlightState.BOOST
                self.launched_at = self.t
        elif s == m.FlightState.BOOST:
            self.vz += (BOOST_ACCEL - G) * dt
            if self.t - self.launched_at >= BOOST_S:
                self.state = m.FlightState.COAST
        elif s == m.FlightState.COAST:
            self.vz -= G * dt
            if self.vz <= 0.0:
                self.state = m.FlightState.APOGEE
                self._apogee_at = self.t
        elif s == m.FlightState.APOGEE:
            self.vz -= G * dt
            if self.t - self._apogee_at > 0.5:
                self.state = m.FlightState.DESCENT
                self.deployed = True
        elif s == m.FlightState.DESCENT:
            # exponential approach to chute terminal velocity
            self.vz += (CHUTE_TERMINAL_V - self.vz) * min(1.0, 2.0 * dt)
            if self.alt <= 0.0:
                self.alt = 0.0
                self.vz = 0.0
                self.state = m.FlightState.LANDED

        if self.state in (m.FlightState.BOOST, m.FlightState.COAST,
                          m.FlightState.APOGEE, m.FlightState.DESCENT):
            self.alt = max(0.0, self.alt + self.vz * dt)
            self.alt_max = max(self.alt_max, self.alt)

        # Gimbal: TVC wiggle in boost, else follow jog command; 1st-order lag.
        if self.state == m.FlightState.BOOST:
            tgt_x = 2.5 * math.sin(7.0 * self.t) + self._rng.gauss(0, 0.15)
            tgt_y = 2.5 * math.cos(6.3 * self.t) + self._rng.gauss(0, 0.15)
        else:
            tgt_x, tgt_y = self.gimbal_cmd_x, self.gimbal_cmd_y
        k = min(1.0, 10.0 * dt)
        self.gimbal_x += (tgt_x - self.gimbal_x) * k
        self.gimbal_y += (tgt_y - self.gimbal_y) * k

    # -- telemetry ------------------------------------------------------------

    def _quat_xyz(self) -> tuple[int, int, int]:
        # small wobble about vertical, bigger in boost
        amp = math.radians(4.0 if self.state == m.FlightState.BOOST else 1.0)
        roll = amp * math.sin(2.1 * self.t)
        pitch = amp * math.sin(1.7 * self.t + 1.0)
        # small-angle quaternion (w ~ 1 so w >= 0 convention holds)
        x = math.sin(roll / 2)
        y = math.sin(pitch / 2)
        z = math.sin(0.2 * math.sin(0.5 * self.t) / 2)
        return (int(x * m.QUAT_SCALE), int(y * m.QUAT_SCALE), int(z * m.QUAT_SCALE))

    def _gyro(self) -> tuple[int, int, int]:
        base = 40.0 if self.state == m.FlightState.BOOST else 2.0
        return tuple(
            max(-32768, min(32767, int((self._rng.gauss(0, base) +
                                        base * math.sin(3 * self.t + i)) / m.GYRO_LSB_DPS)))
            for i in range(3))

    def _flags(self) -> int:
        flags = m.FLAG_SD_OK
        if self.state != m.FlightState.IDLE and self.state != m.FlightState.LANDED:
            if self.armed_at is not None:
                flags |= m.FLAG_ARMED
        if self.deployed:
            flags |= m.FLAG_DEPLOYED
        if self._vbatt_mv() < 7000:
            flags |= m.FLAG_LOW_BATT
        if self.state == m.FlightState.BOOST:
            flags |= m.FLAG_TVC_ACTIVE
        return flags

    def _vbatt_mv(self) -> int:
        v = 8.30 - 0.02 * self.t / 60.0  # slow drain
        if self.state == m.FlightState.BOOST:
            v -= 0.45  # sag under TVC servo load
        return int(v * 1000 + self._rng.gauss(0, 4))

    def telem_fast(self) -> m.TelemFast:
        return m.TelemFast(
            t_ms=int(self.t * 1000) & 0xFFFFFFFF,
            q_xyz=self._quat_xyz(),
            gyro=self._gyro(),
            gimbal_x=int(self.gimbal_x * 100),
            gimbal_y=int(self.gimbal_y * 100),
            alt_dm=max(-32768, min(32767, int((self.alt - self.alt_offset) * 10))),
            state=int(self.state),
            flags=self._flags(),
        )

    def _accel_lsb(self) -> tuple[int, int, int]:
        """Raw LSM6DSR accel counts. Body Z carries thrust/gravity."""
        if self.state == m.FlightState.BOOST:
            az = BOOST_ACCEL / G  # ~5.6 g of thrust felt on the pad axis
            vib = 0.25
        elif self.state in (m.FlightState.COAST, m.FlightState.APOGEE):
            az = 0.02  # near free-fall
            vib = 0.03
        elif self.state == m.FlightState.DESCENT:
            az = 1.0 + 0.15 * math.sin(3.0 * self.t)  # swinging under canopy
            vib = 0.08
        else:
            az = 1.0  # sitting on the pad: 1 g on +Z
            vib = 0.01
        gs = (self._rng.gauss(0, vib), self._rng.gauss(0, vib), az + self._rng.gauss(0, vib))
        return tuple(
            max(-32768, min(32767, int(g / m.ACCEL_LSB_G))) for g in gs)

    def telem_imu(self) -> m.TelemImu:
        return m.TelemImu(
            t_ms=int(self.t * 1000) & 0xFFFFFFFF,
            accel=self._accel_lsb(),
        )

    def telem_status(self) -> m.TelemStatus:
        return m.TelemStatus(
            t_ms=int(self.t * 1000) & 0xFFFFFFFF,
            vbatt_mV=self._vbatt_mv(),
            v6_mV=int(6000 + self._rng.gauss(0, 10)),
            v5_mV=int(5000 + self._rng.gauss(0, 8)),
            v3_mV=int(3300 + self._rng.gauss(0, 5)),
            temp_cC=int(2200 + 15 * math.sin(0.05 * self.t)),
            vz_cms=max(-32768, min(32767, int(self.vz * 100))),
            alt_max_dm=max(-32768, min(32767, int(self.alt_max * 10))),
            loop_us_max=int(750 + self._rng.gauss(0, 60)),
            log_state=1 if self.state not in (m.FlightState.IDLE, m.FlightState.LANDED) else 0,
            flags=self._flags(),
        )

    # -- command handling ------------------------------------------------------

    def handle_command(self, msg) -> list[tuple[float, object]]:
        """Return [(delay_s, reply_message), ...] for a received command."""
        t = m.MsgType
        cmd = int(type(msg).TYPE)

        def ack(status: m.AckStatus, delay: float = 0.0):
            return (delay, m.Ack(cmd=cmd, status=int(status)))

        # Ground-test commands (servo test, jog, deploy test) are only allowed
        # while IDLE (disarmed on the ground).
        on_ground_disarmed = self.state == m.FlightState.IDLE

        if isinstance(msg, m.CmdPing):
            return [ack(m.AckStatus.OK)]

        if isinstance(msg, m.CmdArm):
            if msg.magic != m.ARM_MAGIC:
                return [ack(m.AckStatus.BAD_MAGIC)]
            if self.state != m.FlightState.IDLE:
                return [ack(m.AckStatus.WRONG_STATE)]
            self.state = m.FlightState.ARMED
            self.armed_at = self.t
            return [ack(m.AckStatus.OK)]

        if isinstance(msg, m.CmdDisarm):
            if self.state == m.FlightState.ARMED:
                self.state = m.FlightState.IDLE
                self.armed_at = None
            return [ack(m.AckStatus.OK)]  # disarm always allowed

        if isinstance(msg, m.CmdDeployTest):
            if msg.magic != m.DEPLOY_MAGIC:
                return [ack(m.AckStatus.BAD_MAGIC)]
            if not on_ground_disarmed:
                return [ack(m.AckStatus.WRONG_STATE)]
            self.deployed = True
            return [ack(m.AckStatus.OK)]

        if isinstance(msg, m.CmdStatusReq):
            return [ack(m.AckStatus.OK), (0.0, self.telem_status())]

        if isinstance(msg, m.CmdPidSet):
            if msg.axis not in self.pid:
                return [ack(m.AckStatus.BAD_PARAM)]
            self.pid[msg.axis] = [msg.kp, msg.ki, msg.kd]
            return [ack(m.AckStatus.OK)]

        if isinstance(msg, m.CmdPidGet):
            if msg.axis not in self.pid:
                return [ack(m.AckStatus.BAD_PARAM)]
            kp, ki, kd = self.pid[msg.axis]
            return [ack(m.AckStatus.OK),
                    (0.0, m.PidGains(axis=msg.axis, kp=kp, ki=ki, kd=kd))]

        if isinstance(msg, m.CmdServoTest):
            if not on_ground_disarmed:
                return [ack(m.AckStatus.WRONG_STATE)]
            if msg.servo not in (0, 1, 2):
                return [ack(m.AckStatus.BAD_PARAM)]
            if msg.servo == 0:
                # deploy: angle_cdeg/100 = raw servo degrees, 0..180
                if not 0 <= msg.angle_cdeg <= 18000:
                    return [ack(m.AckStatus.BAD_PARAM)]
            else:
                # gimbal: deflection centidegrees, clamped to +/-500
                angle = max(-500, min(500, msg.angle_cdeg))
                if msg.servo == 1:
                    self.gimbal_cmd_x = angle / 100.0
                else:
                    self.gimbal_cmd_y = angle / 100.0
            return [ack(m.AckStatus.OK)]

        if isinstance(msg, m.CmdGimbalJog):
            if not on_ground_disarmed:
                return [ack(m.AckStatus.WRONG_STATE)]
            self.gimbal_cmd_x = msg.x_cdeg / 100.0
            self.gimbal_cmd_y = msg.y_cdeg / 100.0
            return [ack(m.AckStatus.OK)]

        if isinstance(msg, m.CmdAltZero):
            self.alt_offset = self.alt
            return [ack(m.AckStatus.OK)]

        if isinstance(msg, m.CmdTelemRate):
            if not 1 <= msg.hz <= 50:
                return [ack(m.AckStatus.BAD_PARAM)]
            self.telem_hz = msg.hz
            return [ack(m.AckStatus.OK)]

        if isinstance(msg, m.CmdLogList):
            # One LOG_INFO per file, then the Ack.
            replies: list[tuple[float, object]] = []
            for i, log in enumerate(self.logs):
                replies.append((0.01 * (i + 1), m.LogInfo(
                    index=log.index, size_bytes=len(log.data), name=log.name)))
            replies.append(ack(m.AckStatus.OK, delay=0.01 * (len(self.logs) + 1)))
            return replies

        if isinstance(msg, m.CmdLogRead):
            log = next((l for l in self.logs if l.index == msg.index), None)
            if log is None:
                return [ack(m.AckStatus.BAD_PARAM)]
            replies: list[tuple[float, object]] = [ack(m.AckStatus.OK)]
            delay = 0.002
            for seq in range(0, (len(log.data) + m.LOG_CHUNK_DATA - 1) // m.LOG_CHUNK_DATA):
                chunk = log.data[seq * m.LOG_CHUNK_DATA:(seq + 1) * m.LOG_CHUNK_DATA]
                replies.append((delay, m.LogChunk(index=log.index, seq=seq, data=chunk)))
                delay += 0.002
            replies.append((delay, m.LogEnd(index=log.index, crc32=log.crc32)))
            return replies

        if isinstance(msg, m.CmdTestList):
            # One TEST_RESULT per test (verdict = skip, detail = name), then Ack.
            replies = []
            for i, (tid, name, _verdict, _detail, _dur) in enumerate(TESTS):
                replies.append((0.01 * (i + 1), m.TestResult(
                    test_id=tid, verdict=int(m.TestVerdict.SKIP), detail=name)))
            replies.append(ack(m.AckStatus.OK, delay=0.01 * (len(TESTS) + 1)))
            return replies

        if isinstance(msg, m.CmdTestRun):
            entry = next((e for e in TESTS if e[0] == msg.test_id), None)
            if entry is None:
                return [ack(m.AckStatus.BAD_PARAM)]
            tid, _name, verdict, detail, duration = entry
            # Only one test at a time.
            if self.t < self._test_busy_until:
                return [ack(m.AckStatus.BUSY)]
            # Actuator tests move hardware: refused unless IDLE.
            if tid in ACTUATOR_TEST_IDS and self.state != m.FlightState.IDLE:
                return [ack(m.AckStatus.WRONG_STATE)]
            if duration > 0.0:
                # Phased: RUNNING first, then the final verdict when done.
                self._test_busy_until = self.t + duration
                return [
                    ack(m.AckStatus.OK),
                    (0.05, m.TestResult(test_id=tid,
                                        verdict=int(m.TestVerdict.RUNNING),
                                        detail="running")),
                    (duration, m.TestResult(test_id=tid, verdict=int(verdict),
                                            detail=detail)),
                ]
            # Instant: exactly one final TEST_RESULT then the Ack.
            self._test_busy_until = self.t + 0.35
            return [
                (0.3, m.TestResult(test_id=tid, verdict=int(verdict), detail=detail)),
                ack(m.AckStatus.OK, delay=0.35),
            ]

        return [ack(m.AckStatus.UNKNOWN_CMD)]
