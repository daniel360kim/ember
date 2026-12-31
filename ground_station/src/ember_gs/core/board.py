"""What the flight computer says about itself, and what follows from it."""

from __future__ import annotations

import math
from collections import deque

from ember_proto import messages as m

from .attitude import lean_of, scalar, spin_of
from .tables import FAST, SLOW, Table

PHASES = ("IDLE", "ARMED", "BOOST", "COAST", "APOGEE", "DESCENT", "LANDED", "ERROR")
FLYING = ("BOOST", "COAST", "APOGEE", "DESCENT")

STALE = 1.0             # s without a frame after which nothing is live any more; the board sends 50 a second
CLIMB_WINDOW = 0.5      # s of altitudes that the climb rate is worked out from; they come in steps of 0.1 m
STILL_RATE = 2.9        # deg/s, above which the firmware takes the board to be moving and starts its gyro calibration again
STILL_TIME = 2.0        # s that this calibration needs
FROZEN_IMU = 50         # equal samples in a row; a working sensor never repeats itself, its noise is several steps
FROZEN_BARO = 12        # the same, of the once-a-second message
HOURS = 3600 * 50


class Board:
    """Fed with messages in the order of their arrival. ``now`` is the clock of this computer, in s."""

    def __init__(self) -> None:
        self.fast = Table(FAST, 3 * HOURS)
        self.slow = Table(SLOW, 12 * 3600)
        self.protocol: int | None = None
        self.restarts = 0
        self.heard: float | None = None         # when, on the clock of this computer
        self.t: float | None = None             # session time of the last sample, by the clock of the board
        self._clock: tuple[float, int] | None = None    # session time and board time, ms, of the same moment
        self._last_ms = 0
        self._forget()

    def _forget(self) -> None:
        self.phase: str | None = None
        self.phases: list[dict] = []
        self.flags = 0
        self.status: m.TelemStatus | None = None
        self.altitude = self.climb = self.highest = None
        self.tilt = self.spin = None
        self.lean: tuple[float, float] | None = None
        self.gyro = self.accel = None
        self.gimbal: tuple[float, float] | None = None
        self.uptime: float | None = None
        self.frozen_imu = self.frozen_baro = False
        self._moved = self.t
        self._altitudes: deque[tuple[float, float]] = deque()
        self._waiting: tuple | None = None       # a sample whose accelerations are still to come
        self._same_imu = self._same_baro = 0
        self._imu_before = self._baro_before = None

    # --- messages --------------------------------------------------------------------------------------------------

    def on_fast(self, msg: m.TelemFast, now: float) -> str | None:
        """Returns "restart" when the board has started again, "gap" after a silence, or the name of a phase that has begun."""
        self._finish()
        news = self._keep_time(msg.t_ms, now)
        t = self.t
        x, y, z, w = scalar(msg.q_xyz, m.QUAT_SCALE)
        tilt, lean_x, lean_y = (float(v) for v in lean_of(x, y, z, w))
        turned = float(spin_of(z, w))
        # Without jumps from 180 to -180.
        self.spin = turned if self.spin is None else self.spin + (turned - self.spin + 180) % 360 - 180
        self.tilt, self.lean = tilt, (lean_x, lean_y)
        self.gyro = tuple(v * m.GYRO_LSB_DPS for v in msg.gyro)
        if math.hypot(*self.gyro) > STILL_RATE or self._moved is None:
            self._moved = t
        self.gimbal = (msg.gimbal_x / 100, msg.gimbal_y / 100)
        self.altitude = msg.alt_dm / 10
        self.climb = self._climb(t, self.altitude)
        self.flags = msg.flags
        self.uptime = msg.t_ms / 1000
        phase = PHASES[msg.state] if msg.state < len(PHASES) else "ERROR"
        if phase != self.phase:
            if phase == "ARMED":
                self.highest = None
            # A new flight, or back to the ground without one.
            if phase in ("IDLE", "ARMED", "ERROR"):
                self.phases = []
            self.phases.append({"phase": phase, "t": round(t, 2)})
            news = news or (phase if self.phase is not None else None)
            self.phase = phase
        self.highest = self.altitude if self.highest is None else max(self.highest, self.altitude)
        self._waiting = (msg.t_ms, (t, self.altitude, self.climb, tilt, lean_x, lean_y, self.spin, *self.gyro),
                         (*self.gimbal, x, y, z, w, float(msg.state)), msg.gyro)
        return news

    def on_imu(self, msg: m.TelemImu) -> None:
        if self._waiting is None or abs(msg.t_ms - self._waiting[0]) > 10:
            return
        self.accel = msg.accel_g
        sample = (msg.accel, self._waiting[3])
        self._same_imu = self._same_imu + 1 if sample == self._imu_before else 0
        self._imu_before = sample
        self.frozen_imu = self._same_imu >= FROZEN_IMU
        self._finish(self.accel)

    def _finish(self, accel: tuple[float, float, float] = (math.nan,) * 3) -> None:
        """The firmware sends attitude and accelerations of the same moment in two frames, one after the other. They become one row."""
        if self._waiting is not None:
            _, before, after, _ = self._waiting
            self.fast.append((*before, *accel, *after))
            self._waiting = None

    def on_status(self, msg: m.TelemStatus, now: float) -> str | None:
        news = self._keep_time(msg.t_ms, now)
        self.status = msg
        self.flags = msg.flags
        reading = (msg.temp_cC, msg.vz_cms, self.altitude)
        self._same_baro = self._same_baro + 1 if reading == self._baro_before else 0
        self._baro_before = reading
        self.frozen_baro = self._same_baro >= FROZEN_BARO
        self.slow.append((self.t, msg.vbatt_mV / 1000, msg.v6_mV / 1000, msg.v5_mV / 1000, msg.v3_mV / 1000, msg.temp_cC / 100, float(msg.loop_us_max),
                          msg.vz_cms / 100))
        return news

    def _keep_time(self, t_ms: int, now: float) -> str | None:
        """Time by the clock of the board, because frames arrive in bunches. It starts at 0 with the first frame of the session."""
        news = None
        if self._clock is None:
            self._clock, self.t = (0.0, t_ms), 0.0
        else:
            by_board, by_us = (t_ms - self._last_ms) / 1000, max(now - self.heard, 0.0)
            if by_board < -0.5:
                news = "restart"
                self.restarts += 1
            elif by_board > 0.5:
                news = "gap"
            if news is not None:
                self._finish()
                self.fast.gap(self.t + 0.01)
                self.slow.gap(self.t + 0.01)
                self._altitudes.clear()
            if news == "restart" or by_board > by_us + 5.0:     # the second: it is another board, or this computer slept
                self._clock = (self.t + max(by_us, 0.02), t_ms)
            if news == "restart":
                self._forget()
            self.t = max(self.t, self._clock[0] + (t_ms - self._clock[1]) / 1000)
        self._last_ms, self.heard = t_ms, now
        return news

    def _climb(self, t: float, altitude: float) -> float:
        """Slope of the straight line through the last half second, m/s; 0 while there is too little to tell."""
        points = self._altitudes
        points.append((t, altitude))
        while points[0][0] < t - CLIMB_WINDOW:
            points.popleft()
        if len(points) < 5 or t - points[0][0] < 0.2:
            return 0.0
        middle_t = sum(p[0] for p in points) / len(points)
        middle = sum(p[1] for p in points) / len(points)
        spread = sum((p[0] - middle_t) ** 2 for p in points)
        return sum((p[0] - middle_t) * (p[1] - middle) for p in points) / spread

    def zeroed(self) -> None:
        """The altitude starts from here."""
        self.highest = None
        self._altitudes.clear()
        self._moved = self.t

    # --- questions --------------------------------------------------------------------------------------------------

    def flag(self, bit: int) -> bool:
        return bool(self.flags & bit)

    @property
    def armed(self) -> bool:
        return self.flag(m.FLAG_ARMED)

    @property
    def deployed(self) -> bool:
        return self.flag(m.FLAG_DEPLOYED)

    @property
    def sensor_error(self) -> bool:
        return self.flag(m.FLAG_SENSOR_ERR)

    @property
    def sd_card(self) -> bool:
        return self.flag(m.FLAG_SD_OK)

    @property
    def flying(self) -> bool:
        return self.phase in FLYING

    @property
    def still(self) -> bool:
        return self.t is not None and self._moved is not None and self.t - self._moved >= STILL_TIME

    @property
    def battery(self) -> dict | None:
        """
        On USB alone a little voltage leaks to the battery input, so anything below 5 V is no battery. But the 6 V of the servos only
        come from one: when they are there, the battery is too, and it is its measurement that does not work.
        """
        if self.status is None:
            return None
        volts = self.status.vbatt_mV / 1000
        state = ("unmeasured" if self.powered else "none") if volts < 5.0 else "empty" if volts < 6.6 else "low" if volts < 7.3 else "ok"
        return {"volts": round(volts, 2), "level": round(charge(volts), 2), "state": state}

    @property
    def powered(self) -> bool | None:
        """Whether the servos have their 6 V."""
        return None if self.status is None else self.status.v6_mV >= 5500

    def view(self) -> dict:
        status = self.status
        return {
            "t": _round(self.t, 2), "phase": self.phase, "phases": list(self.phases), "armed": self.armed, "deployed": self.deployed,
            "sdCard": self.sd_card, "sensorError": self.sensor_error, "steering": self.flag(m.FLAG_TVC_ACTIVE),
            "logging": None if status is None else {0: "idle", 1: "logging"}.get(status.log_state, "no card"),
            "altitude": _round(self.altitude, 1), "climb": _round(self.climb, 1), "highest": _round(self.highest, 1),
            "tilt": _round(self.tilt, 1), "lean": _round(self.lean, 1), "spin": _round(self.spin, 0),
            "gyro": _round(self.gyro, 1), "accel": _round(self.accel, 2), "gimbal": _round(self.gimbal, 2),
            "battery": self.battery,
            "rails": None if status is None else {"v6": round(status.v6_mV / 1000, 2), "v5": round(status.v5_mV / 1000, 2), "v3": round(status.v3_mV / 1000, 2)},
            "temperature": None if status is None else round(status.temp_cC / 100, 1), "loop": None if status is None else status.loop_us_max,
            "uptime": None if self.uptime is None else int(self.uptime), "restarts": self.restarts, "still": self.still,
        }


def charge(volts: float) -> float:
    """How full a lithium battery of two cells is, 0 to 1, from its voltage at a small load."""
    cell = volts / 2
    points = ((3.30, 0.0), (3.60, 0.1), (3.70, 0.25), (3.80, 0.5), (3.95, 0.75), (4.10, 0.92), (4.20, 1.0))
    if cell <= points[0][0]:
        return 0.0
    for (v0, c0), (v1, c1) in zip(points, points[1:]):
        if cell <= v1:
            return c0 + (c1 - c0) * (cell - v0) / (v1 - v0)
    return 1.0


def _round(value, digits: int):
    if value is None:
        return None
    if isinstance(value, tuple):
        return [round(v, digits) + 0.0 for v in value]
    return round(value, digits) + 0.0       # no "-0.0"
