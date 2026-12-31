"""The flight computer of Ember in software, in a rocket that can be leaned, shaken and launched.

What goes in and out are the bytes on the USB port. Everything else follows ``firmware/flight_computer/src``
as closely as a ground station could notice, including what the firmware refuses, what it acknowledges
without doing it, and how long it keeps silent. The rocket around the board is in ``rocket.py``.

There is no thread and no clock in here: time passes in :meth:`SimBoard.advance`, and equal seeds and equal
calls give equal bytes, however the time is cut into pieces.

Axes and signs are those of ``ground_station/docs/design.md``. Quaternions are (w, x, y, z), body to world.
"""

from __future__ import annotations

import math
import random
import struct
import zlib
from collections import deque
from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from ember_proto import messages as m
from ember_proto.crc import crc16_ccitt
from ember_proto.framing import FRAME_OVERHEAD, MAX_PAYLOAD, SYNC0, SYNC1, encode_frame
from ember_proto.messages import MOUNT_POLAR, MOUNT_XY, AckStatus, FlightState, MsgType, TestVerdict

from .rocket import CHUTE, CHUTE_LETS_GO, J6, J7, G, Rocket, clamp, polar_nozzle, turned, up

IDLE, ARMED, BOOST, COAST, APOGEE, DESCENT, LANDED, ERROR = FlightState
OK, WRONG_STATE, BAD_PARAM, BUSY = AckStatus.OK, AckStatus.WRONG_STATE, AckStatus.BAD_PARAM, AckStatus.BUSY


class Cal(NamedTuple):
    """Of a servo of the mount: servo angle = a + c * b * angle of the mount. Of the parachute: a holds it, b releases it.
    Nothing ever drives the servo past low and high."""

    a: float
    b: float
    c: float
    low: float
    high: float


class Mount(NamedTuple):
    """What the firmware takes the nozzle to hang in."""

    kind: int
    limit: float            # deg, on each axis (XY) or in any direction (polar)
    turn: float             # deg/s, how fast J6 turns the plane of a polar mount


# pins.h, gimbal_math.h. J6 and J7 have a calibration for each kind of mount, the parachute servo has the same one with both.
DEFAULT_CAL = {
    (MOUNT_XY, J6): Cal(90.0, 6.0, 1.0, 30.0, 150.0), (MOUNT_XY, J7): Cal(90.0, 6.0, 1.0, 30.0, 150.0),
    (MOUNT_POLAR, J6): Cal(90.0, 1.0, 1.0, 0.0, 180.0), (MOUNT_POLAR, J7): Cal(90.0, 4.5, 1.0, 67.0, 113.0),
    CHUTE: Cal(30.0, 150.0, 0.0, 0.0, 180.0),
}
DEFAULT_MOUNT = Mount(MOUNT_XY, 5.0, 400.0)
DEFAULT_GAINS = (0.8, 0.1, 0.15)
SLEW, TILT_SLEW = 200.0, 130.0      # deg/s of the nozzle: on each axis of an X/Y mount, and of the tilt of a polar one
SMALL = 0.25                # deg, a deflection for which a polar mount does not turn its plane
OVERSHOOT = 20.0            # deg past a stop that the plane of a polar mount makes do with the stop
BETTER = 0.5                # deg that the other side has to be nearer for the plane to go there when neither is in reach
INTEGRAL_LIMIT = 2.0        # deg
GYRO_RAW = 0.07             # deg/s for one step of the sensor; telemetry has another step, the SD card has this one
ACCEL_RAW = m.ACCEL_LSB_G * G
LOW_BATTERY = 6.6           # V

TEST_NAMES = (
    "baro read", "imu read", "sd card", "radio init", "rails", "baro interrupt", "imu interrupt", "sd bench", "gimbal sweep", "buzzer", "led cycle",
)
SWEEP = 8                   # from this test on they move or sound something

LOOP = 150                  # us, one pass of the main loop: one command each
CHUNK = 30                  # us for one LOG_CHUNK, four in a pass: 700 kB/s
MELODY, BARO_CAPTURE = 900_000, 1_000_000       # us of setup(): start-up with the melody, then pressure on the ground
OPEN_FILE = 300             # us for trying one of the 1000 possible names on the card
RESERVED = 64 * 1024 * 1024     # bytes that a log takes up until it is closed

SD_RECORD = np.dtype([
    ("magic", "<u2"), ("seq", "<u2"), ("t_us", "<u4"), ("accel", "<i2", 3), ("gyro", "<i2", 3), ("quaternion", "<i2", 3), ("pressure", "<f4"),
    ("temperature", "<i2"), ("altitude", "<i4"), ("gimbal", "<i2", 2), ("climb", "<i2"), ("state", "u1"), ("flags", "u1"),
])

PAD_PRESSURE = 98_400.0     # Pa
FINE, COARSE = 5_000, 20_000    # us, steps of the simulation while something moves and while nothing does


class SimBoard:
    """A powered flight computer on the pad, with card and battery, already running for some seconds.

    A linkage is (centre, ratio, sign): the nozzle really points to sign * (servo angle - centre) / ratio. By default
    that is not what the firmware assumes, so that the rocket has to be calibrated before it flies. ``mount`` is what the
    nozzle really hangs in, "xy" or "polar". The board does not notice, it believes what CMD_MOUNT_SET has told it.
    """

    def __init__(self, firmware: int = 2, seed: int = 1, *,
                 linkage_x: tuple[float, float, float] = (96.5, 4.8, 1.0), linkage_y: tuple[float, float, float] = (84.0, 5.4, -1.0),
                 mount: str = "xy"):
        if firmware not in (1, 2):
            raise ValueError(f"no firmware speaks protocol version {firmware}")
        self.firmware = firmware
        self._random = random.Random(seed)
        self._numpy = np.random.default_rng(seed)
        self.rocket = Rocket(self._random, linkage_x, linkage_y, mount)
        self.battery_volts = 8.1        # of the pack without load; below 6.6 the board reports a low battery
        self.card = True                # the board looks for it only when it starts
        self.imu_fault = self.baro_fault = False    # seen when the board starts
        self.gauge_fault = False        # the battery is there, but its voltage is not measured
        self.storage_fault = False      # the EEPROM does not take a calibration or a mount
        self.frozen = False             # no new samples from either sensor

        self._gyro_bias = [self._random.uniform(-0.6, 0.6) for _ in range(3)]       # deg/s
        self._accel_bias = [self._random.uniform(-0.03, 0.03) for _ in range(3)]    # m/s^2
        self._eeprom: dict = {}         # calibrations under the keys of DEFAULT_CAL, and "mount"
        self._files: dict[int, bytearray | None] = {0: None}    # by the number in the name; None: the earlier flight, made when somebody asks for it
        self._torn: set[int] = set()    # files that were never closed

        # Times are whole microseconds: `_now` since this object exists, the clock of the board since it was switched on.
        self._now = 0
        self._until = 0.0
        self._stepped = 0
        self._out = bytearray()

        self._air = [0.0, 0.0]          # m of altitude, the error of the barometer: draughts, and what its low-pass leaves of its own noise
        self._switch_on()
        self.rocket.jump()
        self._power_at = -self._random.randrange(8_000_000, 30_000_000)
        self._begin_loop()
        self._bias = list(self._gyro_bias)      # has had its two seconds of rest
        self._calibrating = False
        self._status_due = self._now + self._random.randrange(1_000_000)

    # --- the USB port -----------------------------------------------------------------------

    def write(self, data: bytes) -> None:
        """Bytes from the ground station. They are answered when time passes."""
        self._received += data
        while (frame := self._next_frame()) is not None:
            self._commands.append(frame)

    def advance(self, seconds: float) -> bytes:
        """Let time pass and return every byte that the board has sent meanwhile."""
        self._until += seconds * 1e6
        end = round(self._until)
        while (due := self._next_event()) <= end:
            self._stream_log(due)
            self._now = due
            self._pass()
        self._stream_log(end)
        self._now = end
        sent = bytes(self._out)
        self._out.clear()
        return sent

    # --- what somebody next to the rocket can do and see --------------------------------------

    @property
    def lean(self) -> tuple[float, float]:
        """Where it is leaned to by hand, deg in body axes; after a flight how it lies. Not where it is in flight, see ``true_lean``."""
        return self.rocket.lean_to

    @lean.setter
    def lean(self, to: tuple[float, float]) -> None:
        self.rocket.lean(*to)

    @property
    def true_lean(self) -> tuple[float, float]:
        """Where the nose really leans to now, deg in body axes, in flight too."""
        return self.rocket.leaning

    @property
    def battery(self) -> bool:
        """Without it the board runs from the USB port, and the servos do not move."""
        return self.rocket.battery

    @battery.setter
    def battery(self, connected: bool) -> None:
        self.rocket.battery = connected

    @property
    def mount(self) -> str:
        """What the nozzle really hangs in, "xy" or "polar". Changing it takes a screwdriver, and the board does not notice."""
        return self.rocket.mount

    @mount.setter
    def mount(self, kind: str) -> None:
        self.rocket.mount = kind

    @property
    def nozzle(self) -> tuple[float, float]:
        """Where the nozzle really points, deg, with the signs of ``gimbal`` and with either mount."""
        return self.rocket.nozzle

    @property
    def horns(self) -> tuple[float, float, float]:
        """Where the horns of the servos really are, servo deg: parachute, J6, J7."""
        return tuple(self.rocket.servo)

    @property
    def chute_angle(self) -> float:
        """Where the horn of the parachute servo really is, servo deg."""
        return self.rocket.servo[CHUTE]

    @property
    def chute_released(self) -> bool:
        """Whether the parachute is out. On the ground somebody packs it again when the horn is back, after a flight that takes a restart."""
        return self.rocket.chute_out or self.rocket.servo[CHUTE] > CHUTE_LETS_GO

    @property
    def height(self) -> float:
        """True height above the pad, m."""
        return self.rocket.height

    @property
    def state(self) -> FlightState:
        """What the firmware takes the phase to be, also while it does not say so."""
        return self._state

    def launch(self) -> None:
        """Ignite the motor, whether the board is armed or not. There is one motor for each restart on the ground."""
        self.rocket.launch()

    def shake(self, seconds: float = 0.3) -> None:
        """Pick it up and shake it. That is enough for the launch detector of an armed board."""
        self.rocket.shake(seconds)

    def restart(self) -> None:
        """Switch the board off and on. After a flight the rocket is also put back on the pad, with a new motor and a packed parachute."""
        if self._logging:       # nobody has cut the file to its length, and what was still in memory is lost
            self._flush_log()
            data = self._files[self._log_number]
            del data[len(data) // 512 * 512:]
            self._torn.add(self._log_number)
        if self.rocket.spent and not self.rocket.airborne:
            self.rocket.stand_on_pad()
        self._switch_on()
        self._block(MELODY + (0 if self.baro_fault else BARO_CAPTURE), self._begin_loop)

    # --- start -------------------------------------------------------------------------------

    def _switch_on(self) -> None:
        """Memory as it is before setup(), and what setup() does first: parachute held, nozzle straight."""
        self._power_at = self._now
        self._received, self._commands = bytearray(), deque()
        self._then: Callable[[], None] | None = None    # what follows when the main loop goes on; None while it runs
        self._free_at = self._now
        self._loop_at = self._now       # when the next command can be taken

        self._state, self._in_state = IDLE, 0.0
        self._cals = DEFAULT_CAL | {key: kept for key, kept in self._eeprom.items() if key != "mount"}      # version 1 has nothing in its EEPROM
        self._mount: Mount = self._eeprom.get("mount", DEFAULT_MOUNT)
        self._stored = set(self._eeprom)
        self._gains = [DEFAULT_GAINS, DEFAULT_GAINS]
        self._reset_detectors()
        self._reset_controller()
        self._command = (0.0, 0.0)      # deg, from the controller, before the rate limit
        self._jog: list[float] | None = None
        self._held: set[int] = set()    # servos that stand where a CMD_SERVO_RAW has put them, or a CMD_SERVO_TEST the parachute
        self._signal = [0.0, 0.0, 0.0]  # deg, what the servos are told
        self._angles = [0.0, 0.0]       # deg, of the mount as the firmware takes them to be: nozzle x and y (XY), plane and tilt in it (polar)
        self._stow()
        self._centre()
        self._restow_at: int | None = None

        self._imu_ok = self._baro_ok = self._card_ok = False
        self._attitude = (1.0, 0.0, 0.0, 0.0)
        self._gyro, self._accel = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)      # deg/s, m/s^2 as measured
        self._gyro_steps, self._accel_steps = (0, 0, 0), (0, 0, 0)
        self._bias = [0.0, 0.0, 0.0]
        self._calibrating, self._calm, self._calm_sum = False, 0.0, [0.0, 0.0, 0.0]
        self._ground = 101_325.0        # Pa
        self._pressure = self._temperature = self._altitude = self._climb = self._last_altitude = 0.0
        self._baro_at: int | None = None

        self._rails = (0.0, 0.0, 0.0, 0.0)
        self._slowest = 0               # us, longest pass of the main loop since the last status
        self._logging, self._log_number = False, 0
        self._log_seq = 0
        self._rows: list[tuple] = []
        self._transfer: _Transfer | None = None
        self._test: tuple[int, int, TestVerdict, str] | None = None     # number, when it is over, verdict and text that it will have

    def _begin_loop(self) -> None:
        """The rest of setup(): sensors, card, pressure on the ground."""
        self._imu_ok, self._baro_ok, self._card_ok = not self.imu_fault, not self.baro_fault, self.card
        if self._imu_ok:
            self._calibrate_gyro()
        if self._baro_ok:
            self._ground = _pressure_at(self.rocket.height + self._air[0] + self._weather())
        self._telem_due, self._status_due = self._now + 20_000, self._now + 1_000_000
        self._servo_due = self._now + 100_000 if self.firmware > 1 else math.inf
        self._status_wanted, self._slowest = False, 0
        self._sense(1e-6 * COARSE)
        if not (self._imu_ok and self._baro_ok):
            self._enter(ERROR)

    # --- time --------------------------------------------------------------------------------

    def _next_event(self) -> int:
        due = max(self._now, self._stepped + self._pace())
        if self._then is not None:
            return min(due, self._free_at)
        due = min(due, self._telem_due, self._status_due, self._servo_due)
        if self._commands:
            due = min(due, max(self._now, self._loop_at))
        if self._test is not None:
            due = min(due, max(self._now, self._test[1]))
        if self._restow_at is not None:
            due = min(due, max(self._now, self._restow_at))
        return due

    def _pace(self) -> int:
        if self._state == APOGEE:
            return 1_000            # it lasts a single tick of the control loop, so telemetry hardly ever shows it
        jogging = self._state == IDLE and self._jog is not None and self._next_angles(*self._jog, math.inf, math.inf) != self._angles
        return FINE if jogging or self._sweeping() or self.rocket.moving else COARSE

    def _pass(self) -> None:
        """Whatever is due now, in the order of loop()."""
        if self._now >= self._stepped + self._pace():
            self._step()
        if self._then is not None:
            if self._now < self._free_at:
                return
            then, self._then = self._then, None
            self._loop_at = self._now + LOOP
            then()
        elif self._commands and self._now >= self._loop_at:
            self._loop_at = self._now + LOOP
            self._handle(*self._commands.popleft())
            if self._then is not None:
                return
        if self._now >= self._telem_due:
            self._telem_due = self._now + 20_000
            self._send_telemetry()
        if self._now >= self._servo_due:
            self._servo_due = self._now + 100_000
            held = sum(1 << servo for servo in self._held)
            self._send(m.TelemServo(self._millis(), tuple(round(100 * angle) for angle in self._signal), held))
        if self._status_wanted or self._now >= self._status_due:
            self._status_wanted, self._status_due = False, self._now + 1_000_000
            self._send_status()
        if self._test is not None and self._now >= self._test[1]:
            number, _, verdict, detail = self._test
            self._test = None
            if number == SWEEP:
                self._centre()
            self._send_test(number, verdict, detail)
        if self._restow_at is not None and self._now >= self._restow_at:
            self._restow_at = None
            if self._state == IDLE:
                self._stow()

    def _block(self, micros: int, then: Callable[[], None]) -> None:
        """The main loop does not come round for so long: nothing is sent, read or steered, and commands wait."""
        self._stream_log(self._now)
        self._free_at, self._then = self._now + micros, then
        self._slowest = max(self._slowest, micros)

    def _step(self) -> None:
        """The world up to now, then what the board makes of it."""
        dt = 1e-6 * (self._now - self._stepped)
        self._stepped = self._now
        self.rocket.step(dt)
        blend = dt / 3.0
        self._air[0] += -self._air[0] * blend + 0.09 * math.sqrt(2 * blend) * self._random.gauss(0, 1)
        if self._then is None:
            if not self.frozen:
                self._sense(dt)
            self._control(dt)
            if self._logging:
                self._remember()

    # --- sensors --------------------------------------------------------------------------------

    def _weather(self) -> float:
        """What the pressure of the day does to the altitude within minutes, m."""
        return 0.4 * math.sin(1e-6 * self._now / 150.0)

    def _sense(self, dt: float) -> None:
        rand, rocket = self._random.gauss, self.rocket
        if self._imu_ok:
            shiver, buzz = 0.28 + rocket.rough[0], 0.03 + rocket.rough[1]
            drift = 0.02 * math.sin(1e-6 * self._now / 90.0)        # deg/s, with the temperature of the sensor
            true = [math.degrees(rocket.rate[k]) + self._gyro_bias[k] + drift for k in range(3)]
            noise = [rand(0, shiver) for _ in range(3)]
            self._gyro_steps = tuple(_i16(round((true[k] + noise[k]) / GYRO_RAW)) for k in range(3))
            self._accel_steps = tuple(_i16(round((rocket.force[k] + self._accel_bias[k] + rand(0, buzz)) / ACCEL_RAW)) for k in range(3))
            self._gyro = tuple(GYRO_RAW * steps for steps in self._gyro_steps)
            self._accel = tuple(ACCEL_RAW * steps for steps in self._accel_steps)
            # The filter runs on 6660 samples a second, which leaves little of the noise of one.
            quiet = math.sqrt(1 / (6660 * dt))
            smooth = [true[k] + quiet * noise[k] for k in range(3)]
            self._estimate(*(math.radians(smooth[k] - self._bias[k]) for k in range(3)), dt)
            if self._calibrating:
                self._feed_calibration(smooth, dt)
        if self._baro_ok and (self._baro_at is None or self._now >= self._baro_at + 19_999):
            # The sensor smooths over about four samples itself, so it trails a fast climb by some metres.
            if self._baro_at is None:
                self._smooth_height = rocket.height
            self._smooth_height += 0.25 * (rocket.height - self._smooth_height)
            self._air[1] += 0.25 * (rand(0, 0.12) - self._air[1])
            self._pressure = _pressure_at(self._smooth_height + sum(self._air) + self._weather())
            self._temperature = 24.6 + 0.3 * math.sin(1e-6 * self._now / 200.0) + rand(0, 0.01)
            altitude = _altitude_of(self._pressure, self._ground)
            if self._baro_at is not None and (since := 1e-6 * (self._now - self._baro_at)) < 1.0:
                self._climb += 0.25 * ((altitude - self._last_altitude) / since - self._climb)
            self._baro_at, self._last_altitude, self._altitude = self._now, altitude, altitude

    def _estimate(self, gx: float, gy: float, gz: float, dt: float) -> None:
        """attitude_filter.cpp: rates in rad/s, pulled towards gravity while the accelerometer reads about 1 g."""
        ax, ay, az = self._accel
        size = math.sqrt(ax * ax + ay * ay + az * az)
        if 0.9 * G < size < 1.1 * G:
            ux, uy, uz = up(self._attitude)
            gx += (ay * uz - az * uy) / size
            gy += (az * ux - ax * uz) / size
            gz += (ax * uy - ay * ux) / size
        self._attitude = turned(self._attitude, gx, gy, gz, dt)

    def _calibrate_gyro(self) -> None:
        self._calibrating, self._calm, self._calm_sum = True, 0.0, [0.0, 0.0, 0.0]

    def _feed_calibration(self, rate: list[float], dt: float) -> None:
        """The mean of two seconds without motion is the bias; motion starts them again."""
        if math.hypot(*self._gyro) > math.degrees(0.05):
            self._calibrate_gyro()
            return
        self._calm += dt
        self._calm_sum = [total + dt * r for total, r in zip(self._calm_sum, rate)]
        if self._calm >= 2.0:
            self._bias, self._calibrating = [total / self._calm for total in self._calm_sum], False

    def _read_rails(self) -> tuple[float, float, float, float]:
        """V: battery, 6 V, 5 V, 3.3 V, in steps of the converter."""
        steering = self._state in (BOOST, COAST)
        if self.battery:
            volts = (0.0 if self.gauge_fault else self.battery_volts - 0.02 - 0.35 * steering, 6.02 - 0.08 * steering, 5.03, 3.31)
        else:
            volts = (0.2, 4.6, 4.93, 3.31)
        steps = [3.3 / 4095 * divider for divider in (2.8, 2.0, 2.0, 2.0)]
        return tuple(step * max(0, round((v + self._random.gauss(0, 0.006)) / step)) for v, step in zip(volts, steps))

    # --- detectors, states, steering --------------------------------------------------------------

    def _reset_detectors(self) -> None:
        self._above = self._below = 0.0
        self._highest, self._apogee = -1e9, False
        self._quiet, self._band = 0.0, None

    def _reset_controller(self) -> None:
        self._integral, self._last_tilt = [0.0, 0.0], None

    def _enter(self, state: FlightState) -> None:
        self._state, self._in_state = state, 0.0
        if state in (APOGEE, ERROR):
            self._centre()
        if state == DESCENT:
            self._release()
        elif state == ERROR:
            self._stow()
        elif state == LANDED:
            self._close_log()

    def _control(self, dt: float) -> None:
        state = self._state
        self._in_state += dt
        if state == ARMED:
            self._above = self._above + dt if math.hypot(*self._accel) > 15.0 else 0.0
            if self._above >= 0.0999:
                self._enter(BOOST)
        elif state in (BOOST, COAST):
            # The firmware feeds this once a millisecond, so its "five samples" are over within one step here. It latches in BOOST already.
            self._highest = max(self._highest, self._altitude)
            self._apogee = self._apogee or self._climb < -1.0 or self._altitude < self._highest - 3.0
            if state == COAST:
                if self._apogee or self._in_state >= 30.0:
                    self._enter(APOGEE)
            else:
                self._below = self._below + dt if self._accel[2] < 0.0 else 0.0
                if self._below >= 0.1499 or self._in_state >= 6.0:
                    self._enter(COAST)
        elif state == APOGEE:
            self._enter(DESCENT)
        elif state == DESCENT:
            low, high = self._band or (self._altitude, self._altitude)
            self._band = low, high = min(low, self._altitude), max(high, self._altitude)
            if math.hypot(*self._gyro) > math.degrees(0.2) or high - low > 2.0:
                self._band, self._quiet = (self._altitude, self._altitude), 0.0
            else:
                self._quiet += dt
                if self._quiet >= 5.0:
                    self._enter(LANDED)

        if self._state in (BOOST, COAST):
            self._command = self._steer(dt)
            self._deflect(*self._command, self._slew * dt, dt)
        elif self._state == IDLE and self._jog is not None:
            self._deflect(*self._jog, self._slew * dt, dt)
        if self._sweeping():
            # This writes in every pass of the loop, so with version 1 it wins over a jog, which writes once a millisecond and is back afterwards.
            t = 4.0 - 1e-6 * (self._test[1] - self._now)
            u = t % 2.0
            target = 10.0 * u if u < 0.5 else 5.0 - 10.0 * (u - 0.5) if u < 1.5 else -5.0 + 10.0 * (u - 1.5)
            self._deflect(target if t < 2.0 else 0.0, 0.0 if t < 2.0 else target, 10.0, dt)

    @property
    def _slew(self) -> float:
        return TILT_SLEW if self._mount[0] == MOUNT_POLAR else SLEW

    def _steer(self, dt: float) -> tuple[float, float]:
        """pid_controller.cpp: nozzle x answers to the tilt about body y, nozzle y to the one about body x."""
        w, x, y, z = self._attitude
        tilt = (math.degrees(2 * (w * y - x * z)), math.degrees(2 * (w * x + y * z)))
        command = []
        for k, (kp, ki, kd) in enumerate(self._gains):
            self._integral[k] = clamp(self._integral[k] - ki * tilt[k] * dt, INTEGRAL_LIMIT)
            rate = (tilt[k] - self._last_tilt[k]) / dt if self._last_tilt else 0.0
            command.append(clamp(-kp * tilt[k] + self._integral[k] - kd * rate, self._mount.limit))
        self._last_tilt = tilt
        return command[0], command[1]

    # --- actuators ----------------------------------------------------------------------------------

    def _cal_key(self, servo: int) -> int | tuple[int, int]:
        return CHUTE if servo == CHUTE else (self._mount.kind, servo)

    def _cal(self, servo: int) -> Cal:
        return self._cals[self._cal_key(servo)]

    def _deflect(self, x: float, y: float, most: float, dt: float) -> None:
        """Steer towards a deflection of the nozzle, by no more than ``most`` deg."""
        self._angles = self._next_angles(x, y, most, self._mount.turn * dt)
        for servo in (J6, J7):
            if servo not in self._held:
                self._write_mount(servo)

    def _next_angles(self, x: float, y: float, most: float, most_turn: float) -> list[float]:
        (kind, limit, _), (first, second) = self._mount, self._angles
        if kind == MOUNT_XY:
            return [
                at if servo in self._held else at + clamp(clamp(angle, limit) - at, most)
                for servo, angle, at in ((J6, x, first), (J7, y, second))
            ]
        px, py = x, -y          # the end of the nozzle in body axes
        size = math.hypot(px, py)
        if size > limit:
            px, py, size = px * limit / size, py * limit / size, limit
        if J6 not in self._held:
            first += clamp(_plane(px, py, first, *self._turn_range()) - first, most_turn)
        if J7 not in self._held:        # whatever the plane is by now, the tilt in it is what comes closest
            r = math.radians(first)
            second += clamp(px * math.cos(r) + py * math.sin(r) - second, most)
        return [first, second]

    def _turn_range(self) -> list[float]:
        """Between which angles J6 can turn the plane of a polar mount without passing its limits."""
        cal = self._cal(J6)
        return sorted((_mount_angle(cal, cal.low), _mount_angle(cal, cal.high)))

    def _gimbal(self) -> tuple[float, float]:
        """What the firmware takes the deflection of the nozzle to be."""
        return polar_nozzle(*self._angles) if self._mount.kind == MOUNT_POLAR else tuple(self._angles)

    def _centre(self) -> None:
        self._let_go()
        self._angles = [0.0, 0.0]
        self._write_mount(J6)
        self._write_mount(J7)

    def _let_go(self) -> None:
        self._held -= {J6, J7}

    def _write_mount(self, servo: int) -> None:
        cal = self._cal(servo)
        self._write_servo(servo, cal.a + cal.c * self._angles[servo - J6] * cal.b)

    def _write_servo(self, servo: int, angle: float) -> None:
        """Version 1 hands whole degrees to the servo library, version 2 has steps of a few hundredths, and limits."""
        if self.firmware == 1:
            self._signal[servo] = 0.0 if math.isnan(angle) else float(int(min(180.0, max(0.0, angle))))
        elif not math.isnan(angle):
            cal = self._cal(servo)
            self._signal[servo] = round(min(cal.high, max(cal.low, angle)), 2)
        self.rocket.drive(servo, self._signal[servo])

    def _read_back(self, servo: int) -> None:
        """Take for the angle of the mount what the calibration makes of where a servo is held."""
        self._angles[servo - J6] = _mount_angle(self._cal(servo), self._signal[servo])

    def _stowed(self) -> bool:
        return abs(self._signal[CHUTE] - self._cal(CHUTE).a) <= 0.5

    def _stow(self) -> None:
        self._write_servo(CHUTE, self._cal(CHUTE).a)
        self._released = False
        self._held.discard(CHUTE)

    def _release(self) -> None:
        self._write_servo(CHUTE, self._cal(CHUTE).b)
        self._released = True
        self._held.discard(CHUTE)

    # --- telemetry -----------------------------------------------------------------------------------

    def _send(self, message) -> None:
        self._out += encode_frame(message.TYPE, message.pack(), self.firmware)

    def _millis(self) -> int:
        return (self._now - self._power_at) // 1000 & 0xFFFFFFFF

    def _flags(self) -> int:
        deployed = self._released if self.firmware == 1 else not self._stowed()
        return (
            m.FLAG_ARMED * (self._state not in (IDLE, ERROR)) | m.FLAG_DEPLOYED * deployed | m.FLAG_SD_OK * self._card_ok
            | m.FLAG_LOW_BATT * (1.0 < self._rails[0] < LOW_BATTERY) | m.FLAG_SENSOR_ERR * (not (self._imu_ok and self._baro_ok))
            | m.FLAG_TVC_ACTIVE * (self._state in (BOOST, COAST))
        )

    def _send_telemetry(self) -> None:
        w, *xyz = self._attitude
        scale = -m.QUAT_SCALE if w < 0 else m.QUAT_SCALE
        gimbal_x, gimbal_y = self._gimbal()
        self._send(m.TelemFast(
            t_ms=self._millis(), q_xyz=tuple(_i16(scale * v) for v in xyz), gyro=tuple(_i16(rate / m.GYRO_LSB_DPS) for rate in self._gyro),
            gimbal_x=_i16(100 * gimbal_x), gimbal_y=_i16(100 * gimbal_y), alt_dm=_i16(10 * self._altitude),
            state=self._state, flags=self._flags(),
        ))
        self._send(m.TelemImu(t_ms=self._millis(), accel=self._accel_steps))

    def _send_status(self) -> None:
        self._rails = self._read_rails()
        self._send(m.TelemStatus(
            self._millis(), *(int(1000 * volts) for volts in self._rails), temp_cC=_i16(100 * self._temperature), vz_cms=_i16(100 * self._climb),
            alt_max_dm=_i16(10 * self._highest) if self._highest > -1e8 else 0,
            loop_us_max=min(65535, max(self._slowest, self._random.randint(300, 700))),
            log_state=1 if self._logging else 0 if self._card_ok else 2, flags=self._flags(),
        ))
        self._slowest = 0

    # --- commands ---------------------------------------------------------------------------------------

    def _next_frame(self) -> tuple[int, bytes] | None:
        """The parser of the firmware. Unlike that of the ground station it does not search a damaged frame for the beginning of the next one."""
        data = self._received
        while (start := data.find(bytes((SYNC0, SYNC1)))) >= 0:
            del data[:start]
            if len(data) < 3:
                return None
            length = data[2]
            if length > MAX_PAYLOAD:
                del data[:3]
                continue
            if len(data) < FRAME_OVERHEAD + length:
                return None
            body, crc = bytes(data[2:5 + length]), int.from_bytes(data[5 + length:7 + length], "little")
            del data[:FRAME_OVERHEAD + length]
            if crc16_ccitt(body) == crc and body[2] == self.firmware:
                return body[1], body[3:]
        del data[:len(data) - data.endswith(bytes((SYNC0,)))]
        return None

    def _ack(self, kind: int, status: AckStatus = OK) -> None:
        self._send(m.Ack(kind, status))

    def _handle(self, kind: int, payload: bytes) -> None:
        """commands.cpp and AppActions. A status of None: the answer comes when the main loop goes on."""
        status = self._answer(kind, payload)
        if status is not None:
            self._ack(kind, status)

    def _answer(self, kind: int, payload: bytes) -> AckStatus | None:
        def fields(form: str) -> tuple | None:      # a payload of any other length counts as unreadable
            return struct.unpack(form, payload) if len(payload) == struct.calcsize(form) else None

        match kind:
            case MsgType.CMD_PING:
                return OK
            case MsgType.CMD_ARM:
                return self._arm() if fields("<I") == (m.ARM_MAGIC,) else AckStatus.BAD_MAGIC
            case MsgType.CMD_DISARM:
                return self._disarm()
            case MsgType.CMD_DEPLOY_TEST:
                if fields("<I") != (m.DEPLOY_MAGIC,):
                    return AckStatus.BAD_MAGIC
                if self._state != IDLE:
                    return WRONG_STATE
                self._release()
                self._restow_at = self._now + 3_000_000
                return OK
            case MsgType.CMD_STATUS_REQ:
                self._status_wanted = True
                return OK
            case MsgType.CMD_PID_SET:       # in every state, and whatever the numbers are
                if (got := fields("<B3f")) is None or got[0] > 1:
                    return BAD_PARAM
                self._gains[got[0]] = got[1:]
                return OK
            case MsgType.CMD_PID_GET:
                if (got := fields("<B")) is None or got[0] > 1:
                    return BAD_PARAM
                self._send(m.PidGains(got[0], *self._gains[got[0]]))
                return OK
            case MsgType.CMD_SERVO_TEST:
                return BAD_PARAM if (got := fields("<Bh")) is None else self._servo_test(*got)
            case MsgType.CMD_GIMBAL_JOG:
                if (got := fields("<hh")) is None:
                    return BAD_PARAM
                if self._state != IDLE:
                    return WRONG_STATE
                if self._sweep_forbids():
                    return BUSY
                self._let_go()
                self._jog = [got[0] / 100, got[1] / 100]        # more than the limit is acknowledged too, and cut off
                return OK
            case MsgType.CMD_ALT_ZERO:
                if self._state not in (IDLE, ERROR):
                    return WRONG_STATE
                if not self._baro_ok:
                    return BUSY
                self._ground = self._pressure
                self._reset_detectors()
                self._calibrate_gyro()
                return OK
            case MsgType.CMD_TELEM_RATE:    # only the radio listens to it
                return OK if (got := fields("<B")) is not None and 1 <= got[0] <= 50 else BAD_PARAM
            case MsgType.CMD_LOG_LIST:
                return self._list_logs()
            case MsgType.CMD_LOG_READ:
                return BAD_PARAM if (got := fields("<H")) is None else self._read_log(*got)
            case MsgType.CMD_TEST_RUN:
                return BAD_PARAM if (got := fields("<B")) is None else self._run_test(*got)
            case MsgType.CMD_TEST_LIST:
                for number, name in enumerate(TEST_NAMES):
                    self._send_test(number, TestVerdict.SKIP, name)
                return OK
            case MsgType.CMD_CAL_GET if self.firmware > 1:
                if (got := fields("<B")) is None or got[0] not in (CHUTE, J6, J7):
                    return BAD_PARAM
                *cal, low, high = self._cal(got[0])
                stored = m.STORED if self._cal_key(got[0]) in self._stored else 0
                self._send(m.CalData(got[0], stored, *cal, round(100 * low), round(100 * high)))
                return OK
            case MsgType.CMD_CAL_SET if self.firmware > 1:
                return BAD_PARAM if (got := fields("<B3f2H")) is None else self._set_cal(*got)
            case MsgType.CMD_MOUNT_GET if self.firmware > 1:
                self._send(m.MountData(self._mount.kind, m.STORED if "mount" in self._stored else 0, *self._mount[1:]))
                return OK
            case MsgType.CMD_MOUNT_SET if self.firmware > 1:
                return BAD_PARAM if (got := fields("<B2f")) is None else self._set_mount(Mount(*got))
            case MsgType.CMD_SERVO_RAW if self.firmware > 1:
                return BAD_PARAM if (got := fields("<BH")) is None else self._hold_servo(*got)
        return AckStatus.UNKNOWN_CMD

    def _arm(self) -> AckStatus | None:
        if self._state != IDLE or not (self._imu_ok and self._baro_ok):
            return WRONG_STATE
        if self._sweep_forbids():
            self._test = None
            self._send_test(SWEEP, TestVerdict.FAIL, "stopped by arming")
        self._reset_detectors()
        self._reset_controller()
        self._jog = None
        self._centre()
        if self.firmware > 1:       # version 1 leaves the parachute servo wherever a test has put it
            self._restow_at = None
            self._stow()
        self._enter(ARMED)

        def armed() -> None:
            self._open_log()
            self._ack(MsgType.CMD_ARM)

        self._block(self._random.randint(70_000, 90_000) if self._card_ok else LOOP, armed)      # reserving 64 MB on the card
        return None

    def _disarm(self) -> AckStatus | None:
        if self._state in (IDLE, LANDED):       # after a landing it says OK and stays there
            return OK
        if self._state == ERROR:
            self._enter(IDLE)
            return OK
        if self._state != ARMED:
            return WRONG_STATE
        self._enter(IDLE)
        self._block(12_000 if self._logging else LOOP, lambda: self._ack(MsgType.CMD_DISARM))
        self._close_log()
        return None

    def _sweeping(self) -> bool:
        return self._test is not None and self._test[0] == SWEEP

    def _sweep_forbids(self) -> bool:
        """Version 2 keeps everything else off the nozzle during a sweep; with version 1 they get in each other's way."""
        return self.firmware > 1 and self._sweeping()

    def _servo_test(self, servo: int, angle: int) -> AckStatus:
        if self._state != IDLE:
            return WRONG_STATE
        if servo == CHUTE:
            self._write_servo(CHUTE, angle / 100)
            self._released = False      # version 1 says that the parachute is held, whatever the angle
            self._held.add(CHUTE)
        elif servo in (J6, J7):         # x or y of the nozzle, whatever the servo does
            if self._sweep_forbids():
                return BUSY
            if self._mount.kind == MOUNT_POLAR:
                self._let_go()
            self._held.discard(servo)
            self._jog = self._jog or [0.0, 0.0]
            self._jog[servo - J6] = angle / 100
        else:
            return BAD_PARAM
        return OK

    def _set_cal(self, servo: int, a: float, b: float, c: float, low_cdeg: int, high_cdeg: int) -> AckStatus | None:
        if self._state != IDLE:
            return WRONG_STATE
        if servo not in (CHUTE, J6, J7) or not all(map(math.isfinite, (a, b, c))) or high_cdeg > 18000 or high_cdeg - low_cdeg < 1000:
            return BAD_PARAM
        low, high = low_cdeg / 100, high_cdeg / 100

        def within(angle: float) -> bool:
            return low <= round(angle, 3) <= high       # 96.7 comes as 96.69999695

        if servo == CHUTE:
            fine = within(a) and within(b) and abs(a - b) >= 10
        else:
            fine = within(a) and 0.2 <= b <= 12 and abs(c) == 1
        if not fine:
            return BAD_PARAM
        # The servo goes at once to where its present task lies now. One that is held at an angle stays, and so does a parachute that is not
        # stowed, unless that is past the new limits.
        stowed = self._stowed()
        self._cals[self._cal_key(servo)] = cal = Cal(a, b, 0.0 if servo == CHUTE else c, low, high)
        if servo == CHUTE and stowed:
            self._stow()
        elif servo == CHUTE or servo in self._held:
            self._write_servo(servo, self._signal[servo])
            if servo != CHUTE:
                self._read_back(servo)
        else:
            if self._cal_key(servo) == (MOUNT_POLAR, J6):       # the plane cannot stay where the servo does not reach any more
                first, last = self._turn_range()
                self._angles[0] = min(last, max(first, self._angles[0]))
            self._write_mount(servo)
        return self._store(self._cal_key(servo), cal, MsgType.CMD_CAL_SET)

    def _set_mount(self, mount: Mount) -> AckStatus | None:
        if self._state != IDLE:
            return WRONG_STATE
        if mount.kind not in (MOUNT_XY, MOUNT_POLAR) or not (1 <= mount.limit <= 15 and 30 <= mount.turn <= 2000):
            return BAD_PARAM
        if self._sweep_forbids():
            return BUSY
        self._mount, self._jog = mount, None
        self._centre()
        return self._store("mount", mount, MsgType.CMD_MOUNT_SET)

    def _store(self, key, value: Cal | Mount, command: MsgType) -> None:
        """Write to the EEPROM and answer. What cannot be stored applies all the same, until the board is switched off."""
        if self.storage_fault:
            self._stored.discard(key)
        else:
            self._stored.add(key)
            self._eeprom[key] = value
        self._block(12_000, lambda: self._ack(command, OK if key in self._stored else AckStatus.STORAGE_FAILED))

    def _hold_servo(self, servo: int, angle: int) -> AckStatus:
        if self._state != IDLE:
            return WRONG_STATE
        if servo not in (CHUTE, J6, J7) or not self._cal(servo).low <= angle / 100 <= self._cal(servo).high:
            return BAD_PARAM
        if servo == CHUTE:
            self._restow_at = None
        elif self._sweep_forbids():
            return BUSY
        self._write_servo(servo, angle / 100)
        self._held.add(servo)
        if servo != CHUTE:
            self._read_back(servo)
        return OK

    # --- built-in tests ----------------------------------------------------------------------------------

    def _send_test(self, number: int, verdict: TestVerdict, detail: str) -> None:
        self._send(m.TestResult(number, verdict, detail[:22]))      # the firmware keeps the last byte for the zero

    def _run_test(self, number: int) -> AckStatus:
        if self._state not in (IDLE, ERROR) or (number >= SWEEP and self._state != IDLE):
            return WRONG_STATE
        if number >= len(TEST_NAMES):
            return BAD_PARAM
        if self._test is not None:
            return BUSY
        size, spin = math.hypot(*self._accel), math.radians(math.hypot(*self._gyro))
        rails = self._read_rails()
        card = self._card_ok and self.card
        instant = {
            0: lambda: (self._baro_ok, f"{self._pressure / 1000:.1f}kPa {self._temperature:.1f}C" if self._baro_ok else "out of range / dead"),
            1: lambda: (self._imu_ok and abs(size - 9.81) < 1.5 and spin < 0.3, f"|a|={size:.2f} |g|={spin:.2f}"),
            2: lambda: (self._card_ok, "card mounted" if self._card_ok else "no card"),
            3: lambda: (False, "nrf24 down"),
            4: lambda: (3.0 < rails[3] < 3.6 and 4.5 < rails[2] < 5.5, "/".join(f"{volts:.1f}" for volts in rails) + "V"),
            7: lambda: (False, "open failed" if self._card_ok else "no card"),
        }
        if number in instant and not (number == 7 and card):
            passed, detail = instant[number]()
            self._send_test(number, TestVerdict.PASS if passed else TestVerdict.FAIL, detail)
            return OK
        rate, some_time = self._random.uniform(9.0, 19.0), self._random.randrange(2_000, 60_000)     # MB/s, us
        running, micros, passed, detail = {
            5: ("watching INT pin", some_time, self._baro_ok, "INT_BARO pulsing" if self._baro_ok else "no INT edge in 300ms"),
            6: ("watching INT pin", LOOP, self._imu_ok, "INT1 (gyro drdy) ok" if self._imu_ok else "no INT1 edge in 300ms"),
            7: ("writing 256 KB", round(0.25e6 / rate), True, f"{rate:.2f} MB/s"),
            8: ("sweeping X then Y", 4_000_000, True, "sweep complete (verify!)"),
            9: ("3 chirps", 600_000, True, "chirped (audible?)"),
            10: ("R G B W", 1_200_000, True, "R G B W shown"),
        }[number]
        if number == SWEEP and self.firmware > 1:
            self._jog = None
            self._centre()
        self._send_test(number, TestVerdict.RUNNING, running)
        self._test = (number, self._now + (micros if passed else 301_000), TestVerdict.PASS if passed else TestVerdict.FAIL, detail)
        return OK

    # --- SD card --------------------------------------------------------------------------------------------

    def _log(self, number: int) -> bytes:
        """What is in ``flightNNN.bin``. One that was never closed goes on with what the card held there before, here an older log."""
        data = self._files[number]
        if data is None:
            data = self._files[number] = bytearray(_earlier_flight())
        if number not in self._torn:
            return bytes(data)
        older = _earlier_flight()
        return (bytes(data) + older * (RESERVED // len(older) + 1))[:RESERVED]

    def _present(self) -> list[int]:
        return sorted(self._files) if self.card else []

    def _list_logs(self) -> AckStatus | None:
        if self._state not in (IDLE, ERROR) or not self._card_ok:
            return WRONG_STATE
        for index, number in enumerate(self._present()):
            size = RESERVED if number in self._torn else len(self._files[number] or self._log(number))
            self._send(m.LogInfo(index, size, f"flight{number:03d}.bin"))
        self._block(1000 * OPEN_FILE, lambda: self._ack(MsgType.CMD_LOG_LIST))
        return None

    def _read_log(self, index: int) -> AckStatus | None:
        if self._state not in (IDLE, ERROR) or not self._card_ok:
            return WRONG_STATE
        if self._transfer is not None:
            return BUSY
        present = self._present()
        found = index < len(present)

        def opened() -> None:
            if found:
                self._transfer = _Transfer(index, self._log(present[index]), self._now)
            self._ack(MsgType.CMD_LOG_READ, OK if found else BAD_PARAM)

        self._block(OPEN_FILE * (present[index] + 1 if found else 1000), opened)
        return None

    def _stream_log(self, until: int) -> None:
        if self._transfer is None:
            return
        if self._then is not None:      # the main loop is busy with something else
            self._transfer.sent_at = until
            return
        if not self.card:       # what cannot be read looks like the end of the file, with a checksum that fits what has been sent
            self._transfer.data = self._transfer.data[:self._transfer.sent]
        if not self._transfer.send(until, self._out, self.firmware):
            self._transfer = None

    def _open_log(self) -> None:
        if self._card_ok and self.card:
            self._log_number = next(number for number in range(1000) if number not in self._files)
            self._files[self._log_number] = bytearray()
            self._logging, self._rows, self._record_at = True, [], float(self._now)
            self._remember()

    def _remember(self) -> None:
        """One point of the curves from which the records are made, on the clock of this simulation."""
        true = [math.degrees(self.rocket.rate[k]) + self._gyro_bias[k] for k in range(3)] if self._imu_ok else (0.0, 0.0, 0.0)
        felt = self.rocket.force
        if self.frozen:
            true, felt = self._gyro, self._accel
        self._rows.append((
            self._now, *felt, *true, *self._attitude, *self._command,
            self._pressure, 100 * self._temperature, 100 * self._altitude, 100 * self._climb, self._state, self._flags(),
            0.0 if self.frozen else 0.03 + self.rocket.rough[1], 0.0 if self.frozen else 0.28 + self.rocket.rough[0],
        ))
        if len(self._rows) >= 200:
            self._flush_log()

    def _flush_log(self) -> None:
        """Records of the last rows, one for each tick of the control loop, which takes a little more than a millisecond."""
        rows = np.array(self._rows)
        span = rows[-1, 0] - self._record_at
        if len(rows) < 2 or span <= 0:
            return
        at = self._record_at + np.append(0.0, np.cumsum(self._numpy.integers(1000, 1100, int(span / 1000) + 1)))
        at, self._record_at = at[at < rows[-1, 0]], float(at[at >= rows[-1, 0]][0])
        after = np.clip(np.searchsorted(rows[:, 0], at, "right"), 1, len(rows) - 1)
        part = ((at - rows[after - 1, 0]) / (rows[after, 0] - rows[after - 1, 0]))[:, None]
        smooth = rows[after - 1, 1:13] + part * (rows[after, 1:13] - rows[after - 1, 1:13])
        held = rows[np.searchsorted(rows[:, 0], at, "right") - 1, 13:]
        noise = self._numpy.normal(size=(len(at), 6))
        quaternion = smooth[:, 6:10] / np.linalg.norm(smooth[:, 6:10], axis=1, keepdims=True)
        quaternion *= np.where(quaternion[:, :1] < 0, -m.QUAT_SCALE, m.QUAT_SCALE)

        records = np.zeros(len(at), SD_RECORD)
        records["magic"], records["seq"] = 0x4C45, (self._log_seq + np.arange(len(at))) % 65536
        records["t_us"] = (at - self._power_at) % 2**32
        records["accel"] = np.clip(np.rint((smooth[:, :3] + noise[:, :3] * held[:, 6:7]) / ACCEL_RAW), -32768, 32767)
        records["gyro"] = np.clip(np.rint((smooth[:, 3:6] + noise[:, 3:] * held[:, 7:8]) / GYRO_RAW), -32768, 32767)
        records["quaternion"], records["gimbal"] = quaternion[:, 1:], 100 * np.nan_to_num(smooth[:, 10:12])
        records["pressure"], records["temperature"], records["altitude"] = held[:, 0], held[:, 1], held[:, 2]
        records["climb"], records["state"], records["flags"] = np.clip(held[:, 3], -32768, 32767), held[:, 4], held[:, 5]
        for row in rows[:-1][rows[:-1, 17] == APOGEE]:     # it lasts one tick, so it is in exactly one record
            records["state"][min(np.searchsorted(at, row[0]), len(at) - 1)] = APOGEE
        self._log_seq += len(at)
        if self.card:       # nothing on board notices when the card is pulled out
            self._files[self._log_number] += records.tobytes()
        self._rows = self._rows[-1:]

    def _close_log(self) -> None:
        if self._logging:
            self._remember()
            self._flush_log()
            self._logging = False
            if not self.card:
                self._torn.add(self._log_number)


class _Transfer:
    """A log on its way to the ground station."""

    def __init__(self, index: int, data: bytes, now: int):
        self.index, self.data, self.sent_at = index, data, now
        self.sent, self.crc = 0, 0

    def send(self, until: int, out: bytearray, version: int) -> bool:
        """Append the frames that fit into the time until then. Returns whether there is more to come."""
        count = (until - self.sent_at) // CHUNK
        self.sent_at += count * CHUNK
        whole = min(count, (len(self.data) - self.sent) // m.LOG_CHUNK_DATA)
        if whole:
            part = self.data[self.sent:self.sent + whole * m.LOG_CHUNK_DATA]
            out += _chunk_frames(self.index, self.sent // m.LOG_CHUNK_DATA, part, version)
            self.crc = zlib.crc32(part, self.crc)
            self.sent += len(part)
        if whole == count:
            return True
        if rest := self.data[self.sent:]:
            out += encode_frame(MsgType.LOG_CHUNK, m.LogChunk(self.index, self.sent // m.LOG_CHUNK_DATA & 0xFFFF, rest).pack(), version)
        out += encode_frame(MsgType.LOG_END, m.LogEnd(self.index, zlib.crc32(rest, self.crc)).pack(), version)
        return False


_CRC_TABLE = np.array([crc16_ccitt(bytes((byte,)), 0) for byte in range(256)], np.uint16)


def _chunk_frames(index: int, first: int, data: bytes, version: int) -> bytes:
    """LOG_CHUNK frames of full length, all at once: a flight has more than a hundred thousand of them."""
    payload = np.frombuffer(data, np.uint8).reshape(-1, m.LOG_CHUNK_DATA)
    frames = np.empty((len(payload), FRAME_OVERHEAD + 4 + m.LOG_CHUNK_DATA), np.uint8)
    frames[:, :7] = (SYNC0, SYNC1, 4 + m.LOG_CHUNK_DATA, MsgType.LOG_CHUNK, version, index & 0xFF, index >> 8)
    number = first + np.arange(len(payload))
    frames[:, 7], frames[:, 8], frames[:, 9:-2] = number & 0xFF, number >> 8 & 0xFF, payload
    crc = np.full(len(payload), 0xFFFF, np.uint16)
    for column in frames[:, 2:-2].T:
        crc = (crc << 8) ^ _CRC_TABLE[(crc >> 8) ^ column]
    frames[:, -2], frames[:, -1] = crc & 0xFF, crc >> 8
    return frames.tobytes()


@lru_cache(maxsize=1)
def _earlier_flight() -> bytes:
    """A good flight of some other day, with the linkage that the firmware expects."""
    board = SimBoard(seed=20, linkage_x=DEFAULT_CAL[MOUNT_XY, J6][:3], linkage_y=DEFAULT_CAL[MOUNT_XY, J7][:3])
    board._files = {}
    board.write(encode_frame(MsgType.CMD_ARM, m.CmdArm().pack()))
    board.advance(3.0)
    board.launch()
    while board.state != LANDED:
        board.advance(1.0)
    return bytes(board._files[0])


def _mount_angle(cal: Cal, servo_angle: float) -> float:
    """The angle of the mount at which a calibration has its servo there."""
    return (servo_angle - cal.a) / (cal.c * cal.b)


def _plane(px: float, py: float, r: float, low: float, high: float) -> float:
    """Where the plane of a polar mount, now at ``r``, has to go for a nozzle whose end is at (px, py). deg, between low and high.

    The plane is the same after half a turn, with the tilt to its other side. So it never needs more than a quarter,
    except where a stop is in the way.
    """
    if math.hypot(px, py) <= SMALL:
        return r
    near = r + math.remainder(math.degrees(math.atan2(py, px)) - r, 180.0)
    if abs(near - r) < 1e-6:
        return r
    past = max(low - near, near - high)
    if past > OVERSHOOT:
        flipped = near - math.copysign(180.0, near - low)       # towards the range, from above it or from below
        if max(low - flipped, flipped - high) < past - BETTER:
            near = flipped
    return min(high, max(low, near))


def _i16(value: float) -> int:
    """SaturateI16 of the firmware: cut off, not rounded. What is not a number becomes 0."""
    return 0 if value != value else int(max(-32768.0, min(32767.0, value)))


def _pressure_at(height: float) -> float:
    return PAD_PRESSURE * (1 - height / 44330.0) ** 5.255


def _altitude_of(pressure: float, ground: float) -> float:
    return 44330.0 * (1 - (pressure / ground) ** 0.1902949)
