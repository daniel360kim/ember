"""The simulated flight computer behaves as the firmware does. Everything here goes through bytes, as over USB."""

from __future__ import annotations

import math
import statistics
import struct
import zlib

import numpy as np
import pytest

from ember_gs_sim import rocket
from ember_gs_sim.board import SD_RECORD, SimBoard
from ember_proto import messages as m
from ember_proto.framing import FrameParser, encode_frame
from ember_proto.messages import AckStatus, FlightState, MsgType

STRAIGHT = dict(linkage_x=(90.0, 6.0, 1.0), linkage_y=(90.0, 6.0, 1.0))     # what the firmware assumes
IDLE, ARMED, BOOST, COAST, APOGEE, DESCENT, LANDED, ERROR = FlightState
OK, BAD_MAGIC, WRONG_STATE, BAD_PARAM, UNKNOWN_CMD, BUSY, _, STORAGE_FAILED = AckStatus
CHUTE, J6, J7 = 0, 1, 2
X, Y = J6, J7       # with an XY mount
XY, POLAR = m.MOUNT_XY, m.MOUNT_POLAR
PASS, FAIL, _, RUNNING = m.TestVerdict


TELEMETRY = m.TelemFast, m.TelemImu, m.TelemStatus, m.TelemServo


class Bench:
    """One board and the parser of the ground station."""

    def __init__(self, **options):
        self.board = SimBoard(**options)
        self.parser = FrameParser(versions=(self.board.firmware,))

    def run(self, seconds: float) -> list:
        frames = self.parser.feed(self.board.advance(seconds))
        assert not (self.parser.crc_errors or self.parser.length_errors or self.parser.version_errors)
        return [m.decode(frame.type, frame.payload) for frame in frames]

    def say(self, *commands, wait: float = 0.02) -> list:
        """Send commands at once and return what the board sends in the time after."""
        self.board.write(b"".join(encode_frame(command.TYPE, command.pack(), self.board.firmware) for command in commands))
        return self.run(wait)

    def ask(self, command, wait: float = 0.02) -> tuple[AckStatus, list]:
        """The acknowledgement, and the messages before it without telemetry."""
        got = [message for message in self.say(command, wait=wait) if not isinstance(message, TELEMETRY)]
        at = next(k for k, message in enumerate(got) if isinstance(message, m.Ack))
        assert got[at].cmd == command.TYPE
        return AckStatus(got[at].status), got[:at]

    def ok(self, command, wait: float = 0.02) -> list:
        status, before = self.ask(command, wait)
        assert status == OK
        return before

    def last(self, seconds: float = 0.05) -> m.TelemFast:
        return only(self.run(seconds), m.TelemFast)[-1]

    def servo(self) -> m.TelemServo:
        return only(self.run(0.11), m.TelemServo)[-1]

    def calibrate(self, turn: float = 400.0) -> None:
        """Tell the board what its mount and its linkages really are."""
        if self.board.mount == "polar":
            self.ok(m.CmdMountSet(POLAR, 8, turn))
        for servo, linkage in self.board.rocket.linkage.items():
            reach = (400, 17600) if (self.board.mount, servo) == ("polar", J6) else (3000, 15000)
            self.ok(m.CmdCalSet(servo, *linkage, *reach))


def only(messages: list, kind: type) -> list:
    return [message for message in messages if isinstance(message, kind)]


def lean(q: tuple) -> tuple[float, float]:
    """As the ground station works it out, deg."""
    w, x, y, z = q
    up = 2 * (x * z - w * y), 2 * (w * x + y * z), 1 - 2 * (x * x + y * y)
    size, across = math.degrees(math.acos(max(-1.0, min(1.0, up[2])))), math.hypot(*up[:2]) or 1.0
    return -up[0] / across * size, -up[1] / across * size


def fly(bench: Bench, longest: float = 120.0) -> list:
    """Arm, launch and stay until it has landed."""
    bench.ok(m.CmdArm(), wait=0.2)
    got = bench.run(2.0)
    bench.board.launch()
    while longest > 0 and not (got and only(got, m.TelemFast)[-1].state == LANDED):
        got += bench.run(1.0)
        longest -= 1.0
    return got


def phases(messages: list) -> list[int]:
    states = [message.state for message in only(messages, m.TelemFast)]
    return [state for k, state in enumerate(states) if not k or state != states[k - 1]]


@pytest.fixture(params=[1, 2])
def bench(request) -> Bench:
    return Bench(firmware=request.param)


# --- telemetry ------------------------------------------------------------------------------


def test_telemetry_comes_in_step(bench):
    got = bench.run(10.0)
    fast, imu, status = (only(got, kind) for kind in (m.TelemFast, m.TelemImu, m.TelemStatus))
    assert len(fast) == len(imu) == 500 and len(status) == 10
    assert {b.t_ms - a.t_ms for a, b in zip(fast, fast[1:])} == {20}
    assert all(isinstance(got[got.index(a) + 1], m.TelemImu) for a in fast[:50])
    assert fast[0].t_ms > 5000 and {f.state for f in fast} == {IDLE} and {f.flags for f in fast} == {m.FLAG_SD_OK}
    assert statistics.mean(i.accel_g[2] for i in imu) == pytest.approx(1.0, abs=0.01)
    for k in range(3):
        assert len({i.accel[k] for i in imu}) > 3 and len({f.gyro[k] for f in fast}) > 3
    assert all(300 <= s.loop_us_max <= 700 and s.log_state == 0 and s.alt_max_dm == 0 for s in status)
    assert all(7900 < s.vbatt_mV < 8200 and 5900 < s.v6_mV < 6100 and 4900 < s.v5_mV < 5100 and 3200 < s.v3_mV < 3400 for s in status)


def test_barometer_noise():
    altitudes = [0.1 * f.alt_dm for f in only(Bench().run(60.0), m.TelemFast)]
    assert 0.04 < statistics.pstdev(altitudes) < 0.25 and max(map(abs, altitudes)) < 1.0


def test_same_seed_same_bytes_however_time_is_cut():
    def session(step: float) -> bytes:
        board = SimBoard(seed=5)
        out = b""
        for command in (m.CmdGimbalJog(300, -200), m.CmdArm()):
            board.write(encode_frame(command.TYPE, command.pack()))
            out += b"".join(board.advance(step) for _ in range(round(0.6 / step)))
        board.launch()
        return out + b"".join(board.advance(step) for _ in range(round(3.0 / step)))

    assert session(0.6) == session(0.01) == session(0.003)
    assert SimBoard(seed=6).advance(1.0) != SimBoard(seed=7).advance(1.0)


@pytest.mark.parametrize("to", [(10.0, 0.0), (0.0, 10.0), (-12.0, 7.0)])
def test_leaning_by_hand(to):
    bench = Bench()
    bench.board.lean = to
    moving = bench.run(0.2)
    got = bench.run(3.0)
    assert bench.board.lean == to and bench.board.true_lean == pytest.approx(to, abs=0.2)
    assert lean(only(got, m.TelemFast)[-1].quat) == pytest.approx(to, abs=0.6)
    x, y, z = np.mean([i.accel_g for i in only(got, m.TelemImu)[-50:]], axis=0)
    size = math.hypot(*to)
    assert (x, y) == pytest.approx([-math.sin(math.radians(size)) * v / size for v in to], abs=0.02)     # it feels up, away from the nose
    turn = np.median([f.gyro for f in only(moving, m.TelemFast)[2:]], axis=0) * m.GYRO_LSB_DPS
    assert turn[:2] == pytest.approx([-40 * to[1] / size, 40 * to[0] / size], abs=6)      # nose towards +x is a turn about +y


def test_heading_drifts_slowly():
    headings = [2 * math.degrees(math.asin(f.quat[3])) for f in only(Bench().run(120.0), m.TelemFast)]
    assert 0.05 < abs(headings[-1] - headings[0]) < 10


def test_without_battery(bench):
    bench.board.battery = False
    status = only(bench.run(1.0), m.TelemStatus)[-1]
    assert status.vbatt_mV == pytest.approx(200, abs=50) and status.v6_mV == pytest.approx(4600, abs=50)
    assert not status.flags & m.FLAG_LOW_BATT
    before = bench.board.nozzle
    bench.ok(m.CmdGimbalJog(400, 400))
    assert bench.last(0.5).gimbal_x == 400 and bench.board.nozzle == before     # the firmware does not know
    bench.board.battery = True
    bench.run(0.5)
    assert bench.board.nozzle != before
    bench.board.battery_volts = 6.4
    assert only(bench.run(1.0), m.TelemStatus)[-1].flags & m.FLAG_LOW_BATT


# --- commands -------------------------------------------------------------------------------


def test_simple_commands(bench):
    bench.ok(m.CmdPing())
    assert only(bench.say(m.CmdStatusReq()), m.TelemStatus)
    names = [r.detail for r in bench.ok(m.CmdTestList())]
    assert names[0] == "baro read" and names[8] == "gimbal sweep" and len(names) == 11
    (gains,) = bench.ok(m.CmdPidGet(1))
    assert (gains.axis, gains.kp, gains.ki, gains.kd) == pytest.approx((1, 0.8, 0.1, 0.15))
    bench.ok(m.CmdPidSet(1, 1.5, 0.25, 0.5))
    assert bench.ok(m.CmdPidGet(1)) == [m.PidGains(1, 1.5, 0.25, 0.5)]
    assert bench.ask(m.CmdPidGet(2))[0] == bench.ask(m.CmdPidSet(2, 1, 1, 1))[0] == BAD_PARAM
    assert bench.ask(m.CmdTelemRate(51))[0] == bench.ask(m.CmdTelemRate(0))[0] == BAD_PARAM
    bench.ok(m.CmdTelemRate(5))
    assert len(only(bench.run(1.0), m.TelemFast)) == 50
    assert bench.ask(m.CmdArm(1))[0] == bench.ask(m.CmdDeployTest(1))[0] == BAD_MAGIC
    assert bench.ask(m.CmdServoTest(3, 0))[0] == BAD_PARAM
    bench.ok(m.CmdDisarm())


def test_commands_wait_for_their_turn(bench):
    got = bench.say(*[m.CmdPing()] * 5, m.CmdPidGet(0))
    assert [type(message) for message in got if isinstance(message, (m.Ack, m.PidGains))] == [m.Ack] * 5 + [m.PidGains, m.Ack]


def test_payloads_and_frames_that_make_no_sense(bench):
    def raw(kind: int, payload: bytes = b"", version: int | None = None) -> list:
        bench.board.write(encode_frame(kind, payload, version or bench.board.firmware))
        return [(ack.cmd, ack.status) for ack in only(bench.run(0.02), m.Ack)]

    assert raw(0x3F) == [(0x3F, UNKNOWN_CMD)] and raw(MsgType.TELEM_FAST) == [(MsgType.TELEM_FAST, UNKNOWN_CMD)]
    assert raw(MsgType.CMD_ARM, b"\1") == [(MsgType.CMD_ARM, BAD_MAGIC)]
    for kind in ("PID_SET", "PID_GET", "SERVO_TEST", "GIMBAL_JOG", "TELEM_RATE", "LOG_READ", "TEST_RUN"):
        assert raw(MsgType[f"CMD_{kind}"]) == [(MsgType[f"CMD_{kind}"], BAD_PARAM)]
    assert raw(MsgType.CMD_PING, b"junk") == [(MsgType.CMD_PING, OK)]
    assert raw(MsgType.CMD_PING, version=3 - bench.board.firmware) == []

    ping = encode_frame(MsgType.CMD_PING, b"", bench.board.firmware)
    bench.board.write(ping[:3])
    assert not only(bench.run(0.1), m.Ack)
    bench.board.write(ping[3:])
    assert len(only(bench.run(0.1), m.Ack)) == 1
    bench.board.write(ping[:-1] + b"\0" + ping + ping)       # a damaged frame costs only itself
    assert len(only(bench.run(0.1), m.Ack)) == 2
    bench.board.write(b"\xeb\x90\x05" + 3 * ping)     # but the parser of the firmware swallows whatever the wrong length covers, here two of three
    assert len(only(bench.run(0.1), m.Ack)) == 1


def test_calibration_is_unknown_to_version_1():
    bench = Bench(firmware=1)
    for command in (m.CmdCalGet(0), m.CmdCalSet(1, 90, 6, 1), m.CmdServoRaw(1, 9000), m.CmdMountGet(), m.CmdMountSet()):
        assert bench.ask(command)[0] == UNKNOWN_CMD
    assert not only(bench.run(1.0), m.TelemServo)


def test_arming(bench):
    got = bench.run(0.5) + bench.say(m.CmdArm(), wait=0.3)
    fast = only(got, m.TelemFast)
    assert max(b.t_ms - a.t_ms for a, b in zip(fast, fast[1:])) > 60      # silent while the card makes room for the log
    ack = next(k for k, message in enumerate(got) if isinstance(message, m.Ack))
    assert {f.state for f in only(got[:ack], m.TelemFast)} == {IDLE} and {f.state for f in only(got[ack:], m.TelemFast)} == {ARMED}
    assert fast[-1].flags == m.FLAG_ARMED | m.FLAG_SD_OK
    assert only(bench.say(m.CmdStatusReq()), m.TelemStatus)[-1].log_state == 1
    refused = [m.CmdArm(), m.CmdDeployTest(), m.CmdServoTest(1, 0), m.CmdGimbalJog(), m.CmdAltZero(), m.CmdLogList(), m.CmdLogRead(), m.CmdTestRun(1)]
    if bench.board.firmware == 2:
        refused += [m.CmdCalSet(1, 90, 6, 1), m.CmdServoRaw(1, 9000), m.CmdMountSet()]
        assert len(bench.ok(m.CmdCalGet(1))) == len(bench.ok(m.CmdMountGet())) == 1
    for command in refused:
        assert bench.ask(command)[0] == WRONG_STATE
    bench.ok(m.CmdPidSet(0, 1, 0, 0))
    bench.ok(m.CmdDisarm(), wait=0.1)
    assert bench.last().state == IDLE and only(bench.say(m.CmdStatusReq()), m.TelemStatus)[-1].log_state == 0


def test_zero():
    bench = Bench()
    bench.board.restart()
    bench.run(700.0)      # the weather
    bench.ok(m.CmdAltZero())
    assert abs(bench.last(0.02).alt_dm) <= 3


# --- servos ---------------------------------------------------------------------------------


def test_jog_is_acknowledged_beyond_the_limit_and_cut_off(bench):
    way = [f.gimbal_x for f in only(bench.say(m.CmdGimbalJog(900, -300), wait=0.1), m.TelemFast)]
    now = bench.last()
    assert (now.gimbal_x, now.gimbal_y) == (500, -300) and any(0 < x < 500 for x in way)      # 200 deg/s
    bench.ok(m.CmdServoTest(Y, 125))
    now = bench.last(0.1)
    assert (now.gimbal_x, now.gimbal_y) == (500, 125)


def test_nozzle_follows_the_linkage_and_not_the_firmware():
    bench = Bench(firmware=1)
    bench.ok(m.CmdGimbalJog(200, 200), wait=0.5)
    assert bench.board.nozzle == pytest.approx(((102 - 96.5) / 4.8, -(102 - 84.0) / 5.4))
    bench.ok(m.CmdGimbalJog(10, 0), wait=0.5)        # 90.6 deg: version 1 cuts it to whole degrees
    assert bench.board.nozzle[0] == pytest.approx((90 - 96.5) / 4.8)


@pytest.mark.parametrize("firmware", [1, 2])
def test_parachute_servo(firmware):
    bench = Bench(firmware=firmware)
    assert bench.board.chute_angle == 30 and not bench.board.chute_released
    bench.ok(m.CmdDeployTest(), wait=0.1)
    assert 30 < bench.board.chute_angle < 118 and not bench.board.chute_released      # on its way
    assert bench.last(0.3).flags & m.FLAG_DEPLOYED and bench.board.chute_angle == 150 and bench.board.chute_released
    assert not bench.last(3.0).flags & m.FLAG_DEPLOYED and bench.board.chute_angle == 30 and not bench.board.chute_released
    bench.ok(m.CmdServoTest(CHUTE, 14060), wait=0.5)
    assert bench.board.chute_angle == (140 if firmware == 1 else 140.6) and bench.board.chute_released
    assert bool(bench.last().flags & m.FLAG_DEPLOYED) == (firmware == 2)      # version 1 says that it is stowed
    bench.ok(m.CmdArm(), wait=0.5)
    assert bench.board.chute_angle == (140 if firmware == 1 else 30)
    assert not bench.last().flags & m.FLAG_DEPLOYED


def test_servo_held_at_an_angle():
    bench = Bench()
    for servo, angle in ((X, 2999), (X, 15001), (CHUTE, 18001), (3, 9000)):
        assert bench.ask(m.CmdServoRaw(servo, angle))[0] == BAD_PARAM
    bench.ok(m.CmdDeployTest())
    bench.ok(m.CmdServoRaw(X, 11000))
    bench.ok(m.CmdServoRaw(CHUTE, 18000))
    now = bench.last(4.0)       # longer than the 3 s after which a deploy test stows
    assert bench.board.nozzle[0] == pytest.approx((110 - 96.5) / 4.8) and bench.board.chute_angle == 180 and now.flags & m.FLAG_DEPLOYED
    assert now.gimbal_x == pytest.approx(333, abs=1)     # what the calibration makes of it
    bench.ok(m.CmdServoTest(Y, 100), wait=0.5)      # the other axis
    assert bench.board.nozzle[0] == pytest.approx((110 - 96.5) / 4.8)
    bench.ok(m.CmdServoRaw(Y, 15000), wait=0.5)
    assert bench.board.nozzle[1] == -7.0        # its stop
    bench.ok(m.CmdServoTest(X, 0), wait=0.5)
    assert bench.board.nozzle[0] == pytest.approx((90 - 96.5) / 4.8)
    bench.ok(m.CmdServoRaw(X, 11000), wait=0.5)
    bench.ok(m.CmdArm(), wait=0.5)
    assert bench.board.nozzle[0] == pytest.approx((90 - 96.5) / 4.8)


@pytest.mark.parametrize("cal", [
    (X, math.nan, 6, 1), (X, 90, 6, math.inf), (X, 29, 6, 1, 3000, 15000), (X, 151, 6, 1, 3000, 15000), (X, 90, 0.19, 1), (X, 90, 12.1, 1),
    (X, 90, 6, 0), (Y, 90, 6, 0.5), (X, 90, 6, 1, 0, 18001), (X, 90, 6, 1, 8600, 9500), (X, 90, 6, 1, 15000, 3000),
    (CHUTE, -1, 100, 0), (CHUTE, 30, 181, 0), (CHUTE, 90, 99, 0), (CHUTE, 30, math.inf, 0), (CHUTE, 30, 150, 0, 3100, 18000),
    (CHUTE, 30, 150, 0, 0, 14900), (3, 90, 6, 1),
])
def test_calibrations_that_are_refused(cal):
    bench = Bench()
    assert bench.ask(m.CmdCalSet(*cal))[0] == BAD_PARAM
    assert bench.ok(m.CmdCalGet(X)) == [m.CalData(X, 0, 90.0, 6.0, 1.0, 3000, 15000)] and bench.ask(m.CmdCalGet(3))[0] == BAD_PARAM
    assert bench.ok(m.CmdCalGet(CHUTE)) == [m.CalData(CHUTE, 0, 30.0, 150.0, 0.0, 0, 18000)]


@pytest.mark.parametrize("cal", [(X, 31, 0.2, -1, 3000, 4000), (Y, 96.7, 12, 1, 9670, 18000), (CHUTE, 170, 20.1, 0, 2010, 17000)])
def test_calibrations_at_the_edge(cal):
    bench = Bench()
    bench.ok(m.CmdCalSet(*cal))
    (got,) = bench.ok(m.CmdCalGet(cal[0]))
    assert (got.servo, got.a, got.b, got.c, got.low_cdeg, got.high_cdeg) == pytest.approx(cal)


def test_calibration_in_practice():
    """Find out by looking at the nozzle how the linkage is, save it, and the nozzle does what it is told, also after a restart."""
    bench = Bench()
    for axis in (X, Y):
        seen = []
        for angle in (8000, 10000):
            bench.ok(m.CmdServoRaw(axis, angle), wait=0.5)
            seen.append(bench.board.nozzle[axis - X])
        ratio = 20 / (seen[1] - seen[0])
        bench.ok(m.CmdCalSet(axis, 80 - seen[0] * ratio, abs(ratio), math.copysign(1, ratio)))
    bench.ok(m.CmdCalSet(CHUTE, 25, 140, 7))
    assert bench.ok(m.CmdCalGet(Y)) == [m.CalData(Y, m.STORED, pytest.approx(84.0), pytest.approx(5.4), -1.0, 0, 18000)]
    assert bench.last(0.5).flags == m.FLAG_SD_OK and bench.board.chute_angle == 25      # what was stowed stays stowed
    bench.board.restart()
    bench.run(3.0)
    assert bench.ok(m.CmdCalGet(CHUTE)) == [m.CalData(CHUTE, m.STORED, 25.0, 140.0, 0.0)] and bench.board.chute_angle == 25
    for x, y in ((0, 0), (300, -450), (-125, 500)):
        bench.ok(m.CmdGimbalJog(x, y), wait=0.5)
        assert bench.board.nozzle == pytest.approx((x / 100, y / 100), abs=0.01)


def test_calibration_that_cannot_be_stored():
    bench = Bench()
    bench.board.storage_fault = True
    assert bench.ask(m.CmdCalSet(X, 96.5, 4.8, 1))[0] == STORAGE_FAILED
    assert bench.ok(m.CmdCalGet(X)) == [m.CalData(X, 0, 96.5, pytest.approx(4.8), 1.0)]       # applies all the same
    bench.board.restart()
    bench.run(3.0)
    assert bench.ok(m.CmdCalGet(X)) == [m.CalData(X, 0, 90.0, 6.0, 1.0, 3000, 15000)]


# --- limits of the servos ----------------------------------------------------------------------


def test_nothing_drives_a_servo_past_its_limits():
    bench = Bench()
    bench.ok(m.CmdCalSet(X, 90, 6, 1, 8000, 10500))
    bench.ok(m.CmdCalSet(CHUTE, 30, 150, 0, 2500, 15500))
    for command, servo in (
        (m.CmdServoRaw(X, 7999), None), (m.CmdServoRaw(X, 10501), None), (m.CmdServoRaw(CHUTE, 2499), None), (m.CmdServoRaw(CHUTE, 15501), None),
        (m.CmdServoRaw(X, 8000), 80), (m.CmdServoRaw(X, 10500), 105), (m.CmdGimbalJog(500, 0), 105), (m.CmdGimbalJog(-500, 0), 80),
    ):
        assert bench.ask(command, wait=0.5)[0] == (BAD_PARAM if servo is None else OK)
        assert servo is None or bench.board.horns[J6] == servo
    assert bench.last().gimbal_x == -500        # what it wants. What it gets is in TELEM_SERVO.
    assert bench.servo().angle_cdeg == (3000, 8000, 9000)
    for angle, there in ((18000, 155), (0, 25), (-500, 25), (4000, 40)):
        bench.ok(m.CmdServoTest(CHUTE, angle), wait=0.5)
        assert bench.board.chute_angle == there == bench.servo().angle_cdeg[0] / 100
    bench.ok(m.CmdTestRun(8))
    seen = [bench.run(0.02) and bench.board.horns[J6] for _ in range(220)]
    assert min(seen) == 80 and max(seen) == 105


def test_new_limits_bring_a_servo_back():
    bench = Bench()
    bench.ok(m.CmdServoRaw(X, 14000))
    bench.ok(m.CmdServoRaw(CHUTE, 17000), wait=0.5)
    bench.ok(m.CmdCalSet(X, 90, 6, 1, 3000, 12000), wait=0.5)
    bench.ok(m.CmdCalSet(CHUTE, 30, 150, 0, 0, 16000), wait=0.5)
    assert bench.board.horns == (160, 120, 90) and bench.last().gimbal_x == 500 and bench.servo().held == 0b011
    bench.ok(m.CmdGimbalJog(0, 500), wait=0.5)
    bench.ok(m.CmdCalSet(Y, 90, 6, 1, 3000, 11000), wait=0.5)
    assert bench.board.horns == (160, 90, 110)


def test_servo_telemetry():
    bench = Bench()
    got = only(bench.run(2.0), m.TelemServo)
    assert len(got) == 20 and {b.t_ms - a.t_ms for a, b in zip(got, got[1:])} == {100}
    assert {(s.angle_cdeg, s.held) for s in got} == {((3000, 9000, 9000), 0)}
    bench.ok(m.CmdGimbalJog(125, -300), wait=0.2)
    assert bench.servo().angle_cdeg == (3000, 9750, 7200)
    for command, held in (
        (m.CmdServoRaw(X, 9500), 0b010), (m.CmdServoRaw(Y, 9500), 0b110), (m.CmdServoTest(Y, 0), 0b010), (m.CmdServoRaw(CHUTE, 3000), 0b011),
        (m.CmdGimbalJog(0, 0), 0b001), (m.CmdDeployTest(), 0), (m.CmdServoTest(CHUTE, 9000), 0b001), (m.CmdServoRaw(X, 9000), 0b011),
        (m.CmdMountSet(XY, 5, 400), 0b001), (m.CmdServoRaw(Y, 9000), 0b101), (m.CmdArm(), 0),
    ):
        bench.ok(command, wait=0.15)
        assert bench.servo().held == held, command


# --- mounts --------------------------------------------------------------------------------------


def test_mount_of_a_new_board():
    bench = Bench(mount="polar")
    assert bench.ok(m.CmdMountGet()) == [m.MountData(XY, 0, 5.0, 400.0)] and bench.board.mount == "polar"       # nobody has told it yet
    with pytest.raises(ValueError, match="ball joint"):
        bench.board.mount = "ball joint"


@pytest.mark.parametrize("mount", [
    (2, 5, 400), (XY, 0.9, 400), (XY, 15.1, 400), (POLAR, 8, 29), (POLAR, 8, 2001), (POLAR, math.nan, 400), (POLAR, 8, math.inf),
])
def test_mounts_that_are_refused(mount):
    bench = Bench()
    assert bench.ask(m.CmdMountSet(*mount))[0] == BAD_PARAM and bench.ok(m.CmdMountGet()) == [m.MountData(XY, 0, 5.0, 400.0)]


def test_setting_the_mount():
    bench = Bench()
    bench.ok(m.CmdTestRun(8))
    assert bench.ask(m.CmdMountSet(POLAR, 8, 600))[0] == BUSY
    bench.run(4.0)
    bench.ok(m.CmdGimbalJog(300, 300))
    bench.ok(m.CmdServoRaw(Y, 12000), wait=0.5)
    bench.ok(m.CmdMountSet(POLAR, 8, 600), wait=0.5)
    now = bench.last(0.5)
    assert bench.board.horns == (30, 90, 90) and (now.gimbal_x, now.gimbal_y) == (0, 0) and bench.servo().held == 0     # the jog has ended, too
    assert bench.ok(m.CmdMountGet()) == [m.MountData(POLAR, m.STORED, 8.0, 600.0)]
    bench.board.restart()
    bench.run(3.0)
    assert bench.ok(m.CmdMountGet()) == [m.MountData(POLAR, m.STORED, 8.0, 600.0)]
    bench.board.storage_fault = True
    assert bench.ask(m.CmdMountSet(XY, 3, 400))[0] == STORAGE_FAILED
    assert bench.ok(m.CmdMountGet()) == [m.MountData(XY, 0, 3.0, 400.0)]        # applies all the same
    bench.ok(m.CmdGimbalJog(500, -500))
    now = bench.last(0.2)
    assert (now.gimbal_x, now.gimbal_y) == (300, -300)
    bench.board.restart()
    bench.run(3.0)
    assert bench.ok(m.CmdMountGet()) == [m.MountData(POLAR, m.STORED, 8.0, 600.0)]


def test_each_mount_has_its_calibrations():
    bench = Bench()
    bench.ok(m.CmdCalSet(J6, 96.5, 4.75, 1, 3000, 15000))
    bench.ok(m.CmdCalSet(CHUTE, 25, 140, 0))
    bench.ok(m.CmdMountSet(POLAR, 8, 400))
    assert bench.ok(m.CmdCalGet(J6)) == [m.CalData(J6, 0, 90.0, 1.0, 1.0, 0, 18000)]
    assert bench.ok(m.CmdCalGet(J7)) == [m.CalData(J7, 0, 90.0, pytest.approx(4.5), 1.0, 6700, 11300)]
    assert bench.ok(m.CmdCalGet(CHUTE)) == [m.CalData(CHUTE, m.STORED, 25.0, 140.0, 0.0, 0, 18000)]     # there is only one parachute
    bench.ok(m.CmdCalSet(J6, 97, 1, -1, 400, 17600))
    bench.board.restart()
    bench.run(3.0)
    assert bench.board.horns == (25, 97, 90)
    assert bench.ok(m.CmdCalGet(J6)) == [m.CalData(J6, m.STORED, 97.0, 1.0, -1.0, 400, 17600)]
    bench.ok(m.CmdMountSet(XY, 5, 400))
    assert bench.ok(m.CmdCalGet(J6)) == [m.CalData(J6, m.STORED, 96.5, 4.75, 1.0, 3000, 15000)]
    assert bench.ok(m.CmdCalGet(J7)) == [m.CalData(J7, 0, 90.0, 6.0, 1.0, 3000, 15000)] and bench.last(0.5) and bench.board.horns == (25, 96.5, 90)


def polar(**options) -> Bench:
    """A polar mount on a board that knows it and how it is."""
    bench = Bench(mount="polar", **options)
    bench.calibrate()
    return bench


def test_polar_mount_reaches_every_direction():
    bench = polar()
    missed = 0
    for degrees in [*range(0, 360, 15), *range(345, -15, -15), 100, 280, 95, 200, 20]:
        x, y = 8 * math.cos(math.radians(degrees)), 8 * math.sin(math.radians(degrees))
        bench.ok(m.CmdGimbalJog(round(100 * x), round(100 * y)), wait=0.9)
        off = math.dist(bench.board.nozzle, (x, y))
        if bench.board.horns[J6] in (4, 176):       # it stays at a stop for directions of up to 20 deg past it, instead of turning all the way back
            missed += off > 0.05
            assert off < 8 * math.sin(math.radians(20))
        else:
            assert off < 0.05
        now = bench.last()
        assert (now.gimbal_x / 100, now.gimbal_y / 100) == pytest.approx(bench.board.nozzle, abs=0.05)
    assert 0 < missed < 12
    bench.ok(m.CmdGimbalJog(1000, 1000), wait=0.9)
    assert bench.board.nozzle == pytest.approx((8 / math.sqrt(2),) * 2, abs=0.05)       # a circle, not a square
    bench.ok(m.CmdServoTest(Y, 0), wait=0.9)
    assert bench.board.nozzle == pytest.approx((8, 0), abs=0.05)


def test_polar_mount_crossing_the_centre():
    """Wherever a command wanders, the nozzle never points away from it, and through the centre the plane stays where it is."""
    bench = polar()
    for past in (0.0, 0.1, 0.5, 2.0):       # deg, how close to the centre
        for heading in range(0, 180, 20):
            c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
            bench.ok(m.CmdGimbalJog(round(100 * (-6 * c - past * s)), round(100 * (-6 * s + past * c))), wait=0.8)
            turned = []
            for step in range(-60, 61):
                x, y = 0.1 * step * c - past * s, 0.1 * step * s + past * c
                now = only(bench.say(m.CmdGimbalJog(round(100 * x), round(100 * y))), m.TelemFast)[-1]
                assert x * now.gimbal_x + y * now.gimbal_y > -5
                turned.append(bench.board.horns[J6])
            assert past > 0.0 or max(turned) - min(turned) < 3
            assert math.dist((now.gimbal_x / 100, now.gimbal_y / 100), (x, y)) < math.hypot(x, y) * math.sin(math.radians(20))


def test_plane_of_a_polar_mount_at_its_stops():
    """With J6 between 60 and 120 deg the plane turns by 30 deg to either side."""
    bench = Bench()
    bench.ok(m.CmdMountSet(POLAR, 8, 400))
    bench.ok(m.CmdCalSet(J6, 90, 1, 1, 6000, 12000))
    bench.ok(m.CmdCalSet(J7, 90, 6, 1, 3000, 15000))
    for toward, plane in ((20, 20), (45, 30), (60, 30), (100, -30), (170, -10), (190, 10), (-49, -30), (130, -30), (0, 0)):
        x, y = 8 * math.cos(math.radians(toward)), -8 * math.sin(math.radians(toward))
        bench.ok(m.CmdGimbalJog(round(100 * x), round(100 * y)), wait=0.6)
        _, j6, j7 = bench.servo().angle_cdeg
        assert j6 / 100 - 90 == pytest.approx(plane, abs=0.1), toward
        assert (j7 / 100 - 90) / 6 == pytest.approx(8 * math.cos(math.radians(toward - plane)), abs=0.05), toward


def test_small_deflections_do_not_turn_the_plane():
    bench = polar()
    bench.ok(m.CmdGimbalJog(20, 0), wait=0.5)
    bench.ok(m.CmdGimbalJog(0, -24), wait=0.5)
    assert bench.servo().angle_cdeg[1:] == (9700, 8650)
    bench.ok(m.CmdGimbalJog(0, -27), wait=0.5)
    assert bench.servo().angle_cdeg[1:] == (700, 8790)


@pytest.mark.parametrize("speed", [100, 400])
def test_plane_turns_no_faster_than_it_is_told(speed):
    bench = Bench()
    bench.ok(m.CmdMountSet(POLAR, 8, speed))
    way = [s.angle_cdeg[1] / 100 for s in only(bench.say(m.CmdGimbalJog(0, -800), wait=1.2), m.TelemServo)]
    turning = [abs(b - a) for a, b in zip(way, way[1:])]
    assert way[-1] == 180 and max(turning) == pytest.approx(min(90, 0.1 * speed), rel=0.15)


def test_raw_angles_with_a_polar_mount():
    bench = polar()
    bench.ok(m.CmdServoRaw(J6, 5700))
    bench.ok(m.CmdServoRaw(J7, 9950), wait=0.5)     # 40 deg and 2.5 deg
    now = bench.last()
    ends = 2.5 * math.cos(math.radians(40)), -2.5 * math.sin(math.radians(40))
    assert (now.gimbal_x / 100, now.gimbal_y / 100) == pytest.approx(ends, abs=0.02) and bench.board.nozzle == pytest.approx(ends, abs=0.02)
    assert bench.servo().held == 0b110
    bench.ok(m.CmdServoTest(X, 300), wait=0.5)      # x of the nozzle, for which both servos are needed
    assert bench.servo().held == 0 and bench.board.nozzle == pytest.approx((3, 0), abs=0.02)
    assert bench.ask(m.CmdServoRaw(J6, 17700))[0] == BAD_PARAM


def test_rotation_servo_stalls_before_its_end():
    bench = Bench(mount="polar")
    bench.ok(m.CmdMountSet(POLAR, 8, 400))
    for told, there in ((18000, 176), (0, 4), (9000, 90)):
        bench.ok(m.CmdServoRaw(J6, told), wait=0.6)
        assert bench.board.horns[J6] == there and bench.servo().angle_cdeg[1] == told
    bench.ok(m.CmdCalSet(J7, 90, 6, 1, 3000, 15000))
    bench.ok(m.CmdServoRaw(J7, 15000), wait=0.6)
    assert math.hypot(*bench.board.nozzle) == pytest.approx(9.0)


def test_sweep_with_a_polar_mount():
    bench = polar()
    bench.ok(m.CmdTestRun(8))
    real = [bench.run(0.02) and bench.board.nozzle for _ in range(200)]
    for k in (0, 1):
        assert max(n[k] for n in real) > 4.6 and min(n[k] for n in real) < -4.6
    assert max(abs(y) for _, y in real[:95]) < 0.1 and bench.last(0.5).gimbal_x == 0 and bench.board.horns[1:] == (97, 86.5)


# --- built-in tests ----------------------------------------------------------------------------


def result(bench: Bench, number: int, wait: float = 0.5) -> tuple[int, str]:
    """What a test ends with. Long ones say first that they are running, all of them before the Ack."""
    got = [message for message in bench.say(m.CmdTestRun(number), wait=wait) if isinstance(message, (m.TestResult, m.Ack))]
    running = got[0].verdict == RUNNING
    assert got[1] == m.Ack(MsgType.CMD_TEST_RUN, OK) and len(got) == 2 + running and not (running and number < 5)
    end = got[2 * running]
    assert end.test_id == number
    return end.verdict, end.detail


def test_built_in_tests(bench):
    assert result(bench, 0)[0] == PASS and result(bench, 0)[1].endswith("C")
    assert result(bench, 1)[0] == PASS and result(bench, 1)[1].startswith("|a|=9.")
    assert result(bench, 2) == (PASS, "card mounted") and result(bench, 3) == (FAIL, "nrf24 down")
    assert result(bench, 4) == (PASS, "8.1/6.0/5.0/3.3V")
    assert result(bench, 5) == (PASS, "INT_BARO pulsing") and result(bench, 6) == (PASS, "INT1 (gyro drdy) ok")
    assert result(bench, 7)[0] == PASS and result(bench, 7)[1].endswith("MB/s")
    assert result(bench, 9, 0.7) == (PASS, "chirped (audible?)") and result(bench, 10, 1.3) == (PASS, "R G B W shown")
    assert bench.ask(m.CmdTestRun(11))[0] == BAD_PARAM


def test_sweep(bench):
    status, before = bench.ask(m.CmdTestRun(8))
    assert status == OK and before == [m.TestResult(8, RUNNING, "sweeping X then Y")]
    assert bench.ask(m.CmdTestRun(1))[0] == BUSY
    assert bench.ask(m.CmdGimbalJog(0, 0))[0] == (OK if bench.board.firmware == 1 else BUSY)
    got = []
    real = []
    for _ in range(40):
        got += bench.run(0.1)
        real.append(bench.board.nozzle)
    x, y = [f.gimbal_x for f in only(got, m.TelemFast)], [f.gimbal_y for f in only(got, m.TelemFast)]
    assert max(x) > 480 and min(x) < -480 and max(y) > 480 and min(y) < -480 and (x[-1], y[-1]) == (0, 0)
    assert max(n[0] for n in real) - min(n[0] for n in real) > 9
    assert only(got, m.TestResult)[-1] == m.TestResult(8, PASS, "sweep complete (verify")      # the text is longer than its field


def test_arming_during_a_sweep():
    bench = Bench()
    bench.ok(m.CmdTestRun(8))
    assert bench.ask(m.CmdArm(), wait=0.3) == (OK, [m.TestResult(8, FAIL, "stopped by arming")])


def test_dead_sensors():
    bench = Bench()
    bench.board.imu_fault = bench.board.baro_fault = True
    assert bench.last().state == IDLE       # only a start shows it
    bench.board.restart()
    now = bench.last(2.5)
    assert now.state == ERROR and now.q_xyz == now.gyro == (0, 0, 0) and now.alt_dm == 0 and now.flags == m.FLAG_SD_OK | m.FLAG_SENSOR_ERR
    assert result(bench, 0) == (FAIL, "out of range / dead") and result(bench, 1) == (FAIL, "|a|=0.00 |g|=0.00")
    assert result(bench, 5) == (FAIL, "no INT edge in 300ms") and result(bench, 6) == (FAIL, "no INT1 edge in 300ms")
    assert bench.ask(m.CmdTestRun(8))[0] == bench.ask(m.CmdArm())[0] == bench.ask(m.CmdGimbalJog(0, 0))[0] == WRONG_STATE
    assert bench.ask(m.CmdAltZero())[0] == BUSY
    bench.ok(m.CmdDisarm())
    assert bench.last().state == IDLE and bench.ask(m.CmdArm())[0] == WRONG_STATE
    bench.ok(m.CmdGimbalJog(0, 0))
    bench.board.imu_fault = bench.board.baro_fault = False
    bench.board.restart()
    bench.run(3.0)
    bench.ok(m.CmdArm(), wait=0.2)


@pytest.mark.parametrize("dead", ["imu", "baro"])
def test_which_sensor_is_dead(dead):
    """In ERROR the tests tell which one it is."""
    bench = Bench()
    setattr(bench.board, f"{dead}_fault", True)
    bench.board.restart()
    assert bench.last(4.0).state == ERROR
    baro, imu, baro_pin, imu_pin = (result(bench, number) for number in (0, 1, 5, 6))
    if dead == "imu":
        assert imu == (FAIL, "|a|=0.00 |g|=0.00") and imu_pin == (FAIL, "no INT1 edge in 300ms")
        assert baro[0] == PASS and "kPa" in baro[1] and baro_pin == (PASS, "INT_BARO pulsing")
    else:
        assert baro == (FAIL, "out of range / dead") and baro_pin == (FAIL, "no INT edge in 300ms")
        assert imu[0] == PASS and imu[1].startswith("|a|=9.") and imu_pin == (PASS, "INT1 (gyro drdy) ok")
    assert bench.last().state == ERROR


def test_frozen_sensors():
    bench = Bench()
    bench.board.frozen = True
    got = bench.run(2.0)
    assert len({f.gyro + f.q_xyz + (f.alt_dm,) for f in only(got, m.TelemFast)}) == len({i.accel for i in only(got, m.TelemImu)}) == 1


# --- power ---------------------------------------------------------------------------------------


def test_restart(bench):
    bench.ok(m.CmdPidSet(0, 2, 0, 0))
    bench.board.lean = (15.0, 0.0)
    bench.run(3.0)
    bench.board.restart()
    assert bench.run(1.85) == []
    fast = only(bench.run(8.0), m.TelemFast)
    assert 1900 <= fast[0].t_ms <= 2000
    assert abs(lean(fast[0].quat)[0]) < 2 and lean(fast[-1].quat)[0] == pytest.approx(15, abs=1)      # it finds out within some seconds how it stands
    assert bench.ok(m.CmdPidGet(0))[0].kp == pytest.approx(0.8)


def test_card_is_looked_for_at_the_start_only(bench):
    bench.board.card = False
    assert bench.last().flags & m.FLAG_SD_OK
    assert bench.ok(m.CmdLogList(), wait=0.5) == []
    assert result(bench, 7) == (FAIL, "open failed")
    bench.board.restart()
    assert not bench.last(3.0).flags & m.FLAG_SD_OK and bench.ask(m.CmdLogList())[0] == WRONG_STATE
    assert result(bench, 2) == (FAIL, "no card") and result(bench, 7) == (FAIL, "no card")
    bench.ok(m.CmdArm())
    assert only(bench.say(m.CmdStatusReq()), m.TelemStatus)[-1].log_state == 2


def test_power_cut_while_logging():
    bench = Bench()
    bench.ok(m.CmdArm(), wait=2.0)
    bench.board.restart()
    bench.run(3.0)
    infos = bench.ok(m.CmdLogList(), wait=0.5)
    assert [(i.index, i.name) for i in infos] == [(0, "flight000.bin"), (1, "flight001.bin")] and infos[1].size_bytes == 64 * 1024 * 1024
    bench.ok(m.CmdArm(), wait=1.0)
    bench.ok(m.CmdDisarm(), wait=0.5)
    assert bench.ok(m.CmdLogList(), wait=0.5)[2].size_bytes < 100_000


# --- SD card -----------------------------------------------------------------------------------------


def download(bench: Bench, index: int) -> tuple[bytes, list]:
    got = bench.say(m.CmdLogRead(index), wait=0.5)
    while not only(got, m.LogEnd):
        got += bench.run(0.5)
    ack = next(k for k, message in enumerate(got) if isinstance(message, m.Ack))
    chunks, (end,) = only(got, m.LogChunk), only(got, m.LogEnd)
    assert got[ack].status == OK and not only(got[:ack], m.LogChunk)
    assert [c.seq for c in chunks] == [k & 0xFFFF for k in range(len(chunks))] and {c.index for c in chunks} == {index} == {end.index}
    data = b"".join(c.data for c in chunks)
    assert zlib.crc32(data) == end.crc32
    return data, got


def test_download(bench):
    listing = bench.run(0.1) + bench.say(m.CmdLogList(), wait=0.5)
    assert min(k for k, x in enumerate(listing) if isinstance(x, m.LogInfo)) < next(k for k, x in enumerate(listing) if isinstance(x, m.Ack))
    fast = only(listing, m.TelemFast)
    assert max(b.t_ms - a.t_ms for a, b in zip(fast, fast[1:])) > 280
    assert only(bench.say(m.CmdStatusReq()), m.TelemStatus)[0].loop_us_max == 65535
    (info,) = only(listing, m.LogInfo)
    data, got = download(bench, 0)
    assert len(data) == info.size_bytes and len(data) // 21 > 65536 and info.name == "flight000.bin"
    seconds = 0.02 * len(only(got, m.TelemFast))
    assert 0.5e6 < len(data) / seconds < 0.75e6
    check_log(data)

    bench.say(m.CmdLogRead(0))
    assert bench.ask(m.CmdLogRead(0))[0] == BUSY
    bench.ok(m.CmdPing())
    bench.board.card = False        # what is left looks like a good end
    end = only(bench.run(0.5), m.LogEnd)
    assert len(end) == 1 and end[0].crc32 != zlib.crc32(data)
    bench.board.card = True
    assert bench.ask(m.CmdLogRead(7), wait=0.5)[0] == BAD_PARAM


def check_log(data: bytes) -> np.ndarray:
    assert len(data) % 44 == 0 == SD_RECORD.itemsize - 44
    records = np.frombuffer(data, SD_RECORD)
    assert (records["magic"] == 0x4C45).all() and (np.diff(records["seq"]) == 1).all()
    steps = np.diff(records["t_us"].astype(np.int64))
    assert steps.min() >= 999 and steps.max() <= 1101
    states = records["state"]
    assert [int(states[0]), *(int(b) for a, b in zip(states, states[1:]) if a != b)] == [ARMED, BOOST, COAST, APOGEE, DESCENT]
    assert (states == APOGEE).sum() == 1      # one tick of the control loop
    climb, top = records["altitude"] / 100, int(np.argmax(records["altitude"]))
    assert 140 < climb[top] < 250 and abs(top - int(np.argmax(states == APOGEE))) < 1000
    assert (44330 * (1 - (records["pressure"] / records["pressure"][:500].mean()) ** 0.1902949))[top] == pytest.approx(climb[top], abs=0.5)
    pad = records[states == ARMED][:1000]
    assert 0.488e-3 * pad["accel"][:, 2].mean() == pytest.approx(1, abs=0.01) and pad["gyro"].std() > 1
    return records


# --- flights --------------------------------------------------------------------------------------------


def test_whole_flight():
    bench = Bench(seed=3)
    bench.calibrate()
    got = fly(bench)
    fast, status, imu = only(got, m.TelemFast), only(got, m.TelemStatus), only(got, m.TelemImu)
    assert [state for state in phases(got) if state != APOGEE] == [ARMED, BOOST, COAST, DESCENT, LANDED]       # APOGEE lasts a millisecond
    times = {state: [f.t_ms / 1000 for f in fast if f.state == state] for state in (BOOST, COAST, DESCENT)}
    assert 3.0 < times[COAST][0] - times[BOOST][0] < 3.8
    assert 2.0 < times[DESCENT][0] - times[COAST][0] < 6.0
    top = max(f.alt_dm for f in fast) / 10
    assert 150 < top < 250 and status[-1].alt_max_dm / 10 == pytest.approx(top, abs=0.2)
    assert max(math.hypot(*lean(f.quat)) for f in fast if f.state == BOOST) < 12
    falling = [f.alt_dm / 10 for f in fast if f.state == DESCENT][100:600]
    assert (falling[0] - falling[-1]) / (0.02 * 499) == pytest.approx(6.0, abs=0.5)
    assert max(math.hypot(*f.gyro[:2]) for f in fast if f.state == DESCENT) * m.GYRO_LSB_DPS > 15
    assert max(i.accel_g[2] for i in imu) > 3 and bench.board.chute_released and bench.board.height == 0
    assert all(bool(f.flags & m.FLAG_TVC_ACTIVE) == (f.state in (BOOST, COAST)) and f.flags & m.FLAG_ARMED for f in fast)
    assert all(bool(f.flags & m.FLAG_DEPLOYED) == (f.state in (DESCENT, LANDED)) for f in fast)
    boost = [s.vbatt_mV for s in status if s.flags & m.FLAG_TVC_ACTIVE]
    assert max(boost) < status[0].vbatt_mV - 200

    # LANDED counts as armed, and a disarm is acknowledged without doing anything.
    bench.ok(m.CmdDisarm())
    assert bench.last().state == LANDED and status[-5].log_state == 1 and only(bench.run(1.0), m.TelemStatus)[-1].log_state == 0
    for command in (m.CmdLogList(), m.CmdLogRead(0), m.CmdTestRun(1), m.CmdAltZero(), m.CmdArm()):
        assert bench.ask(command)[0] == WRONG_STATE

    bench.board.restart()
    bench.run(3.0)
    assert bench.last().state == IDLE and bench.board.true_lean == (0, 0) and not bench.board.chute_released
    infos = bench.ok(m.CmdLogList(), wait=0.5)
    assert [i.name for i in infos] == ["flight000.bin", "flight001.bin"]
    data, _ = download(bench, 1)
    records = check_log(data)
    assert len(data) == infos[1].size_bytes
    # The card and the radio tell the same story, in different steps for the rates.
    at = np.searchsorted(records["t_us"], 1000 * fast[-1].t_ms - 20e6)
    near = min(fast, key=lambda f: abs(1000 * f.t_ms - int(records["t_us"][at])))
    assert near.alt_dm / 10 == pytest.approx(records["altitude"][at] / 100, abs=0.5)
    assert np.array(near.q_xyz) == pytest.approx(records["quaternion"][at], abs=1500)


def test_wrong_sign_makes_it_tumble():
    """The defaults of the firmware have the y axis the wrong way round for this rocket."""
    got = fly(Bench())
    fast = only(got, m.TelemFast)
    assert max(math.hypot(*lean(f.quat)) for f in fast if f.state == BOOST) > 90 and max(f.alt_dm for f in fast) < 500


def tilt_while_burning(bench: Bench, gains: tuple | None = None) -> float:
    """The most that it leans before the motor is out, deg."""
    for axis in (0, 1) if gains else ():
        bench.ok(m.CmdPidSet(axis, *gains))
    bench.ok(m.CmdArm(), wait=1.0)
    bench.board.launch()
    tilt = 0.0
    while bench.board.state in (ARMED, BOOST):
        bench.board.advance(0.02)
        tilt = max(tilt, math.hypot(*bench.board.true_lean))
    return tilt


def test_polar_mount_without_inertia_flies_like_xy(monkeypatch):
    """Mapping, signs and calibration are right: were the servos and the turning fast enough, the mount would steer like the other one."""
    monkeypatch.setattr(rocket, "SERVO_SPEED", 1e6)
    tilts = []
    for seed in range(1, 9):
        bench = Bench(mount="polar", seed=seed)
        bench.calibrate(turn=2000)
        tilts.append(tilt_while_burning(bench))
    assert max(tilts) < 12


def test_polar_mount_steers_worse_than_xy():
    """With real servos it takes J6 up to a quarter of a second to face a new disturbance. The gains of the firmware are too sharp for that
    delay, softer ones hold the rocket better, and neither comes near the XY mount."""
    def flights(kind: str, gains: tuple | None = None) -> list[float]:
        tilts = []
        for seed in range(1, 17):
            bench = Bench(mount=kind, seed=seed)
            bench.calibrate()
            tilts.append(tilt_while_burning(bench, gains))
        return tilts

    xy, default, soft = flights("xy"), flights("polar"), flights("polar", (0.4, 0.0, 0.05))
    assert max(xy) < 12
    assert statistics.median(default) > statistics.median(soft) > 2 * statistics.median(xy)
    assert statistics.median(soft) < 20


def test_polar_mount_on_a_board_that_believes_in_xy():
    for seed in range(1, 5):
        assert tilt_while_burning(Bench(mount="polar", seed=seed)) > 60


def test_whole_flight_with_a_polar_mount():
    bench = polar(seed=3)
    got = fly(bench)
    assert [state for state in phases(got) if state != APOGEE] == [ARMED, BOOST, COAST, DESCENT, LANDED] and bench.board.chute_released
    steering = [math.hypot(f.gimbal_x, f.gimbal_y) for f in only(got, m.TelemFast) if f.flags & m.FLAG_TVC_ACTIVE]
    assert 500 < max(steering) <= 801
    turned = [s.angle_cdeg[1] for s in only(got, m.TelemServo)]
    assert min(turned) >= 400 and max(turned) <= 17600 and max(turned) - min(turned) > 9000


def test_version_1_flies_with_a_linkage_that_fits():
    bench = Bench(firmware=1, seed=2, **STRAIGHT)
    got = fly(bench)
    assert phases(got)[-1] == LANDED and max(f.alt_dm for f in only(got, m.TelemFast)) > 1500 and bench.board.chute_released


def test_parachute_that_does_not_let_go():
    bench = Bench(**STRAIGHT)
    bench.ok(m.CmdCalSet(CHUTE, 30, 110, 0))
    got = fly(bench)
    fast = only(got, m.TelemFast)
    falling = [f for f in fast if f.state == DESCENT]
    assert falling[-1].flags & m.FLAG_DEPLOYED and not bench.board.chute_released       # the firmware believes in it
    heights = [f.alt_dm / 10 for f in falling]
    assert max(a - b for a, b in zip(heights, heights[25:])) / 0.5 > 25


def test_launch_without_arming():
    bench = Bench(**STRAIGHT)
    bench.board.launch()
    fast = only(bench.run(30.0), m.TelemFast)
    assert {f.state for f in fast} == {IDLE} and max(f.alt_dm for f in fast) > 100
    assert bench.board.height == 0 and not bench.board.chute_released
    bench.board.launch()        # there is no motor left
    bench.run(1.0)
    assert bench.board.height == 0


def test_shaking_launches_an_armed_board(bench):
    bench.board.shake()
    assert phases(bench.run(1.0)) == [IDLE]
    bench.ok(m.CmdArm(), wait=0.5)
    bench.board.shake()
    got = bench.run(0.5)
    assert phases(got) == [ARMED, BOOST] and bench.ask(m.CmdDisarm())[0] == WRONG_STATE
    got = bench.run(60.0)       # The noise of the barometer passes for the apogee, so it lets the parachute go on the bench.
    assert [state for state in phases(got) if state not in (COAST, APOGEE)] == [BOOST, DESCENT, LANDED]
    assert bench.board.chute_released


def test_sensors_that_freeze_in_flight():
    bench = Bench(**STRAIGHT)
    bench.ok(m.CmdArm(), wait=0.5)
    bench.board.launch()
    bench.run(1.0)
    bench.board.frozen = True
    fast = only(bench.run(40.0), m.TelemFast)
    first = {state: next(f.t_ms for f in fast if f.state == state) for state in (COAST, DESCENT)}
    assert first[DESCENT] - first[COAST] == pytest.approx(30_000, abs=50)      # only the clock is left to tell


def test_struct_sizes_match_the_firmware():
    sizes = {m.CmdCalSet: 17, m.CalData: 18, m.CmdServoRaw: 3, m.CmdMountSet: 9, m.MountData: 10, m.TelemServo: 11}
    assert {kind: struct.calcsize(kind.FMT) for kind in sizes} == sizes
