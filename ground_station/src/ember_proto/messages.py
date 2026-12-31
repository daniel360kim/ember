"""Typed message dataclasses for the Ember wire protocol, versions 1 and 2.

Version 2 adds the servo calibration with its limits (CMD_CAL_GET, CMD_CAL_SET, CAL_DATA), the kind of nozzle mount
(CMD_MOUNT_GET, CMD_MOUNT_SET, MOUNT_DATA), CMD_SERVO_RAW, TELEM_SERVO and the acknowledgement STORAGE_FAILED. Nothing
that version 1 had has changed.

Mirrors firmware/flight_computer/include/protocol.h exactly. All payloads are
packed little-endian. Golden vectors: ground_station/shared/test_vectors.json.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import IntEnum

from .errors import DecodeError, UnknownMessageError

PROTOCOL_VERSION = 2

ARM_MAGIC = 0x41524D21  # "ARM!"
DEPLOY_MAGIC = 0x44504C59  # "DPLY"


class MsgType(IntEnum):
    # Telemetry (downlink) 0x10-0x1F
    TELEM_FAST = 0x10
    TELEM_STATUS = 0x11
    TELEM_IMU = 0x12
    TELEM_SERVO = 0x13  # version 2
    # Commands (uplink) 0x20-0x3F
    CMD_PING = 0x20
    CMD_ARM = 0x21
    CMD_DISARM = 0x22
    CMD_DEPLOY_TEST = 0x23
    CMD_STATUS_REQ = 0x24
    CMD_PID_SET = 0x25
    CMD_PID_GET = 0x26
    CMD_SERVO_TEST = 0x27
    CMD_GIMBAL_JOG = 0x28
    CMD_ALT_ZERO = 0x29
    CMD_TELEM_RATE = 0x2A
    CMD_LOG_LIST = 0x2B
    CMD_LOG_READ = 0x2C
    CMD_TEST_RUN = 0x2D
    CMD_TEST_LIST = 0x2E
    CMD_CAL_GET = 0x2F  # version 2
    CMD_CAL_SET = 0x30  # version 2
    CMD_SERVO_RAW = 0x31  # version 2
    CMD_MOUNT_GET = 0x32  # version 2
    CMD_MOUNT_SET = 0x33  # version 2
    # Replies (downlink) 0x40+
    ACK = 0x40
    PID_GAINS = 0x45
    LOG_INFO = 0x46
    LOG_CHUNK = 0x47
    LOG_END = 0x48
    TEST_RESULT = 0x49
    CAL_DATA = 0x4A  # version 2
    MOUNT_DATA = 0x4B  # version 2


class FlightState(IntEnum):
    IDLE = 0
    ARMED = 1
    BOOST = 2
    COAST = 3
    APOGEE = 4
    DESCENT = 5
    LANDED = 6
    ERROR = 7


class AckStatus(IntEnum):
    OK = 0
    BAD_MAGIC = 1
    WRONG_STATE = 2
    BAD_PARAM = 3
    UNKNOWN_CMD = 4
    BUSY = 5
    NOT_SUPPORTED = 6
    STORAGE_FAILED = 7  # version 2: the calibration could not be written


class TestVerdict(IntEnum):
    PASS = 0
    FAIL = 1
    SKIP = 2
    RUNNING = 3


# Flag bits (TelemFast.flags / TelemStatus.flags)
FLAG_ARMED = 1 << 0
FLAG_DEPLOYED = 1 << 1
FLAG_SD_OK = 1 << 2
FLAG_LOW_BATT = 1 << 3
FLAG_SENSOR_ERR = 1 << 4
FLAG_TVC_ACTIVE = 1 << 5

# Fixed-point scale factors
QUAT_SCALE = 32767.0
GYRO_LSB_DPS = 0.061  # LSM6DSR +/-2000 dps
ACCEL_LSB_G = 0.488e-3  # LSM6DSR +/-16 g, g per raw LSB
LOG_CHUNK_DATA = 21


def quat_from_xyz(q_xyz: tuple[int, int, int] | list[int]) -> tuple[float, float, float, float]:
    """Reconstruct the unit quaternion (w, x, y, z) from scaled x,y,z.

    Sender guarantees w >= 0 (negates the quaternion first if needed).
    """
    x, y, z = (v / QUAT_SCALE for v in q_xyz)
    w = math.sqrt(max(0.0, 1.0 - x * x - y * y - z * z))
    return (w, x, y, z)


# ---------------------------------------------------------------------------

MESSAGE_REGISTRY: dict[int, type] = {}


def _register(cls: type) -> type:
    MESSAGE_REGISTRY[int(cls.TYPE)] = cls  # type: ignore[attr-defined]
    return cls


class _Fixed:
    """Mixin for fixed-layout messages driven by a struct format string.

    Subclasses set TYPE and FMT; field order in the dataclass matches the
    format. Override pack()/unpack() for anything fancier.
    """

    TYPE: MsgType
    FMT: str = "<"

    def pack(self) -> bytes:
        return struct.pack(self.FMT, *self._flat())

    def _flat(self) -> tuple:
        return tuple(getattr(self, f) for f in self.__dataclass_fields__)  # type: ignore[attr-defined]

    @classmethod
    def unpack(cls, payload: bytes):
        expected = struct.calcsize(cls.FMT)
        if len(payload) != expected:
            raise DecodeError(f"{cls.__name__}: expected {expected} B payload, got {len(payload)}")
        return cls(*struct.unpack(cls.FMT, payload))  # type: ignore[call-arg]


def _cstr(raw: bytes) -> str:
    """Decode a NUL-padded fixed char field."""
    return raw.split(b"\x00", 1)[0].decode("ascii", errors="replace")


def _cstr_pack(s: str, size: int) -> bytes:
    b = s.encode("ascii", errors="replace")[:size]
    return b.ljust(size, b"\x00")


# --- Telemetry -------------------------------------------------------------


@_register
@dataclass
class TelemFast(_Fixed):
    TYPE = MsgType.TELEM_FAST
    FMT = "<I3h3hhhhBB"

    t_ms: int = 0
    q_xyz: tuple[int, int, int] = (0, 0, 0)
    gyro: tuple[int, int, int] = (0, 0, 0)
    gimbal_x: int = 0
    gimbal_y: int = 0
    alt_dm: int = 0
    state: int = 0
    flags: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            self.FMT,
            self.t_ms,
            *self.q_xyz,
            *self.gyro,
            self.gimbal_x,
            self.gimbal_y,
            self.alt_dm,
            self.state,
            self.flags,
        )

    @classmethod
    def unpack(cls, payload: bytes) -> "TelemFast":
        if len(payload) != struct.calcsize(cls.FMT):
            raise DecodeError(f"TelemFast: bad payload length {len(payload)}")
        v = struct.unpack(cls.FMT, payload)
        return cls(
            t_ms=v[0],
            q_xyz=(v[1], v[2], v[3]),
            gyro=(v[4], v[5], v[6]),
            gimbal_x=v[7],
            gimbal_y=v[8],
            alt_dm=v[9],
            state=v[10],
            flags=v[11],
        )

    @property
    def quat(self) -> tuple[float, float, float, float]:
        return quat_from_xyz(self.q_xyz)


@_register
@dataclass
class TelemImu(_Fixed):
    TYPE = MsgType.TELEM_IMU
    FMT = "<I3h"

    t_ms: int = 0
    accel: tuple[int, int, int] = (0, 0, 0)  # raw LSM6DSR +/-16 g LSB

    def pack(self) -> bytes:
        return struct.pack(self.FMT, self.t_ms, *self.accel)

    @classmethod
    def unpack(cls, payload: bytes) -> "TelemImu":
        if len(payload) != struct.calcsize(cls.FMT):
            raise DecodeError(f"TelemImu: bad payload length {len(payload)}")
        v = struct.unpack(cls.FMT, payload)
        return cls(t_ms=v[0], accel=(v[1], v[2], v[3]))

    @property
    def accel_g(self) -> tuple[float, float, float]:
        return tuple(a * ACCEL_LSB_G for a in self.accel)


@_register
@dataclass
class TelemStatus(_Fixed):
    TYPE = MsgType.TELEM_STATUS
    FMT = "<IHHHHhhhHBB"

    t_ms: int = 0
    vbatt_mV: int = 0
    v6_mV: int = 0
    v5_mV: int = 0
    v3_mV: int = 0
    temp_cC: int = 0
    vz_cms: int = 0
    alt_max_dm: int = 0
    loop_us_max: int = 0
    log_state: int = 0
    flags: int = 0


@_register
@dataclass
class TelemServo(_Fixed):
    """Ten times a second over USB: the angles that the servos are commanded to, after every limit."""

    TYPE = MsgType.TELEM_SERVO
    FMT = "<I3HB"

    t_ms: int = 0
    angle_cdeg: tuple[int, int, int] = (0, 0, 0)  # by servo number
    held: int = 0  # bit per servo number: stands where CMD_SERVO_RAW has put it

    def pack(self) -> bytes:
        return struct.pack(self.FMT, self.t_ms, *self.angle_cdeg, self.held)

    @classmethod
    def unpack(cls, payload: bytes) -> "TelemServo":
        if len(payload) != struct.calcsize(cls.FMT):
            raise DecodeError(f"TelemServo: bad payload length {len(payload)}")
        v = struct.unpack(cls.FMT, payload)
        return cls(t_ms=v[0], angle_cdeg=(v[1], v[2], v[3]), held=v[4])


# --- Commands --------------------------------------------------------------


@_register
@dataclass
class CmdPing(_Fixed):
    TYPE = MsgType.CMD_PING
    FMT = "<"


@_register
@dataclass
class CmdArm(_Fixed):
    TYPE = MsgType.CMD_ARM
    FMT = "<I"
    magic: int = ARM_MAGIC


@_register
@dataclass
class CmdDisarm(_Fixed):
    TYPE = MsgType.CMD_DISARM
    FMT = "<"


@_register
@dataclass
class CmdDeployTest(_Fixed):
    TYPE = MsgType.CMD_DEPLOY_TEST
    FMT = "<I"
    magic: int = DEPLOY_MAGIC


@_register
@dataclass
class CmdStatusReq(_Fixed):
    TYPE = MsgType.CMD_STATUS_REQ
    FMT = "<"


@_register
@dataclass
class CmdPidSet(_Fixed):
    TYPE = MsgType.CMD_PID_SET
    FMT = "<Bfff"
    axis: int = 0  # 0 = X, 1 = Y
    kp: float = 0.0
    ki: float = 0.0
    kd: float = 0.0


@_register
@dataclass
class CmdPidGet(_Fixed):
    TYPE = MsgType.CMD_PID_GET
    FMT = "<B"
    axis: int = 0


@_register
@dataclass
class CmdServoTest(_Fixed):
    TYPE = MsgType.CMD_SERVO_TEST
    FMT = "<Bh"
    servo: int = 0  # 0 = deploy, 1 = gimbal X, 2 = gimbal Y
    angle_cdeg: int = 0


@_register
@dataclass
class CmdGimbalJog(_Fixed):
    TYPE = MsgType.CMD_GIMBAL_JOG
    FMT = "<hh"
    x_cdeg: int = 0
    y_cdeg: int = 0


@_register
@dataclass
class CmdAltZero(_Fixed):
    TYPE = MsgType.CMD_ALT_ZERO
    FMT = "<"


@_register
@dataclass
class CmdTelemRate(_Fixed):
    TYPE = MsgType.CMD_TELEM_RATE
    FMT = "<B"
    hz: int = 10  # 1..50


@_register
@dataclass
class CmdLogList(_Fixed):
    TYPE = MsgType.CMD_LOG_LIST
    FMT = "<"


@_register
@dataclass
class CmdLogRead(_Fixed):
    TYPE = MsgType.CMD_LOG_READ
    FMT = "<H"
    index: int = 0


@_register
@dataclass
class CmdTestRun(_Fixed):
    TYPE = MsgType.CMD_TEST_RUN
    FMT = "<B"
    test_id: int = 0


@_register
@dataclass
class CmdTestList(_Fixed):
    TYPE = MsgType.CMD_TEST_LIST
    FMT = "<"


# Servo numbers, as in CMD_SERVO_TEST. On a polar mount J6 turns the plane in which J7 tilts the nozzle.
SERVO_DEPLOY, SERVO_J6, SERVO_J7 = 0, 1, 2

# Kinds of nozzle mount
MOUNT_XY, MOUNT_POLAR = 0, 1

# CalData.flags, MountData.flags
STORED = 1 << 0  # kept in the EEPROM; clear: the defaults of the firmware


@_register
@dataclass
class CmdCalGet(_Fixed):
    """Answered with one CalData and an Ack."""

    TYPE = MsgType.CMD_CAL_GET
    FMT = "<B"
    servo: int = 0


@_register
@dataclass
class CmdCalSet(_Fixed):
    """Applies a calibration and stores it; IDLE only. The numbers are those of CalData."""

    TYPE = MsgType.CMD_CAL_SET
    FMT = "<B3f2H"
    servo: int = 0
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    low_cdeg: int = 0
    high_cdeg: int = 18000


@_register
@dataclass
class CmdServoRaw(_Fixed):
    """Holds a servo at an angle, past the calibration but not past its limits; IDLE only."""

    TYPE = MsgType.CMD_SERVO_RAW
    FMT = "<BH"
    servo: int = 0
    angle_cdeg: int = 0


@_register
@dataclass
class CmdMountGet(_Fixed):
    """Answered with one MountData and an Ack."""

    TYPE = MsgType.CMD_MOUNT_GET
    FMT = "<"


@_register
@dataclass
class CmdMountSet(_Fixed):
    """Applies and stores what the nozzle hangs in; IDLE only. J6 and J7 have a calibration for each kind."""

    TYPE = MsgType.CMD_MOUNT_SET
    FMT = "<B2f"
    kind: int = MOUNT_XY
    limit_deg: float = 5.0
    turn_dps: float = 400.0


# --- Replies ---------------------------------------------------------------


@_register
@dataclass
class Ack(_Fixed):
    TYPE = MsgType.ACK
    FMT = "<BB"
    cmd: int = 0  # MsgType of the command being answered
    status: int = 0  # AckStatus


@_register
@dataclass
class PidGains(_Fixed):
    TYPE = MsgType.PID_GAINS
    FMT = "<Bfff"
    axis: int = 0
    kp: float = 0.0
    ki: float = 0.0
    kd: float = 0.0


@_register
@dataclass
class LogInfo(_Fixed):
    TYPE = MsgType.LOG_INFO
    FMT = "<IH"  # unused; custom pack/unpack

    index: int = 0
    size_bytes: int = 0
    name: str = ""

    def pack(self) -> bytes:
        return struct.pack("<HI", self.index, self.size_bytes) + _cstr_pack(self.name, 16)

    @classmethod
    def unpack(cls, payload: bytes) -> "LogInfo":
        if len(payload) != 22:
            raise DecodeError(f"LogInfo: bad payload length {len(payload)}")
        index, size_bytes = struct.unpack_from("<HI", payload)
        return cls(index=index, size_bytes=size_bytes, name=_cstr(payload[6:22]))


@_register
@dataclass
class LogChunk(_Fixed):
    TYPE = MsgType.LOG_CHUNK

    index: int = 0
    seq: int = 0
    data: bytes = b""  # <= 21 B; final chunk may be short

    def pack(self) -> bytes:
        if len(self.data) > LOG_CHUNK_DATA:
            raise DecodeError(f"LogChunk: data {len(self.data)} B exceeds {LOG_CHUNK_DATA}")
        return struct.pack("<HH", self.index, self.seq) + self.data

    @classmethod
    def unpack(cls, payload: bytes) -> "LogChunk":
        if not 4 <= len(payload) <= 4 + LOG_CHUNK_DATA:
            raise DecodeError(f"LogChunk: bad payload length {len(payload)}")
        index, seq = struct.unpack_from("<HH", payload)
        return cls(index=index, seq=seq, data=payload[4:])


@_register
@dataclass
class LogEnd(_Fixed):
    TYPE = MsgType.LOG_END
    FMT = "<HI"
    index: int = 0
    crc32: int = 0  # zlib CRC-32 of the whole file


@_register
@dataclass
class TestResult(_Fixed):
    TYPE = MsgType.TEST_RESULT

    test_id: int = 0
    verdict: int = 0  # TestVerdict
    detail: str = ""

    def pack(self) -> bytes:
        return struct.pack("<BB", self.test_id, self.verdict) + _cstr_pack(self.detail, 23)

    @classmethod
    def unpack(cls, payload: bytes) -> "TestResult":
        if len(payload) != 25:
            raise DecodeError(f"TestResult: bad payload length {len(payload)}")
        return cls(test_id=payload[0], verdict=payload[1], detail=_cstr(payload[2:25]))


@_register
@dataclass
class CalData(_Fixed):
    """J6 and J7: servo angle = a + c * b * angle of the mount, with c = +1 or -1. Parachute servo: a = angle that holds,
    b = angle that releases, c = 0. No servo is ever driven past its limits."""

    TYPE = MsgType.CAL_DATA
    FMT = "<BB3f2H"
    servo: int = 0
    flags: int = 0
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    low_cdeg: int = 0
    high_cdeg: int = 18000


@_register
@dataclass
class MountData(_Fixed):
    """limit_deg: how far the nozzle may go, on each axis (XY) or in any direction (polar). turn_dps: how fast J6 turns a polar mount."""

    TYPE = MsgType.MOUNT_DATA
    FMT = "<BB2f"
    kind: int = MOUNT_XY
    flags: int = 0
    limit_deg: float = 5.0
    turn_dps: float = 400.0


# ---------------------------------------------------------------------------


def decode(msg_type: int, payload: bytes):
    """Decode a frame payload into its message dataclass."""
    cls = MESSAGE_REGISTRY.get(msg_type)
    if cls is None:
        raise UnknownMessageError(f"unknown message type 0x{msg_type:02X}")
    return cls.unpack(payload)


def try_decode(msg_type: int, payload: bytes):
    """Like decode() but returns None instead of raising."""
    try:
        return decode(msg_type, payload)
    except Exception:
        return None
