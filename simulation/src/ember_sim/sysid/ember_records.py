"""Recordings of the Ember rocket: the log its flight computer keeps on the SD card (``flight000.bin``),
and what the ground station heard over radio or USB (``ember_*.embr``).

The layouts are those of ``src/log/sd_logger.h`` and ``include/protocol.h`` in ``firmware/flight_computer``,
and of ``ember_gs/core/recorder.py`` in ``ground_station``. The firmware writes in body axes, with z toward
the nose, as we do. Only the sign of the nozzle's x angle differs (``deploy.convention``).
"""

from __future__ import annotations

import binascii
import math
import struct
from dataclasses import dataclass, field

import numpy as np

from ..core.constants import G0
from ..core.notes import Note
from .quantities import NotALog

STATES = ("IDLE", "ARMED", "BOOST", "COAST", "APOGEE", "DESCENT", "LANDED", "ERROR")

#: What one step of the integers in a record is worth.
ACCELEROMETER_STEP = 0.488e-3 * G0              # m/s^2, LSM6DSR at +-16 g
GYRO_STEP = math.radians(70e-3)                 # rad/s, LSM6DSR at +-2000 deg/s, as the driver in lsm6dsr.h has it
ANGLE_STEP = math.radians(0.01)                 # rad, nozzle angles come in hundredths of a degree
QUATERNION_SCALE = 32767.0                      # steps for 1
_TELEMETRY_RATE_STEP = math.radians(0.061)      # rad/s, kGyroLsbDps: on the way to the ground rates are converted to another step

#: A record on the SD card, and the number that each begins with.
SD_MAGIC = 0x4C45
SD_RECORD = np.dtype([
    ("magic", "<u2"), ("seq", "<u2"), ("t_us", "<u4"), ("accel", "<i2", 3), ("gyro", "<i2", 3), ("quaternion", "<i2", 3), ("pressure", "<f4"),
    ("temperature", "<i2"), ("altitude", "<i4"), ("gimbal", "<i2", 2), ("climb", "<i2"), ("state", "u1"), ("flags", "u1"),
])
_LONGEST_GAP = 10_000_000                       # us between two records of one log; the card never keeps the logger waiting that long

_SYNC = b"\xeb\x90"
_PROTOCOLS = (1, 2)          # the same telemetry in both
_TELEM_FAST, _TELEM_IMU = 0x10, 0x12
_FAST = np.dtype([("t_ms", "<u4"), ("quaternion", "<i2", 3), ("gyro", "<i2", 3), ("gimbal", "<i2", 2), ("altitude", "<i2"), ("state", "u1"), ("flags", "u1")])
_IMU = np.dtype([("t_ms", "<u4"), ("accel", "<i2", 3)])


@dataclass
class Recording:
    """Quantity to time (s, on the clock of the flight computer) and value (SI)."""

    signals: dict[str, tuple[np.ndarray, np.ndarray]]
    states: list[tuple[str, float]]         # what the flight computer took the phase of flight to be, from when on
    notes: list[Note] = field(default_factory=list)


def recognises(start: bytes) -> bool:
    """Whether a file that starts with these bytes is one of the two."""
    return _is_sd_log(start) or start[6:8] == _SYNC


def read(data: bytes) -> Recording:
    return read_sd_log(data) if _is_sd_log(data) else read_telemetry(data)


def _is_sd_log(start: bytes) -> bool:
    return start[:2] == struct.pack("<H", SD_MAGIC)


# --- the SD card --------------------------------------------------------------------------


def read_sd_log(data: bytes) -> Recording:
    """The log that the flight computer writes once per control tick from arming to landing.

    Altitude and climb rate are left out, because the firmware works them out from the pressure in
    the same record.
    """
    records, notes = _continuous(_records(data))
    lost = int((np.diff(records["seq"]) - np.uint16(1)).sum())      # the counter wraps around, and so does the difference
    if lost:
        notes.append(Note("gaps", f"{lost} of {lost + len(records)} records are missing"))
    time = 1e-6 * (float(records["t_us"][0]) + np.append(0.0, np.cumsum(np.diff(records["t_us"]), dtype=float)))     # wraps after 71 minutes
    signals = {
        **_vector("specific_force", time, ACCELEROMETER_STEP * records["accel"]),
        **_vector("omega", time, GYRO_STEP * records["gyro"]),
        "pressure": (time, records["pressure"].astype(float)),
        **_attitude(time, records["quaternion"]),
        **_nozzle(time, records["gimbal"]),
    }
    return Recording(signals, _states(time, records["state"]), notes)


def _records(data: bytes) -> np.ndarray:
    """Every complete record. After torn bytes the search goes on at the next magic number that another one follows at the right distance."""
    raw, size = np.frombuffer(data, np.uint8), SD_RECORD.itemsize
    starts = np.flatnonzero((raw[:-1] == SD_MAGIC & 0xFF) & (raw[1:] == SD_MAGIC >> 8))
    starts = starts[np.isin(starts + size, starts) | (starts + 2 * size > len(raw))]
    pieces, at = [], 0
    while (k := int(np.searchsorted(starts, at))) < len(starts) and starts[k] + size <= len(raw):
        at = int(starts[k])
        block = np.frombuffer(data, SD_RECORD, (len(raw) - at) // size, at)
        torn = np.flatnonzero(block["magic"] != SD_MAGIC)
        pieces.append(block[:torn[0]] if len(torn) else block)
        at += len(pieces[-1]) * size
    if not pieces:
        raise NotALog("the file holds no record of the flight computer")
    return np.concatenate(pieces)


def _continuous(records: np.ndarray) -> tuple[np.ndarray, list[Note]]:
    """The log that starts at the beginning of the file.

    The firmware reserves 64 MB and cuts the file to its length only after landing. If the power went
    before, what follows the log is whatever the card held there, often an older log.
    """
    runs = np.split(records, np.flatnonzero(np.diff(records["t_us"]) > _LONGEST_GAP) + 1)
    kept = runs[:1]
    for run in runs[1:]:
        if (int(run["t_us"][0]) - int(kept[-1]["t_us"][-1])) % 2**32 <= _LONGEST_GAP:      # an earlier time looks far ahead
            kept.append(run)
    log = np.concatenate(kept)
    foreign = len(records) - len(log)
    return log, [Note("foreign", f"{foreign} records behind the end of the log belong to another recording")] if foreign else []


# --- the ground station -------------------------------------------------------------------


def read_telemetry(data: bytes) -> Recording:
    """What the ground station heard. Its altitude is relative to the pressure on the pad, which is not transmitted."""
    frames, notes = _frames(data)
    fast = np.frombuffer(b"".join(payload for kind, payload in frames if kind == _TELEM_FAST), _FAST)
    if not len(fast):
        raise NotALog("the recording holds no flight telemetry")
    # A restart of the flight computer sets its clock back. The flight is where the rocket got highest.
    restarts = np.flatnonzero(np.diff(fast["t_ms"].astype(int)) < 0) + 1
    if len(restarts):
        parts = np.split(fast, restarts)
        fast = max(parts, key=lambda part: np.ptp(part["altitude"].astype(int)))
        notes.append(Note("restart", f"the flight computer restarted {len(restarts)} times during the recording; the part with the highest climb is used"))
    accel = np.frombuffer(b"".join(payload for kind, payload in frames if kind == _TELEM_IMU), _IMU)
    accel = accel[(accel["t_ms"] >= fast["t_ms"][0]) & (accel["t_ms"] <= fast["t_ms"][-1])]
    accel = accel[np.append(True, np.diff(accel["t_ms"].astype(int)) > 0)] if len(accel) else accel
    time = 1e-3 * fast["t_ms"]
    signals = {
        "altitude": (time, 0.1 * fast["altitude"]),
        **_vector("omega", time, _TELEMETRY_RATE_STEP * fast["gyro"]),
        **_attitude(time, fast["quaternion"]),
        **_nozzle(time, fast["gimbal"]),
    }
    if len(accel):
        signals.update(_vector("specific_force", 1e-3 * accel["t_ms"], ACCELEROMETER_STEP * accel["accel"]))
    return Recording(signals, _states(time, fast["state"]), notes)


def _frames(data: bytes) -> tuple[list[tuple[int, bytes]], list[Note]]:
    """Type and payload of every frame. The recorder puts its own clock (4 bytes) and the length (2 bytes) in front of each."""
    frames, at, damaged = [], 0, 0
    while at + 6 <= len(data):
        length = int.from_bytes(data[at + 4:at + 6], "little")
        frame, at = data[at + 6:at + 6 + length], at + 6 + length
        body = frame[2:-2]
        if len(frame) < 7 or frame[:2] != _SYNC or binascii.crc_hqx(body, 0xFFFF) != int.from_bytes(frame[-2:], "little") or body[2] not in _PROTOCOLS:
            damaged += 1
        else:
            frames.append((body[1], body[3:]))
    return frames, [Note("damaged", f"{damaged} frames are damaged and left out")] if damaged else []


# --- shared -------------------------------------------------------------------------------


def _vector(name: str, time: np.ndarray, values: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {f"{name}.{axis}": (time, values[:, k]) for k, axis in enumerate("xyz")}


def _attitude(time: np.ndarray, xyz: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The firmware leaves out w after making it positive."""
    vector = xyz / QUATERNION_SCALE
    w = np.sqrt(np.clip(1.0 - (vector**2).sum(axis=1), 0.0, None))
    return {**_vector("quaternion", time, vector), "quaternion.w": (time, w)}


def _nozzle(time: np.ndarray, angles: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {"gimbal_command.x": (time, -ANGLE_STEP * angles[:, 0]), "gimbal_command.y": (time, ANGLE_STEP * angles[:, 1])}


def _states(time: np.ndarray, states: np.ndarray) -> list[tuple[str, float]]:
    entered = np.append(0, np.flatnonzero(np.diff(states.astype(int))) + 1)
    return [(STATES[states[k]] if states[k] < len(STATES) else f"state {states[k]}", float(time[k])) for k in entered]
