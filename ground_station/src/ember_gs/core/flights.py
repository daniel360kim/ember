"""Flights on this computer: what the station recorded, and logs of the SD card. All of them as the same columns.

The columns are those of ``tables.FAST``, with the battery voltage for recordings, and pressure and temperature
for SD logs. Beside each file lies a small ``.json`` with its name, notes and the figures of the list.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from ember_proto import messages as m

from . import recording
from .attitude import lean_of, spin_of
from .board import CLIMB_WINDOW, FLYING, PHASES
from .files import read_json, write_json
from .tables import FAST

SD_SUFFIX = ".bin"
SD_MAGIC = 0x4C45
SD_RECORD = np.dtype([      # src/log/sd_logger.h
    ("magic", "<u2"), ("seq", "<u2"), ("t_us", "<u4"), ("accel", "<i2", 3), ("gyro", "<i2", 3), ("q", "<i2", 3), ("pressure", "<f4"),
    ("temperature", "<i2"), ("altitude", "<i4"), ("gimbal", "<i2", 2), ("climb", "<i2"), ("phase", "u1"), ("flags", "u1"),
])
GYRO_RAW_DPS = 0.070        # deg/s for one step of the sensor at 2000 deg/s; telemetry is converted to steps of 0.061
_LONGEST_PAUSE = 10_000_000     # us between two records of one log
_GAP = 0.5                  # s without a sample that a curve is not drawn across
_VERSION = 4                # of the figures; older ones are worked out again

_FAST = np.dtype([("t_ms", "<u4"), ("q", "<i2", 3), ("gyro", "<i2", 3), ("gimbal", "<i2", 2), ("altitude", "<i2"), ("phase", "u1"), ("flags", "u1")])
_IMU = np.dtype([("t_ms", "<u4"), ("accel", "<i2", 3)])
_STATUS = np.dtype([("t_ms", "<u4"), ("battery", "<u2"), ("rest", "V16")])

_SIMULATED = "_simulated"       # in the name of the file
_NAMED = re.compile(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d(.*?)(?:_simulated)?(?:-\d+)?$")        # files that the station has written itself


class NotAFlight(ValueError):
    """The file holds nothing that can be shown."""


@dataclass
class Flight:
    columns: dict[str, np.ndarray]
    problems: list[str] = field(default_factory=list)

    @property
    def phases(self) -> list[dict]:
        phase, t = self.columns["phase"], self.columns["t"]
        known = np.isfinite(phase)
        phase, t = phase[known].astype(int), t[known]
        starts = np.append(0, np.flatnonzero(np.diff(phase)) + 1) if len(phase) else []
        return [{"phase": PHASES[phase[k]] if phase[k] < len(PHASES) else "ERROR", "t": round(float(t[k]), 3)} for k in starts]

    def figures(self) -> dict:
        t, altitude, phases = self.columns["t"], self.columns["altitude"], self.phases
        flying = np.isin(self.columns["phase"], [PHASES.index(phase) for phase in FLYING])
        flew = bool(flying.any())
        part = flying if flew else np.isfinite(altitude)
        return {
            "seconds": round(float(t[-1] - t[0]), 1), "flew": flew, "phases": phases[:200], "problems": self.problems,
            "highest": round(float(np.nanmax(altitude[part])), 1) if part.any() else None,
            "fastest": round(float(np.nanmax(self.columns["climb"][part])), 1) if flew else None,
        }

    def thinned(self, most: int) -> dict[str, np.ndarray]:
        """Every n-th row, and the first row of every phase, so that short phases survive."""
        t = self.columns["t"]
        if len(t) <= most:
            return self.columns
        keep = np.zeros(len(t), bool)
        keep[::-(-len(t) // most)] = True
        phase = self.columns["phase"]
        keep[1:] |= (phase[1:] != phase[:-1]) & (np.isfinite(phase[1:]) | np.isfinite(phase[:-1]))
        keep[-1] = True
        return {name: values[keep] for name, values in self.columns.items()}


def read(data: bytes) -> Flight:
    if data[:2] == SD_MAGIC.to_bytes(2, "little"):
        return _read_sd_log(data)
    if data[6:8] == b"\xeb\x90" or recording.read_frames(data[:4096])[0]:
        return _read_recording(data)
    raise NotAFlight("This is neither a recording of the ground station nor a log of the flight computer.")


def _read_sd_log(data: bytes) -> Flight:
    problems = []
    rows, torn, cut = _records(data)
    rows, wrong = _without_wrong_times(rows)
    if damaged := torn + wrong * SD_RECORD.itemsize:
        problems.append(f"{damaged} damaged bytes were skipped")
    if cut:
        problems.append("The file ends in the middle of a record, so the end of the flight may be missing")
    # The board reserves 64 MB and cuts the file to its length when it lands. If the power went first, what follows is an older log.
    steps = np.diff(rows["t_us"]).astype(np.int64)
    if len(ends := np.flatnonzero(steps > _LONGEST_PAUSE)):
        foreign = len(rows) - int(ends[0]) - 1
        rows = rows[:ends[0] + 1]
        problems = [problem for problem in problems if not problem.startswith("The file ends")]
        problems.append(f"The log was not closed properly; {foreign} old records behind its end are left out")
    lost = int((np.diff(_mended(rows["seq"])) - np.uint16(1)).sum())    # the counter wraps around, and so does the difference
    if lost:
        problems.append(f"{lost} of {lost + len(rows)} records are missing; the card may be too slow")
    t = np.append(0.0, np.cumsum(np.diff(rows["t_us"]).astype(float))) / 1e6
    return _flight(t, rows["q"], rows["gyro"] * GYRO_RAW_DPS, rows["accel"] * m.ACCEL_LSB_G, rows["gimbal"], rows["altitude"] / 100, rows["phase"], problems,
                   {"pressure": rows["pressure"].astype(float), "temperature": rows["temperature"] / 100})


def _records(data: bytes) -> tuple[np.ndarray, int, bool]:
    """Every complete record, how many bytes belong to none, and whether the last one is cut off. After torn ones the search
    goes on at the next number that another one follows at the right distance."""
    raw, size = np.frombuffer(data, np.uint8), SD_RECORD.itemsize
    starts = np.flatnonzero((raw[:-1] == SD_MAGIC & 0xFF) & (raw[1:] == SD_MAGIC >> 8))
    starts = starts[np.isin(starts + size, starts) | (starts + 2 * size > len(raw))]
    pieces, at = [], 0
    while (k := int(np.searchsorted(starts, at))) < len(starts) and starts[k] + size <= len(raw):
        at = int(starts[k])
        block = np.frombuffer(data, SD_RECORD, (len(raw) - at) // size, at)
        wrong = np.flatnonzero(block["magic"] != SD_MAGIC)
        pieces.append(block[:wrong[0]] if len(wrong) else block)
        at += len(pieces[-1]) * size
    if not pieces:
        raise NotAFlight("The file holds no record of the flight computer.")
    rows = np.concatenate(pieces)
    cut = len(raw) - at < size and len(raw) > at
    return rows, (at if cut else len(raw)) - len(rows) * size, cut


def _without_wrong_times(rows: np.ndarray) -> tuple[np.ndarray, int]:
    """Records whose time fits to neither neighbour, while the neighbours fit to each other. A few flipped bits would otherwise look like the end of the log."""
    before = len(rows)
    for _ in range(3):
        t = rows["t_us"]
        if len(rows) < 3:
            break
        far = np.diff(t) > _LONGEST_PAUSE       # also when the time goes back, because the difference wraps around
        wrong = np.zeros(len(rows), bool)
        wrong[1:-1] = (far[:-1] | far[1:]) & (t[2:] - t[:-2] <= _LONGEST_PAUSE)
        wrong[0] = far[0] and not far[1]
        if not wrong.any():
            break
        rows = rows[~wrong]
    return rows, before - len(rows)


def _mended(seq: np.ndarray) -> np.ndarray:
    """A number that is wrong between two that are right is no lost record."""
    seq = seq.copy()
    if len(seq) > 2:
        wrong = np.flatnonzero((seq[2:] - seq[:-2] == 2) & (seq[1:-1] - seq[:-2] != 1)) + 1
        seq[wrong] = seq[wrong - 1] + np.uint16(1)
    return seq


def _read_recording(data: bytes) -> Flight:
    frames, damaged = recording.read_frames(data)
    problems = [f"{damaged} damaged place{'' if damaged == 1 else 's'} in the file {'was' if damaged == 1 else 'were'} skipped"] if damaged else []
    kinds = np.array([frame[3] for _, frame in frames], np.uint8)
    heard = np.array([t for t, _ in frames], float) / 1000

    def of(kind: m.MsgType, layout: np.dtype) -> tuple[np.ndarray, np.ndarray]:
        chosen = [k for k in np.flatnonzero(kinds == kind) if len(frames[k][1]) == 7 + layout.itemsize]
        return np.frombuffer(b"".join(frames[k][1][5:-2] for k in chosen), layout), heard[chosen]

    rows, at = of(m.MsgType.TELEM_FAST, _FAST)
    if not len(rows):
        raise NotAFlight("The recording holds no telemetry.")
    # By the clock of the board, which does not jitter. After a restart, or a pause, by the clock of the recorder.
    steps = np.diff(rows["t_ms"].astype(float)) / 1000
    restarts = steps < -0.5
    if restarts.any():
        problems.append(f"The board started again {int(restarts.sum())} time{'' if restarts.sum() == 1 else 's'} during the recording")
    by_us = np.maximum(np.diff(at), 0.02)
    steps = np.where(restarts | (steps > by_us + 5.0), by_us, np.maximum(steps, 0.0))
    t = np.append(0.0, np.cumsum(steps))
    accel = _beside(rows["t_ms"], *(lambda imu: (imu["t_ms"], imu["accel"] * m.ACCEL_LSB_G))(of(m.MsgType.TELEM_IMU, _IMU)[0]))
    status, status_at = of(m.MsgType.TELEM_STATUS, _STATUS)
    battery = np.interp(at, status_at, status["battery"] / 1000) if len(status) else np.full(len(t), np.nan)
    return _flight(t, rows["q"], rows["gyro"] * m.GYRO_LSB_DPS, accel, rows["gimbal"], rows["altitude"] / 10, rows["phase"], problems, {"battery": battery})


def _beside(t_ms: np.ndarray, their_ms: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Accelerations come in frames of their own, right behind the ones they belong to, with nearly the same time."""
    out = np.full((len(t_ms), 3), np.nan)
    if not len(their_ms):
        return out
    # Restarts put the clock back, so times alone say nothing. The k-th frame of a time is meant by the k-th frame of the other kind.
    ours, theirs = _unwound(t_ms), _unwound(their_ms)
    k = np.clip(np.searchsorted(theirs, ours - 5), 0, len(theirs) - 1)
    near = np.abs(theirs[k] - ours) <= 10
    out[near] = values[k[near]]
    return out


def _unwound(t_ms: np.ndarray) -> np.ndarray:
    """Times that only grow: each restart adds more than any clock shows."""
    t = t_ms.astype(np.int64)
    return t + np.append(0, np.cumsum(np.diff(t) < -500)) * 2**33


def _flight(t: np.ndarray, q: np.ndarray, gyro: np.ndarray, accel: np.ndarray, gimbal: np.ndarray, altitude: np.ndarray, phase: np.ndarray,
            problems: list[str], more: dict[str, np.ndarray]) -> Flight:
    x, y, z = (q / m.QUAT_SCALE).T
    w = np.sqrt(np.clip(1.0 - x * x - y * y - z * z, 0.0, None))
    tilt, lean_x, lean_y = lean_of(x, y, z, w)
    values = (t, altitude, _climb(t, altitude), tilt, lean_x, lean_y, np.degrees(np.unwrap(np.radians(spin_of(z, w)))), *gyro.T, *accel.T, *(gimbal / 100).T,
              x, y, z, w, phase.astype(float))
    columns = {name: np.asarray(v, float) for name, v in zip(FAST, values)} | more
    gaps = np.flatnonzero(np.diff(t) > _GAP) + 1
    if len(gaps):
        columns = {name: np.insert(v, gaps, t[gaps - 1] + 0.001 if name == "t" else np.nan) for name, v in columns.items()}
    return Flight(columns, problems)


def _climb(t: np.ndarray, altitude: np.ndarray) -> np.ndarray:
    """Slope of the straight line through half a second around each moment. The altitude changes only 50 times a second, also in a log with 1000 rows."""
    if len(t) < 3 or t[-1] - t[0] < CLIMB_WINDOW:
        return np.zeros(len(t))
    step = 0.02
    grid = np.arange(t[0], t[-1] + step, step)
    even = np.interp(grid, t, altitude)
    half = round(CLIMB_WINDOW / step / 2)
    offsets = np.arange(-half, half + 1)
    slope = np.convolve(np.pad(even, half, mode="edge"), -offsets / (offsets**2).sum() / step, mode="valid")
    return np.interp(t, grid, slope)


def csv_rows(flight: Flight, rows: int = 5000):
    """The table as text, piece by piece, with a line of names and units first."""
    units = {"t": "s", "altitude": "m", "climb": "m/s", "battery": "V", "pressure": "Pa", "temperature": "degC", "phase": "", "qx": "", "qy": "", "qz": "", "qw": ""}
    names = list(flight.columns)

    def unit(name: str) -> str:
        return units.get(name, "deg/s" if name.startswith("gyro") else "g" if name.startswith("accel") else "deg")

    yield ",".join(f"{name} ({unit(name)})" if unit(name) else name for name in names) + "\n"
    digits = {"t": "%.4f", "phase": "%.0f", "pressure": "%.1f", "altitude": "%.2f"}
    form = ",".join(digits.get(name, "%.5f" if name[0] == "q" else "%.3f") for name in names)
    table = np.column_stack([flight.columns[name] for name in names])
    table = table[np.isfinite(table[:, names.index("phase")])]
    for start in range(0, len(table), rows):
        yield "\n".join(form % tuple(row) for row in table[start:start + rows]).replace("nan", "") + "\n"


# --- the folder ---------------------------------------------------------------------------------------------------------


class Library:
    """The folder with the flights. Files that somebody puts there by hand appear, too."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._lock = threading.Lock()
        self._loaded: tuple[str, float, Flight] | None = None       # the last one; a page asks for several things about it

    def list(self, *, busy: Path | None = None) -> list[dict]:
        """Newest first. ``busy`` is being written and not listed yet."""
        if not self.folder.is_dir():
            return []
        files = [path for path in self.folder.iterdir() if path.suffix in (recording.SUFFIX, SD_SUFFIX) and path != busy]
        return sorted((self.info(path.name) for path in files), key=lambda info: (info["created"], info["id"]), reverse=True)

    def path(self, flight: str) -> Path:
        path = self.folder / flight
        if Path(flight).name != flight or path.suffix not in (recording.SUFFIX, SD_SUFFIX) or not path.is_file():
            raise KeyError(flight)
        return path

    def info(self, flight: str) -> dict:
        path = self.path(flight)
        stat = path.stat()
        note = read_json(self._note(path), {})
        if note.get("version") != _VERSION or note.get("size") != stat.st_size:
            try:
                figures = self.load(flight).figures()
            except (NotAFlight, OSError, ValueError, MemoryError) as e:
                figures = {"seconds": 0.0, "flew": False, "phases": [], "problems": [str(e)], "highest": None, "fastest": None}
            note = {"name": "", "notes": ""} | note | figures | {"version": _VERSION, "size": stat.st_size}
            note.setdefault("created", _created(path, stat.st_mtime))
            self._write_note(path, note)
        kind = "sd" if path.suffix == SD_SUFFIX else "recording"
        own = _NAMED.match(path.stem)       # else it has been imported, and its name says more than ours would
        name = note["name"] or (path.stem if own is None else f"Log of {own[1].strip('_') or 'the SD card'}" if kind == "sd" else "Flight" if note["flew"] else "On the ground")
        return {"id": path.name, "name": name, "kind": kind, "created": note["created"], "size": stat.st_size, "simulated": _SIMULATED in path.stem,
                **{key: note[key] for key in ("seconds", "flew", "highest", "fastest", "phases", "notes", "problems")}}

    def load(self, flight: str) -> Flight:
        path = self.path(flight)
        changed = path.stat().st_mtime
        with self._lock:
            if self._loaded is None or self._loaded[:2] != (flight, changed):
                self._loaded = (flight, changed, read(path.read_bytes()))
            return self._loaded[2]

    def change(self, flight: str, *, name: str | None = None, notes: str | None = None) -> dict:
        self.info(flight)
        path = self.path(flight)
        note = read_json(self._note(path), {})
        if name is not None:
            note["name"] = name.strip()[:120]
        if notes is not None:
            note["notes"] = notes[:20_000]
        self._write_note(path, note)
        return self.info(flight)

    def remove(self, flight: str) -> None:
        path = self.path(flight)
        path.unlink()
        self._note(path).unlink(missing_ok=True)

    def add_log(self, name: str, data: bytes, *, simulated: bool = False) -> str:
        """A log from the card. The same one twice is kept once."""
        if known := self.find_log(name, len(data), simulated=simulated):
            if self.path(known).read_bytes() == data:
                return known
        stem = re.sub(r"[^A-Za-z0-9_-]", "", Path(name).stem) or "log"
        return self._add(f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{stem}{_SIMULATED if simulated else ''}{SD_SUFFIX}", data)

    def find_log(self, name: str, size: int, *, simulated: bool = False) -> str | None:
        """Whether a log of this name and size is here already."""
        if not self.folder.is_dir():
            return None
        return next((path.name for path in sorted(self.folder.glob(f"*_{Path(name).stem}*{SD_SUFFIX}"), reverse=True)
                     if path.stat().st_size == size and (_SIMULATED in path.stem) == simulated), None)

    def import_file(self, name: str, data: bytes) -> str:
        read(data)      # or NotAFlight
        suffix = SD_SUFFIX if data[:2] == SD_MAGIC.to_bytes(2, "little") else recording.SUFFIX
        if self.folder.is_dir():
            for path in self.folder.glob(f"*{suffix}"):
                if path.stat().st_size == len(data) and path.read_bytes() == data:
                    return path.name
        stem = re.sub(r"[^A-Za-z0-9_-]", "_", Path(name).stem)[:80] or "flight"
        return self._add(stem + suffix, data)

    def _add(self, name: str, data: bytes) -> str:
        self.folder.mkdir(parents=True, exist_ok=True)
        path, attempt = self.folder / name, 1
        while path.exists():
            attempt += 1
            path = self.folder / f"{Path(name).stem}-{attempt}{Path(name).suffix}"
        draft = path.with_name(path.name + ".new")
        draft.write_bytes(data)
        draft.replace(path)
        return path.name

    @staticmethod
    def _note(path: Path) -> Path:
        return path.with_name(path.name + ".json")

    def _write_note(self, path: Path, note: dict) -> None:
        try:
            write_json(self._note(path), note)
        except OSError:
            pass        # a folder that cannot be written to can still be looked at


def _created(path: Path, modified: float) -> str:
    """From the name, which survives copying."""
    if found := re.match(r"(?:ember_)?(\d{4})-?(\d\d)-?(\d\d)_(\d\d)-?(\d\d)-?(\d\d)", path.stem):
        try:
            return datetime(*map(int, found.groups())).astimezone().isoformat()
        except ValueError:
            pass
    return datetime.fromtimestamp(modified).astimezone().isoformat(timespec="seconds")
