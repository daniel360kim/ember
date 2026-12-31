"""What was heard, kept in a file. Every session with a board is recorded from its first frame, without being asked.

A ``.embr`` file is a row of records, little-endian: ``u32`` ms since the recording began, ``u16`` length, one frame
of the wire protocol. The commands that were sent are in it too; their types are 0x20 to 0x3F. A computer that
stops in the middle leaves a torn last record, which readers skip.
"""

from __future__ import annotations

import struct
import time
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

from ember_proto.crc import crc16_ccitt
from ember_proto.framing import SYNC0, SYNC1, VERSIONS

SUFFIX = ".embr"
_RECORD = struct.Struct("<IH")


class Recorder:
    """Writes to ``folder``. The file appears with the first frame."""

    def __init__(self, folder: Path, name: str = "") -> None:
        self._folder, self._suffix = folder, f"_{name}{SUFFIX}" if name else SUFFIX
        self._file: BinaryIO | None = None
        self._start = 0.0
        self.path: Path | None = None
        self.started: datetime | None = None
        self.seconds = 0.0
        self.bytes = 0
        self.error: str | None = None

    def write(self, frame: bytes) -> None:
        if self.error is not None:
            return
        try:
            if self._file is None:
                self._open()
            self.seconds = time.monotonic() - self._start
            self._file.write(_RECORD.pack(int(self.seconds * 1000) & 0xFFFFFFFF, len(frame)) + frame)
            self.bytes += _RECORD.size + len(frame)
        except OSError as e:
            self.error = f"Cannot record to {self._folder}: {e.strerror or e}"

    def _open(self) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        self.started = datetime.now().astimezone()
        stem = self.started.strftime("%Y-%m-%d_%H-%M-%S")
        for attempt in range(100):
            path = self._folder / f"{stem}{f'-{attempt}' if attempt else ''}{self._suffix}"
            try:
                self._file = open(path, "xb")  # noqa: SIM115 - open until the session ends
            except FileExistsError:
                continue
            self.path, self._start = path, time.monotonic()
            return
        raise OSError(f"too many recordings named {stem}")

    def flush(self) -> None:
        """Once a second, so that a crash costs a second and not the flight."""
        if self._file is not None and self.error is None:
            try:
                self._file.flush()
            except OSError as e:
                self.error = f"Cannot record to {self._folder}: {e.strerror or e}"

    def close(self, *, keep: bool = True) -> Path | None:
        """The finished file, or none when there was nothing worth keeping."""
        if self._file is None:
            return None
        try:
            self._file.close()
        except OSError:
            pass
        self._file = None
        if keep:
            return self.path
        self.path.unlink(missing_ok=True)
        return None


def read_frames(data: bytes) -> tuple[list[tuple[int, bytes]], int]:
    """Time in ms and frame of every intact record, and how many were damaged."""
    frames, at, damaged = [], 0, 0
    while at + _RECORD.size <= len(data):
        time_ms, length = _RECORD.unpack_from(data, at)
        frame = data[at + _RECORD.size:at + _RECORD.size + length]
        if is_frame(frame):
            frames.append((time_ms, frame))
            at += _RECORD.size + length
            continue
        damaged += 1
        # The length itself may be what is damaged. Go on where the next frame begins.
        following = data.find(bytes((SYNC0, SYNC1)), at + _RECORD.size + 2)
        if following < 0:
            break
        at = following - _RECORD.size
    return frames, damaged


def is_frame(frame: bytes) -> bool:
    return (len(frame) >= 7 and frame[0] == SYNC0 and frame[1] == SYNC1 and frame[2] == len(frame) - 7 and frame[4] in VERSIONS
            and crc16_ccitt(frame[2:-2]) == int.from_bytes(frame[-2:], "little"))


def is_command(frame: bytes) -> bool:
    return 0x20 <= frame[3] < 0x40
