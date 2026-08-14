"""Recorder: taps raw valid frames into a timestamped .embr file.

File format (little-endian): repeated records of
    [u32 t_ms since recording start][u16 len][frame bytes]
"""

from __future__ import annotations

import struct
import time
from pathlib import Path
from typing import BinaryIO, Optional


class Recorder:
    def __init__(self) -> None:
        self._file: Optional[BinaryIO] = None
        self._t0 = 0.0
        self.path: Optional[Path] = None
        self.frames_written = 0

    @property
    def active(self) -> bool:
        return self._file is not None

    def start(self, path: str | Path) -> None:
        self.stop()
        self.path = Path(path)
        self._file = open(self.path, "wb")
        self._t0 = time.monotonic()
        self.frames_written = 0

    def on_frame(self, raw: bytes, _msg: object = None) -> None:
        """Slot for LinkWorker.frame_received."""
        if self._file is None:
            return
        t_ms = int((time.monotonic() - self._t0) * 1000) & 0xFFFFFFFF
        self._file.write(struct.pack("<IH", t_ms, len(raw)) + raw)
        self.frames_written += 1

    def stop(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def default_recording_path(directory: str | Path = ".") -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return Path(directory) / f"ember_{stamp}.embr"
