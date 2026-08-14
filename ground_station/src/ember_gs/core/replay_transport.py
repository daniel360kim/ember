"""ReplayTransport: plays back a .embr recording, preserving frame timing.

.embr format (little-endian): repeated [u32 t_ms][u16 len][frame bytes].
"""

from __future__ import annotations

import struct
import time
from pathlib import Path

from .transport import Transport, TransportError

_HEADER = struct.Struct("<IH")


def load_embr(path: str | Path) -> list[tuple[int, bytes]]:
    """Parse a .embr file into [(t_ms, frame_bytes), ...]."""
    data = Path(path).read_bytes()
    records = []
    off = 0
    while off + _HEADER.size <= len(data):
        t_ms, length = _HEADER.unpack_from(data, off)
        off += _HEADER.size
        if off + length > len(data):
            raise TransportError(f"{path}: truncated record at offset {off}")
        records.append((t_ms, data[off:off + length]))
        off += length
    if off != len(data):
        raise TransportError(f"{path}: {len(data) - off} trailing bytes")
    return records


class ReplayTransport(Transport):
    """Emits recorded frames on the original timeline. write() is a no-op
    (there is nothing to command); at end of file the stream simply idles."""

    def __init__(self, path: str | Path, speed: float = 1.0) -> None:
        self._records = load_embr(path)
        self._path = str(path)
        self._speed = speed
        self._i = 0
        self._t0 = time.monotonic()

    def read(self) -> bytes:
        if self._i >= len(self._records):
            time.sleep(0.02)
            return b""
        elapsed_ms = (time.monotonic() - self._t0) * 1000.0 * self._speed
        out = bytearray()
        while self._i < len(self._records) and self._records[self._i][0] <= elapsed_ms:
            out += self._records[self._i][1]
            self._i += 1
        if not out:
            time.sleep(0.005)
        return bytes(out)

    def write(self, data: bytes) -> None:
        pass  # commands have no meaning against a recording

    def close(self) -> None:
        pass

    @property
    def description(self) -> str:
        return f"replay:{self._path}"

    @property
    def finished(self) -> bool:
        return self._i >= len(self._records)
