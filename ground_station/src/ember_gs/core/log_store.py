"""LogStore: assembles LOG_CHUNK sequences into complete files.

Detects sequence gaps and verifies the LOG_END CRC-32 (zlib). Downloads keep
the raw bytes; decode() parses them into a structured numpy array using the
final SD record format (44 B/record, resync on magic since records may be
dropped under load).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ember_proto import messages as m

# SD log record: little-endian packed, 44 bytes, repeated. Records may be
# dropped under write load, so parsers resync on the magic (and monotonic seq).
RECORD_MAGIC = 0x4C45
RECORD_DTYPE = np.dtype([
    ("magic", "<u2"),
    ("seq", "<u2"),
    ("t_us", "<u4"),
    ("raw_accel", "<i2", (3,)),
    ("raw_gyro", "<i2", (3,)),
    ("q_xyz", "<i2", (3,)),
    ("press_pa", "<f4"),
    ("temp_cC", "<i2"),
    ("alt_cm", "<i4"),
    ("gimbal_cmd_x_cdeg", "<i2"),
    ("gimbal_cmd_y_cdeg", "<i2"),
    ("vz_cms", "<i2"),
    ("state", "u1"),
    ("flags", "u1"),
])
assert RECORD_DTYPE.itemsize == 44

# raw_gyro is the LSM6DSR's own count, 70 mdps/LSB at the +/-2000 dps range the
# firmware sets (drivers/lsm6dsr.h). Telemetry repacks the rate at a different
# scale, messages.GYRO_LSB_DPS, which must not be used on log records.
RAW_GYRO_LSB_DPS = 0.070


def decode_records(data: bytes) -> np.ndarray:
    """Parse raw SD log bytes into a structured array of RECORD_DTYPE.

    Walks the buffer resyncing on RECORD_MAGIC: a record is accepted when its
    magic matches; otherwise the scan advances one byte (dropped/partial
    records under load leave torn bytes behind).
    """
    size = RECORD_DTYPE.itemsize
    records = []
    off = 0
    n = len(data)
    while off + size <= n:
        if data[off] == (RECORD_MAGIC & 0xFF) and data[off + 1] == (RECORD_MAGIC >> 8):
            rec = np.frombuffer(data, dtype=RECORD_DTYPE, count=1, offset=off)
            records.append(rec)
            off += size
        else:
            off += 1
    if not records:
        return np.empty(0, dtype=RECORD_DTYPE)
    return np.concatenate(records)


@dataclass
class LogDownload:
    index: int
    expected_size: Optional[int] = None  # from LogInfo, if known
    chunks: dict[int, bytes] = field(default_factory=dict)  # seq -> data
    end_crc32: Optional[int] = None
    complete: bool = False

    @property
    def bytes_received(self) -> int:
        return sum(len(c) for c in self.chunks.values())

    @property
    def gaps(self) -> list[int]:
        """Missing sequence numbers below the highest seen."""
        if not self.chunks:
            return []
        top = max(self.chunks)
        return [s for s in range(top + 1) if s not in self.chunks]

    def assemble(self) -> bytes:
        """Concatenate chunks in order. Raises if there are gaps."""
        if self.gaps:
            raise ValueError(f"log {self.index}: missing chunks {self.gaps}")
        return b"".join(self.chunks[s] for s in sorted(self.chunks))

    @property
    def crc_ok(self) -> Optional[bool]:
        """True/False once LOG_END arrived and there are no gaps, else None."""
        if self.end_crc32 is None or self.gaps:
            return None
        return (zlib.crc32(self.assemble()) & 0xFFFFFFFF) == self.end_crc32

    def decode(self) -> np.ndarray:
        """Decode the downloaded log into a structured array (RECORD_DTYPE),
        resyncing on the record magic. Raw bytes remain available via
        assemble()."""
        return decode_records(self.assemble())


class LogStore:
    """Tracks LogInfo listings and in-flight downloads."""

    def __init__(self) -> None:
        self.infos: dict[int, m.LogInfo] = {}
        self.downloads: dict[int, LogDownload] = {}

    def on_log_info(self, info: m.LogInfo) -> None:
        self.infos[info.index] = info

    def start_download(self, index: int) -> LogDownload:
        info = self.infos.get(index)
        dl = LogDownload(index=index,
                         expected_size=info.size_bytes if info else None)
        self.downloads[index] = dl
        return dl

    def on_log_chunk(self, chunk: m.LogChunk) -> Optional[LogDownload]:
        dl = self.downloads.get(chunk.index)
        if dl is None:  # unsolicited chunk: track it anyway
            dl = self.start_download(chunk.index)
        dl.chunks[chunk.seq] = chunk.data
        return dl

    def on_log_end(self, end: m.LogEnd) -> Optional[LogDownload]:
        dl = self.downloads.get(end.index)
        if dl is None:
            return None
        dl.end_crc32 = end.crc32
        dl.complete = not dl.gaps and dl.crc_ok is True
        return dl
