"""Frame encoding and incremental parsing for the Ember wire protocol.

Frame layout (little-endian):
    0xEB 0x90 | len u8 | type u8 | ver u8 | payload[len] | crc16 u16 LE

crc16 = CRC-16/CCITT-FALSE over len..payload. len counts payload bytes only,
max 25 so a whole frame fits one 32-byte NRF24 packet.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from .crc import crc16_ccitt
from .errors import LengthError

SYNC0 = 0xEB
SYNC1 = 0x90
PROTOCOL_VERSION = 2
#: Versions this side understands. Version 2 only adds messages.
VERSIONS = (1, 2)
MAX_PAYLOAD = 25
FRAME_OVERHEAD = 7  # sync(2) + len + type + ver + crc(2)
MAX_FRAME = MAX_PAYLOAD + FRAME_OVERHEAD  # 32


@dataclass(frozen=True)
class Frame:
    """A validated wire frame."""

    type: int
    payload: bytes
    version: int = PROTOCOL_VERSION

    @property
    def raw(self) -> bytes:
        return encode_frame(self.type, self.payload, self.version)


def encode_frame(msg_type: int, payload: bytes = b"", version: int = PROTOCOL_VERSION) -> bytes:
    """Encode a complete frame, sync bytes through CRC."""
    if len(payload) > MAX_PAYLOAD:
        raise LengthError(f"payload {len(payload)} B exceeds max {MAX_PAYLOAD}")
    header = struct.pack("<BBB", len(payload), msg_type, version)
    crc = crc16_ccitt(header + payload)
    return bytes((SYNC0, SYNC1)) + header + payload + struct.pack("<H", crc)


class FrameParser:
    """Incremental byte-stream frame parser with resync.

    Feed arbitrary chunks via :meth:`feed`; it yields ``Frame`` objects for
    every valid frame found. On a bad sync byte, oversize length, CRC mismatch
    or version mismatch, the parser discards one byte past the sync marker and
    rescans, counting the error.
    """

    def __init__(self, versions: tuple[int, ...] = VERSIONS) -> None:
        self.versions = versions
        self.crc_errors = 0
        self.version_errors = 0
        self.length_errors = 0
        self.foreign: int | None = None  # the last version that was not one of ours
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[Frame]:
        """Consume *data*, returning all complete valid frames."""
        self._buf.extend(data)
        frames: list[Frame] = []
        buf = self._buf
        while True:
            # Find sync marker.
            start = buf.find(bytes((SYNC0, SYNC1)))
            if start < 0:
                # Keep a trailing lone SYNC0 in case SYNC1 arrives next.
                keep = 1 if buf and buf[-1] == SYNC0 else 0
                del buf[: len(buf) - keep]
                break
            if start > 0:
                del buf[:start]
            if len(buf) < 5:  # need sync(2) + len + type + ver
                break
            length = buf[2]
            if length > MAX_PAYLOAD:
                self.length_errors += 1
                del buf[:2]  # skip this sync, rescan
                continue
            total = FRAME_OVERHEAD + length
            if len(buf) < total:
                break
            msg_type = buf[3]
            version = buf[4]
            body = bytes(buf[2 : 5 + length])  # len..payload
            crc_rx = struct.unpack_from("<H", buf, 5 + length)[0]
            if crc16_ccitt(body) != crc_rx:
                self.crc_errors += 1
                del buf[:2]
                continue
            if version not in self.versions:
                self.version_errors += 1
                self.foreign = version
                del buf[:total]
                continue
            frames.append(Frame(type=msg_type, payload=body[3:], version=version))
            del buf[:total]
        return frames

    def reset(self) -> None:
        """Drop buffered bytes (error counters are preserved)."""
        self._buf.clear()
