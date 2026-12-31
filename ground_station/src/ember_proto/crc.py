"""CRC-16/CCITT-FALSE, as used by the Ember wire protocol.

Poly 0x1021, init 0xFFFF, no reflection, no xor-out.
Check value: crc16_ccitt(b"123456789") == 0x29B1.
"""

from __future__ import annotations

from binascii import crc_hqx


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    """Return the CRC-16/CCITT-FALSE of *data*."""
    return crc_hqx(data, crc)
