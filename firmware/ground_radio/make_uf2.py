"""Turns firmware.bin into a UF2 file for the bootloader drive of the board (SAMD21, application at 0x2000)."""

import struct
import sys
from pathlib import Path

START, FAMILY_SAMD21 = 0x2000, 0x68ED2B88


def uf2(image: bytes) -> bytes:
    pages = [image[i:i + 256].ljust(256, b"\0") for i in range(0, len(image), 256)]
    return b"".join(
        struct.pack("<8I", 0x0A324655, 0x9E5D5157, 0x2000, START + 256 * n, 256, n, len(pages), FAMILY_SAMD21) + page.ljust(476, b"\0")
        + struct.pack("<I", 0x0AB16F30)
        for n, page in enumerate(pages))


if __name__ == "__main__":
    source, target = sys.argv[1:]
    Path(target).write_bytes(uf2(Path(source).read_bytes()))
