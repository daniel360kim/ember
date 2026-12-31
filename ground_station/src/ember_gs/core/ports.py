"""Which serial ports there are, and which of them is a flight computer."""

from __future__ import annotations

import re
from dataclasses import dataclass

from serial.tools import list_ports

TEENSY_VENDOR = 0x16C0
#: The ground radio (firmware/ground_radio) while its firmware runs; its bootloader has another product number.
GROUND_RADIO = (0x239A, 0x8013)
#: Ports that every Mac has and nobody means.
_HIDDEN = ("bluetooth-incoming-port", "debug-console", "wlan-debug")


@dataclass(frozen=True)
class Port:
    device: str
    name: str
    #: Probably a flight computer, at the other end of the cable or of the radio.
    board: bool
    #: It is reached by radio.
    radio: bool = False


def find_ports() -> list[Port]:
    """Flight computers first."""
    ports = []
    for p in list_ports.comports():
        if any(word in p.device.lower() for word in _HIDDEN) or (p.vid is None and p.device.startswith("/dev/ttyS")):
            continue
        radio = (p.vid, p.pid) == GROUND_RADIO
        board = radio or p.vid == TEENSY_VENDOR
        # Windows puts the port into the description: "USB Serial Device (COM5)".
        described = re.sub(r"\s*\(COM\d+\)$", "", p.description or "").strip()
        name = "Ground radio" if radio else "Teensy flight computer" if board else described if described not in ("", "n/a") else "Serial port"
        ports.append(Port(p.device, name, board, radio))
    return sorted(ports, key=lambda p: (not p.board, p.radio, [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.device)]))


def is_present(device: str) -> bool:
    return any(p.device == device for p in list_ports.comports())
