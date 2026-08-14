"""Transport abstraction: a byte pipe the link layer reads/writes.

Serial (USB or NRF24 relay), simulator and replay transports all present the
same interface, so the rest of the app never knows which one it is on.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod

import serial
import serial.tools.list_ports


class TransportError(Exception):
    """Transport open/read/write failure."""


class Transport(ABC):
    """A byte-stream transport. read() may return b'' when idle."""

    @abstractmethod
    def read(self) -> bytes:
        """Return whatever bytes are available (possibly none). Non-blocking
        or short-blocking; must never block indefinitely."""

    @abstractmethod
    def write(self, data: bytes) -> None:
        """Send bytes to the flight computer."""

    @abstractmethod
    def close(self) -> None:
        """Release resources. Idempotent."""

    @property
    def description(self) -> str:
        return type(self).__name__


def list_serial_ports() -> list[tuple[str, str]]:
    """Return [(device, human description), ...] for present serial ports."""
    return [(p.device, p.description or "") for p in serial.tools.list_ports.comports()]


class SerialTransport(Transport):
    """pyserial-backed transport with short-timeout, non-blocking-ish reads."""

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 0.02) -> None:
        try:
            self._ser = serial.Serial(port=port, baudrate=baudrate, timeout=timeout,
                                      write_timeout=1.0)
        except serial.SerialException as e:
            raise TransportError(f"cannot open {port}: {e}") from e
        self._port = port
        self._last_probe = 0.0

    def read(self) -> bytes:
        try:
            n = self._ser.in_waiting
            data = self._ser.read(n or 1)  # blocks at most `timeout`
        except (serial.SerialException, OSError) as e:
            raise TransportError(f"read failed on {self._port}: {e}") from e
        if not data:
            # macOS quirk: after the USB device is unplugged the stale fd
            # reads empty forever instead of raising, so a dead link looks
            # identical to a quiet one. Probe the device node (rate-limited)
            # and raise so LinkWorker's reconnect loop takes over.
            now = time.monotonic()
            if now - self._last_probe > 0.5:
                self._last_probe = now
                if not os.path.exists(self._port):
                    raise TransportError(f"{self._port} disappeared (device unplugged)")
        return data

    def write(self, data: bytes) -> None:
        try:
            self._ser.write(data)
        except (serial.SerialException, OSError) as e:
            raise TransportError(f"write failed on {self._port}: {e}") from e

    def close(self) -> None:
        try:
            self._ser.close()
        except Exception:
            pass

    @property
    def description(self) -> str:
        return f"serial:{self._port}@{self._ser.baudrate}"
