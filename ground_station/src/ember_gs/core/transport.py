"""Where the bytes come from: a serial port, the simulated board, or a recording."""

from __future__ import annotations

import os
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import serial

from ember_gs_sim.board import SimBoard

from . import recording
from .ports import is_present


class TransportError(Exception):
    """The connection could not be made, or has gone. The message is for the operator."""


class Transport(ABC):
    @abstractmethod
    def read(self) -> bytes:
        """What has arrived. Waits a moment when there is nothing, never long."""

    @abstractmethod
    def write(self, data: bytes) -> None: ...

    @abstractmethod
    def close(self) -> None: ...


class SerialTransport(Transport):
    def __init__(self, port: str, baud: int = 115200) -> None:
        self.port = port
        try:
            self._serial = serial.Serial(port, baud, timeout=0.02, write_timeout=1.0)
        except (serial.SerialException, OSError, ValueError) as e:
            raise TransportError(_why_not(port, e)) from e
        self._probed = time.monotonic()

    def read(self) -> bytes:
        try:
            data = self._serial.read(self._serial.in_waiting or 1)
        except (serial.SerialException, OSError, TypeError) as e:      # TypeError: closed by another thread while waiting
            raise TransportError(f"{self.port} has been unplugged") from e
        # On a Mac an unplugged port goes on reading nothing for ever. The board is never silent for this long.
        if data:
            self._probed = time.monotonic()
        elif time.monotonic() - self._probed > 1.0:
            self._probed = time.monotonic()
            if not (os.path.exists(self.port) if os.name == "posix" else is_present(self.port)):
                raise TransportError(f"{self.port} has been unplugged")
        return data

    def write(self, data: bytes) -> None:
        try:
            self._serial.write(data)
        except (serial.SerialException, OSError, TypeError) as e:
            raise TransportError(f"{self.port} does not take data") from e

    def close(self) -> None:
        try:
            self._serial.close()
        except Exception:  # noqa: BLE001 - a port that has gone cannot be closed properly
            pass


def _why_not(port: str, e: Exception) -> str:
    text = str(e).lower()
    if "filenotfound" in text or "no such file" in text or "could not find" in text:
        return f"{port} is not there. Is the board plugged in and switched on?"
    if "permission" in text and os.name == "posix" and "/dev/tty" in port:
        return f"No permission to use {port}. On Linux your user has to be in the group dialout."
    if "permission" in text or "access is denied" in text or "busy" in text or "in use" in text:
        return f"{port} is in use by another program, such as a serial monitor or a second ground station. Close that one first."
    return f"Cannot open {port}: {e}"


class SimTransport(Transport):
    """The simulated board, on the clock of this computer. The board itself outlives the connection, as a real one with a battery does."""

    def __init__(self, board: SimBoard) -> None:
        self.board = board
        self._lock = threading.Lock()
        self._then = time.monotonic()
        self._unplugged = False

    def read(self) -> bytes:
        time.sleep(0.01)
        if self._unplugged:
            raise TransportError("The simulated board has been unplugged")
        with self._lock:
            now = time.monotonic()
            passed, self._then = min(now - self._then, 0.5), now
            return self.board.advance(passed)

    def write(self, data: bytes) -> None:
        with self._lock:
            self.board.write(data)

    def unplug(self) -> None:
        self._unplugged = True

    def close(self) -> None:
        pass


class ReplayTransport(Transport):
    """A recording, as fast as it was recorded or ``speed`` times that."""

    def __init__(self, path: Path, speed: float = 1.0) -> None:
        self._frames, _ = recording.read_frames(path.read_bytes())
        self._frames = [frame for frame in self._frames if not recording.is_command(frame[1])]
        if not self._frames:
            raise TransportError(f"{path.name} holds nothing that a board has sent")
        self._speed, self._next = speed, 0
        self.ended = False      # whether everything has been read, and whoever read it has come back for more
        self._start = time.monotonic()
        self.duration = (self._frames[-1][0] - self._frames[0][0]) / 1000

    @property
    def time(self) -> float:
        return min((time.monotonic() - self._start) * self._speed, self.duration)

    def read(self) -> bytes:
        self.ended = self._next == len(self._frames)
        time.sleep(0.01)
        # Not from ``time``: that stops at the duration, which rounding can put just before the last frame.
        until = self._frames[0][0] + (time.monotonic() - self._start) * self._speed * 1000
        out = bytearray()
        while self._next < len(self._frames) and self._frames[self._next][0] <= until:
            out += self._frames[self._next][1]
            self._next += 1
        return bytes(out)

    def write(self, data: bytes) -> None:
        raise TransportError("A recording cannot be commanded")

    def close(self) -> None:
        pass
