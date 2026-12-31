"""``main.cpp`` of the flight computer, flown on the simulated board of ``board.cpp``."""

from __future__ import annotations

import ctypes
import shutil
from pathlib import Path

import numpy as np

from ember_sim.deploy.native import compile_cpp

#: Headers that need the Teensy. An empty file of the same name hides each of them; board.cpp declares what they would.
_HARDWARE = ("Arduino.h", "app/builtin_tests.h", "comms/rf24_transport.h", "comms/usb_transport.h", "drivers/bmp388.h",
             "drivers/lsm6dsr.h", "log/sd_logger.h", "status/indicators.h", "status/power.h")
_PURE = ("actuators/calibration.cpp", "control/*.cpp", "flight/*.cpp", "comms/*.cpp", "drivers/bmp388_compensate.cpp")

STATE, NOZZLE, SERVO, QUAT, ALTITUDE, CLIMB, RELEASED = 0, slice(1, 3), slice(3, 5), slice(5, 9), 9, 10, 11     # columns of the log


class Board:
    """One flight computer. It can fly once, because main.cpp keeps its state in globals."""

    def __init__(self, folder: Path, firmware: Path):
        """``folder`` is where it is built."""
        for header in _HARDWARE:
            (folder / header).parent.mkdir(parents=True, exist_ok=True)
            (folder / header).touch()
        source = firmware / "src"
        shutil.copy(source / "main.cpp", folder)
        shutil.copy(Path(__file__).with_name("board.cpp"), folder)
        sources = [folder / "board.cpp", *(f for pattern in _PURE for f in sorted(source.glob(pattern)))]
        library = compile_cpp(sources, folder / "board.so", include=(folder, source, source / "control", firmware / "include"),
                              flags=("-std=c++17", "-O1", "-shared", "-fPIC", "-fno-access-control"))
        self.library = ctypes.CDLL(str(library))

    def fly(self, readings: np.ndarray, *, tick: float, pad: float = 20.0) -> np.ndarray:
        """Play back (T, 7) readings of gyro, accelerometer and altitude, one every ``tick`` seconds, after
        ``pad`` seconds at rest in the first one. Returns the log (T, 12)."""
        readings, log = np.ascontiguousarray(readings, np.float32), np.empty((len(readings), 12), np.float32)
        self.library.board_fly(len(readings), round(1e6 * tick), ctypes.c_double(pad), *(a.ctypes.data_as(ctypes.c_void_p) for a in (readings, log)))
        return log
