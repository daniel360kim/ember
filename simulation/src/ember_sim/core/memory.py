"""How much memory this computer has, and what a process takes of it. Linux, macOS and Windows tell it in different ways."""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
from contextlib import suppress
from pathlib import Path


def installed() -> float:
    """Bytes, infinite where nobody says so."""
    if sys.platform == "win32":
        return float(_status().installed)
    try:
        return float(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError):
        return math.inf


def free() -> float:
    """Bytes to be had without swapping, infinite where nobody says so."""
    if sys.platform == "win32":
        return float(_status().free)
    with suppress(OSError, StopIteration), open("/proc/meminfo", encoding="ascii") as f:
        return next(1024.0 * int(line.split()[1]) for line in f if line.startswith("MemAvailable"))
    return 0.5 * installed()        # macOS only tells it after some arithmetic, and half of it is a fair guess


def taken_by(pid: int) -> float:
    """Bytes that a process takes, zero where nobody says so."""
    if sys.platform == "win32":
        return _committed(pid)
    with suppress(OSError):
        return float(int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE"))
    with suppress(OSError, ValueError):     # macOS
        return 1024.0 * int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout)
    return 0.0


# --- Windows --------------------------------------------------------------------------------


class _Status(ctypes.Structure):
    """MEMORYSTATUSEX."""

    _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32), ("installed", ctypes.c_uint64), ("free", ctypes.c_uint64), ("others", ctypes.c_uint64 * 5)]


class _Counters(ctypes.Structure):
    """PROCESS_MEMORY_COUNTERS."""

    _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32), ("others", ctypes.c_size_t * 6), ("committed", ctypes.c_size_t), ("most", ctypes.c_size_t)]


def _status() -> _Status:
    status = _Status(ctypes.sizeof(_Status))
    ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status))
    return status


def _committed(pid: int) -> float:
    kernel, counters, code = ctypes.WinDLL("kernel32"), _Counters(ctypes.sizeof(_Counters)), ctypes.c_uint32()
    kernel.OpenProcess.restype = ctypes.c_void_p
    process = ctypes.c_void_p(kernel.OpenProcess(0x1000, False, pid))       # to ask about it, and for nothing else
    kernel.K32GetProcessMemoryInfo(process, ctypes.byref(counters), counters.size)
    kernel.GetExitCodeProcess(process, ctypes.byref(code))
    kernel.CloseHandle(process)
    return float(counters.committed) if code.value == 259 else 0.0      # still active. One that has ended goes on telling what it took
