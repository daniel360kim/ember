"""A process that reads CAD files for the server.

A few hundred bytes can place the same part a million times or ask for a hundred gigabytes of memory, and a
damaged file can crash the geometry kernel. Nothing but the file should suffer from that. So the server lets a
process of its own read CAD files, and ends it when that takes too long or too much memory.

The process stays for the next file, because loading a geometry kernel takes as long as reading most files.
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import threading
import time
import traceback
from contextlib import suppress
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..spec.vehicle import CadModel
from .spare import SIGKILL

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    from ..cad import CadResult

PATIENCE = 240.0        # s for one file. The largest that ``cad.model`` admits take two minutes, and browsers wait for five.
MEMORY = 8e9            # bytes for one file, and no more than half of what there is. The largest take five.
LOOK = 0.1              # s between looks at them
IDLE = 600.0            # s without a file after which the process ends
_KERNELS = ("meshes", "skin", "protrusions", "brep")    # modules of ``cad`` that take long to load, the slowest last

Read = Callable[[CadModel, Path], "CadResult"]


def _cad_geometry(model: CadModel, folder: Path) -> "CadResult":
    from ..cad import cad_geometry

    return cad_geometry(model, base_dir=folder)


class CadReader:
    """Reads one file after another in at most one process. Call it like :func:`~ember_sim.cad.cad_geometry`."""

    def __init__(self, read: Read = _cad_geometry):
        """``read`` does the work over there, so it has to be a function of some module."""
        self._read = read
        self._busy = threading.Lock()
        self._process: Any = None
        self._pipe: Connection | None = None
        self._used = -math.inf
        self._closed = False

    def __call__(self, model: CadModel, folder: Path) -> "CadResult":
        """
        Raises:
            ValueError: the file cannot be read, or not within reason.
            OSError: it could not be read this time. The computer was too busy or short of memory.
            ImportError: there is no geometry kernel.
        """
        with self._busy:
            self._start()
            answer = self._answer(model, folder)
            self._used = time.monotonic()
        if isinstance(answer, Exception):
            raise answer
        return answer

    def expect(self) -> None:
        """Somebody is choosing a file, so load what it takes to read one. Returns at once."""
        if self._busy.acquire(blocking=False):
            try:
                with suppress(OSError):     # the file will not be read either, and that says why
                    self._start()
                self._used = time.monotonic()
            finally:
                self._busy.release()

    def retire(self, after: float = IDLE) -> None:
        """End the process if nobody has had a use for it in this many seconds."""
        if self._process and self._busy.acquire(blocking=False):
            try:
                if time.monotonic() - self._used > after:
                    self._end()
            finally:
                self._busy.release()

    def close(self) -> None:
        """End the process, whatever it is doing, and start no other for the files that wait."""
        self._closed = True
        if process := self._process:
            process.kill()

    # -- internals ----------------------------------------------------------------------

    def _start(self) -> None:
        if self._closed:
            raise OSError("the server is shutting down")
        if self._process and self._process.is_alive():
            return
        self._end()
        context = get_context("spawn")      # a copy of the server would inherit locks that its threads hold
        pipe, far_end = context.Pipe()
        process = context.Process(target=_serve, args=(far_end, self._read), daemon=True)
        process.start()
        far_end.close()
        self._process, self._pipe = process, pipe

    def _end(self) -> None:
        if self._process:
            self._process.kill()
            self._process.join()
            self._pipe.close()
            self._process = self._pipe = None

    def _answer(self, model: CadModel, folder: Path) -> "CadResult | Exception":
        file, end, room = Path(model.file).name, time.monotonic() + PATIENCE, _room()
        try:
            self._pipe.send((model, folder))
            while not self._pipe.poll(LOOK):
                late, large = time.monotonic() > end, _memory(self._process.pid) > room
                if late or large:
                    self._end()
                    error, limit = (TimeoutError, f"{PATIENCE / 60:.0f} minutes") if late else (ValueError, f"{room / 1e9:.0f} GB of memory")
                    return error(f"{file} takes more than {limit} to read, so that was given up. If it is not damaged, export only the parts that matter for shape and weight, or a coarser mesh")
            return self._pipe.recv()
        except (EOFError, OSError):
            self._process.join()
            code = self._process.exitcode
            if code == -SIGKILL:        # no fault of its own does that to a process
                return OSError(f"{file} was not read: the program for CAD files was ended from outside, probably because the computer ran out of memory. Close other programs and try again")
            return ValueError(f"{file} cannot be read: the geometry kernel crashed on it ({_last_words(code)}). Perhaps another export is sound, for instance as STL")


def _room() -> float:
    """Bytes of memory that reading a file may take."""
    try:
        return min(MEMORY, 0.5 * os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, ValueError, OSError):
        return MEMORY


def _memory(pid: int) -> float:
    """Bytes of memory that a process takes, zero where nobody says so."""
    with suppress(OSError):
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    with suppress(OSError, ValueError):     # macOS
        return 1024.0 * int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout)
    return 0.0


def _last_words(code: int) -> str:
    return f"exit code {code}" if code >= 0 else f"signal {-code}, {signal.strsignal(-code)}"


# --- in the process ----------------------------------------------------------------------


def _serve(pipe: "Connection", read: Read) -> None:
    """Answer requests with results or exceptions, until the server is gone."""
    from ..cad.load import backend

    signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl-C in the terminal is meant for the server, which ends this process
    with suppress(OSError):                         # on Linux: should memory run out, this process goes first
        Path("/proc/self/oom_score_adj").write_text("1000")
    for module in _KERNELS:
        if pipe.poll():                             # somebody waits already, and not every file needs all of them
            break
        with suppress(ImportError):
            backend(module)
    with suppress(EOFError, OSError):
        while True:
            pipe.send(_tried(read, *pipe.recv()))


def _tried(read: Read, model: CadModel, folder: Path) -> "CadResult | Exception":
    try:
        return read(model, folder)
    except ImportError as e:
        return ImportError(str(e))
    except (ValueError, LookupError) as e:
        return ValueError(str(e))
    except Exception as e:      # the kernel has many kinds, without a common base class
        traceback.print_exc()
        return ValueError(f"{Path(model.file).name} cannot be read: {type(e).__name__}{f': {e}' if str(e) else ''}")
