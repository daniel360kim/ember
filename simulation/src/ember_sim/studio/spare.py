"""One process ahead.

Every job has a process of its own, and a process takes longer to load torch and the simulator
than to compute a flight. So the next one is started before it is needed. ``python -m
ember_sim.jobs --wait`` gets everything ready for a flight and waits at its standard input to
be told which run it is. From then on it is a job like any other.

Nobody has to clean up after it. However the server ends, the system closes its end of the
pipe, and a process that comes to the end of its input before it has a run exits by itself.
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

SOURCES = Path(__file__).parents[1]
ROOM = 1.5e9  # bytes of memory that have to be free for a process that nobody has asked for; it takes 0.6e9 of them

SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # Windows has only one way to end a process


def signal_group(process: subprocess.Popen, how: int) -> None:
    """Signal a job and everything it started."""
    if os.name == "nt":
        process.terminate()
        return
    with suppress(ProcessLookupError, PermissionError):  # macOS says EPERM for a group that is only zombies
        os.killpg(process.pid, how)


def _code_on_disk() -> int:
    """Another number after any edit of the simulator, and after a package has been installed or removed."""
    files = [os.path.join(folder, name) for folder, _, names in os.walk(SOURCES) for name in names if name.endswith(".py")]
    versions = []
    for path in [*files, *(folder for folder in sys.path if folder.endswith("-packages"))]:
        with suppress(OSError):
            versions.append((path, os.stat(path).st_mtime_ns))
    return hash(tuple(versions))


def _free_memory() -> float:
    """Bytes to be had without swapping. Where it takes more than a look into a file to know, there is enough."""
    try:
        return 1024.0 * int(re.search(r"MemAvailable:\s*(\d+)", Path("/proc/meminfo").read_text())[1])
    except (OSError, TypeError):
        return math.inf


@dataclass(frozen=True)
class Recipe:
    """What the process of a job is made from. One that waits can only stand in for a new one if both have the same."""

    command: tuple[str, ...]
    cwd: Path
    env: Mapping[str, str]
    code: int = field(default_factory=_code_on_disk)

    @property
    def options(self) -> dict[str, object]:
        """For ``Popen``. Ctrl-C in the server's terminal must not reach jobs before the server has asked them to stop, hence the session."""
        return {"cwd": self.cwd, "env": self.env, "stderr": subprocess.STDOUT, "start_new_session": True}


class WaitingProcess(subprocess.Popen):
    """A process without a run. What it prints meanwhile goes to the output of its run later, as if it had just been started."""

    def __init__(self, recipe: Recipe):
        self.recipe, self._said = recipe, tempfile.TemporaryFile()
        super().__init__([*recipe.command, "--wait"], stdin=subprocess.PIPE, stdout=self._said, **recipe.options)

    def fits(self, recipe: Recipe) -> bool:
        return self.recipe == recipe and self.poll() is None

    def give(self, run: Path, output: Path) -> None:
        """Make it the job of this run. Raises OSError if it has died this very moment."""
        self.stdin.write(json.dumps([str(run), str(output)]).encode() + b"\n")
        self.stdin.close()

    def last_words(self) -> bytes:
        """What a dead process said while it had no run."""
        self._said.seek(0)
        return self._said.read()


class Spare:
    """At most one process that waits."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: WaitingProcess | None = None
        self._wanted = -math.inf  # when somebody last had a use for one
        self._closed = False

    @property
    def pid(self) -> int | None:
        process = self._process
        return process.pid if process else None

    def prepare(self, recipe: Recipe) -> None:
        """See to it that a process made from this recipe waits, unless memory is short."""
        with self._lock:
            self._wanted = time.monotonic()
            if self._closed or (self._process and self._process.fits(recipe)):
                return
            self._end()
            if _free_memory() > ROOM:
                with suppress(OSError):  # the job will not start either, and that says why
                    self._process = WaitingProcess(recipe)

    def take(self, recipe: Recipe, run: Path, output: Path) -> WaitingProcess | None:
        """The waiting process, now with this run and its output in this file. None if there is none that will do."""
        with self._lock:
            if not (self._process and self._process.fits(recipe)):
                return None
            try:
                self._process.give(run, output)
            except OSError:
                return None
            process, self._process = self._process, None
            return process

    def retire(self, after: float) -> None:
        """Let it go if nobody has had a use for it in this many seconds."""
        with self._lock:
            if time.monotonic() - self._wanted > after:
                self._end()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._end()

    def _end(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.poll() is None:  # or its number may belong to somebody else by now
            signal_group(process, SIGKILL)
            process.wait()
        with suppress(OSError):  # of what was still on its way to it
            process.stdin.close()
