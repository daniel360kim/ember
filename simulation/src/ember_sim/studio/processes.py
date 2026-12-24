"""Runs jobs as child processes.

Each job is ``python -m ember_sim.jobs RUN_DIR`` in a process group of its own, and talks to
the server only through its run directory. Heavy jobs beyond ``max_heavy`` wait their turn;
a single flight does not queue behind a night of training. So that a flight starts at once,
one process is kept ahead that has loaded everything already; see ``spare.py``.

When the server exits it ends its jobs: it asks politely, waits, then terminates what is
left. A training run that should outlive the Studio belongs in a terminal (``ember train``),
where it shows up in the browser just the same.

``pid`` and ``host`` in run.json name the process responsible for a run: first whoever queued
it, then the job itself. A run whose process has disappeared is marked as failed.
"""

from __future__ import annotations

import logging
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..runs import FINAL, Run, RunStore
from .spare import SIGKILL, Recipe, Spare, WaitingProcess, signal_group
from .threads import environment_for_jobs

logger = logging.getLogger(__name__)

JOB_COMMAND = (sys.executable, "-m", "ember_sim.jobs")
OUTPUT = "output.txt"  # in artifacts/
MAX_LIGHT = 4          # every process that has loaded torch takes about half a gigabyte
GRACE = 5.0            # s between terminating a process and killing it
IDLE = 600.0           # s without a flight after which no process is kept ahead any more
FLYING, DRAWING = 5.0, 1.0  # s that the next process waits, at most for a flight to end and then for the browser to show it


class JobConflict(Exception):
    """The request makes no sense in the state the run is in."""


def is_heavy(kind: str, config: Mapping[str, Any]) -> bool:
    return kind != "flight" or config.get("flights", 1) > 10


# --- who runs what -------------------------------------------------------------------


def claim(run: Run) -> None:
    """Record this process as the one responsible for the run."""
    run.update(pid=os.getpid(), host=platform.node())


def runs_here(info: Mapping[str, Any]) -> bool:
    """Whether the process responsible for the run is alive on this computer."""
    pid = info.get("pid")
    if pid is None or info.get("host", platform.node()) != platform.node():
        return False
    if os.name == "nt":
        return _runs_on_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # alive, under another user
    return True


def _runs_on_windows(pid: int) -> bool:
    """``os.kill`` would end the process there instead of probing it."""
    import ctypes

    system = ctypes.WinDLL("kernel32", use_last_error=True)
    system.OpenProcess.restype = ctypes.c_void_p
    process = system.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
    if not process:
        return ctypes.get_last_error() == 5     # it is there, but belongs to somebody else
    code = ctypes.c_ulong()
    known = system.GetExitCodeProcess(ctypes.c_void_p(process), ctypes.byref(code))
    system.CloseHandle(ctypes.c_void_p(process))
    return bool(known) and code.value == 259        # STILL_ACTIVE


def abandoned(info: Mapping[str, Any]) -> bool:
    """Unfinished although its process is gone. Runs of other computers cannot be judged."""
    return info["status"] not in FINAL and info.get("host") == platform.node() and not runs_here(info)


def settle(run: Run, reason: str) -> None:
    """Write the ending that a vanished process could not write itself."""
    with suppress(OSError):  # deleted meanwhile, or not ours to write
        info = run.info  # read only now: the process may have finished properly before it went
        if info["status"] in FINAL:
            return
        if run.should_stop():
            run.finish(info.get("summary"))
        else:
            tail = output_tail(run)
            run.fail(f"{reason}. Its last output:\n{tail}" if tail else f"{reason}.")


def output_tail(run: Run, lines: int = 25) -> str:
    path = run.path / "artifacts" / OUTPUT
    if not path.is_file():
        return ""
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - 8000))
        return "\n".join(f.read().decode("utf-8", "replace").splitlines()[-lines:]).strip()


# --- the runner ----------------------------------------------------------------------


@dataclass(eq=False)
class _Job:
    run: Run
    heavy: bool
    process: subprocess.Popen | None = None  # none while it waits


class JobRunner:
    def __init__(self, store: RunStore, *, cwd: Path, max_heavy: int = 2):
        self.store, self.cwd = store, cwd
        self._limits = {True: max_heavy, False: MAX_LIGHT}
        self._jobs: dict[str, _Job] = {}  # waiting and running, oldest first
        self._changed = threading.Condition(threading.RLock())
        self.spare = Spare()
        self._closing = False

    def submit(self, run: Run) -> None:
        """Start the job now, or as soon as a slot is free."""
        claim(run)
        job = _Job(run, is_heavy(run.info["kind"], run.config))
        with self._changed:
            if self._closing:
                run.fail("the server was shutting down")
                raise JobConflict("the server is shutting down")
            self._jobs[run.id] = job
            self._start_waiting()
            if job.process is None and run.id in self._jobs:
                run.update(progress_text=f"waiting for another job to finish ({self._limits[job.heavy]} at a time)")

    def resume(self, run: Run) -> None:
        """Start the job of a run that has ended once more. What that means is up to the job: a training goes on from its last checkpoint."""
        with self._changed:
            if run.info["status"] not in FINAL:
                raise JobConflict(f"run {run.id} is still at work")
            (run.path / "STOP").unlink(missing_ok=True)
            run.update(status="queued", ended=None, error=None)
            self.submit(run)

    def expect(self) -> None:
        """Somebody is about to fly, by all appearances: have a process ready for it. Returns at once."""
        threading.Thread(target=lambda: self.spare.prepare(self._recipe(heavy=False)), daemon=True).start()

    def stop(self, run: Run) -> None:
        """Ask the job to finish cleanly; when asked again, end it."""
        with self._changed:
            if run.info["status"] in FINAL:
                raise JobConflict(f"run {run.id} has already ended")
            again = run.should_stop()
            run.request_stop()
            job = self._jobs.get(run.id)
            if job and job.process is None:
                del self._jobs[run.id]
                run.finish()
            elif again and job:
                threading.Thread(target=_end, args=(job.process,), daemon=True).start()
            elif again and runs_here(run.info):
                raise JobConflict(f"run {run.id} was started elsewhere; end process {run.info['pid']} there")
            elif again:
                settle(run, "Nobody answered")  # its process is gone, so nobody else will write the ending

    def sweep(self, infos: Mapping[str, Mapping[str, Any]]) -> None:
        """Mark runs of this computer whose process died without a word, whoever started them. Meant to be called every few seconds."""
        self.spare.retire(IDLE)
        for run_id, info in infos.items():
            if abandoned(info):
                with self._changed:
                    if run_id not in self._jobs:
                        settle(Run(self.store.root / run_id), "The process behind this run is gone: it was killed, or the computer restarted")

    def close(self, patience: float = 10.0) -> None:
        """End everything this runner started, and keep it from starting more."""
        self.spare.close()
        with self._changed:
            self._closing = True
            for run_id, job in list(self._jobs.items()):
                with suppress(OSError):  # someone may have deleted the folder
                    job.run.request_stop()
                    if job.process is None:
                        job.run.finish()
                if job.process is None:
                    del self._jobs[run_id]
            if self._jobs:
                logger.warning("Waiting up to %.0f s for %d running job(s) to finish cleanly", patience, len(self._jobs))
            self._changed.wait_for(lambda: not self._jobs, patience)
            for job in self._jobs.values():
                threading.Thread(target=_end, args=(job.process,), daemon=True).start()
            self._changed.wait_for(lambda: not self._jobs, 2 * GRACE)

    # -- internals ----------------------------------------------------------------------

    def _start_waiting(self) -> None:
        for run_id, job in list(self._jobs.items()):
            busy = sum(j.heavy == job.heavy and j.process is not None for j in self._jobs.values())
            if job.process is None and busy < self._limits[job.heavy]:
                try:
                    job.process = self._spawn(job.run, job.heavy)
                except OSError as e:
                    del self._jobs[run_id]
                    job.run.fail(f"cannot start a process for this job: {e}")
                    continue
                threading.Thread(target=self._watch, args=(job, job.process), daemon=True).start()

    def _recipe(self, *, heavy: bool) -> Recipe:
        import_path = [str(Path(__file__).parents[2]), os.environ.get("PYTHONPATH", "")]  # the child must run this very code
        env = {**environment_for_jobs(heavy=heavy), "PYTHONPATH": os.pathsep.join(filter(None, import_path)), "PYTHONUNBUFFERED": "1", "EMBER_RUNS": str(self.store.root)}
        return Recipe(JOB_COMMAND, self.cwd, env)

    def _spawn(self, run: Run, heavy: bool) -> subprocess.Popen:
        self.cwd.mkdir(parents=True, exist_ok=True)
        run.update(progress_text="")
        recipe, output = self._recipe(heavy=heavy), run.file("artifacts", OUTPUT)
        process = self.spare.take(recipe, run.path, output)
        if process is None:
            with open(output, "wb") as file:
                process = subprocess.Popen([*recipe.command, str(run.path)], stdin=subprocess.DEVNULL, stdout=file, **recipe.options)
        if not heavy:
            threading.Thread(target=self._replace, args=(run.id,), daemon=True).start()
        return process

    def _replace(self, run_id: str) -> None:
        """Who flies once flies again, so have the next process ready. But loading it takes a core, which this flight and its picture need first."""
        with self._changed:
            self._changed.wait_for(lambda: run_id not in self._jobs, FLYING)
        time.sleep(DRAWING)
        self.spare.prepare(self._recipe(heavy=False))

    def _watch(self, job: _Job, process: subprocess.Popen) -> None:
        code = process.wait()
        signal_group(process, signal.SIGTERM)  # a solver it had started may still be running
        output = job.run.path / "artifacts" / OUTPUT
        if isinstance(process, WaitingProcess) and not output.exists():  # it did not live to see its run
            with suppress(OSError):
                output.write_bytes(process.last_words())
        with self._changed:
            del self._jobs[job.run.id]
            settle(job.run, _describe_exit(code))
            if not self._closing:
                self._start_waiting()
            self._changed.notify_all()


def _describe_exit(code: int) -> str:
    if code >= 0:
        return f"The job ended without recording a result (exit code {code})"
    hint = ", which usually means that memory ran out" if -code == SIGKILL else ""
    return f"The job was ended by signal {-code} ({signal.strsignal(-code)}){hint}"


def _end(process: subprocess.Popen) -> None:
    signal_group(process, signal.SIGTERM)
    try:
        process.wait(GRACE)
    except subprocess.TimeoutExpired:
        signal_group(process, SIGKILL)
