"""Runs jobs as child processes.

Each job is ``python -m ember_sim.jobs RUN_DIR`` in a process group of its own, and talks to
the server only through its run directory. Heavy jobs beyond ``max_heavy`` wait their turn;
a single flight does not queue behind a night of training.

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
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..runs import FINAL, Run, RunStore
from .threads import environment_for_jobs

logger = logging.getLogger(__name__)

JOB_COMMAND = (sys.executable, "-m", "ember_sim.jobs")
OUTPUT = "output.txt"  # in artifacts/
MAX_LIGHT = 4          # every process that has loaded torch takes about half a gigabyte
GRACE = 5.0            # s between terminating a process and killing it

_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # Windows has only one way to end a process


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
        return True  # os.kill would end the process there instead of probing it
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # alive, under another user
    return True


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
        """Mark runs of this computer whose process died without a word, whoever started them."""
        for run_id, info in infos.items():
            if abandoned(info):
                with self._changed:
                    if run_id not in self._jobs:
                        settle(Run(self.store.root / run_id), "The process behind this run is gone: it was killed, or the computer restarted")

    def close(self, patience: float = 10.0) -> None:
        """End everything this runner started, and keep it from starting more."""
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
                    job.process = self._spawn(job.run)
                except OSError as e:
                    del self._jobs[run_id]
                    job.run.fail(f"cannot start a process for this job: {e}")
                    continue
                threading.Thread(target=self._watch, args=(job, job.process), daemon=True).start()

    def _spawn(self, run: Run) -> subprocess.Popen:
        import_path = [str(Path(__file__).parents[2]), os.environ.get("PYTHONPATH", "")]  # the child must run this very code
        env = {**environment_for_jobs(), "PYTHONPATH": os.pathsep.join(filter(None, import_path)), "PYTHONUNBUFFERED": "1", "EMBER_RUNS": str(self.store.root)}
        self.cwd.mkdir(parents=True, exist_ok=True)
        run.update(progress_text="")
        with open(run.file("artifacts", OUTPUT), "wb") as output:
            return subprocess.Popen(
                [*JOB_COMMAND, str(run.path)], cwd=self.cwd, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                start_new_session=True,  # Ctrl-C in the server's terminal must not reach jobs before the server has asked them to stop
            )

    def _watch(self, job: _Job, process: subprocess.Popen) -> None:
        code = process.wait()
        _signal_group(process, signal.SIGTERM)  # a solver it had started may still be running
        with self._changed:
            del self._jobs[job.run.id]
            settle(job.run, _describe_exit(code))
            if not self._closing:
                self._start_waiting()
            self._changed.notify_all()


def _describe_exit(code: int) -> str:
    if code >= 0:
        return f"The job ended without recording a result (exit code {code})"
    hint = ", which usually means that memory ran out" if -code == _SIGKILL else ""
    return f"The job was ended by signal {-code} ({signal.strsignal(-code)}){hint}"


def _end(process: subprocess.Popen) -> None:
    _signal_group(process, signal.SIGTERM)
    try:
        process.wait(GRACE)
    except subprocess.TimeoutExpired:
        _signal_group(process, _SIGKILL)


def _signal_group(process: subprocess.Popen, how: int) -> None:
    """Signal a job and everything it started."""
    if os.name == "nt":
        process.terminate()
        return
    with suppress(ProcessLookupError, PermissionError):  # macOS says EPERM for a group that is only zombies
        os.killpg(process.pid, how)
