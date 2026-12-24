"""Running SU2 on one case: meshing, launching, watching, restarting and judging the result.

Every case has a folder of its own in the working directory, next to the mesh it shares with others.
A run that was stopped or killed continues from its last solution file, and a finished one is read
back instead of being repeated.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from ...geometry.model import VehicleGeometry
from ..solution import FlowSolution
from .case import Su2Case, Su2Options
from .config import caveats, su2_config
from .install import Su2Installation, find_su2
from .output import failure, read_history, read_solution, write_solution
from .problem import Problem, prepare
from .restart import start_fields


@dataclass(frozen=True)
class Su2Progress:
    """State of a case that is being solved, for live plots."""

    case: Su2Case
    fraction: float             # of the iterations allowed, 0 to 1
    steps: int
    residual: float             # of mass conservation
    ca: float
    cn: float | None            # not computed for a body flying straight
    cm: float | None


Progress = Callable[[Su2Progress], None]
ShouldStop = Callable[[], bool]

_POLL = 1.0                 # s between looks at a running solver
_GRACE = 120.0              # s that SU2 gets to write its files after it was asked to stop
_LAST = 10.0                # s between the last request and force
_WINDOW = 100               # iterations over which forces must have settled
_SETTLED = 0.005            # largest change of a coefficient over the window, relative
_RESIDUAL_DROP = 2.0        # orders of magnitude below the residual of an impulsive start
_FLOOR_DROP = 1.5           # the same for a residual that has stopped falling while the forces stand still
_DEEP = 5.0                 # with a residual this far down, a shorter window is enough
_DEEP_WINDOW = 30
_STALLED = 0.2              # a residual that fell less than this over two windows has reached its floor


class Su2Error(RuntimeError):
    """SU2 failed; the message holds its own explanation."""


class Su2Stopped(Exception):
    """A run was stopped on request before there was anything to show. Running it again continues it."""


def run_su2(g: VehicleGeometry, case: Su2Case, workdir: str | Path, progress: Progress | None = None, should_stop: ShouldStop | None = None, *,
            options: Su2Options = Su2Options(), start_from: str | Path | None = None) -> FlowSolution:
    """Solve one flow with SU2.

    Args:
        g: the vehicle.
        case: flight condition, geometry treatment and turbulence model.
        workdir: files are kept here. Calling again with the same directory continues an unfinished
            run and returns a finished one at once.
        progress: called every second or so while SU2 iterates.
        should_stop: asked every second. When it says yes, SU2 saves its state and the unfinished
            solution is returned with ``info["stopped"]`` set. :class:`Su2Stopped` is raised if there
            is none yet.
        options: resolution, roughness, iteration limit, number of MPI ranks.
        start_from: folder of a case solved with the same mesh and turbulence model to start from.

    The solution has ``info["converged"]``. If that is False the numbers are not a result, and
    ``info["warnings"]`` says why; :func:`su2_database` leaves such cases out.
    """
    return solve(prepare(g, [case], Path(workdir), options), case, progress, should_stop, start_from=start_from)


def solve(problem: Problem, case: Su2Case, progress: Progress | None = None, should_stop: ShouldStop | None = None, *,
          start_from: str | Path | None = None) -> FlowSolution:
    """Solve a case on the mesh of ``problem``."""
    limit = problem.options.iterations(case)
    run = _CaseFolder.open(problem, case)
    done = run.finished(limit)
    if done is not None:
        return done
    su2 = find_su2()
    begun = time.monotonic()
    stopped = False
    while not (stopped or run.state.settled or run.iterations >= limit):
        try:
            stopped = run.advance(su2, limit, progress, should_stop, start_from)
        except Su2Error:
            if not run.start_carefully():
                raise
    run.state.seconds += time.monotonic() - begun
    run.save_state()
    verdict = _judgement(run.history(), run.state.reference_residual, stopped, limit)
    if run.state.careful:
        verdict["warnings"].append("solved with careful settings after SU2 had diverged; they smear details, so check the drag on a finer mesh")
    verdict["warnings"] += problem.mesh.notes + caveats(case, problem.walls, problem.options)
    solution = problem.solution(case, run.folder, run.history(), {"seconds": round(run.state.seconds, 1), "stopped": stopped, **verdict})
    if not stopped:
        solution.info["key"] = run.state.key
        solution.save(run.folder / "solution.npz")
    return solution


@dataclass
class _State:
    """What has happened in a case folder, saved as JSON."""

    key: str                                # fingerprint of mesh and configuration
    careful: bool = False                   # the normal settings diverged
    parts: int = 0                          # SU2 runs so far with these settings
    settled: bool = False                   # the last of them ended by itself
    reference_residual: float | None = None # log10, first iteration from the undisturbed stream
    seconds: float = 0.0


class _CaseFolder:
    """Files of one case and the bookkeeping to continue it."""

    def __init__(self, problem: Problem, case: Su2Case, folder: Path, state: _State):
        self.problem, self.case, self.folder, self.state = problem, case, folder, state

    @classmethod
    def open(cls, problem: Problem, case: Su2Case) -> "_CaseFolder":
        folder = problem.workdir / case.label
        folder.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256((problem.key + cls._config(problem, case, 0)).encode()).hexdigest()[:16]
        file = folder / "state.json"
        state = _State(**json.loads(file.read_text(encoding="utf-8"))) if file.exists() else None
        run = cls(problem, case, folder, state or _State(key))
        if state is None or state.key != key:
            run.state = _State(key)
            run._clear()
            run.save_state()
        return run

    @staticmethod
    def _config(problem: Problem, case: Su2Case, iterations: int, **kw) -> str:
        return su2_config(case, problem.walls, problem.boundaries, problem.reference, problem.options, iterations=iterations,
                          mesh=f"../{problem.mesh_file.name}", **kw)

    def save_state(self) -> None:
        (self.folder / "state.json").write_text(json.dumps(asdict(self.state), indent=1), encoding="utf-8")

    def _clear(self) -> None:
        for pattern in ("history-*.csv", "log-*.txt", "restart.dat", "start.dat", "solution.npz", "forces_breakdown.dat"):
            for file in self.folder.glob(pattern):
                file.unlink()

    def finished(self, limit: int) -> FlowSolution | None:
        """The stored solution, unless a larger iteration limit now allows an unconverged one to go on."""
        file = self.folder / "solution.npz"
        if not file.exists():
            return None
        solution = FlowSolution.load(file)
        return solution if solution.info["converged"] or self.iterations >= limit else None

    def start_carefully(self) -> bool:
        """Begin again with the settings for difficult flows; False if they were in use already."""
        if self.state.careful:
            return False
        self._clear()
        self.state = replace(self.state, careful=True, parts=0)
        self.save_state()
        return True

    # -- history ----------------------------------------------------------------------

    def history(self) -> dict[str, np.ndarray]:
        """Convergence of all parts so far, joined."""
        return _history([read_history(self.folder / f"history-{k}.csv") for k in range(1, self.state.parts + 1)], self.problem.columns)

    @property
    def iterations(self) -> int:
        return len(self.history()["residual"])

    def _last_cfl(self) -> float | None:
        """CFL number at the end of the last part."""
        values = read_history(self.folder / f"history-{self.state.parts}.csv").get("Avg CFL", ())
        return float(values[-1]) if len(values) else None

    # -- running ----------------------------------------------------------------------

    def advance(self, su2: Su2Installation, limit: int, progress: Progress | None, should_stop: ShouldStop | None, start_from: str | Path | None) -> bool:
        """Run SU2 until it converges, reaches the limit or is stopped; True if it was stopped."""
        earlier = self.history()
        before = len(earlier["residual"])
        start, reached = self._start_file(start_from), self._last_cfl()
        self.state.parts += 1
        part = self.state.parts
        config = self._config(self.problem, self.case, limit - before, careful=self.state.careful, history=f"history-{part}", start=start, cfl=reached)
        (self.folder / "case.cfg").write_text(config, encoding="ascii")
        self.save_state()

        def enough() -> bool:
            """Report progress, and tell whether the solution is as good as it will get."""
            h = _history([read_history(self.folder / f"history-{part}.csv")], self.problem.columns)
            if not len(h["residual"]):
                return False
            if start is None and self.state.reference_residual is None:
                self.state.reference_residual = float(h["residual"][0])
            k = before + len(h["residual"])
            if progress is not None:
                ca, cn, cm = (float(h[name][-1]) if name in h else None for name in ("ca", "cn", "cm"))
                progress(Su2Progress(self.case, min(k / limit, 1.0), k, 10.0 ** float(h["residual"][-1]), ca, cn, cm))
            return _is_final({name: np.concatenate([earlier[name], h[name]]) for name in h}, self.state.reference_residual)

        command = su2.command("case.cfg", self.problem.options.ranks)
        log = self.folder / f"log-{part}.txt"
        code, stopped = _supervise(command, self.folder, log, enough, should_stop)
        if stopped and (code != 0 or not (self.folder / "forces_breakdown.dat").exists()):
            raise Su2Stopped(f"{self.case.label} was stopped before SU2 had anything to save")
        if code != 0:
            raise Su2Error(f"SU2 failed on {self.case.label}: {failure(log)}")
        enough()
        self.state.settled = not stopped and self.iterations < limit
        self.save_state()
        return stopped

    def _start_file(self, start_from: str | Path | None) -> str | None:
        """Prepare the solution to begin with: that of an earlier part, or of another case."""
        mine, start = self.folder / "restart.dat", self.folder / "start.dat"
        if self.state.parts and mine.exists():
            try:
                read_solution(mine)
                shutil.copyfile(mine, start)
            except ValueError:      # SU2 was killed while writing; the one before is still there
                pass
            return start.name if start.exists() else None
        if start_from is not None and not self.state.careful:
            other = Path(start_from)
            solved = read_solution(other / "restart.dat")
            if len(solved["x"]) != len(self.problem.mesh.points):
                raise ValueError(f"cannot start from {other}: it was solved on another mesh")
            write_solution(start, start_fields(solved, self.case))
            self.state.reference_residual = _State(**json.loads((other / "state.json").read_text(encoding="utf-8"))).reference_residual
            return start.name
        return None


def _supervise(command: Sequence[str], folder: Path, log: Path, enough: Callable[[], bool], should_stop: ShouldStop | None) -> tuple[int, bool]:
    """Run SU2 until it ends, ``enough`` says that it may, or ``should_stop`` that it must. Both are asked every ``_POLL`` seconds.

    Returns the exit code and whether ``should_stop`` ended it.
    """
    pids = folder / "pids"
    pids.unlink(missing_ok=True)
    asked: float | None = None      # when SU2 was told to end
    stopped = False
    with open(log, "w", encoding="utf-8") as out:
        process = subprocess.Popen(command, cwd=folder, stdout=out, stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "1"})
        try:
            while True:
                try:
                    return process.wait(_POLL), stopped
                except subprocess.TimeoutExpired:
                    pass
                if asked is None:
                    stopped = should_stop is not None and should_stop()
                    if enough() or stopped:
                        asked = time.monotonic()
                        _ask_to_stop(process, pids)
                elif time.monotonic() - asked > _GRACE:
                    _end(process)
        finally:
            _end(process)


def _end(process: subprocess.Popen) -> None:
    """Make sure that the process is gone. mpiexec has to be asked first: if it is killed, its ranks live on."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(_LAST)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _ask_to_stop(process: subprocess.Popen, pids: Path) -> None:
    """SU2 finishes its iteration and saves everything when a rank receives SIGTERM; mpiexec would just kill it."""
    if pids.exists():
        for pid in pids.read_text(encoding="ascii").split():
            try:
                os.kill(int(pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
    else:
        process.terminate()


# --- judging ---------------------------------------------------------------------------------


def _history(parts: Sequence[dict[str, np.ndarray]], columns: Mapping[str, str]) -> dict[str, np.ndarray]:
    """Residual of mass conservation (log10) and the coefficients of ``columns`` over all iterations."""
    sources = {"residual": ("rms[Rho]", "rms[P]"), **{name: (column.lstrip("-"),) for name, column in columns.items()}}
    out = {}
    for name, candidates in sources.items():
        found = [p[c] for p in parts for c in candidates if c in p]
        sign = -1.0 if columns.get(name, "").startswith("-") else 1.0
        out[name] = sign * np.concatenate(found) if found else np.zeros(0)
    return out


def _drop(history: dict[str, np.ndarray], reference: float | None, window: int = 1) -> float:
    """Orders of magnitude between the residual of an impulsive start and the largest one of the last ``window`` iterations."""
    residual = history["residual"]
    if not len(residual):
        return 0.0
    return float((residual[0] if reference is None else reference) - residual[-window:].max())


def _spreads(history: dict[str, np.ndarray], window: int) -> dict[str, float]:
    """Largest deviation of every coefficient from its last value, over that; values below 0.05 count as 0.05."""
    out = {}
    for name, v in history.items():
        if name != "residual":
            v = v[-window:]
            out[name] = float(np.abs(v - v[-1]).max() / max(abs(v[-1]), 0.05)) if len(v) == window else np.inf
    return out


def _is_final(history: dict[str, np.ndarray], reference: float | None) -> bool:
    """Whether more iterations would not change the forces: the equations are solved, or solved as well as they will be."""
    if reference is None:
        return False
    if _drop(history, reference, _DEEP_WINDOW) > _DEEP:
        return max(_spreads(history, _DEEP_WINDOW).values()) < 0.02 * _SETTLED
    return _at_floor(history, reference)


def _at_floor(history: dict[str, np.ndarray], reference: float | None) -> bool:
    """Whether the residual has stopped falling and the forces have stood still for twice the usual window.

    With shocks the gradient limiter keeps switching in a few cells, and the residual never gets near zero.
    """
    residual = history["residual"]
    if len(residual) < 4 * _WINDOW or _drop(history, reference, _WINDOW) < _FLOOR_DROP:
        return False
    fell = residual[:-2 * _WINDOW].min() - residual[-2 * _WINDOW:].min()
    return bool(fell < _STALLED and max(_spreads(history, 2 * _WINDOW).values()) < 0.5 * _SETTLED)


def _judgement(history: dict[str, np.ndarray], reference: float | None, stopped: bool, limit: int) -> dict:
    """Whether the forces have settled and the equations are solved, and what to tell the user if not."""
    n, drop = len(history["residual"]), _drop(history, reference)
    spread = _spreads(history, _DEEP_WINDOW if drop > _DEEP else _WINDOW)
    unsettled = [name for name, v in spread.items() if v > _SETTLED]
    warnings = []
    if stopped:
        warnings.append(f"stopped after {n} iterations; run it again to continue")
    elif n >= limit:
        warnings.append(f"reached the limit of {limit} iterations")
    if unsettled:
        warnings.append(f"the coefficients {', '.join(unsettled)} still change; the flow may be unsteady, or needs more iterations")
    solved = drop >= _RESIDUAL_DROP or _at_floor(history, reference)
    if not solved:
        warnings.append(f"the residual fell by only {drop:.1f} orders of magnitude")
    converged = solved and not stopped and not unsettled
    change = max(spread.values())
    return {"converged": converged, "iterations": n, "residual_drop": round(drop, 2), "force_change": round(change, 6) if np.isfinite(change) else None,
            "warnings": warnings}
