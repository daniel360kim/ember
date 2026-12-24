"""The job "aero" of ``jobs.py``: the flow around a vehicle at every condition of a grid, by the solver of choice.

Results are stored as soon as they are there, so a run that is stopped, or loses a condition, keeps the rest.
In its directory it leaves

    artifacts/flow/<n>.npz    solution.FlowSolution
    artifacts/flow.json       what became of every condition so far, see :meth:`_Results.keep` and :meth:`_Results.lose`
    artifacts/database.json   database.AeroDatabase of the solutions that have converged
    artifacts/su2/            the files of SU2, if it is the solver
    metrics.jsonl             iteration, residual, ca, cn and cm of solvers that iterate, and the condition they
                              belong to; the iterations count on from one condition to the next

and :meth:`_Results.summary` as its summary.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..files import replace_file
from ..geometry import build_geometry
from ..geometry.model import VehicleGeometry
from ..runs import Run, json_safe
from ..spec import AeroRunSpec, VehicleSpec
from .advice import advice
from .build import build_aero
from .coefficients import coefficients_at
from .database import AeroDatabase, AeroPoint
from .solution import FlowSolution

if TYPE_CHECKING:
    from .cfd import CfdProgress
    from .model import AeroForces
    from .su2 import Su2Progress

_OFTEN = 0.25                   # s between two rows of metrics
_FIRST_GUESS = 0.4              # share of the steps allowed that a flow usually takes to settle, until one has shown it
_TILTED = math.radians(0.25)    # incidence from which the centre of pressure is a sensible quotient
_REASONS = (ArithmeticError, MemoryError, ValueError, RuntimeError)     # how solvers say that a condition cannot be had

#: Solves one condition. Calls back after every step and asks as often whether to stop.
Solve = Callable[["Condition", Callable[["CfdProgress"], None], Callable[[], bool]], FlowSolution]


@dataclass(frozen=True)
class Condition:
    mach: float
    alpha: float                # rad
    phi: float                  # rad

    def __str__(self) -> str:
        roll = f" and {math.degrees(self.phi):.4g} deg of roll" if self.phi else ""
        return f"Mach {self.mach:g} at {math.degrees(self.alpha):.4g} deg{roll}"


def conditions(spec: AeroRunSpec) -> list[Condition]:
    """The grid of a run in the order it is solved. Without incidence the roll angle makes no difference, so that flow is solved once."""
    found: dict[tuple, Condition] = {}
    for mach in spec.machs:
        for phi in spec.phis_deg:
            for alpha in spec.alphas_deg:
                found.setdefault((mach, alpha, phi if alpha else None), Condition(mach, math.radians(alpha), math.radians(phi)))
    return list(found.values())


def run_job(run: Run) -> dict[str, Any]:
    """Solve everything that was asked for, and return the summary of the run.

    A condition that a solver cannot cover is refused before the first one is solved. One that fails is named
    in the log and left out. Raises ``RuntimeError`` if there is not a single solution in the end.
    """
    spec = AeroRunSpec.model_validate(run.config)
    wanted = conditions(spec)
    run.progress(0.0, "building the vehicle")
    vehicle, folder = _vehicle(spec)
    built = build_geometry(vehicle.stages, base_dir=folder)
    for warning in built.warnings:
        run.message(warning, "warning")
    geometry = built.geometry
    computed = vehicle.aero.model_copy(update={"drag_factor": 1.0})     # a solver knows nothing of what flights have shown either
    results = _Results(run, spec, geometry, build_aero(geometry, computed), len(wanted))
    if spec.solver.startswith("su2"):
        _solve_with_su2(run, spec, geometry, wanted, results)
    else:
        solve = (_panel if spec.solver == "panel" else _cfd)(spec, geometry, wanted)
        pace = _Pace(run, len(wanted))
        for condition in wanted:
            if run.should_stop():
                break
            pace.begin(condition)
            try:
                solution = solve(condition, pace.step, run.should_stop)
            except _REASONS as e:
                results.lose(condition, str(e))
            else:
                results.keep(condition, solution)
            pace.end()
    return results.summary()


def _vehicle(spec: AeroRunSpec) -> tuple[VehicleSpec, Path | None]:
    """The vehicle, and the folder that file names in it start from."""
    if isinstance(spec.vehicle, str):
        return VehicleSpec.from_yaml(spec.vehicle), Path(spec.vehicle).parent
    return spec.vehicle, None


# --- solvers ----------------------------------------------------------------------------------------------


def _panel(spec: AeroRunSpec, g: VehicleGeometry, wanted: list[Condition]) -> Solve:
    from .panel import PanelSystem, crossflow_slice, require_covered

    for c in wanted:
        require_covered(c.mach, c.alpha)
    system = lru_cache(maxsize=1)(lambda mach: PanelSystem(g, mach, spec.panels))       # one serves all angles

    def solve(c: Condition, report, should_stop) -> FlowSolution:
        solution = system(c.mach).solve(c.alpha, c.phi)
        solution.slices.append(crossflow_slice(system(c.mach), c.alpha, c.phi))
        return solution

    return solve


def _cfd(spec: AeroRunSpec, g: VehicleGeometry, wanted: list[Condition]) -> Solve:
    from .cfd import CfdCase, run_cfd

    cases = {
        c: CfdCase(c.mach, c.alpha, c.phi, spec.altitude, spec.cells_per_diameter, spec.solver, spec.max_steps, device=spec.device) for c in wanted
    }
    return lambda c, report, should_stop: run_cfd(g, cases[c], report, should_stop)


def _solve_with_su2(run: Run, spec: AeroRunSpec, g: VehicleGeometry, wanted: list[Condition], results: "_Results") -> None:
    """All at once, because the conditions share meshes and start from each other's solutions."""
    from .su2 import Su2Case, Su2Options, su2_database

    solver = spec.solver.removeprefix("su2_")
    if solver == "axisymmetric" and any(c.alpha for c in wanted):
        raise ValueError("su2_axisymmetric solves the body flying straight; set alphas_deg to [0], or take su2_3d")
    cases = {c: Su2Case(c.mach, c.alpha, c.phi, spec.altitude, solver, spec.turbulence) for c in wanted}
    asked = {case: c for c, case in cases.items()}
    pace, begun, solved = _Pace(run, len(wanted)), set(), set()

    def step(p: "Su2Progress") -> None:
        if p.case not in begun:
            if begun:
                pace.end()
            begun.add(p.case)
            pace.begin(asked[p.case])
        pace.step(p)

    def keep(solution: FlowSolution) -> None:
        condition = next(c for c in wanted if (c.mach, c.alpha, c.phi) == (solution.mach, solution.alpha, solution.phi))
        solved.add(condition)
        results.keep(condition, solution)

    database = su2_database(g, cases.values(), run.path / "artifacts" / "su2", step, run.should_stop,
                            options=Su2Options(ranks=spec.ranks, refine=spec.refine, max_iterations=spec.max_steps), on_solution=keep)
    if not run.should_stop():
        for c in wanted:
            if c not in solved:
                results.lose(c, next((line for line in database.description.splitlines() if cases[c].label in line), "SU2 failed"))


# --- what the run says while it works -----------------------------------------------------------------------


class _Pace:
    """Tells the run how far the solver is, a few times per second.

    A solver ends when the forces have settled, long before the steps it is allowed. How long that takes is
    much the same for all conditions of a run, so each is measured by the slowest one before it.
    """

    def __init__(self, run: Run, count: int):
        self._run, self._count = run, count
        self._done = self._before = 0           # flows, and the steps that they took
        self._share: float | None = None        # of the steps allowed that a flow takes
        self._condition, self._steps, self._reached, self._last = "", 0, 0.0, 0.0

    def begin(self, condition: Condition) -> None:
        self._condition, self._steps, self._reached = str(condition), 0, 0.0
        self._run.progress(self._done / self._count, self._text)

    @property
    def _text(self) -> str:
        return f"{self._condition}, {self._done + 1} of {self._count}"

    def step(self, p: "CfdProgress | Su2Progress") -> None:
        now, self._steps, self._reached = time.monotonic(), p.steps, p.fraction
        if now - self._last < _OFTEN:
            return
        self._last = now
        here = min(p.fraction / (self._share or _FIRST_GUESS), 0.95)
        self._run.log(iteration=self._before + p.steps, condition=self._condition, residual=p.residual, ca=p.ca, cn=p.cn, cm=p.cm)
        self._run.progress((self._done + here) / self._count, f"{self._text}: step {p.steps} of at most {round(p.steps / p.fraction)}")

    def end(self) -> None:
        self._done += 1
        self._before += self._steps
        self._share = max(self._share or 0.0, self._reached) or None


class _Results:
    """What a run has found so far, in its files. ``built_in`` is the engineering model, to compare with."""

    def __init__(self, run: Run, spec: AeroRunSpec, geometry: VehicleGeometry, built_in: "AeroForces", count: int):
        self._run, self._spec, self._geometry, self._built_in, self._count = run, spec, geometry, built_in, count
        self._database = AeroDatabase.for_geometry(geometry)
        self._entries: list[dict[str, Any]] = []
        self._lost: list[str] = []
        self._table: dict[str, dict[str, Any]] = {}
        self._said: set[str] = set()

    def keep(self, condition: Condition, solution: FlowSolution) -> None:
        """Store a solution. In flow.json it has its number ``n``, its coefficients, and what the solver says about them."""
        n, info, point = len(self._table), solution.info, replace(solution.point(), altitude=self._spec.altitude)
        solution.save(self._run.file("artifacts", "flow", f"{n}.npz"))
        converged = bool(info.get("converged", True))
        self._entries.append({
            "n": n, "source": solution.source, **{k: getattr(solution, k) for k in ("mach", "alpha", "phi", "ca", "cn", "cm", "cy", "cl", "reynolds")},
            "converged": converged, "warnings": info.get("warnings", []), "seconds": info.get("seconds"),
        })
        self._table[str(condition)] = {**self._numbers(point), "converged": converged}
        for level, texts in (("info", info.get("notes", [])), ("warning", info.get("warnings", []))):
            for text in texts:
                if text not in self._said:      # much of it is about the solver, and the same for every condition
                    self._said.add(text)
                    self._run.message(f"{condition}: {text}", level)
        if converged:
            self._database.points.append(point)
        else:
            self._lost.append(f"{condition} left out: it has not converged")
        self._write()

    def lose(self, condition: Condition, reason: str) -> None:
        """Note that there is no solution. In flow.json the condition has an ``error`` and no number."""
        self._entries.append({"mach": condition.mach, "alpha": condition.alpha, "phi": condition.phi, "error": reason})
        self._lost.append(f"{condition} left out: {reason}")
        self._run.message(f"{condition}: {reason}", "error")
        self._write()

    def summary(self) -> dict[str, Any]:
        """``conditions`` asked for, ``converged`` ones, the coefficients of every ``solution`` next to those of the built-in
        model, and what is known about corrections of that kind, see ``advice``."""
        errors = [e["error"] for e in self._entries if "error" in e]
        if errors and not self._table:
            raise RuntimeError(errors[0])
        known = advice(self._geometry, self._database.points)
        return {"conditions": self._count, "converged": len(self._database.points), "solutions": self._table, **({"advice": known} if known else {})}

    def _numbers(self, p: AeroPoint) -> dict[str, float | None]:
        """Coefficients and the centre of pressure (m) next to those of the built-in model, without what rounding leaves of a zero."""
        ours = {k: float(v[0]) for k, v in coefficients_at(self._built_in, [p]).items()}
        tilted = p.alpha > _TILTED and abs(p.cn) > 1e-6
        return {
            "ca": round(p.ca, 6), "built-in ca": round(ours["ca"], 6), "cn": round(p.cn, 6) + 0.0, "built-in cn": round(ours["cn"], 6) + 0.0,
            "cp": round(self._database.ref_diameter * p.cm / p.cn, 6) if tilted else None, "built-in cp": round(ours["z_cp"], 6) if tilted else None,
        }

    def _write(self) -> None:
        self._replace("flow.json", lambda draft: draft.write_text(json.dumps(json_safe(self._entries)), encoding="utf-8"))
        if self._spec.save_database and self._database.points:
            solver = self._entries[-1].get("source") or self._spec.solver
            self._database.description = "\n".join([f"{solver}, {len(self._database.points)} of {self._count} conditions", *self._lost])
            self._replace("database.json", self._database.save)

    def _replace(self, name: str, write: Callable[[Path], Any]) -> None:
        """In one step, because the Studio may be reading."""
        path = self._run.file("artifacts", name)
        draft = path.with_suffix(".tmp")
        write(draft)
        replace_file(draft, path)
