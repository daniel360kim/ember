"""Running a built-in flow solver: set-up, iteration, averaging and the finished solution."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Literal, Protocol

import numpy as np

from ...geometry.model import TriMesh, VehicleGeometry
from ..database import AeroDatabase
from ..solution import FlowSolution
from . import forces
from .fields import Block, FlowField, standard_slices
from .problem import CfdCase, Problem, prepare

QUALITATIVE = 24                # cells across the body below which forces are only a guide
_ATTACHED = np.radians(12.0)    # incidence beyond which flow over a real body separates
_UNRESOLVED = {"edges": "edges of the thin fins", "base": "base"}


@dataclass(frozen=True)
class CfdProgress:
    """State of a running solution, for live plots."""

    fraction: float             # of the largest number of steps, 0 to 1
    steps: int
    residual: float             # rate of change of the flow
    ca: float                   # forces of the pressure at this step
    cn: float
    cm: float
    seconds: float

    @property
    def text(self) -> str:
        return f"step {self.steps}: ca {self.ca:.3f}, cn {self.cn:.3f}, residual {self.residual:.1e}"


Progress = Callable[[CfdProgress], None]
ShouldStop = Callable[[], bool]


class FlowSolver(Protocol):
    """What :func:`run_cfd` needs from a solver. ``C`` pieces of wall make up the surface."""

    source: str                 # name of the method in a database
    point: np.ndarray           # (C, 3) m, centres of the pieces
    area: np.ndarray            # (C, 3) m^2, area vectors pointing into the body
    cells: int
    steps_per_call: int
    window: int                 # calls to average over
    limit: int                  # calls after which to give up, unless the case says otherwise
    residual: float
    friction_resolved: bool
    base: Literal["solved", "doubtful", "covered"]      # whether the pressure on the base is there, and to be trusted
    notes: list[str]            # what the method leaves out of every flow like this one

    def advance(self) -> None: ...

    def surface(self) -> np.ndarray:
        """(1, C) pressure coefficient or, if friction is resolved, (4, C) with the friction force over q, m^2, below it."""

    def blocks(self) -> list[Block]: ...


class _Windows:
    """Means over consecutive stretches of a run. It has settled when little changes from one to the next and little is to come.

    Slow flows settle slowly: at Mach 0.1 a window may change by two percent when ten are still to come. Changes that shrink
    by a factor r from window to window add up to r / (1 - r) times the last one.
    """

    _SLOWEST = 0.9              # largest r believed; tiny changes do not shrink, they tremble

    def __init__(self, length: int, tolerance: float):
        self._length, self._tolerance = length, tolerance
        self._sum: np.ndarray | float = 0.0
        self._loads: list[np.ndarray] = []
        self._means: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []       # surface, loads, their spread

    def add(self, surface: np.ndarray, loads: np.ndarray) -> bool:
        """True when a window is complete and the mean loads are where they will stay."""
        self._sum = self._sum + surface
        self._loads.append(loads)
        if len(self._loads) < self._length:
            return False
        self._close()
        if len(self._means) < 3:
            return False                                                        # the first one is the start-up
        earlier, before, now = (means[1] for means in self._means[-3:])
        last, scale = now - before, np.maximum(np.abs(now), [0.05, 0.05, 0.1])
        shrink = np.divide(last, before - earlier, out=np.zeros(3), where=before != earlier).clip(0.0, self._SLOWEST)
        return bool((np.abs(last) * np.maximum(1.0, shrink / (1.0 - shrink)) <= self._tolerance * scale).all())

    def _close(self) -> None:
        loads = np.array(self._loads)
        self._means.append((self._sum / len(loads), loads.mean(0), loads.std(0)))
        self._sum, self._loads = 0.0, []

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean surface values and spread of the loads in the last complete window, or in what there is."""
        if not self._means:
            self._close()
        return self._means[-1][0], self._means[-1][2]


def run_cfd(g: VehicleGeometry | TriMesh, case: CfdCase, progress: Progress | None = None, should_stop: ShouldStop | None = None) -> FlowSolution:
    """Solve one flow around a vehicle or any closed mesh.

    Args:
        g: the vehicle, or a watertight mesh in body axes (nose toward +z) in metres.
        case: flight condition, solver, resolution and device.
        progress: called after every step or cycle with residual and forces.
        should_stop: polled as often. When it says yes, the flow as it is then is returned with
            ``info["stopped"]`` set.

    ``ca_parts`` splits the axial force into "pressure" on the front and the sides, "base", "friction"
    and, if fins are too thin for the grid, "edges". All but the first are estimates of the
    engineering model unless the boundary layer is resolved (see ``forces``); ``info["estimated"]`` names
    them. The axial force of a bare mesh with a flat base is NaN in the Euler solver, which has no say on the base.
    ``info["warnings"]`` holds what speaks against the numbers, ``info["notes"]`` what the method does
    without in general.

    Raises ``MemoryError`` before starting if the grid does not fit, and ``ArithmeticError`` if the solution
    diverges.
    """
    from .euler_run import EulerRun
    from .lbm_run import LbmRun

    began = time.perf_counter()
    problem = prepare(g, case)
    solver: FlowSolver = (EulerRun if case.method == "euler" else LbmRun)(problem)
    loads = _loads(problem, solver)
    limit = solver.limit if case.max_steps is None else max(1, -(-case.max_steps // solver.steps_per_call))
    windows = _Windows(min(solver.window, max(1, limit // 3)), case.tolerance)
    history: list[tuple[float, ...]] = []
    settled = stopped = False
    for call in range(1, limit + 1):
        solver.advance()
        surface = solver.surface()
        now = loads(surface[0])
        if not np.isfinite(now).all():
            raise ArithmeticError(f"the solution diverged after {call * solver.steps_per_call} steps; try more or fewer cells per diameter")
        history.append((call * solver.steps_per_call, solver.residual, *now[:3]))
        settled = windows.add(surface, now[:3])
        if progress is not None:
            seconds = time.perf_counter() - began
            progress(CfdProgress(call / limit, call * solver.steps_per_call, solver.residual, *(float(v) for v in now[:3]), seconds))
        stopped = should_stop is not None and should_stop()
        if settled or stopped:
            break
    surface, spread = windows.result()
    solution = _solution(problem, solver, loads, surface)
    solution.history = dict(zip(("step", "residual", "ca", "cn", "cm"), np.array(history).T))
    solution.info.update(
        steps=len(history) * solver.steps_per_call, seconds=round(time.perf_counter() - began, 2), converged=settled, stopped=stopped,
        ca_spread=float(spread[0]), cn_spread=float(spread[1]))
    if stopped:
        solution.info["warnings"].append("stopped on request before the forces had settled")
    elif not settled:
        solution.info["warnings"].append(f"the forces still changed by more than {100 * case.tolerance:.0f}% at the limit of {solution.info['steps']} steps")
    return solution


def _loads(problem: Problem, solver: FlowSolver) -> forces.WallLoads:
    """Sums over the wall, with the axial force of the engineering model where the grid has no say."""
    g, point, area = problem.geometry, solver.point, solver.area
    thin = forces.thin_fins(g, problem.spacing)
    parts = {"base": forces.on_base(problem, point, area)}
    known = {}
    if thin:
        parts["edges"], known["edges"] = forces.on_fins(g, thin, point, problem.spacing), forces.edge_drag(thin, problem.reference)
    if g is not None and solver.base != "solved" and problem.nose_first:
        known["base"] = forces.base_drag(g, problem.case)
    elif solver.base == "covered":
        known["base"] = float("nan")
    return forces.WallLoads(point, area, problem.reference, symmetric=problem.symmetric, parts=parts, known=known)


def _doubts(problem: Problem, solver: FlowSolver, loads: forces.WallLoads, cp: np.ndarray) -> dict[str, list[str]]:
    """What the user should know about the numbers."""
    case, warnings, notes = problem.case, [], list(solver.notes)
    if case.cells_per_diameter < QUALITATIVE:
        warnings.append(f"{case.cells_per_diameter} cells across the body: forces are qualitative below {QUALITATIVE}")
    for name, value in loads.known.items():
        if np.isnan(value):
            warnings.append("the axial force is unknown, because the drag of the base comes from the engineering model, which needs a vehicle and not a bare mesh")
        elif loads.parts[name].any():
            notes.append(f"the pressure on the {_UNRESOLVED[name]} is not to be trusted at this resolution; its axial force coefficient of "
                         f"{loads.computed(name, cp):.3f} is replaced by {value:.3f} from the engineering model")
    if solver.base == "doubtful" and "base" not in loads.known:
        warnings.append(f"the axial force coefficient of {loads.computed('base', cp):.3f} on the base is a guess: the layer of air that sets it is not "
                        "resolved, and the engineering model knows it only for vehicles that meet the air nose first")
    if case.alpha > _ATTACHED and not solver.friction_resolved:
        warnings.append(f"at {np.degrees(case.alpha):.0f} deg the flow separates from the smooth sides of a real body, "
                        "which this solution leaves to numerical errors")
    estimated = [name for name, value in loads.known.items() if np.isfinite(value)] + ["friction"] * (not solver.friction_resolved)
    return {"warnings": warnings, "notes": notes, "estimated": estimated}


def _solution(problem: Problem, solver: FlowSolver, loads: forces.WallLoads, surface: np.ndarray) -> FlowSolution:
    """Loads, surface pressure and slices from the mean values on the wall."""
    case, reference, shown, cp = problem.case, problem.reference, problem.shown, surface[0]
    believed = np.ones(len(cp), bool)
    if "edges" in loads.known:
        believed = ~(loads.parts["edges"] & (np.abs(loads.area[:, 2]) > 0.5 * np.linalg.norm(loads.area, axis=1)))
    around = _whole(loads.point[believed], loads.area[believed], problem.symmetric)
    face_cp = forces.on_faces(shown, *around, np.tile(cp[believed], 1 + problem.symmetric), problem.spacing)
    if solver.friction_resolved:
        rubbing = forces.coefficients(loads.point, surface[1:].T, reference).sum(1) * (forces.HALF if problem.symmetric else 1.0)
    else:
        rubbing = forces.friction(problem.geometry, shown, face_cp, reference)
    total, parts = loads(cp) + rubbing, loads.axial(cp) | {"friction": float(rubbing[0])}
    total[0] = sum(parts.values())
    field = FlowField(solver.blocks(), symmetric=problem.symmetric)
    slices = standard_slices(field, problem.mesh.vertices.min(0), problem.mesh.vertices.max(0), problem.width, problem.spacing, problem.turn)
    return FlowSolution(
        source=solver.source, mach=case.mach, alpha=case.alpha, phi=case.phi, **{k: float(v) for k, v in zip(forces.NAMES, total)},
        reynolds=reference.reynolds * problem.width, ca_parts=parts,
        mesh=TriMesh(shown.vertices @ problem.turn.T, shown.faces, shown.groups), cp=face_cp, slices=slices,
        info={"cells": solver.cells, "cells_per_diameter": case.cells_per_diameter, "symmetric": problem.symmetric, "device": str(problem.device),
              "friction_resolved": solver.friction_resolved, **_doubts(problem, solver, loads, cp)})


def _whole(point: np.ndarray, area: np.ndarray, symmetric: bool) -> tuple[np.ndarray, np.ndarray]:
    """Pieces of wall of the whole body from those of one half."""
    if not symmetric:
        return point, area
    mirror = np.array([1.0, -1.0, 1.0])
    return np.concatenate([point, point * mirror]), np.concatenate([area, area * mirror])


def cfd_database(
    g: VehicleGeometry,
    cases: Iterable[CfdCase],
    progress: Callable[[float, str], None] | None = None,
    should_stop: ShouldStop | None = None,
    *,
    on_solution: Callable[[FlowSolution], None] | None = None,
    include_unconverged: bool = False,
) -> AeroDatabase:
    """Solve many cases and collect their coefficients.

    ``progress`` gets the fraction of all the work and a line of text. ``on_solution`` is called with every
    solution as it is finished, to save it. Cases that diverge or whose forces do not settle are left out and
    named in the description. ``include_unconverged`` keeps the latter, marked by ``meta["converged"]``.
    """
    cases = list(cases)
    db = AeroDatabase.for_geometry(g)
    left_out = []
    for k, case in enumerate(cases):
        name = f"{case.method} Mach {case.mach:g}, {np.degrees(case.alpha):g} deg"

        def report(p: CfdProgress) -> None:
            progress((k + p.fraction) / len(cases), f"{name}, {p.text}")  # noqa: B023  used before k changes

        try:
            solution = run_cfd(g, case, report if progress is not None else None, should_stop)
        except ArithmeticError as e:
            left_out.append(f"{name} left out: {e}")
            continue
        if solution.info["stopped"]:
            break
        if on_solution is not None:
            on_solution(solution)
        if solution.info["converged"] or include_unconverged:
            db.points.append(replace(solution.point(), altitude=case.altitude))
        else:
            left_out.append(f"{name} left out: {solution.info['warnings'][-1]}")
    db.description = "\n".join([f"built-in CFD, {len(db.points)} of {len(cases)} cases", *left_out])
    return db
