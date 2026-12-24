"""SU2 samples for the flight model."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Iterable

from ...geometry.model import VehicleGeometry
from ..database import AeroDatabase
from ..solution import FlowSolution
from .case import Su2Case, Su2Options
from .problem import Problem, prepare
from .run import Progress, ShouldStop, Su2Error, Su2Stopped, solve


def su2_database(
    g: VehicleGeometry,
    cases: Iterable[Su2Case],
    workdir: str | Path,
    progress: Progress | None = None,
    should_stop: ShouldStop | None = None,
    *,
    options: Su2Options = Su2Options(),
    on_solution: Callable[[FlowSolution], None] | None = None,
    include_unconverged: bool = False,
) -> AeroDatabase:
    """Solve many cases and collect their coefficients.

    Cases that can share a mesh do, and each starts from the most similar one already solved. Everything
    is kept in ``workdir``: calling again with the same directory skips finished cases and continues
    the one that was interrupted.

    Cases that do not converge, or fail, are left out and named in the ``description`` of the database.
    ``include_unconverged`` keeps the former, marked by ``meta["converged"]``. ``on_solution`` is called
    with every solution as it is finished, converged or not. The arguments are otherwise those of
    :func:`run_su2`.

    Euler solutions have ``ca = NaN``, since they say nothing about friction and base drag.
    """
    cases, folder = list(cases), Path(workdir)
    solved: dict[Su2Case, FlowSolution] = {}
    left_out: list[str] = []
    todo = [(problem, case) for problem, members in _problems(g, cases, folder, options) for case in _sweep(members)]
    for k, (problem, case) in enumerate(todo):
        report = None if progress is None else lambda f, text: progress((k + f) / len(todo), text)  # noqa: B023  used before k changes
        try:
            solution = solve(problem, case, report, should_stop, start_from=_nearest(solved, case, problem))
        except Su2Error as e:
            left_out.append(str(e))
            continue
        except Su2Stopped:
            break
        if solution.info["stopped"]:
            break
        if on_solution is not None:
            on_solution(solution)
        if solution.info["converged"]:
            solved[case] = solution
        else:
            left_out.append(f"{case.label} did not converge: {'; '.join(solution.info['warnings'])}")
            if include_unconverged:
                solved[case] = solution
    text = f"SU2, {len(solved)} of {len(cases)} cases" + "".join(f"\n{line}" for line in left_out)
    db = AeroDatabase.for_geometry(g, text)
    db.points = [solved[c].point() for c in cases if c in solved]
    for p, c in zip(db.points, [c for c in cases if c in solved]):
        p.altitude = c.altitude
    return db


def _problems(g: VehicleGeometry, cases: list[Su2Case], folder: Path, options: Su2Options) -> list[tuple[Problem, list[Su2Case]]]:
    """One mesh for all cases that can share it."""
    groups: dict[tuple, list[Su2Case]] = {}
    for c in dict.fromkeys(cases):
        groups.setdefault((c.solver, c.viscous, c.phi if c.solver == "3d" else 0.0), []).append(c)
    return [(prepare(g, members, folder, options), members) for members in groups.values()]


def _sweep(cases: list[Su2Case]) -> list[Su2Case]:
    """Order in which every case has a similar one before it."""
    return sorted(cases, key=lambda c: (c.turbulence, c.altitude, c.mach, c.alpha))


def _nearest(solved: dict[Su2Case, FlowSolution], case: Su2Case, problem: Problem) -> Path | None:
    """Folder of the most similar converged case on the same mesh and with the same model."""
    similar = [
        c for c, s in solved.items()
        if s.info["converged"] and (c.solver, c.turbulence, c.phi) == (case.solver, case.turbulence, case.phi)
    ]
    if not similar:
        return None
    distance = lambda c: abs(math.log(c.mach / case.mach)) + 3.0 * abs(c.alpha - case.alpha) + 1e-5 * abs(c.altitude - case.altitude)  # noqa: E731
    return problem.workdir / min(similar, key=distance).label
