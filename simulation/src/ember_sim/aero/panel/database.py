"""Panel-method samples for the flight model."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from ...geometry.model import VehicleGeometry
from ..database import AeroDatabase
from ..solution import FlowSolution
from .system import PanelSystem


def panel_database(
    g: VehicleGeometry,
    machs: Iterable[float],
    alphas: Sequence[float],
    phis: Sequence[float] = (0.0,),
    resolution: int = 2500,
    on_solution: Callable[[FlowSolution], None] | None = None,
) -> AeroDatabase:
    """Coefficients at every combination of Mach number, roll angle and angle of attack (rad).

    The cost is one linear system per Mach number; angles are almost free. ``on_solution`` is
    called with each flow as it is finished, to save it or to report progress.

    ``ca`` of every point is NaN: the method says nothing about drag. The normal force is that of
    attached flow, without the viscous crossflow force of a body at high incidence.
    """
    db = AeroDatabase.for_geometry(g, f"panel method, about {resolution} panels, attached potential flow")
    for mach in machs:
        system = PanelSystem(g, mach, resolution)
        for phi in phis:
            for alpha in alphas:
                solution = system.solve(alpha, phi)
                db.points.append(solution.point())
                if on_solution is not None:
                    on_solution(solution)
    return db
