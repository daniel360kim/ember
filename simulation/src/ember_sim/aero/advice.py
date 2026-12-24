"""What a correction by a flow solver is worth, judged by rockets that were measured in wind tunnels.

A solver computes the shape as it is but leaves out the boundary layer. The engineering model simplifies the shape, and has
been compared with many tunnels. Which of the two weighs more depends on the solver, the speed and the kind of rocket, so
:data:`RECORD` holds the errors with and without a correction for each, and :func:`advice` tells them to whoever is about
to fly with one. ``docs/flow-solvers.md`` has the cases one by one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from ..geometry.model import VehicleGeometry
from .database import AeroPoint

#: Solvers by ``AeroPoint.source``. SU2 has not been compared.
SOLVERS = {"panel": "panel method", "euler": "Euler solver", "lbm": "lattice Boltzmann solver"}
KINDS = {"tube": "with fins on a plain tube", "boattail": "with fins on or just ahead of a boat-tail", "bare": "without fins"}
#: Change of the error in normal force from which a correction counts as better or worse.
_MATTERS = 0.03


@dataclass(frozen=True)
class Record:
    """Root mean square errors in wind tunnels: of the normal force up to 4 degrees, relative, and of its centre, calibres."""

    tests: int                          # rockets times Mach numbers
    alone: tuple[float, float]          # the engineering model by itself
    corrected: tuple[float, float]      # with samples of the solver at 2 degrees


#: By solver, whether above Mach 1, and kind of rocket. The Euler solver had 20 cells across the body below Mach 1, else it was 12.
RECORD = {
    ("panel method", False, "tube"): Record(15, (0.056, 0.12), (0.054, 0.16)),
    ("panel method", False, "boattail"): Record(6, (0.139, 0.36), (0.237, 0.58)),
    ("panel method", False, "bare"): Record(5, (0.050, 0.32), (0.050, 0.37)),
    ("Euler solver", False, "tube"): Record(3, (0.055, 0.15), (0.149, 0.18)),
    ("Euler solver", False, "boattail"): Record(1, (0.085, 0.11), (0.286, 0.46)),
    ("Euler solver", False, "bare"): Record(2, (0.074, 0.33), (0.137, 0.45)),
    ("Euler solver", True, "tube"): Record(3, (0.086, 0.19), (0.032, 0.07)),
    ("Euler solver", True, "boattail"): Record(2, (0.013, 0.14), (0.021, 0.10)),
    ("lattice Boltzmann solver", False, "tube"): Record(2, (0.068, 0.16), (0.179, 0.31)),
    ("lattice Boltzmann solver", False, "bare"): Record(1, (0.099, 0.46), (0.090, 0.39)),
}


def kind(g: VehicleGeometry) -> str:
    """Key of :data:`KINDS`. Fins count as standing by a boat-tail if the body narrows between their leading edge and one
    diameter behind their trailing edge."""
    if not g.fins:
        return "bare"
    for f in g.fins:
        radius = g.radius(np.linspace(f.z_root_le, f.z_root_le - f.root_chord - g.ref_diameter, 100).clip(0.0, g.length))
        if radius.min() < 0.98 * radius[0]:
            return "boattail"
    return "tube"


def advice(g: VehicleGeometry, points: Iterable[AeroPoint]) -> dict[str, Any] | None:
    """What to expect of a correction by these samples.

    Returns:
        ``text`` for the person, and ``worse``: whether tunnels say that the model is better off without it. None if
        nobody has compared this solver with a tunnel.
    """
    mine, said, worse = kind(g), [], False
    for solver, fast in dict.fromkeys((SOLVERS.get(p.source, ""), p.mach >= 1.0) for p in points):
        record = RECORD.get((solver, fast, mine))
        if record is None:
            continue
        gain = record.alone[0] - record.corrected[0]
        worse = worse or gain < -_MATTERS
        verdict, unusual = (
            ("the built-in model is likely to be better without this correction", "may still gain by it") if gain < -_MATTERS else
            ("this correction is likely to help", "may gain more") if gain > _MATTERS else
            ("this correction is likely to change little", "may gain more"))
        tests = f"{record.tests} wind tunnel tests of rockets" if record.tests > 1 else "a wind tunnel test of a rocket"
        said.append(
            f"{'Above' if fast else 'Below'} Mach 1, {verdict}. In {tests} {KINDS[mine]} the normal force of the model was "
            f"{100.0 * record.alone[0]:.0f}% off and its centre of pressure {record.alone[1]:.2f} calibres, and {100.0 * record.corrected[0]:.0f}% and "
            f"{record.corrected[1]:.2f} calibres once corrected by the {solver}. A shape far from a round body with flat fins {unusual}.")
    return {"text": " ".join(said), "worse": worse} if said else None
