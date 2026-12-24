"""Flight conditions and solver settings of an SU2 run, and the axes it is computed in.

SU2 sees the vehicle in flow axes: x downstream from the nose tip, z the way the crossflow goes,
y completing the right-handed set. For a vehicle flying at incidence alpha in the plane phi the air
arrives along (cos alpha, 0, sin alpha), which is SU2's own angle-of-attack convention, and its force
coefficients along x, y and z are ``ca``, ``cy`` and ``cn`` of ``aero.database``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ...core.constants import GAMMA_AIR
from ..flow import standard_air

Solver = Literal["axisymmetric", "3d"]
Turbulence = Literal["sst", "sa", "euler"]

#: Below this Mach number the incompressible solver is used. The compressible one needs many times
#: more iterations there, and what it would add is a change of pressures by at most 2 percent.
INCOMPRESSIBLE = 0.2


@dataclass(frozen=True)
class Su2Case:
    """One flow to solve.

    ``axisymmetric`` solves the body alone at zero incidence in its meridian plane, in minutes.
    ``3d`` solves the whole vehicle, in hours.

    ``sst`` is Menter's k-omega SST model of 2003 and ``sa`` the one-equation model of Spalart and
    Allmaras, both fully turbulent. ``euler`` leaves out viscosity: it gives normal force and wave drag,
    but neither friction nor base drag.
    """

    mach: float
    alpha: float = 0.0          # rad, 0 to pi / 2
    phi: float = 0.0            # rad, roll direction of the crossflow
    altitude: float = 0.0       # m, US Standard Atmosphere 1976
    solver: Solver = "axisymmetric"
    turbulence: Turbulence = "sst"

    def __post_init__(self) -> None:
        if not 0.01 <= self.mach <= 10.0:
            raise ValueError(f"Mach {self.mach} is outside the range of 0.01 to 10 that can be solved")
        if not 0.0 <= self.alpha <= 0.5 * math.pi:
            raise ValueError(f"incidence {self.alpha} rad must lie between 0 and pi / 2; turn the crossflow around with phi instead of a negative angle")
        if self.solver == "axisymmetric" and self.alpha != 0.0:
            raise ValueError("an axisymmetric flow has no incidence; use solver='3d' for alpha > 0")

    @property
    def viscous(self) -> bool:
        return self.turbulence != "euler"

    @property
    def incompressible(self) -> bool:
        return self.mach < INCOMPRESSIBLE

    @property
    def source(self) -> str:
        """Name of the method in a database."""
        return "su2-rans" if self.viscous else "su2-euler"

    @property
    def label(self) -> str:
        """Name of the folder the case is solved in."""
        angles = "" if self.solver == "axisymmetric" else f"-a{math.degrees(self.alpha):.4g}-r{math.degrees(self.phi):.4g}"
        return f"{self.solver}-{self.turbulence}-m{self.mach:.4g}{angles}-h{self.altitude:.6g}"


@dataclass(frozen=True)
class Su2Options:
    """How to solve it."""

    ranks: int = 1                      # MPI processes
    refine: float = 1.0                 # divides all cell sizes along the skin and in the wake
    y_plus: float = 1.0                 # height of the first cell in wall units, a tenth of the length behind the nose tip
    rough: bool = True                  # use the surface roughness of the segments
    max_iterations: int | None = None   # blank: 3000 in two dimensions, 1500 in three
    far: float = 15.0                   # distance of the outer boundary in body lengths

    def iterations(self, case: Su2Case) -> int:
        return self.max_iterations or (3000 if case.solver == "axisymmetric" else 1500)


@dataclass(frozen=True)
class FreeStream:
    """Air around the vehicle, SI."""

    mach: float
    speed: float
    density: float
    temperature: float
    viscosity: float

    @classmethod
    def of(cls, case: Su2Case) -> "FreeStream":
        air = {k: float(v) for k, v in standard_air(case.altitude).items()}
        return cls(case.mach, case.mach * air["sound_speed"], air["density"], air["temperature"], air["viscosity"])

    def reynolds(self, length: float) -> float:
        return self.density * self.speed * length / self.viscosity

    @property
    def pressure(self) -> float:
        """Over density times speed squared, as SU2 stores it."""
        return 1.0 / (GAMMA_AIR * self.mach**2)


def flow_axes(phi: float) -> np.ndarray:
    """Body-frame directions of the flow axes x, y, z as the columns of a rotation matrix."""
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[0.0, s, -c], [0.0, -c, -s], [-1.0, 0.0, 0.0]])


def to_flow(points: np.ndarray, length: float, phi: float) -> np.ndarray:
    """Body-frame points (N, 3) in flow axes, for a vehicle of this ``length``."""
    return (points - [0.0, 0.0, length]) @ flow_axes(phi)


def to_body(points: np.ndarray, length: float, phi: float) -> np.ndarray:
    """Inverse of :func:`to_flow`."""
    return points @ flow_axes(phi).T + [0.0, 0.0, length]
