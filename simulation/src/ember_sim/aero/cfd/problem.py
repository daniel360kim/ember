"""What to solve, and the same thing the way the solvers want it.

Solver axes are the body axes turned about z so that the crossflow blows toward -x whatever the
roll direction ``phi``. The body then keeps its place on the grid at every angle of attack and only
the wind turns, so errors of the grid are the same along a sweep and cancel in slopes. A body that
is its own mirror image in the pitch plane needs half the cells.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from ...geometry.mesh import skin_mesh
from ...geometry.model import TriMesh, VehicleGeometry
from ..flow import standard_air
from .forces import Reference, refined
from .grids import available_memory
from .voxel import is_mirrored

Solver = Literal["auto", "lbm", "euler"]

LBM_FASTEST, EULER_SLOWEST, EULER_FASTEST = 0.3, 0.1, 5.0      # Mach numbers the solvers cover
_FACETS = 480                   # around the body at most; what they cut off a circle is 0.003 of the finest cells allowed in a run


@dataclass(frozen=True)
class CfdCase:
    """One flow to solve with a built-in solver.

    "auto" takes the lattice Boltzmann solver below Mach 0.3 and the Euler solver from there. The latter works from
    Mach 0.1 and is several times faster for the normal force of a streamlined vehicle; the former follows separated,
    unsteady flow around any shape and, at Reynolds numbers low enough, resolves friction.
    """

    mach: float
    alpha: float = 0.0                          # rad, 0 to pi
    phi: float = 0.0                            # rad, roll direction of the crossflow
    altitude: float = 0.0                       # m, US Standard Atmosphere 1976; sets the Reynolds number
    cells_per_diameter: int = 24
    solver: Solver = "auto"
    max_steps: int | None = None                # lbm: time steps of the finest grid; euler: multigrid cycles; None: as many as may help
    tolerance: float = 0.02                     # change of the mean forces that counts as none
    far: float = 15.0                           # distance of the outer boundary from the body in diameters
    symmetric: bool | None = None               # compute one half; None does so if the shape allows it
    reynolds: float | None = None               # on the reference diameter, instead of the one at ``altitude``
    reference_diameter: float | None = None     # m, for a bare mesh; None takes its largest width
    device: str | None = None                   # torch device; None picks cuda when present
    dtype: Literal["float32", "float64"] = "float32"

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= np.pi:
            raise ValueError(f"incidence {self.alpha} rad must lie between 0 and pi; turn the crossflow around with phi instead of a negative angle")
        for name in ("max_steps", "tolerance", "far", "reynolds", "reference_diameter"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                raise ValueError(f"{name} must be positive, not {value}")
        if self.cells_per_diameter < 4:
            raise ValueError(f"{self.cells_per_diameter} cells across the body cannot represent it; use at least 12, better 24")
        if self.solver == "lbm" and not 0.0 < self.mach <= LBM_FASTEST:
            raise ValueError(f"the lattice Boltzmann solver covers Mach numbers up to {LBM_FASTEST}, not {self.mach}; use solver='euler'")
        if self.solver == "euler" and not EULER_SLOWEST <= self.mach <= EULER_FASTEST:
            raise ValueError(f"the Euler solver covers Mach {EULER_SLOWEST} to {EULER_FASTEST}, not {self.mach}")
        if self.solver == "auto" and not 0.0 < self.mach <= EULER_FASTEST:
            raise ValueError(f"Mach {self.mach} is outside the range of the built-in solvers, 0 to {EULER_FASTEST}")

    @property
    def method(self) -> Literal["lbm", "euler"]:
        """The solver that is used."""
        return self.solver if self.solver != "auto" else "lbm" if self.mach < LBM_FASTEST else "euler"


@dataclass
class Problem:
    """A case in solver axes."""

    case: CfdCase
    geometry: VehicleGeometry | None
    mesh: TriMesh               # what the solver cuts out of the grid
    shown: TriMesh              # triangles small enough to carry the pressure, for display and friction
    turn: np.ndarray            # (3, 3) from solver to body axes
    width: float                # m, reference diameter
    spacing: float              # m, finest cells
    symmetric: bool
    reference: Reference
    device: torch.device
    dtype: torch.dtype

    @property
    def length(self) -> float:
        return float(np.ptp(self.mesh.vertices[:, 2]))

    @property
    def nose_first(self) -> bool:
        """Whether the incidence is below 45 degrees, so that dead air trails behind the base rather than beside it."""
        return bool(-self.reference.flow[2] > np.cos(0.25 * np.pi))

    def require(self, cells: float, bytes_per_cell: float) -> None:
        """Refuses a grid that does not fit into memory."""
        needed, free = cells * bytes_per_cell, available_memory(self.device)
        if free is not None and needed > 0.9 * free:
            fits = int(self.case.cells_per_diameter * (0.8 * free / needed) ** (1.0 / 3.0))
            advice = "" if self.symmetric else ", or a roll angle at which the vehicle is symmetric about the pitch plane"
            raise MemoryError(
                f"{cells / 1e6:.1f} million cells need about {needed / 2**30:.1f} GB on {self.device}, but only {free / 2**30:.1f} GB are free. "
                f"Use {fits} instead of {self.case.cells_per_diameter} cells per diameter{advice}"
            )


def prepare(g: VehicleGeometry | TriMesh, case: CfdCase) -> Problem:
    bare = isinstance(g, TriMesh)
    mesh = g if bare else skin_mesh(g, n_theta=min(24 * int(np.ceil(4.2 * case.cells_per_diameter / 24)), _FACETS))
    shown = g if bare else skin_mesh(g)
    if len(mesh.faces) == 0:
        raise ValueError("the mesh has no triangles")
    width = (case.reference_diameter or float(np.ptp(mesh.vertices[:, :2], axis=0).max())) if bare else g.ref_diameter
    spacing = width / case.cells_per_diameter
    c, s = np.cos(case.phi), np.sin(case.phi)
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    mesh, shown = (TriMesh(np.asarray(m.vertices, float) @ turn, np.asarray(m.faces, np.int64), m.groups) for m in (mesh, shown))
    mirrored = is_mirrored(mesh, 0.05 * spacing)
    if case.symmetric and not mirrored:
        raise ValueError(f"the vehicle is not symmetric about the pitch plane at phi = {np.degrees(case.phi):.1f} deg; leave 'symmetric' blank")

    air = {k: float(v) for k, v in standard_air(case.altitude).items()}
    per_metre = case.reynolds / width if case.reynolds else air["density"] * case.mach * air["sound_speed"] / air["viscosity"]
    flow = -np.array([np.sin(case.alpha), 0.0, np.cos(case.alpha)])
    device = torch.device(case.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "mps" and case.dtype == "float64":
        raise ValueError("Apple GPUs have no float64; use dtype='float32'")
    return Problem(case, None if bare else g, mesh, refined(shown, max(3.0 * spacing, 0.15 * width)), turn, width, spacing,
                   mirrored if case.symmetric is None else case.symmetric,
                   Reference(0.25 * np.pi * width**2 if bare else g.ref_area, width, case.mach, per_metre, flow), device, getattr(torch, case.dtype))
