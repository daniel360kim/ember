"""The lattice Boltzmann solver applied to a problem."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as nnf

from .fields import Block
from .lbm import GHOST, SOUND, NestedFlow, nested_ranges
from .problem import Problem

_SLOWEST = 0.17                 # Mach number of the lattice; slower flows would only take longer, and loads differ by 1 / sqrt(1 - M^2), 1.5%
_SMAGORINSKY = 0.1              # constant of the subgrid model where eddies are not resolved
_LAYER = 4.0                    # cells in a boundary layer from which it is resolved
_BYTES = 360                    # per cell at the peak, for a million cells, measured on a CPU
_SIDE, _WAKE = (0.35, 1.2, 3.0), (1.0, 2.5, 6.0)       # distance of the inner boxes from the body, in its diameters


class LbmRun:
    """See ``run.FlowSolver``."""

    source = "lbm"

    def __init__(self, problem: Problem):
        cells_across = problem.case.cells_per_diameter
        self._mach, self._speed = problem.case.mach, SOUND * max(problem.case.mach, _SLOWEST)
        across, along = (problem.reference.reynolds * length for length in (problem.width, problem.length))
        # Thickness of a laminar boundary layer at the end of the body, 5 L / sqrt(Re_L).
        self.friction_resolved = 5.0 * problem.length / np.sqrt(along) >= _LAYER * problem.spacing
        flow, wide = problem.reference.flow, 2.0 if self.friction_resolved else 1.0
        self.base = "solved" if self.friction_resolved or flow[2] >= 0.0 else "doubtful"        # wind on the base presses on it whatever the layer
        margins = [self._margin(wide * side, wide * wake, flow) for side, wake in zip(_SIDE, _WAKE)]
        margins = [m * problem.width for m in (*margins, self._margin(problem.case.far, 1.3 * problem.case.far, flow))]
        ranges = nested_ranges(problem.mesh, problem.spacing, margins, problem.symmetric)
        self.cells = int(sum(np.prod(b - a) for a, b in ranges))
        problem.require(self.cells, _BYTES)
        self._flow = NestedFlow(
            problem.mesh, problem.spacing, margins, self._speed, flow, self._speed * cells_across / across, symmetric=problem.symmetric,
            slip=not self.friction_resolved, smagorinsky=0.0 if self.friction_resolved else _SMAGORINSKY, device=problem.device, dtype=problem.dtype)
        self.point, self.area = self._flow.walls.point, self._flow.walls.area * problem.spacing**2
        self.warnings = [] if self.friction_resolved else [
            f"at Reynolds number {across:.1e} the boundary layer is thinner than the cells: the air slips along the walls and separates only at edges, "
            "friction is that of a flat plate"]
        self.steps_per_call = self._flow.steps_per_advance
        per_diameter = cells_across / self._speed / self.steps_per_call         # calls in which the air covers one diameter
        self.window = int(np.ceil((4.0 + 0.4 * problem.length / problem.width) * per_diameter))
        self.limit = 10 * self.window
        self._area_of_cell = problem.spacing**2
        self._before, self.residual = None, np.inf

    @staticmethod
    def _margin(side: float, wake: float, flow: np.ndarray) -> np.ndarray:
        """Distances toward -x, +x, -y, +y, -z, +z, longer where the wake goes."""
        toward = np.stack([-flow, flow], axis=1).ravel()
        return side + (wake - side) * np.maximum(toward, 0.0)

    def advance(self) -> None:
        self._flow.advance()

    def surface(self) -> np.ndarray:
        walls, q = self._flow.walls, 0.5 * self._speed**2
        cp = walls.pressure() / q
        if self._before is not None:
            self.residual = float((cp - self._before).square().mean().sqrt())
        self._before = cp
        rows = cp[None]
        if self.friction_resolved:
            rows = torch.cat([rows, walls.friction() * (self._area_of_cell / q)])
        return rows.cpu().double().numpy()

    def blocks(self) -> list[Block]:
        out, finer = [], None
        last = len(self._flow.boxes) - 1
        for k in range(last, -1, -1):
            rho, velocity = self._flow.boxes[k].density_and_velocity()
            values = torch.cat([rho[None], velocity])[:, GHOST:-GHOST, GHOST:-GHOST, GHOST:-GHOST].cpu()
            if finer is not None:                               # cells under a finer box have no flow of their own
                origin = self._flow.ranges[k][0]
                covered = (slice(int(a // 2 - o), int(b // 2 - o)) for a, b, o in zip(*self._flow.ranges[k + 1], origin))
                values[(slice(None), *covered)] = nnf.avg_pool3d(finer, 2)
            finer = values
            grid = self._flow.grid(k, ghosts=False)
            air = ~self._flow.walls.solid[GHOST:-GHOST, GHOST:-GHOST, GHOST:-GHOST] if k == last else np.ones(grid.shape, bool)
            rho, *u = values.double().numpy()
            u = np.stack(u) / self._speed
            out.append(Block(grid, air, u, (rho - 1.0) / (1.5 * self._speed**2), self._mach * np.sqrt((u**2).sum(0))))
        return out[::-1]
