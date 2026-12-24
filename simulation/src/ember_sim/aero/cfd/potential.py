"""Irrotational flow of constant density around a body on a cut grid, to start a subsonic solution from.

A sudden start from the undisturbed stream sends out waves many times stronger than the pressures of
the steady flow. They leave slow air along the walls, which takes hundreds of cycles to wash away
and meanwhile adds to the loads. Potential flow has none of it, and only the wakes are left to
develop. It solves a Laplace equation, which costs about as much as a few cycles.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as nnf
from torch import Tensor

from .cutcell import CutCells

if TYPE_CHECKING:
    from .euler import EulerLevel

_ACCURACY = 1e-3                # of the solution, relative to the disturbance itself
_MOST = 2000                    # iterations


def potential_flow(levels: list["EulerLevel"], cuts: list[CutCells]) -> Tensor:
    """Velocity (3, nx, ny, nz) on the first of these grids, each of which has half the lines of the one before."""
    potential = torch.zeros_like(levels[-1].volume)
    for level, cut in zip(reversed(levels), reversed(cuts)):
        laplace = _Laplace(level, cut)
        potential = laplace.solve(potential)
        if level is not levels[0]:                      # the first guess for the next finer grid
            for d in range(3):
                potential = potential.repeat_interleave(2, dim=d)
    return laplace.velocity(potential)


class _Laplace:
    """Balance of the flow through the faces of every cell, m^2 times the speed of sound.

    The flow is that of the undisturbed stream plus the differences of a potential, which has one
    value per cell and is zero far away. Joined cells share theirs, kept in the host.
    """

    def __init__(self, level: "EulerLevel", cut: CutCells):
        self._level = level
        self._area, self._stream, self._conductance = [], [], []
        for d in range(3):
            area = cut.open[d] * np.expand_dims(np.multiply.outer(*(level.grid.widths[k] for k in range(3) if k != d)), d)
            if d == 1 and level.symmetric:
                area[:, 0] = 0.0                                        # nothing crosses the plane of symmetry
            gap = np.diff(cut.positions(level.grid, 1)[d][tuple(slice(None) if k == d else slice(1, -1) for k in range(3))], axis=d)
            self._area.append(level.tensor(area))
            self._stream.append(self._area[d] * level.free[1 + d])
            self._conductance.append(level.tensor(np.divide(area, gap, out=np.zeros_like(area), where=gap > 0.0)))
        diagonal = self._gathered(sum(_ends(c, d) for d, c in enumerate(self._conductance)))
        self._scale = (diagonal > 0.0) / diagonal.clamp_min(1e-30)

    def solve(self, potential: Tensor) -> Tensor:
        """Conjugate gradients from a first guess, with the diagonal as preconditioner."""
        source = self._surplus(self._stream)
        enough = _ACCURACY**2 * float((source * source * self._scale).sum())
        rest = self._surplus([s + f for s, f in zip(self._stream, self._driven(potential))])
        search = self._scale * rest
        size = float((rest * search).sum())
        for _ in range(_MOST):
            if size <= enough:
                break
            change = -self._surplus(self._driven(search))
            step = size / float((search * change).sum())
            potential, rest = potential + step * search, rest - step * change
            scaled = self._scale * rest
            before, size = size, float((rest * scaled).sum())
            search = scaled + size / before * search
        return self._shared(potential)

    def velocity(self, potential: Tensor) -> Tensor:
        """(3, nx, ny, nz) mean over the open faces at the two ends of each cell."""
        out = []
        for d, flow in enumerate(self._driven(potential)):
            through, area = (self._gathered(_ends(q, d)) for q in (self._stream[d] + flow, self._area[d]))
            out.append((area > 0.0) * through / area.clamp_min(1e-30))
        return self._level.joined(torch.stack(out))

    def _driven(self, potential: Tensor) -> list[Tensor]:
        """Flow through the faces along each axis due to the potential."""
        potential = self._shared(potential)
        around = lambda d: [int(k == d) for k in (2, 2, 1, 1, 0, 0)]  # noqa: E731
        return [c * torch.diff(nnf.pad(potential, around(d)), dim=d) for d, c in enumerate(self._conductance)]

    def _surplus(self, flow: list[Tensor]) -> Tensor:
        """What leaves each cell in excess of what enters it."""
        return self._gathered(sum(torch.diff(f, dim=d) for d, f in enumerate(flow)))

    def _shared(self, field: Tensor) -> Tensor:
        return self._level.joined(field[None].clone())[0]

    def _gathered(self, field: Tensor) -> Tensor:
        """Moves the values of small cells to their hosts, in place."""
        flat = field.reshape(-1)
        flat.index_add_(0, self._level.host, flat[self._level.small])
        flat[self._level.small] = 0.0
        return field


def _ends(field: Tensor, d: int) -> Tensor:
    """Sum of the values on the two faces of every cell along axis ``d``."""
    n = field.shape[d] - 1
    return field.narrow(d, 0, n) + field.narrow(d, 1, n)
