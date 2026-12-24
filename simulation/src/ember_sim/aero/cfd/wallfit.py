"""Linear reconstruction of the flow in the cells at the wall.

Elsewhere the slope of the flow along a grid line follows from the two neighbours on it. A cell cut by
the wall may lack one of them, and the centres of what is left of the cells do not stand in line. There
a linear function is fitted to all neighbours behind open faces, nearer ones counting more, and
evaluated at the centre of the open part of every face and on the wall.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from .cutcell import CutCells
from .voxel import Grid, expand

_DAMPING = 1e-3                 # holds the slope at zero in directions without neighbours


@dataclass
class WallFit:
    """C cells, joined ones counting as one, with up to K neighbours, F open faces and W pieces of wall.

    Cells are numbered through the grid with its ghost layers.
    """

    cell: Tensor                # (C,)
    neighbour: Tensor           # (C, K), the cell itself where there are fewer
    weight: Tensor              # (C, K, 3) 1/m; the gradient is the sum of these times the changes toward the neighbours
    owner: Tensor               # (F + W,) row of the cell that a face or piece of wall belongs to
    away: Tensor                # (F + W, 3) m, from the centre of the cell to it
    allowed: Tensor             # (5, 1) by how much the flow on a face may go beyond that in all neighbours
    axis: np.ndarray            # (F,) axis the face is normal to
    upper: np.ndarray           # (F,) whether it is the upper face of the cell along it
    face: np.ndarray            # (F, 3) its indices

    def states(self, w: Tensor) -> Tensor:
        """Primitive variables (5, F + W) on the faces and the wall as seen from the cells, from those of
        all cells (5, ...) including ghosts."""
        flat = w.reshape(5, -1)
        centre = flat[:, self.cell]
        change = flat[:, self.neighbour] - centre[:, :, None]
        low, high = change.amin(2).clamp_max_(0.0) - self.allowed, change.amax(2).clamp_min_(0.0) + self.allowed
        for k in (0, 4):                                                # or more density and pressure would leave a cell of thin air than it has
            low[k], high[k] = torch.maximum(low[k], -0.5 * centre[k]), torch.minimum(high[k], 0.5 * centre[k])
        gradient = torch.einsum("vck,cki->vci", change, self.weight)
        rise = (gradient[:, self.owner] * self.away).sum(-1)
        return centre[:, self.owner] + torch.minimum(torch.maximum(rise, low[:, self.owner]), high[:, self.owner])


def fit_at_walls(grid: Grid, cut: CutCells, positions: np.ndarray, layers: int, allowed: np.ndarray,
                 real: Callable[[np.ndarray], Tensor], index: Callable[[np.ndarray], Tensor]) -> WallFit:
    """The fit for every cell with a face that is not fully open.

    ``positions`` are those of :meth:`CutCells.positions` with ``layers`` of ghost cells. ``real`` and
    ``index`` turn arrays into tensors.
    """
    flat = lambda c: np.ravel_multi_index(tuple(c.T), grid.shape)  # noqa: E731
    padded = lambda c: np.ravel_multi_index(tuple((c + layers).T), tuple(n + 2 * layers for n in grid.shape))  # noqa: E731
    at = lambda c: positions[(slice(None), *(c + layers).T)].T  # noqa: E731
    unit = np.eye(3, dtype=int)

    own = np.arange(int(np.prod(grid.shape)))                           # cell that stands for each
    own[flat(cut.small)] = flat(cut.host)
    member = np.argwhere(_cramped(cut) & (cut.volume > 0))
    cell, row = np.unique(own[flat(member)], return_inverse=True)
    wall_row = np.searchsorted(cell, flat(cut.cell))
    cell = np.stack(np.unravel_index(cell, grid.shape), axis=1)
    centre = at(cell)

    pairs, faces = [], []
    for d in range(3):
        for upper in (False, True):
            face = member + upper * unit[d]
            there = np.flatnonzero(cut.open[d][tuple(face.T)] > 0.0)
            face, neighbour, r = face[there], member[there] + (1 if upper else -1) * unit[d], row[there]
            middle = np.stack([(grid.edges if k == d else grid.centres)[k][face[:, k]] for k in range(3)], axis=1) + cut.middle[d][(slice(None), *face.T)].T
            pairs.append((r, padded(neighbour), at(neighbour) - centre[r]))
            faces.append((r, middle - centre[r], np.full(len(r), d), np.full(len(r), upper), face))
    neighbour, weight = _weights(*(np.concatenate(q) for q in zip(*pairs)), padded(cell))
    r, away, axis, upper, face = (np.concatenate(q) for q in zip(*faces))
    return WallFit(index(padded(cell)), index(neighbour), real(weight), index(np.concatenate([r, wall_row])),
                   real(np.concatenate([away, cut.point - centre[wall_row]])), real(allowed[:, None]), axis, upper, face)


def _cramped(cut: CutCells) -> np.ndarray:
    """Cells with a face that is closed at least in part."""
    out = np.zeros(cut.volume.shape, bool)
    for d, n in enumerate(out.shape):
        out |= (np.take(cut.open[d], range(n), d) < 1.0) | (np.take(cut.open[d], range(1, n + 1), d) < 1.0)
    return out


def _weights(row: np.ndarray, neighbour: np.ndarray, away: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Neighbours (C, K) of each cell and their weights (C, K, 3) in a least-squares gradient.

    The arguments list all pairs: row of the cell, neighbour and the way to it, m. ``own`` (C,) fills the gaps.
    """
    order, count = np.argsort(row, kind="stable"), np.bincount(row, minlength=len(own))
    r, k = expand(count)
    table, to = np.tile(own[:, None], (1, count.max())), np.zeros((len(own), count.max(), 3))
    table[r, k], to[r, k] = neighbour[order], away[order]
    pull = to / np.maximum((to**2).sum(-1, keepdims=True), 1e-300)
    spread = np.einsum("cki,ckj->cij", pull, to)
    spread += _DAMPING * np.trace(spread, axis1=1, axis2=2)[:, None, None] * np.eye(3)
    return table, np.einsum("cij,ckj->cki", np.linalg.inv(spread), pull)
