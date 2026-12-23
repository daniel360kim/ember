"""Surface gradient of a cell-centred field on the structured body grid."""

from __future__ import annotations

import numpy as np

from .singularities import Quads

Neighbours = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # two other panels and their signed distances


class SurfaceGradient:
    """Second-order differences between panel centroids, measured along the folded surface.

    ``seams`` (rows, sectors) marks panel edges across which the field jumps: the edge between
    sector k - 1 and k of a row. No difference reaches across a seam; next to one it is taken
    from three panels on the same side.
    """

    def __init__(self, quads: Quads, seams: np.ndarray):
        rows, sectors = seams.shape
        cell = np.arange(rows * sectors).reshape(rows, sectors)
        corner = quads.vertices[quads.corners].reshape(rows, sectors, 4, 3)
        centre = quads.centroid.reshape(rows, sectors, 3)
        front, aft = corner[:, :, [0, 3]].mean(2), corner[:, :, [1, 2]].mean(2)
        left, right = corner[:, :, [0, 1]].mean(2), corner[:, :, [2, 3]].mean(2)

        to_next_row = _folded_distance(centre[:-1], centre[1:], corner[:-1, :, 1], corner[:-1, :, 2])
        to_next_sector = _folded_distance(centre, np.roll(centre, -1, axis=1), corner[:, :, 3], corner[:, :, 2])
        self._along = _three_point(cell, *_axial_neighbours(cell, to_next_row))
        self._around = _three_point(cell, *_azimuthal_neighbours(cell, to_next_sector, seams))

        # Directional derivatives d1 = g.t1 and d2 = g.t2 give g = d1 e1 + d2 e2 with the dual basis e.
        t1, t2 = _unit(aft - front).reshape(-1, 3), _unit(right - left).reshape(-1, 3)
        c = (t1 * t2).sum(1, keepdims=True)
        self._e1, self._e2 = (t1 - c * t2) / (1 - c * c), (t2 - c * t1) / (1 - c * c)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """``values`` (N, K) in row-major panel order; returns (N, 3, K), tangent to each panel."""
        d1, d2 = (sum(w[:, None] * values[i] for i, w in stencil) for stencil in (self._along, self._around))
        return self._e1[:, :, None] * d1[:, None] + self._e2[:, :, None] * d2[:, None]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _folded_distance(c0: np.ndarray, c1: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Length of the path between two centroids that crosses the shared edge ``a b`` at mid height."""
    t = b - a
    middle = 0.5 * (c0 + c1)
    along = np.divide(((middle - a) * t).sum(-1), (t * t).sum(-1), out=np.zeros(t.shape[:-1]), where=(t * t).sum(-1) > 0)
    e = a + along[..., None] * t
    return np.linalg.norm(e - c0, axis=-1) + np.linalg.norm(c1 - e, axis=-1)


def _axial_neighbours(cell: np.ndarray, gap: np.ndarray) -> Neighbours:
    """Panels ahead and behind in the same sector; at either end, the next two inward."""
    i = np.arange(len(cell))
    last = i[-1]
    p = np.where(i == 0, 1, i - 1)
    q = np.where(i == 0, 2, np.where(i == last, last - 2, i + 1))
    s = np.vstack([np.zeros(cell.shape[1]), np.cumsum(gap, axis=0)])
    return cell[p], cell[q], s[p] - s, s[q] - s


def _azimuthal_neighbours(cell: np.ndarray, gap: np.ndarray, seams: np.ndarray) -> Neighbours:
    """Panels on either side in the same row; next to a seam, the next two away from it."""

    def shifted(a: np.ndarray, k: int) -> np.ndarray:
        return np.roll(a, -k, axis=1)

    left_shut, right_shut = seams, shifted(seams, 1)
    p = np.where(left_shut, shifted(cell, 1), shifted(cell, -1))
    q = np.where(left_shut, shifted(cell, 2), np.where(right_shut, shifted(cell, -2), shifted(cell, 1)))
    before = shifted(gap, -1)
    dp = np.where(left_shut, gap, -before)
    dq = np.where(left_shut, gap + shifted(gap, 1), np.where(right_shut, -before - shifted(gap, -2), gap))
    return p, q, dp, dq


def _three_point(cell: np.ndarray, p: np.ndarray, q: np.ndarray, a: np.ndarray, b: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Panels and weights whose sum is the slope at ``cell`` of the parabola through it, ``p`` at
    distance ``a`` and ``q`` at distance ``b``."""
    weights = (cell, -(a + b) / (a * b)), (p, b / (a * (b - a))), (q, -a / (b * (b - a)))
    return [(i.ravel(), w.ravel()) for i, w in weights]
