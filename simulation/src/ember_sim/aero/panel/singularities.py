"""Influence of constant-strength source and doublet panels in incompressible flow.

Sign conventions, with ``n`` the panel normal and ``Omega`` the solid angle of the panel seen
from the field point, positive on the side ``n`` points to:

* unit source panel:  ``phi = integral dS / (4 pi r)``. Fluid *leaving* the surface at rate
  ``sigma`` has potential ``-sigma phi``.
* unit doublet panel: ``phi = Omega / (4 pi)``. The potential jumps by +1 when crossing the
  panel towards ``n``; the velocity is that of a vortex ring along the panel edge.

The source integral is the closed form over a flat polygon (Hess & Smith; Katz & Plotkin,
*Low-Speed Aerodynamics*, sec. 10.4). The solid angle uses van Oosterom & Strackee's triangle
formula (IEEE Trans. Biomed. Eng. 30, 1983), which needs no special case in the plane of the
panel. ``tests/aero/panel/test_panel_singularities.py`` checks both against quadrature.

Shapes: ``T`` field points, ``N`` panels, ``K`` independent sets of panel strengths.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

_FOUR_PI = 4.0 * np.pi
_CHUNK = 1 << 15        # point-panel pairs evaluated at once, so that the work arrays stay in cache


class Quads:
    """Flat four-sided panels sharing a vertex array.

    Corners run counter-clockwise seen from the side the normal points to. Repeating a corner
    makes a triangle. Slightly warped panels are allowed: doublets follow the true edges (two
    triangles), sources use the mean plane.
    """

    def __init__(self, vertices: np.ndarray, corners: np.ndarray):
        self.vertices = np.asarray(vertices, float)
        self.corners = np.asarray(corners, int)
        v = self.vertices[self.corners]                         # (N, 4, 3)
        t1 = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        t2 = np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 0])
        double_area = np.linalg.norm(t1 + t2, axis=1)
        self.area = 0.5 * double_area
        size = np.where(double_area > 0, double_area, 1.0)[:, None]
        self.normal = (t1 + t2) / size                          # zero for a panel without area
        w = (t1 * self.normal).sum(1, keepdims=True) / size
        self.centroid = w * v[:, [0, 1, 2]].mean(1) + (1.0 - w) * v[:, [0, 2, 3]].mean(1)

        self.triangles = (t1, t2)                               # twice the area vectors
        self.diagonal_sq = ((v[:, 2] - v[:, 0]) ** 2).sum(1)
        edge = np.roll(v, -1, axis=1) - v
        self.edge_length = np.linalg.norm(edge, axis=2)         # (N, 4)
        out = np.cross(edge, self.normal[:, None])
        size = np.linalg.norm(out, axis=2, keepdims=True)
        self.edge_out = np.divide(out, size, out=np.zeros_like(out), where=size > 0)  # in the plane, pointing off the panel

    def __len__(self) -> int:
        return len(self.corners)

    def _corner_distances(self, points: np.ndarray) -> list[np.ndarray]:
        """Distances (T, N) from the points to each of the four corners."""
        v = self.vertices
        d2 = (points**2).sum(1)[:, None] + (v**2).sum(1) - 2.0 * points @ v.T
        d = np.sqrt(np.maximum(d2, 0.0))
        return [d[:, self.corners[:, k]] for k in range(4)]


def _chunks(points: np.ndarray, q: Quads) -> Iterator[slice]:
    step = max(1, _CHUNK // max(len(q), 1))
    for i in range(0, len(points), step):
        yield slice(i, min(i + step, len(points)))


def _solid_angle(p: np.ndarray, q: Quads, r: list[np.ndarray]) -> np.ndarray:
    d = q.edge_length**2
    v0 = q.vertices[q.corners[:, 0]]
    omega = 0.0
    for n, (i, j, k), (dij, djk, dki) in (
        (q.triangles[0], (0, 1, 2), (d[:, 0], d[:, 1], q.diagonal_sq)),
        (q.triangles[1], (0, 2, 3), (q.diagonal_sq, d[:, 2], d[:, 3])),
    ):
        volume = p @ n.T - (v0 * n).sum(1)
        a, b, c = r[i], r[j], r[k]
        a2, b2, c2 = a * a, b * b, c * c
        den = a * b * c + 0.5 * ((a2 + b2 - dij) * c + (b2 + c2 - djk) * a + (c2 + a2 - dki) * b)
        omega = omega + 2.0 * np.arctan2(volume, den)
    return omega


def _edge_log(q: Quads, r: list[np.ndarray], e: int) -> np.ndarray:
    """Potential of a unit line source on edge ``e``, zero for a collapsed edge."""
    s, d = r[e] + r[(e + 1) % 4], q.edge_length[:, e]
    return np.log((s + d) / (s - d))


def _ring_velocity(p: np.ndarray, q: Quads, core: np.ndarray) -> np.ndarray:
    """Velocity (3, T, N) of the unit doublet panels, times 4 pi. ``core`` is (T, N, 4)."""
    out = np.zeros((3, len(p), len(q)))
    r = q._corner_distances(p)
    for e in range(4):
        f = (e + 1) % 4
        a, b = q.vertices[q.corners[:, e]], q.vertices[q.corners[:, f]]
        length_sq = q.edge_length[:, e] ** 2
        product = r[e] * r[f]
        inner = 0.5 * (r[e] * r[e] + r[f] * r[f] - length_sq)
        near = product + inner                                  # vanishes only on the edge itself
        off_edge = np.minimum(near, 1e-6 * product) > 1e-13 * length_sq     # down to rounding errors
        k = np.divide(r[e] + r[f], product * near, out=np.zeros_like(product), where=off_edge)
        if core.any():
            k = k * _core_factor((product - inner) * near, core[:, :, e] ** 2 * length_sq)
        # (p - a) x (p - b) is linear in p.
        ab, base = a - b, np.cross(a, b)
        for c in range(3):
            i, j = (c + 1) % 3, (c + 2) % 3
            out[c] -= k * (p[:, i, None] * ab[:, j] - p[:, j, None] * ab[:, i] + base[:, c])
    return out


def _core_factor(distance_sq: np.ndarray, core_sq: np.ndarray) -> np.ndarray:
    """What is left of a vortex at a distance s in core radii, ``1 - (1 - 2 s^2) exp(-s^2)``.

    Zero at the vortex and one far away like any core, but the integral of the part removed is
    zero. A smooth sheet split into vortices is therefore seen without loss, whereas a core that
    only takes away underestimates it in proportion to the core size.
    """
    s2 = np.clip(distance_sq / np.maximum(core_sq, 1e-30), 0.0, 700.0)      # without a core exp(-700) = 0
    return 1.0 - (1.0 - 2.0 * s2) * np.exp(-s2)


def doublet_potential(points: np.ndarray, q: Quads) -> np.ndarray:
    """Potential of unit doublet panels, (T, N)."""
    out = np.empty((len(points), len(q)))
    for s in _chunks(points, q):
        out[s] = _solid_angle(points[s], q, q._corner_distances(points[s])) / _FOUR_PI
    return out


def potentials(points: np.ndarray, q: Quads, sources: np.ndarray, doublet: np.ndarray) -> np.ndarray:
    """Potential (T, K) of source panels of strengths ``sources`` (N, K).

    The potentials of unit doublet panels come at no extra cost and are written to ``doublet``
    (T, N), a block of the system matrix.
    """
    out = np.empty((len(points), sources.shape[1]))
    v = q.vertices[q.corners]
    edge_offset = (v * q.edge_out).sum(2)
    plane_offset = (v[:, 0] * q.normal).sum(1)
    for s in _chunks(points, q):
        p = points[s]
        r = q._corner_distances(p)
        omega = _solid_angle(p, q, r)
        unit = (plane_offset - p @ q.normal.T) * omega
        for e in range(4):
            unit += (edge_offset[:, e] - p @ q.edge_out[:, e].T) * _edge_log(q, r, e)
        out[s] = unit @ sources / _FOUR_PI
        doublet[s] = omega / _FOUR_PI
    return out


def source_velocity(points: np.ndarray, q: Quads, sources: np.ndarray) -> np.ndarray:
    """Gradient (T, 3, K) of the potential of source panels of strengths ``sources`` (N, K)."""
    out = np.empty((len(points), 3, sources.shape[1]))
    for s in _chunks(points, q):
        r = q._corner_distances(points[s])
        omega = _solid_angle(points[s], q, r)
        logs = [_edge_log(q, r, e) for e in range(4)]
        for c in range(3):
            unit = omega * q.normal[:, c]
            for e in range(4):
                unit += logs[e] * q.edge_out[:, e, c]
            out[s, c] = unit @ sources / -_FOUR_PI
    return out


def doublet_velocity(points: np.ndarray, q: Quads, doublets: np.ndarray, core: np.ndarray | float = 0.0) -> np.ndarray:
    """Gradient (T, 3, K) of the potential of doublet panels of strengths ``doublets`` (N, K).

    An edge induces nothing at points lying on it. ``core`` (m) is the radius of a vortex core for
    field points that may fall arbitrarily close to an edge. With a core as wide as the spacing of
    parallel vortices the points see a smooth sheet. It broadcasts to (T, N, 4), the last axis
    counting the edges from the first corner.
    """
    out = np.empty((len(points), 3, doublets.shape[1]))
    core = np.broadcast_to(core, (len(points), len(q), 4))
    for s in _chunks(points, q):
        for c, unit in enumerate(_ring_velocity(points[s], q, core[s])):
            out[s, c] = unit @ doublets / _FOUR_PI
    return out


def doublet_normal_velocity(points: np.ndarray, normals: np.ndarray, q: Quads, core: np.ndarray | float = 0.0) -> np.ndarray:
    """Component along ``normals`` (T, 3) of the velocity of unit doublet panels, (T, N)."""
    out = np.empty((len(points), len(q)))
    core = np.broadcast_to(core, (len(points), len(q), 4))
    for s in _chunks(points, q):
        out[s] = np.einsum("tc,ctn->tn", normals[s], _ring_velocity(points[s], q, core[s])) / _FOUR_PI
    return out
