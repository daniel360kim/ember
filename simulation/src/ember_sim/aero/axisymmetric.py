r"""Potential flow about a body of revolution at small incidence (numpy).

Slender-body theory places the lift of a nose where the cross-section grows. Real noses are
not slender: part of their lift acts on the cylinder behind, which moves the centre of pressure
aft by 0.2 to 0.45 diameters. This solves the linear problem without that assumption.

Green's third identity gives the perturbation potential on the surface from the known normal
velocity. With the azimuth integrated out (complete elliptic integrals), the axial flow and
the cross-flow, which varies as the cosine of the roll angle, each leave one unknown per
ring. The dead air behind a blunt base is replaced by a solid cylinder of the base's radius.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ellipe, ellipkm1

#: Panel length at a corner over the body diameter, and how fast panels grow away from it.
_FINEST, _GROWTH = 0.05, 0.25
#: Length of the solid cylinder that stands in for the wake, in body diameters.
_WAKE = 10.0
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(6)


def _graded(length: float, finest: float) -> np.ndarray:
    """Panel edges from 0 to ``length``, ``finest`` apart at 0 and growing from there."""
    levels = np.log1p(_GROWTH * length / finest) / _GROWTH
    return np.expm1(_GROWTH * np.linspace(0.0, levels, int(np.ceil(levels)) + 1)) * finest / _GROWTH


def panels(x: np.ndarray, r: np.ndarray, diameter: float) -> tuple[np.ndarray, np.ndarray]:
    """Panel edges along a profile of straight elements, small near its corners."""
    points = np.stack([x, r], axis=1)
    edges = [points[:1]]
    for a, b in zip(points[:-1], points[1:]):
        length = float(np.hypot(*(b - a)))
        if length > 1e-6 * diameter:
            near = _graded(0.5 * length, _FINEST * diameter) / length
            along = np.concatenate([near, 1.0 - near[-2::-1]])[1:]
            edges.append(a + along[:, None] * (b - a))
    out = np.concatenate(edges)
    return out[:, 0], out[:, 1]


def _rings(x, r, xq, rq, nx, nr):
    """Potential at (x, r) of ring sources and of ring doublets along (nx, nr) at (xq, rq), for
    strengths that are uniform and that vary as the cosine of the roll angle."""
    dx = x - xq
    a, b = dx**2 + (r + rq) ** 2, dx**2 + (r - rq) ** 2
    k, e = ellipkm1(b / a), ellipe(1.0 - b / a)
    root, c, p = np.sqrt(a), dx**2 + r**2 + rq**2, 2.0 * r * rq
    # Integrals over the roll angle of cos^m / R and cos^m / R^3 by recursion, R the distance.
    i0, j0 = 4.0 * k / root, 4.0 * e / (root * b)
    i1, j1 = (c * i0 - 4.0 * e * root) / p, (c * j0 - i0) / p
    j2 = (c * j1 - i1) / p
    direct, turned = dx * nx - rq * nr, r * nr
    scale = rq / (4.0 * np.pi)
    return i0 * scale, i1 * scale, (direct * j0 + turned * j1) * scale, (direct * j1 + turned * j2) * scale


def _influence(x, r, dx, dr, ds, nx, nr) -> list[np.ndarray]:
    """The four kernels of :func:`_rings` integrated over every panel, seen from every panel centre."""
    t = 0.5 * _NODES[:, None]
    weights = 0.5 * _WEIGHTS[:, None] * ds
    apart = _rings(x[:, None, None], r[:, None, None], x + t * dx, r + t * dr, nx, nr)
    out = [np.einsum("igj,gj->ij", q, weights) for q in apart]
    # The panel around its own centre: cut it in half there and integrate in the square root of
    # the distance, which removes the logarithmic singularity.
    u = 0.5 * (_NODES + 1.0)
    t = 0.5 * np.concatenate([u**2, -(u**2)])[:, None]
    weights = 0.5 * np.tile(_WEIGHTS * u, 2)[:, None] * ds
    for matrix, q in zip(out, _rings(x, r, x + t * dx, r + t * dr, nx, nr)):
        np.fill_diagonal(matrix, (q * weights).sum(0))
    return out


def normal_force(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Normal force (m^2) and its moment about the aft end (m^3), per radian over dynamic pressure.

    ``x``, ``r``: panel edges from the nose tip aft, m, starting on the axis. The pressure also
    pushes along the axis with the skin as lever arm, so a ring's load acts at ``x + r dr/dx``.
    """
    skin, end, diameter = len(x) - 1, x[-1], 2.0 * r.max()
    if r[-1] > 0.01 * diameter:
        wake = _graded(_WAKE * diameter, _FINEST * diameter)[1:]
        x, r = np.concatenate([x, end + wake]), np.concatenate([r, np.full(len(wake), r[-1])])
    dx, dr = np.diff(x), np.diff(r)
    ds = np.hypot(dx, dr)
    x, r = 0.5 * (x[1:] + x[:-1]), 0.5 * (r[1:] + r[:-1])
    nx, nr = -dr / ds, dx / ds
    source, source_cos, doublet, doublet_cos = _influence(x, r, dx, dr, ds, nx, nr)
    half = 0.5 * np.eye(len(x))
    axial = np.linalg.solve(half - doublet, source @ nx)
    cross = np.linalg.solve(half - doublet_cos, source_cos @ nr)
    # To first order in incidence only the two velocities along the meridian multiply.
    arc = np.cumsum(ds) - 0.5 * ds
    strength = 2.0 * np.pi * r * np.gradient(x + axial, arc) * np.gradient(r + cross, arc)
    return np.array([strength[:skin] @ dx[:skin], strength[:skin] @ ((end - x) * dx - r * dr)[:skin]])
