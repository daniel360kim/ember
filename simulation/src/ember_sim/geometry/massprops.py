"""Mass, centre of gravity and inertia of homogeneous solids, as :class:`MassItem`.

Solids of revolution are integrated exactly for their polygonal profile, so the only error is
that of the polygon itself (about 1e-7 for the profiles of ``shapes.py``).
"""

from __future__ import annotations

import numpy as np

from .model import MassItem, combine_mass

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(3)  # exact to degree 5; the integrands are quartic


def revolved(name: str, density: float, z: np.ndarray, r: np.ndarray) -> MassItem:
    """Solid between the axis and the profile ``r(z)``, with ascending stations ``z``.

    Sum of discs of mass dm = rho pi r^2 dz, whose own inertia is dm r^2/2 about the axis and
    dm r^2/4 about a diameter.
    """
    z, r = np.asarray(z, float), np.asarray(r, float)
    s = 0.5 * (1.0 + _NODES)[:, None]
    zs, rs = z[:-1] + s * np.diff(z), r[:-1] + s * np.diff(r)
    dm = density * np.pi * rs**2 * 0.5 * _WEIGHTS[:, None] * np.diff(z)
    mass = float(dm.sum())
    if mass <= 0.0:
        return MassItem(name, 0.0, np.array([0.0, 0.0, 0.5 * (z[0] + z[-1])]), np.zeros((3, 3)))
    cg = float((dm * zs).sum()) / mass
    axial = 0.5 * float((dm * rs**2).sum())
    transverse = 0.5 * axial + float((dm * (zs - cg) ** 2).sum())
    return MassItem(name, mass, np.array([0.0, 0.0, cg]), np.diag([transverse, transverse, axial]))


def shell(name: str, density: float, z: np.ndarray, r: np.ndarray, wall: float | None) -> MassItem:
    """Shell of thickness ``wall`` measured normal to its outer profile; ``None`` is solid."""
    solid = revolved(name, density, z, r)
    if wall is None:
        return solid
    cavity = revolved(name, density, *inner_profile(z, r, wall))
    return combine_mass([solid, MassItem(name, -cavity.mass, cavity.cg, -cavity.inertia)], name)


def inner_profile(z: np.ndarray, r: np.ndarray, wall: float) -> tuple[np.ndarray, np.ndarray]:
    """Profile of the cavity inside a wall of constant thickness, over the same stations.

    Each edge of the outer polygon moves toward the axis by ``wall`` along its normal and is
    trimmed against its neighbours. The radius is zero where the wall leaves no cavity.
    """
    keep = np.append(True, np.hypot(np.diff(z), np.diff(r)) > 1e-12)
    p = np.stack([np.asarray(z, float)[keep], np.asarray(r, float)[keep]], axis=1)
    edge = np.diff(p, axis=0)
    edge /= np.linalg.norm(edge, axis=1, keepdims=True)
    normal = edge[:, ::-1] * [1.0, -1.0]
    # Beyond an open end the wall runs straight on; beyond a tip it meets its mirror image.
    first, last = (np.array([1.0, -1.0 if tip else 1.0]) for tip in p[[0, -1], 1] == 0.0)
    n1, n2 = np.vstack([normal[0] * first, normal]), np.vstack([normal, normal[-1] * last])
    q = p + wall * (n1 + n2) / (1.0 + (n1 * n2).sum(axis=1, keepdims=True))
    zi, ri = np.maximum.accumulate(q[:, 0]), q[:, 1]

    def at_end(i: int) -> float:
        """Cavity radius in the end plane, where the wall is cut square to the axis."""
        if p[i, 1] == 0.0:
            return 0.0
        if zi[0] <= p[i, 0] <= zi[-1]:
            return float(np.interp(p[i, 0], zi, ri))
        return float(p[i, 1] - wall / max(abs(edge[i, 0]), 1e-9))

    inside = (zi > p[0, 0]) & (zi < p[-1, 0])
    return np.concatenate([p[:1, 0], zi[inside], p[-1:, 0]]), np.maximum([at_end(0), *ri[inside], at_end(-1)], 0.0)


def tube_mass(density: float, length: float, diameter: float, bore: float = 0.0) -> float:
    return float(density * np.pi / 4 * (diameter**2 - bore**2) * length)


def cylinder(name: str, mass: float, z_aft: float, length: float, diameter: float, bore: float = 0.0,
             xy: tuple[float, float] = (0.0, 0.0)) -> MassItem:
    """Cylinder parallel to the body axis. With a zero dimension it is a rod, a disc or a point."""
    r2 = 0.25 * (diameter**2 + bore**2)
    transverse = mass * (3.0 * r2 + length**2) / 12.0
    return MassItem(name, mass, np.array([xy[0], xy[1], z_aft + 0.5 * length]), np.diag([transverse, transverse, 0.5 * mass * r2]))


def with_mass(item: MassItem, mass: float) -> MassItem:
    """The same shape at another mass."""
    return MassItem(item.name, mass, item.cg, item.inertia * (mass / item.mass if item.mass > 0.0 else 0.0), item.kind)


def rotated(item: MassItem, rotation: np.ndarray, pivot: np.ndarray) -> MassItem:
    """The same body turned about ``pivot``."""
    return MassItem(item.name, item.mass, pivot + rotation @ (item.cg - pivot), rotation @ item.inertia @ rotation.T, item.kind)
