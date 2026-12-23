"""Volume, centroid and inertia of the shapes in ``cad_rockets`` from integrals over their equations.

Independent of the simulator and of OpenCASCADE. Lengths in millimetres, density 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import quad

Radius = Callable[[float], float]


@dataclass
class Solid:
    volume: float
    centroid: np.ndarray    # (3,)
    inertia: np.ndarray     # (3, 3) about the centroid

    def moved(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> "Solid":
        return Solid(self.volume, self.centroid + [x, y, z], self.inertia)

    def rolled(self, degrees: float) -> "Solid":
        """Turned about the z axis."""
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return Solid(self.volume, turn @ self.centroid, turn @ self.inertia @ turn.T)


def total(solids: list[Solid]) -> Solid:
    """All solids as one rigid body."""
    volume = sum(s.volume for s in solids)
    centroid = sum(s.volume * s.centroid for s in solids) / volume
    inertia = np.zeros((3, 3))
    for s in solids:
        d = s.centroid - centroid
        inertia += s.inertia + s.volume * (d @ d * np.eye(3) - np.outer(d, d))
    return Solid(volume, centroid, inertia)


def revolved(outer: Radius, inner: Radius, length: float, corners: tuple[float, ...] = ()) -> Solid:
    """Between two radii, functions of z from 0 to ``length``; ``corners`` are stations where they bend."""
    def integral(f: Callable[[float], float]) -> float:
        return quad(f, 0.0, length, points=corners or None, epsabs=0.0, epsrel=1e-12, limit=400)[0]

    area = lambda z: math.pi * (outer(z) ** 2 - inner(z) ** 2)  # noqa: E731
    polar = 0.5 * math.pi * integral(lambda z: outer(z) ** 4 - inner(z) ** 4)
    volume = integral(area)
    middle = integral(lambda z: z * area(z)) / volume
    across = 0.5 * polar + integral(lambda z: (z - middle) ** 2 * area(z))
    return Solid(volume, np.array([0.0, 0.0, middle]), np.diag([across, across, polar]))


def cylinder(diameter: float, hole: float, length: float) -> Solid:
    return revolved(lambda z: diameter / 2, lambda z: hole / 2, length)


def ogive(length: float, radius: float, wall: float) -> Solid:
    """Tangent ogive with a wall of constant thickness along its normal; solid ahead of the cavity."""
    rho = (radius**2 + length**2) / (2 * radius)
    arc = lambda a: lambda z: max(math.sqrt(max(a * a - z * z, 0.0)) + radius - rho, 0.0)  # noqa: E731
    cavity = math.sqrt((rho - wall) ** 2 - (rho - radius) ** 2)
    return revolved(arc(rho), arc(rho - wall), length, (cavity,))


def cone(length: float, radius: float, wall: float) -> Solid:
    """Cone with a wall of constant thickness along its normal."""
    inner = radius - wall / math.cos(math.atan2(radius, length))
    cavity = length * inner / radius
    return revolved(lambda z: radius * (1 - z / length), lambda z: max(inner * (1 - z / cavity), 0.0), length, (cavity,))


def half_ellipsoid(length: float, radius: float) -> Solid:
    return revolved(lambda z: radius * math.sqrt(1 - (z / length) ** 2), lambda z: 0.0, length)


def frustum(d_aft: float, d_fore: float, length: float, wall: float) -> Solid:
    outer = lambda z: 0.5 * (d_aft + (d_fore - d_aft) * z / length)  # noqa: E731
    return revolved(outer, lambda z: outer(z) - wall, length)


def box(x: float, y: float, z: float) -> Solid:
    m = x * y * z
    return Solid(m, np.zeros(3), m / 12 * np.diag([y * y + z * z, x * x + z * z, x * x + y * y]))


def plate(outline: list[tuple[float, float]], thickness: float) -> Solid:
    """Flat plate in the x-z plane with a polygon outline (x, z), from Green's theorem."""
    p = np.array(outline, float)
    q = np.roll(p, -1, axis=0)
    c = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    c = c * np.sign(c.sum())
    area = 0.5 * c.sum()
    x, z = ((p + q) * c[:, None]).sum(0) / (6 * area)
    xx, zz = ((p * p + p * q + q * q) * c[:, None]).sum(0) / 12 - area * np.array([x * x, z * z])
    xz = (c * (p[:, 0] * q[:, 1] + 2 * p[:, 0] * p[:, 1] + 2 * q[:, 0] * q[:, 1] + q[:, 0] * p[:, 1])).sum() / 24 - area * x * z
    yy = area * thickness**2 / 12
    return Solid(area * thickness, np.array([x, 0.0, z]), thickness * np.array([[yy + zz, 0, -xz], [0, xx + zz, 0], [-xz, 0, xx + yy]]))


def fin(root: float, tip: float, span: float, sweep: float, thickness: float, body_radius: float, z_aft: float, embed: float = 0.05) -> Solid:
    """The plate that ``cad_rockets.fin`` draws."""
    r, z = body_radius, z_aft
    return plate([(r - embed, z + root), (r, z + root), (r + span, z + root - sweep), (r + span, z + root - sweep - tip), (r, z), (r - embed, z)], thickness)
