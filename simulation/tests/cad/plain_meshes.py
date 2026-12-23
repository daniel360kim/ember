"""Closed triangle meshes of simple solids, made with nothing but numpy. Any length unit."""

from __future__ import annotations

from typing import Callable

import numpy as np

Mesh = tuple[np.ndarray, np.ndarray]


def lathe(z: np.ndarray, r: np.ndarray, facets: int = 64) -> Mesh:
    """Solid of revolution about z under a profile with ascending ``z``; its vertices lie on the profile."""
    angle = 2 * np.pi * np.arange(facets) / facets
    rings = np.stack([np.outer(r, np.cos(angle)), np.outer(r, np.sin(angle)), np.repeat(z[:, None], facets, axis=1)], axis=2).reshape(-1, 3)
    ends = np.array([[0.0, 0.0, z[0]], [0.0, 0.0, z[-1]]])
    a = np.arange(facets)
    b = np.roll(a, -1)
    faces = []
    for k in range(len(z) - 1):
        low, high = k * facets, (k + 1) * facets
        faces += [np.column_stack([low + a, low + b, high + b]), np.column_stack([low + a, high + b, high + a])]
    aft, fore, top = len(rings), len(rings) + 1, (len(z) - 1) * facets
    faces += [np.column_stack([b, a, np.full(facets, aft)]), np.column_stack([top + a, top + b, np.full(facets, fore)])]
    return drop_flat(np.vstack([rings, ends]), np.vstack(faces))


def drop_flat(vertices: np.ndarray, faces: np.ndarray) -> Mesh:
    """Merge equal vertices and drop the faces that collapse, such as those around a pointed tip."""
    vertices, index = np.unique(vertices.round(12) + 0.0, axis=0, return_inverse=True)
    faces = index.reshape(-1)[faces]
    return vertices, faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]


def prism(outline: list[tuple[float, float]], thickness: float) -> Mesh:
    """Plate in the x-z plane with a convex outline (x, z), centred on y = 0."""
    p = np.array(outline, float)
    if np.cross(np.append(p[1] - p[0], 0), np.append(p[2] - p[1], 0))[2] < 0:
        p = p[::-1]
    n = len(p)
    side = lambda y: np.column_stack([p[:, 0], np.full(n, y), p[:, 1]])  # noqa: E731
    a = np.arange(n)
    b = np.roll(a, -1)
    fan = np.column_stack([np.zeros(n - 2, int), a[1:-1], a[2:]])
    faces = np.vstack([fan, fan[:, ::-1] + n, np.column_stack([b, a, a + n]), np.column_stack([b, a + n, b + n])])
    return np.vstack([side(-0.5 * thickness), side(0.5 * thickness)]), faces


def box(x: float, y: float, z: float) -> Mesh:
    """Centred on the origin."""
    return prism([(-x / 2, -z / 2), (x / 2, -z / 2), (x / 2, z / 2), (-x / 2, z / 2)], y)


def fin(root: float, tip: float, span: float, sweep: float, thickness: float, body_radius: float, z_aft: float, roll_deg: float, embed: float = 0.05) -> Mesh:
    """Trapezoidal plate whose edges run on straight for ``embed`` below the body radius."""
    r, z, k = body_radius, z_aft, embed / span
    v, f = prism([(r - embed, z - k * (root - sweep - tip)), (r + span, z + root - sweep - tip), (r + span, z + root - sweep), (r - embed, z + root + k * sweep)], thickness)
    c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
    return v @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]), f


def joined(meshes: list[Mesh]) -> Mesh:
    start = np.cumsum([0] + [len(v) for v, _ in meshes])
    return np.vstack([v for v, _ in meshes]), np.vstack([f + k for (_, f), k in zip(meshes, start)])


def nose_on_tube(nose: Callable[[np.ndarray], np.ndarray], length: float, radius: float, tube: float, facets: int = 64, slices: int = 60) -> Mesh:
    """Solid rocket: a tube with a nose whose radius is ``nose(x)`` at distance x from the tip."""
    x = length * (1 - np.cos(np.linspace(0, np.pi / 2, slices)))[::-1]
    return lathe(np.r_[0.0, tube, tube + length - x[1:]], np.r_[radius, radius, nose(x[1:])], facets)
