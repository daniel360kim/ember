"""Simple shapes for the panel-method tests, built without the geometry package."""

from __future__ import annotations

import numpy as np

from ember_sim.geometry.model import BodySegment, FinGeometry, TriMesh, VehicleGeometry


def segment(z, r, name="body", kind="tube") -> BodySegment:
    return BodySegment(name, kind, np.asarray(z, float), np.asarray(r, float), roughness=0.0)


def spheroid(length: float, diameter: float, n: int = 400) -> VehicleGeometry:
    """Closed ellipsoid of revolution with its centre at half length."""
    t = np.linspace(np.pi, 0.0, n)
    r = 0.5 * diameter * np.sin(t)
    r[[0, -1]] = 0.0
    return VehicleGeometry([segment(0.5 * length * (1 + np.cos(t)), r)], [], [], diameter, length, 0.0)


def ogive(length: float, radius: float, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Tangent ogive as (distance ahead of its base, radius)."""
    rho = (radius**2 + length**2) / (2 * radius)
    x = np.linspace(0.0, length, n)
    r = np.sqrt(rho**2 - x**2) + radius - rho
    r[-1] = 0.0
    return x, r


def rocket(radius: float, nose: float, tube: float, fins=()) -> VehicleGeometry:
    """Ogive nose on a cylinder."""
    x, r = ogive(nose, radius)
    body = [segment([0.0, tube], [radius, radius]), segment(tube + x, r, "nose", "nose")]
    return VehicleGeometry(body, list(fins), [], 2 * radius, tube + nose, radius)


def fin_set(count, root, tip, span, sweep, body_radius, *, z_le=None, cant=0.0, rotation=0.0, thickness=0.003) -> FinGeometry:
    """Trapezoidal fins, flush with the base unless ``z_le`` puts the root leading edge elsewhere."""
    outline = np.array([[0.0, 0.0], [sweep, span], [sweep + tip, span], [root, 0.0]])
    z_le = root if z_le is None else z_le
    return FinGeometry("fins", count, z_le, root, tip, span, sweep, outline, thickness, "square", body_radius, cant, rotation)


def wing(outline, span: float, root: float, count: int = 2) -> VehicleGeometry:
    """Fins without a body; two of them make a wing in the x-z plane. Reference area is 1 m^2."""
    f = FinGeometry("wing", count, 0.0, root, 0.0, span, 0.0, np.asarray(outline, float), 1e-6, "square", 0.0)
    return VehicleGeometry([], [f], [], float(np.sqrt(4 / np.pi)), 1.0, 0.0)


def polygon_area(outline) -> float:
    x, y = np.asarray(outline, float).T
    return 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def revolved_mesh(z, r, around: int = 72, squash: float = 1.0) -> TriMesh:
    """Closed triangulation of a contour (z ascending), elliptical with axis ratio ``squash``.

    Like a CAD export it has triangles as long as the straight parts of the contour.
    """
    t = 2 * np.pi * np.arange(around) / around
    x, y = np.sqrt(squash) * np.outer(r, np.cos(t)), np.outer(r, np.sin(t)) / np.sqrt(squash)
    rings = np.stack([x, y, np.tile(np.reshape(z, (-1, 1)), around)], axis=-1)
    vertices = np.vstack([rings.reshape(-1, 3), [0.0, 0.0, z[0]], [0.0, 0.0, z[-1]]])
    k, k1 = np.arange(around), (np.arange(around) + 1) % around
    top, base_centre, tip_centre = (len(z) - 1) * around, len(z) * around + 0 * k, len(z) * around + 1 + 0 * k
    faces = [np.stack([base_centre, k1, k], 1), np.stack([tip_centre, top + k, top + k1], 1)]
    for low in range(0, top, around):
        high = low + around
        faces += [np.stack([low + k, low + k1, high + k1], 1), np.stack([low + k, high + k1, high + k], 1)]
    return TriMesh(vertices, np.vstack(faces))
