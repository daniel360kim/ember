"""Simple closed meshes and a finned rocket whose loads are known from theory."""

from __future__ import annotations

import numpy as np

from ember_sim.geometry.model import BodySegment, FinGeometry, TriMesh, VehicleGeometry


def revolved(z, r, n_theta: int = 96) -> TriMesh:
    """Surface of revolution from a profile of ascending stations; ends with a radius are closed by discs."""
    z, r = np.r_[z[0], z, z[-1]], np.r_[0.0, r, 0.0]
    a = 2 * np.pi * np.arange(n_theta) / n_theta
    v = np.stack([np.outer(r, np.cos(a)), np.outer(r, np.sin(a)), np.repeat(z, n_theta).reshape(-1, n_theta)], axis=-1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(z) - 1), np.arange(n_theta), indexing="ij")
    at = lambda i, j: i * n_theta + j % n_theta  # noqa: E731
    p, q, s, t = at(i, j), at(i, j + 1), at(i + 1, j), at(i + 1, j + 1)
    faces = np.stack([p, q, t, p, t, s], axis=-1).reshape(-1, 3)
    _, first, index = np.unique(np.round(v * 1e9).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    faces = index.reshape(-1)[faces]
    return TriMesh(v[first], faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)])


def sphere(diameter: float = 1.0) -> TriMesh:
    t = np.linspace(-np.pi / 2, np.pi / 2, 61)
    return revolved(0.5 * diameter * np.sin(t), 0.5 * diameter * np.cos(t))


def cone(half_angle: float, length: float = 1.0) -> TriMesh:
    """Pointed at z = ``length``, with a flat base at z = 0."""
    return revolved(np.array([0.0, length]), np.array([length * np.tan(half_angle), 0.0]))


def box(low, high) -> TriMesh:
    x = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return TriMesh(np.asarray(low, float) + x * (np.asarray(high, float) - np.asarray(low, float)), faces)


def joined(*meshes: TriMesh) -> TriMesh:
    """Meshes that do not touch each other as one."""
    start = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
    return TriMesh(np.concatenate([m.vertices for m in meshes]), np.concatenate([m.faces + s for m, s in zip(meshes, start)]))


def basic_finner() -> TriMesh:
    """Army-Navy Basic Finner with the single-wedge fins of the real one, as a CAD file would describe it.

    A cone of 10 deg half-angle on a cylinder, 10 diameters (m) long, and four square fins of one
    diameter flush with the base, 8 percent thick at the trailing edge. The leading edge, a cylinder of
    0.004 diameters radius, is drawn square.
    """
    import trimesh

    nose = 0.5 / np.tan(np.radians(10.0))
    body = revolved(np.array([0.0, 10.0 - nose, 10.0]), np.array([0.5, 0.5, 0.0]))
    fin = np.array([[x, side * half, z] for x in (0.3, 1.5) for z, half in ((0.0, 0.04), (1.0, 0.004)) for side in (1, -1)])
    parts = [trimesh.Trimesh(body.vertices, body.faces, process=False)]
    for a in 0.5 * np.pi * np.arange(4):
        parts.append(trimesh.convex.convex_hull(fin @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])))
    whole = trimesh.boolean.union(parts, engine="manifold")
    return TriMesh(np.array(whole.vertices), np.array(whole.faces, np.int64))


def finned_rocket(*, fins: int = 4, thickness: float = 0.05, rotation: float = 0.0, cant: float = 0.0, body: float = 7.0) -> VehicleGeometry:
    """Cone of 3, cylinder of ``body`` diameters, trapezoidal fins at the very end. The diameter is 1 m."""
    segments = [
        BodySegment("tube", "tube", np.array([0.0, body]), np.array([0.5, 0.5]), 20e-6),
        BodySegment("nose", "nose", np.array([body, body + 3.0]), np.array([0.5, 0.0]), 20e-6),
    ]
    outline = np.array([[0.0, 0.0], [0.75, 0.75], [1.5, 0.75], [1.5, 0.0]])
    sets = [FinGeometry("fins", fins, 1.5, 1.5, 0.75, 0.75, 0.75, outline, thickness, "square", 0.5, cant=cant, rotation=rotation)] if fins else []
    return VehicleGeometry(segments, sets, [], 1.0, body + 3.0, 0.5)
