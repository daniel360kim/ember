"""Closed triangle surfaces of bodies and fins, and the skin handed to flow solvers.

Vertices lie on the true surface, so the cross-section of a body with ``n`` facets is smaller
than its circle by ``1 - sin(2 pi / n) / (2 pi / n)``: 0.29 percent for 48, 0.07 for 96.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np

from .fins import bands, buried_planform, fin_poses, half_thickness, whole_chords
from .model import BodySegment, FinGeometry, TriMesh, VehicleGeometry
from .shapes import resample

BASE = "base"        # face group of the flat aft end
UNNAMED = "unnamed"  # faces of an exact mesh that are in none of its groups

# Most rows of triangles along a segment of the body and across a fin. Only lengths in the wrong unit need more.
_MOST_RINGS = 2000
_MOST_STRIPS = 200

Profile = tuple[np.ndarray, np.ndarray]  # stations from tail to nose, radii


class Solid(NamedTuple):
    """A closed surface wound outward."""

    vertices: np.ndarray    # (N, 3) m
    faces: np.ndarray       # (M, 3)
    group: np.ndarray       # (M,) index into a list of names


# --- skin ---------------------------------------------------------------------------------


def skin_mesh(g: VehicleGeometry, *, n_theta: int = 48) -> TriMesh:
    """Exterior of body and fins as one closed manifold with outward normals.

    ``n_theta`` is the number of facets around the body; along the body and across the fins the
    triangles are about twice as long as a facet is wide. ``groups`` gives the (start, stop) range
    of faces of every body segment, every fin set and the flat aft end ("base"). A vehicle from a
    CAD file has its own skin, which is returned unchanged.
    """
    return g.mesh if g.mesh is not None else joined_skin([], [g.segments], g.fins, g, n_theta=n_theta)


def joined_skin(exact: Sequence[TriMesh], bodies: Sequence[Sequence[BodySegment]], fins: Sequence[FinGeometry], g: VehicleGeometry, *,
                n_theta: int) -> TriMesh:
    """One skin from exact meshes, such as those of CAD files, and parametric bodies and fins of ``g``.

    Each body is a run of segments, tail to nose. Fins may stand on any part of ``g``. Raises
    ``ValueError`` when an exact mesh is not a closed surface.
    """
    step = 2.0 * math.pi * g.ref_diameter / n_theta
    names = [name for m in exact for name in m.groups] + [s.name for b in bodies for s in b] + [f.name for f in fins] + [BASE, UNNAMED]
    number = {name: i for i, name in enumerate(dict.fromkeys(names))}
    solids = []
    for m in exact:
        group = np.full(len(m.faces), number[UNNAMED])
        for name, (start, stop) in m.groups.items():
            group[start:stop] = number[name]
        solids.append(Solid(m.vertices, m.faces, group))
    for segments in bodies:
        solids.append(_body(segments, [number[s.name] for s in segments], number[BASE], step, n_theta))
    for fin in fins:
        solids += fin_solids(fin, buried_planform(fin, g.radius), step, number[fin.name])
    skin = _union(solids) if len(solids) > 1 else solids[0]
    order = np.argsort(skin.group, kind="stable")
    count = np.bincount(skin.group, minlength=len(number))
    ends = np.cumsum(count)
    return TriMesh(skin.vertices, skin.faces[order], {name: (int(end - n), int(end)) for name, end, n in zip(number, ends, count) if n})


def _union(solids: list[Solid]) -> Solid:
    try:
        from manifold3d import Manifold, ManifoldError, Mesh64, OpType
    except ImportError as e:
        raise ImportError("joining fins to the body needs manifold3d: pip install 'ember-sim[cad]'") from e
    group = np.concatenate([s.group for s in solids])
    first = np.cumsum([0] + [len(s.faces) for s in solids])
    try:
        parts = [
            Manifold(Mesh64(np.ascontiguousarray(s.vertices, float), np.ascontiguousarray(s.faces, np.uint64), face_id=np.arange(a, b, dtype=np.uint64)))
            for s, a, b in zip(solids, first, first[1:])
        ]
        whole = Manifold.batch_boolean(parts, OpType.Add).to_mesh64()
    except ManifoldError as e:
        raise ValueError(f"a mesh is not a closed surface and cannot be joined with the rest: {e}") from e
    source = whole.face_id.astype(np.int64)
    return Solid(np.array(whole.vert_properties[:, :3]), whole.tri_verts.astype(np.int64), group[source])


# --- surfaces of revolution ---------------------------------------------------------------


def _body(segments: Sequence[BodySegment], groups: list[int], base: int, step: float, n_theta: int) -> Solid:
    """Segments as one solid with flat ends. The aft end is of group ``base`` if it is that of the vehicle."""
    rings = [(segments[0].z[:1], np.zeros(1), np.array([base if segments[0].z[0] == 0.0 else groups[0]]))]
    for s, group in zip(segments, groups):
        arc = np.hypot(np.diff(s.z), np.diff(s.r)).sum()
        turning = np.abs(np.diff(np.arctan2(np.diff(s.r), np.diff(s.z)))).sum()
        z, r = resample(s.z, s.r, 2 + min(int(arc / step + turning * n_theta / 2.5), _MOST_RINGS))
        rings.append((z, r, np.full(len(z), group)))
    rings.append((segments[-1].z[-1:], np.zeros(1), rings[-1][2][:1]))
    z, r, owner = (np.concatenate(a) for a in zip(*rings))
    # A step in diameter belongs to the wider segment.
    strip = np.where(r[:-1] > r[1:], owner[:-1], owner[1:])
    strip[0] = owner[0]
    return _revolved(z, r, strip, n_theta, closed=False)


def hollow(outer: Profile, inner: Profile, n_theta: int) -> Solid:
    """Solid between two profiles. Inner radii of zero leave no hole."""
    z, r = (np.concatenate([a, b[::-1]]) for a, b in zip(outer, inner))
    return _revolved(z, r, np.zeros(len(z), int), n_theta, closed=True)


def _revolved(z: np.ndarray, r: np.ndarray, group: np.ndarray, n_theta: int, *, closed: bool) -> Solid:
    """Turn a line about the axis. It runs up the outside of the solid and, if ``closed``, back down the inside.

    ``group`` has one entry per edge of the line.
    """
    a = 2.0 * np.pi * np.arange(n_theta) / n_theta
    vertices = np.stack([np.outer(r, np.cos(a)), np.outer(r, np.sin(a)), np.repeat(z, n_theta).reshape(-1, n_theta)], axis=-1)
    faces, row = _lattice(len(z), n_theta, closed)
    return weld(vertices.reshape(-1, 3), faces, group[row])


def _lattice(rows: int, columns: int, closed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Faces between rows of points that each run around a solid, counter-clockwise seen from the next row.

    Also returns the row below each face. ``closed`` joins the last row to the first.
    """
    i, j = np.meshgrid(np.arange(rows if closed else rows - 1), np.arange(columns), indexing="ij")
    at = lambda i, j: (i % rows) * columns + j % columns  # noqa: E731
    a, b, c, d = at(i, j), at(i, j + 1), at(i + 1, j), at(i + 1, j + 1)
    return np.stack([a, b, d, a, d, c], axis=-1).reshape(-1, 3), np.repeat(i.ravel(), 2)


def weld(vertices: np.ndarray, faces: np.ndarray, group: np.ndarray) -> Solid:
    """Merge points that coincide within a nanometre, and drop the faces and points this leaves over."""
    _, first, index = np.unique(np.round(vertices * 1e9).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    faces = index.reshape(-1)[faces]
    real = (faces != np.roll(faces, 1, axis=1)).all(axis=1)
    used, faces = np.unique(faces[real], return_inverse=True)
    return Solid(vertices[first[used]], faces.reshape(-1, 3), group[real])


# --- fins ---------------------------------------------------------------------------------


def fin_solids(fin: FinGeometry, polygon: np.ndarray, step: float, group: int = 0) -> list[Solid]:
    """All fins of a set with the planform ``polygon``, each as one closed solid or as several that touch.

    ``step`` (m) limits the size of the triangles.
    """
    turns, pivot = fin_poses(fin)
    step = max(step, float(np.ptp(polygon, axis=0).max()) / _MOST_STRIPS)
    solids = []
    strips = bands(polygon)
    for y, *edges in _runs(np.hstack([strips, whole_chords(fin, strips)])):
        rows = np.concatenate([np.linspace(a, b, 1 + math.ceil((b - a) / step))[:-1] for a, b in zip(y, y[1:])] + [y[-1:]])
        le, te, fore, aft = (np.interp(rows, y, edge)[:, None] for edge in edges)
        x = le + _chord_stations(fin, te - le, step)
        y = np.repeat(rows[:, None], x.shape[1], axis=1)
        side = np.stack([fin.body_radius + y, -half_thickness(fin, x, y, fore, aft), fin.z_root_le - x], axis=-1)
        around = np.concatenate([side, side[:, ::-1] * [1.0, -1.0, 1.0]], axis=1)  # aft along one side, forward along the other
        n = around.shape[1]
        k = np.arange(x.shape[1] - 1)
        end = np.concatenate([np.stack([k, k + 1, n - 2 - k], axis=1), np.stack([k, n - 2 - k, n - 1 - k], axis=1)])
        faces = np.concatenate([_lattice(len(rows), n)[0], end[:, ::-1], end + n * (len(rows) - 1)])
        one = weld(around.reshape(-1, 3), faces, np.full(len(faces), group))
        solids += [one._replace(vertices=pivot + (one.vertices - pivot) @ turn.T) for turn in turns]
    return solids


def _runs(strips: np.ndarray) -> list[np.ndarray]:
    """Trapezoids that continue each other joined into (5, L) rows: height, edges of the strip, edges of the whole section."""
    runs: list[list[tuple]] = []
    for y0, y1, le0, te0, le1, te1, fore0, aft0, fore1, aft1 in strips:
        lower = y0, le0, te0, fore0, aft0
        run = next((r for r in runs if np.allclose(r[-1], lower, rtol=0.0, atol=1e-9)), None)
        if run is None:
            runs.append(run := [lower])
        run.append((y1, le1, te1, fore1, aft1))
    return [np.array(r).T for r in runs]


def _chord_stations(fin: FinGeometry, chord: np.ndarray, step: float) -> np.ndarray:
    """Distances (L, K) behind the leading edge at which strips of length ``chord`` (L, 1) are sampled."""
    n = max(4, 2 * math.ceil(0.5 * fin.root_chord / step))
    if fin.section == "airfoil":
        return chord * 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, max(n, 16) + 1)))
    if fin.section == "rounded":
        edge = 0.5 * np.minimum(chord, fin.thickness)
        arc = edge * (1.0 - np.cos(np.linspace(0.0, 0.5 * np.pi, 6)))
        return np.concatenate([arc, edge + (chord - 2.0 * edge) * np.linspace(0.0, 1.0, n + 1)[1:-1], chord - arc[:, ::-1]], axis=1)
    return chord * np.linspace(0.0, 1.0, n + 1)
