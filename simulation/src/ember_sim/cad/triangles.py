"""Geometry of indexed triangle arrays: welding, bodies, mass properties, radial outline.

Plain numpy functions on ``(vertices, faces)``. Unless a function says it needs a closed
surface it accepts any triangle soup, because the axis and the outline of a rocket can be
found even when its mesh has holes.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..geometry.model import TriMesh


def weld(vertices: np.ndarray, faces: np.ndarray, tol: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices that round to the same multiple of ``tol`` and drop collapsed faces."""
    key = np.round(vertices / tol).astype(np.int64) if tol > 0 else vertices + 0.0  # + 0.0 turns -0.0 into 0.0
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    f = inverse.reshape(-1)[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    return vertices[first], f


def unique_faces(faces: np.ndarray) -> np.ndarray:
    """Drop repeated faces (same corners, same winding)."""
    first = faces.argmin(1)
    turned = faces[np.arange(len(faces))[:, None], (first[:, None] + np.arange(3)) % 3]
    return faces[np.sort(np.unique(turned, axis=0, return_index=True)[1])]


def compact(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop unused vertices."""
    used, inverse = np.unique(faces, return_inverse=True)
    return vertices[used], inverse.reshape(faces.shape)


def joined(meshes: list[TriMesh]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All meshes as one vertex and one face array, and the index of the mesh each face comes from."""
    start = np.cumsum([0] + [len(m.vertices) for m in meshes])
    return (np.concatenate([m.vertices for m in meshes]), np.concatenate([m.faces + k for m, k in zip(meshes, start)]),
            np.repeat(np.arange(len(meshes)), [len(m.faces) for m in meshes]))


def directed_edges(faces: np.ndarray) -> np.ndarray:
    """(3M, 2) edges in winding order, all first edges, then all second, then all third."""
    return np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])


def open_edges(faces: np.ndarray) -> np.ndarray:
    """Directed edges used more often than their reverse, (K, 2).

    There are none exactly when the surface is closed and consistently wound, which is what the
    divergence theorem needs; surfaces that touch themselves along an edge still qualify.
    """
    e = directed_edges(faces).astype(np.int64)
    n = int(faces.max(initial=0)) + 1
    keys, counts = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
    a, b = keys // n, keys % n
    reverse = b * n + a
    at = np.minimum(np.searchsorted(keys, reverse), len(keys) - 1)
    excess = counts - np.where(keys[at] == reverse, counts[at], 0)
    return np.column_stack([a, b])[excess > 0]


def is_closed(faces: np.ndarray) -> bool:
    return len(faces) > 3 and len(open_edges(faces)) == 0


def _shared_edges(faces: np.ndarray) -> np.ndarray:
    """Pairs of :func:`directed_edges`, by index, that are the same edge of two faces and of no other, (P, 2)."""
    e = np.sort(directed_edges(faces), axis=1)
    order = np.lexsort((e[:, 1], e[:, 0]))
    start = np.flatnonzero(np.r_[True, np.any(e[order[1:]] != e[order[:-1]], axis=1)])
    two = start[np.diff(np.r_[start, len(e)]) == 2]
    return np.column_stack([order[two], order[two + 1]])


def face_adjacency(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of faces that share an edge nobody else uses, (P, 2), and those edges, (P, 2)."""
    shared = _shared_edges(faces)
    return shared % len(faces), directed_edges(faces)[shared[:, 0]]


def consistent_winding(faces: np.ndarray) -> np.ndarray:
    """Turn over the faces that disagree with most of their connected surface.

    Neighbours agree when they run along their common edge in opposite directions. Every face
    has two nodes in a graph, as it is and turned over, and neighbours link those that agree. On
    a surface with two sides the nodes fall into two sets, one for each side.
    """
    n = len(faces)
    shared = _shared_edges(faces)
    a, b = (shared % n).T
    first = directed_edges(faces)[:, 0]
    clash = first[shared[:, 0]] == first[shared[:, 1]]
    links = np.concatenate([a, a + n]), np.concatenate([np.where(clash, b + n, b), np.where(clash, b, b + n)])
    label = connected_components(coo_matrix((np.ones(2 * len(a)), links), shape=(2 * n, 2 * n)), directed=False)[1]
    side = np.minimum(label[:n], label[n:])
    turn = label[:n] != side
    turn ^= np.bincount(side, weights=np.where(turn, 1.0, -1.0))[side] > 0
    return np.where(turn[:, None], faces[:, ::-1], faces)


def bodies(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Label of the connected surface each face belongs to, (M,).

    Solids that touch along an edge are told apart: going around the edge, a solid fills the
    wedge from a face wound against the edge to the next face wound along it.
    """
    pairs = [face_adjacency(faces)[0], _wedges(vertices, faces)]
    a, b = np.concatenate(pairs).T
    n = len(faces)
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]


def _wedges(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Pairs of faces that bound the same solid at edges shared by four or more faces, (P, 2)."""
    e = directed_edges(faces)
    key = np.sort(e, axis=1)
    _, edge, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    edge = edge.reshape(-1)
    crowded = np.flatnonzero((count[edge] > 2) & (count[edge] % 2 == 0))
    crowded = crowded[np.argsort(edge[crowded], kind="stable")]
    pairs = []
    for group in np.split(crowded, np.flatnonzero(np.diff(edge[crowded])) + 1) if len(crowded) else []:
        along = e[group, 0] < e[group, 1]
        if along.sum() * 2 != len(group):
            continue
        a, b = vertices[key[group[0]]]
        axis = (b - a) / np.linalg.norm(b - a)
        # The third corner of each face, seen along the edge.
        third = vertices[faces[group % len(faces), (group // len(faces) + 2) % 3]] - a
        x = third[0] - (third[0] @ axis) * axis
        angle = np.arctan2(third @ np.cross(axis, x), third @ x)
        into, out = group[~along] % len(faces), group[along] % len(faces)
        turn = (angle[along][None] - angle[~along][:, None]) % (2 * np.pi)
        turn[turn < 0.01] = 2 * np.pi       # faces in contact bound nothing; rounding tilts short ones a little
        pairs += [(into[i], out[j]) for i, j in enumerate(turn.argmin(1))]
    return np.array(pairs, np.int64).reshape(-1, 2)


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals (zero for degenerate faces) and areas."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    twice = np.linalg.norm(n, axis=1)
    return n / np.where(twice > 0, twice, 1.0)[:, None], 0.5 * twice


def fill_small_holes(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Close holes that look like missing triangles, not like the open end of a tube.

    A hole is filled with a fan about its centroid, whose signed volume is exact for any planar
    loop, if it covers under 0.1 percent of the surface, or under 2 percent with at most 6 sides.
    """
    area = face_normals(vertices, faces)[1].sum()
    centres, fans = [], []
    for loop in _loops(open_edges(faces)):
        centre = vertices[loop].mean(0)
        a, b = vertices[loop] - centre, np.roll(vertices[loop], -1, axis=0) - centre
        size = 0.5 * np.linalg.norm(np.cross(a, b), axis=1).sum()
        if size < (0.02 if len(loop) <= 6 else 0.001) * area:
            fans.append(np.column_stack([np.full(len(loop), len(vertices) + len(centres)), np.roll(loop, -1), loop]))
            centres.append(centre)
    if not fans:
        return vertices, faces, 0
    return np.vstack([vertices, *centres]), np.vstack([faces, *fans]), len(fans)


def _loops(edges: np.ndarray) -> list[np.ndarray]:
    """Closed vertex loops made of directed edges."""
    following: dict[int, list[int]] = {}
    for a, b in edges.tolist():
        following.setdefault(a, []).append(b)
    loops = []
    while following:
        start = next(iter(following))
        loop, at = [start], start
        while following.get(at):
            nxt = following[at].pop()
            if not following[at]:
                del following[at]
            if nxt == start:
                loops.append(np.array(loop))
                break
            loop.append(nxt)
            at = nxt
        else:
            following.pop(at, None)  # a chain that does not close cannot be filled
    return loops


def solid_properties(vertices: np.ndarray, faces: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Volume, centroid, and inertia about the centroid per unit mass (m^2) of a closed surface.

    Divergence theorem: the solid is the signed sum of tetrahedra ``(o, a, b, c)``, for which
    ``int x x^T dV = V (s s^T + a a^T + b b^T + c c^T) / 20`` with ``s = a + b + c`` and x from o.
    A negative volume means the normals point inward.
    """
    o = 0.5 * (vertices.min(0) + vertices.max(0))  # near the solid, for conditioning
    a, b, c = (vertices[faces[:, k]] - o for k in range(3))
    v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    volume = float(v.sum())
    if volume == 0.0:
        return 0.0, o, np.zeros((3, 3))
    s = a + b + c
    mean = (v[:, None] * s).sum(0) / (4.0 * volume)
    second = sum(np.einsum("i,ij,ik->jk", v, p, p) for p in (s, a, b, c)) / (20.0 * volume)
    return volume, o + mean, _inertia_from_covariance(second - np.outer(mean, mean))


def sheet_properties(vertices: np.ndarray, faces: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Area, centroid, and inertia about the centroid per unit mass (m^2) of a uniform thin sheet.

    For a triangle ``int x x^T dA = A (s s^T + a a^T + b b^T + c c^T) / 12`` with ``s = a + b + c``.
    """
    o = 0.5 * (vertices.min(0) + vertices.max(0))
    a, b, c = (vertices[faces[:, k]] - o for k in range(3))
    area = face_normals(vertices, faces)[1]
    total = float(area.sum())
    if total == 0.0:
        return 0.0, o, np.zeros((3, 3))
    s = a + b + c
    mean = (area[:, None] * s).sum(0) / (3.0 * total)
    second = sum(np.einsum("i,ij,ik->jk", area, p, p) for p in (s, a, b, c)) / (12.0 * total)
    return total, o + mean, _inertia_from_covariance(second - np.outer(mean, mean))


def encloses(vertices: np.ndarray, faces: np.ndarray, point: np.ndarray) -> bool:
    """Whether a closed surface contains ``point``: its solid angle there is 4 pi, not 0.

    Solid angle of a triangle after Van Oosterom and Strackee, IEEE Trans. Biomed. Eng. 30 (1983).
    """
    a, b, c = (vertices[faces[:, k]] - point for k in range(3))
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    dot = lambda u, v: np.einsum("ij,ij->i", u, v)  # noqa: E731
    den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
    return abs(float(np.arctan2(num, den).sum())) > np.pi


def _inertia_from_covariance(c: np.ndarray) -> np.ndarray:
    c = 0.5 * (c + c.T)
    return np.trace(c) * np.eye(3) - c


def radial_outline(vertices: np.ndarray, faces: np.ndarray, stations: np.ndarray, n_theta: int = 360) -> np.ndarray:
    """Largest distance of the surface from the z axis, per station and roll angle.

    Returns (K, n_theta) for ``theta = 2 pi (j + 1/2) / n_theta`` and ascending ``stations``;
    0 where a ray from the axis hits nothing. Works on open and self-intersecting meshes.
    """
    out = np.zeros((len(stations), n_theta))
    row, column, radius = ray_hits(vertices, faces, stations, n_theta)
    np.maximum.at(out, (row, column), radius)
    return out


def ray_hits(vertices: np.ndarray, faces: np.ndarray, stations: np.ndarray, n_theta: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Station index, roll index and radius of every crossing of the surface by the rays of :func:`radial_outline`."""
    nothing = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    tri = vertices[faces]
    z = tri[:, :, 2]
    lo = np.searchsorted(stations, z.min(1), side="left")
    count = np.searchsorted(stations, z.max(1), side="left") - lo
    hit = count > 0
    if not hit.any():
        return nothing
    tri, lo, count = tri[hit], lo[hit], count[hit]
    which = np.repeat(np.arange(len(tri)), count)
    row = _ranges(lo, count)
    p, q = _cut_triangles(tri[which], stations[row])

    # Every segment covers the roll samples between the polar angles of its ends.
    step = 2.0 * np.pi / n_theta
    a, b = np.arctan2(p[:, 1], p[:, 0]), np.arctan2(q[:, 1], q[:, 0])
    span = (b - a + np.pi) % (2.0 * np.pi) - np.pi
    first = np.where(span >= 0, a, a + span)
    j0 = np.ceil(first / step - 0.5).astype(np.int64)
    n = np.maximum(np.floor((first + np.abs(span)) / step - 0.5).astype(np.int64) - j0 + 1, 0)
    seg = np.repeat(np.arange(len(p)), n)
    if len(seg) == 0:
        return nothing
    j = _ranges(j0, n)
    angle = (j + 0.5) * step
    d = q[seg] - p[seg]
    den = np.cos(angle) * d[:, 1] - np.sin(angle) * d[:, 0]
    num = p[seg, 0] * d[:, 1] - p[seg, 1] * d[:, 0]
    ok = np.abs(den) > 1e-300
    return row[seg[ok]], j[ok] % n_theta, num[ok] / den[ok]


def _ranges(start: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Concatenation of ``start[i] + arange(count[i])``."""
    offset = np.repeat(np.cumsum(count) - count, count)
    return np.repeat(start, count) + np.arange(int(count.sum())) - offset


def _cut_triangles(tri: np.ndarray, height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """End points (P, 2) of the cut of each triangle (P, 3, 3) with its plane z = height."""
    above = tri[:, :, 2] > height[:, None]
    # The vertex alone on its side of the plane; both cut edges start there.
    lone = np.where(above.sum(1) == 1, above.argmax(1), (~above).argmax(1))
    i = np.arange(len(tri))
    a, b, c = tri[i, lone], tri[i, (lone + 1) % 3], tri[i, (lone + 2) % 3]
    s = (height - a[:, 2]) / (b[:, 2] - a[:, 2])
    t = (height - a[:, 2]) / (c[:, 2] - a[:, 2])
    return (a + s[:, None] * (b - a))[:, :2], (a + t[:, None] * (c - a))[:, :2]
