"""Finds the centreline of a rocket in a triangle soup of any orientation.

Every normal of a surface of revolution meets its axis. That property scores candidate lines
on the whole surface, so fins, lugs and off-axis internals only lower the score of the right
line without moving it. Candidates come from circular rims, whose centres and planes give the
axis to rounding error, and from the spread of the normals when a mesh has no clean rims.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .triangles import face_adjacency, face_normals

_SHARP = np.cos(np.radians(40.0))   # facets of a tube with 10 or more sides stay below this angle
_MAX_FACES = 20_000                 # enough to compare candidate lines
_PATCHES = 10_000                   # large triangles are cut into pieces of this share of the surface


@dataclass
class Axis:
    point: np.ndarray       # (3,) on the line, m
    direction: np.ndarray   # (3,) unit vector, sign arbitrary
    support: float          # share of the lateral surface that is a surface of revolution about it


@dataclass(frozen=True)
class Frame:
    """The body frame as it lies in the file, both in metres."""

    axes: np.ndarray        # (3, 3) columns are body x, y, z in file axes
    origin: np.ndarray      # (3,) body origin in the file

    def points(self, p: np.ndarray) -> np.ndarray:
        """Points of the file in body coordinates."""
        return (p - self.origin) @ self.axes

    def tensor(self, t: np.ndarray) -> np.ndarray:
        """A tensor in file axes, such as an inertia, in body axes."""
        return self.axes.T @ t @ self.axes

    def raised(self, dz: float) -> "Frame":
        """The same frame with its origin moved along its own z axis."""
        return Frame(self.axes, self.origin + dz * self.axes[:, 2])


@dataclass
class Rim:
    """A sharp circular edge."""

    centre: np.ndarray
    normal: np.ndarray
    radius: float
    points: np.ndarray


def find_axis(vertices: np.ndarray, faces: np.ndarray, direction: np.ndarray | None = None) -> Axis:
    """The line most of the surface revolves about, restricted to ``direction`` when it is given."""
    surface = _patches(vertices, faces)
    middle = np.average(surface[0], axis=0, weights=surface[2])

    if direction is None:
        def score(line: tuple[np.ndarray, np.ndarray]) -> float:
            """Support, less a little for lying off centre, which settles ties between a core and equal boosters."""
            aside = np.linalg.norm(np.cross(surface[0] - middle, line[1]), axis=1).mean()
            return support(*surface, *line) - 0.05 * float(np.linalg.norm(np.cross(line[0] - middle, line[1]))) / aside

        rims = find_rims(vertices, faces)
        lines = [(r.centre, r.normal) for r in sorted(rims, key=lambda r: -r.radius)[:40]]
        scores = [score(line) for line in lines]
        if max(scores, default=0.0) < 0.5:
            spread = np.einsum("i,ij,ik->jk", surface[2], surface[1], surface[1])
            fitted = [fit_axis(*surface, middle, d) for d in np.linalg.eigh(spread)[1].T]
            lines, scores = lines + fitted, scores + [score(line) for line in fitted]
        point, d = lines[int(np.argmax(scores))]
        polished = _through_rims(rims, point, d)
        if polished is None:
            polished = fit_axis(*surface, point, d)
        if support(*surface, *polished) >= 0.98 * support(*surface, point, d):
            point, d = polished
        d = _snap(d)
    else:
        d = direction / np.linalg.norm(direction)
        point = fit_axis(*surface, middle, d, tilt=False)[0]
    return Axis(point, d, support(*surface, point, d))


def support(centres: np.ndarray, normals: np.ndarray, areas: np.ndarray, point: np.ndarray, direction: np.ndarray) -> float:
    """Area share of the faces whose normal passes within a tenth of their radius of the line."""
    q = centres - point
    q = q - np.outer(q @ direction, direction)
    n = normals - np.outer(normals @ direction, direction)
    lateral = np.linalg.norm(n, axis=1) > 0.05                      # flat ends say nothing
    cosine = np.abs(np.einsum("ij,ij->i", q, n)) / np.maximum(np.linalg.norm(q, axis=1) * np.linalg.norm(n, axis=1), 1e-300)
    total = areas[lateral].sum()
    return float(areas[lateral & (cosine > np.sqrt(1 - 0.1**2))].sum() / total) if total > 0 else 0.0


def fit_axis(centres: np.ndarray, normals: np.ndarray, areas: np.ndarray, point: np.ndarray, direction: np.ndarray, *, tilt: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Robust least-squares axis starting from a guess.

    A line through ``a`` along ``d`` meets the normal line ``(p, n)`` when
    ``n . (a x d) + d . (p x n) = 0`` (Pottmann and Wallner, Computational Line Geometry, 2001).
    That is linear in the small shift and tilt from the current guess; faces that miss the axis
    by more than about a tenth of their radius lose their weight.
    """
    size = float(np.linalg.norm(np.ptp(centres, axis=0)))
    for _ in range(50):
        frame = frame_along(direction)
        q, n = (centres - point) @ frame, normals @ frame
        moment = np.cross(q, n)
        radius = np.hypot(q[:, 0], q[:, 1]) + 1e-3 * size
        w = areas / (1.0 + (moment[:, 2] / (0.1 * radius)) ** 2) ** 2 / radius
        jac = np.column_stack([-n[:, 1], n[:, 0], moment[:, 0], moment[:, 1]])[:, : 4 if tilt else 2]
        step = np.linalg.lstsq((jac * w[:, None]).T @ jac, -(jac * w[:, None]).T @ moment[:, 2], rcond=1e-12)[0]
        shift, lean = np.append(step[:2], 0.0), np.append(step[2:], 1.0) if tilt else np.array([0.0, 0.0, 1.0])
        point = point + frame @ shift
        direction = frame @ lean / np.linalg.norm(lean)
        if np.abs(shift).max() < 1e-12 * size and np.abs(lean[:2]).max() < 1e-12:
            break
    return point, direction


def find_rims(vertices: np.ndarray, faces: np.ndarray) -> list[Rim]:
    """Closed sharp edges that are circles, ignoring those under 1 percent of the model's size."""
    normals = face_normals(vertices, faces)[0]
    pairs, edges = face_adjacency(faces)
    sharp = np.einsum("ij,ij->i", normals[pairs[:, 0]], normals[pairs[:, 1]]) < _SHARP
    edges = edges[sharp]
    if len(edges) == 0:
        return []
    used, index = np.unique(edges, return_inverse=True)
    index = index.reshape(-1, 2)
    n = len(used)
    label = connected_components(coo_matrix((np.ones(len(index)), (index[:, 0], index[:, 1])), shape=(n, n)), directed=False)[1]
    degree = np.bincount(index.ravel(), minlength=n)
    count = np.bincount(label)
    simple = np.bincount(label, weights=degree != 2) == 0          # every vertex joins exactly two edges
    points = vertices[used]
    middle = np.stack([np.bincount(label, weights=points[:, k]) for k in range(3)], axis=1) / count[:, None]
    reach = np.zeros(len(count))
    np.maximum.at(reach, label, np.linalg.norm(points - middle[label], axis=1))
    size = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    rims = []
    for k in np.flatnonzero(simple & (count >= 8) & (reach > 0.01 * size)):
        rim = _fit_circle(points[label == k])
        if rim is not None:
            rims.append(rim)
    return rims


def _fit_circle(points: np.ndarray) -> Rim | None:
    middle = points.mean(0)
    _, _, axes = np.linalg.svd(points - middle, full_matrices=False)
    u, v = (points - middle) @ axes[0], (points - middle) @ axes[1]
    # Kasa's linear form of the circle: u^2 + v^2 = 2 a u + 2 b v + c.
    (a, b, c), *_ = np.linalg.lstsq(np.column_stack([2 * u, 2 * v, np.ones_like(u)]), u**2 + v**2, rcond=None)
    radius = float(np.sqrt(max(c + a**2 + b**2, 0.0)))
    miss = np.hypot(np.hypot(u - a, v - b) - radius, (points - middle) @ axes[2])
    if radius == 0.0 or miss.max() > 0.005 * radius:
        return None
    return Rim(middle + a * axes[0] + b * axes[1], axes[2], radius, points)


def _through_rims(rims: list[Rim], point: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Exact line through the rims coaxial with a guess.

    The best direction makes every rim lie in a plane across it and lines the centres up along
    it: it minimises ``d^T (P - C) d`` with ``P`` the scatter of the points about their rim
    centres and ``C`` the scatter of the centres.
    """
    def distance(r: Rim) -> float:
        return float(np.linalg.norm(np.cross(r.centre - point, direction)))

    chosen = [r for r in rims if abs(r.normal @ direction) > np.cos(np.radians(1.0)) and distance(r) < 0.05 * r.radius]
    if not chosen:
        return None
    for _ in range(2):      # the second time without parts that sit off the common axis
        weight = np.array([len(r.points) * r.radius for r in chosen])
        mean = np.average([r.centre for r in chosen], axis=0, weights=weight)
        scatter = np.zeros((3, 3))
        for r, w in zip(chosen, weight):
            off = r.points - r.centre
            scatter += w * (off.T @ off / len(off) - np.outer(r.centre - mean, r.centre - mean))
        point, direction = mean, np.linalg.eigh(scatter)[1][:, 0]
        offsets = np.array([distance(r) for r in chosen])
        chosen = [r for r, o in zip(chosen, offsets) if o <= 3 * np.median(offsets) + 1e-9]
    return point, direction


def _snap(direction: np.ndarray) -> np.ndarray:
    """Exactly the file axis when the direction is within rounding (2e-5 rad) of one."""
    k = int(np.abs(direction).argmax())
    unit = np.eye(3)[k] * np.sign(direction[k])
    return unit if np.linalg.norm(direction - unit) < 2e-5 else direction


def frame_along(direction: np.ndarray) -> np.ndarray:
    """Rotation whose third column is ``direction``: the shortest turn from +z to it.

    Columns are the new axes in old coordinates, so ``points @ frame`` are new coordinates.
    """
    x, y, z = direction / np.linalg.norm(direction)
    if z < -1 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    k = 1.0 / (1.0 + z)
    return np.array([[1 - k * x * x, -k * x * y, x], [-k * x * y, 1 - k * y * y, y], [-x, -y, z]])


def _patches(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centres, normals and areas of small pieces of the surface.

    Triangles are cut into ``m * m`` equal ones, so that the two halves of a long facet, or of
    the side of a box, count as the flat strip they are and not as two points off its middle.
    """
    normals, areas = face_normals(vertices, faces)
    if len(faces) > _MAX_FACES:     # an even sample of the area, in which a triangle stands for the small ones next to it in the file
        share = areas.sum() / _MAX_FACES
        sample = np.searchsorted(np.cumsum(areas), share * (np.arange(_MAX_FACES) + 0.5))
        sample, times = np.unique(sample, return_counts=True)
        faces, normals, areas = faces[sample], normals[sample], share * times
    cuts = np.maximum(np.round(np.sqrt(areas / areas.sum() * _PATCHES)), 1).astype(int)
    centres, source = [], []
    for m in np.unique(cuts):
        i, j = (k.ravel() for k in np.meshgrid(np.arange(m), np.arange(m), indexing="ij"))
        up, down = i + j < m, i + j < m - 1
        a = np.concatenate([(i[up] + 1 / 3) / m, (i[down] + 2 / 3) / m])
        b = np.concatenate([(j[up] + 1 / 3) / m, (j[down] + 2 / 3) / m])
        which = np.flatnonzero(cuts == m)
        centres.append(np.einsum("kc,fcx->fkx", np.column_stack([1 - a - b, a, b]), vertices[faces[which]]).reshape(-1, 3))
        source.append(np.repeat(which, m * m))
    source = np.concatenate(source)
    return np.concatenate(centres), normals[source], (areas / cuts**2)[source]
