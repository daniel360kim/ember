"""Measures the silhouette of a vehicle around its axis and the radius of the body in it.

At every station rays leave the axis in all roll directions and record the last surface they
cross. On a body with fins most rays end on the body and a few on a fin, so the body radius is
the value most rays agree on. Where something surrounds the body, such as tube fins or strap-on
boosters, the body is found by looking for the same circle further in. This needs neither
closed meshes nor any idea of the parts.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .triangles import directed_edges, radial_outline, ray_hits

N_THETA = 360
_DENSE = 0.3        # share of the rays that gives a first idea of the body radius
_AGREE = 0.5        # share that has to end on the body for it to count as round


@dataclass
class Rings:
    """Circles of mesh vertices around the axis: the edges between CAD surfaces, exactly."""

    z: np.ndarray       # (R,) ascending, m
    r: np.ndarray       # (R,)
    count: np.ndarray   # (R,) corners of the polygon, at different roll angles

    @property
    def sagitta(self) -> float:
        """How far the flats between the vertices of the wider rings lie inside the circle, over its radius."""
        wide = self.count[self.r > 0.5 * self.r.max(initial=0.0)]
        return 1.0 - np.cos(np.pi / np.median(wide)) if len(wide) else 0.0


@dataclass
class Outline:
    z: np.ndarray           # (K,) ascending stations
    rho: np.ndarray         # (K, N_THETA) last surface along each ray, 0 for none
    r: np.ndarray           # (K,) body radius, 0 where there is no body
    on_body: np.ndarray     # (K,) share of the rays that meet the body
    tolerance: float        # rays this close to the body radius, relative to it, are on the body
    rings: Rings

    @property
    def body(self) -> np.ndarray:
        return self.r > 0

    @property
    def round(self) -> np.ndarray:
        """Stations where the body is a circle, apart from what sticks out of it."""
        return self.on_body >= _AGREE

    @property
    def round_share(self) -> float:
        """Share of the body's length over which it is round."""
        width = np.gradient(self.z)
        return float(width[self.body & self.round].sum() / width[self.body].sum())

    def round_at(self, z0: float, z1: float) -> bool:
        """Whether the body is round over most of a stretch."""
        inside = self.body & (self.z >= z0) & (self.z <= z1)
        return not inside.any() or float(self.round[inside].mean()) > 0.5

    def radius(self, z: np.ndarray) -> np.ndarray:
        return np.interp(z, self.z, self.r, left=0.0, right=0.0)

    def moved(self, dz: float) -> "Outline":
        """The same outline with every station shifted by ``dz``."""
        return replace(self, z=self.z + dz, rings=replace(self.rings, z=self.rings.z + dz))


def measure_outline(vertices: np.ndarray, faces: np.ndarray, stations: int = 400) -> Outline:
    """Outline of a mesh whose axis of revolution is the z axis.

    Stations are even, plus one just before and just after every ring of vertices, where the
    profile may step or bend.
    """
    lo, hi = float(vertices[:, 2].min()), float(vertices[:, 2].max())
    length = hi - lo
    rings = find_rings(vertices, faces, 1e-6 * length)
    eps = 2e-6 * length
    even = lo + length * (np.arange(stations) + 0.5) / stations
    edges = rings.z
    if len(edges) > 1000:       # a finely sliced mesh; a few rings per even step say enough
        edges = edges[np.unique((edges - lo) // (0.25 * length / stations), return_index=True)[1]]
    z = np.unique(np.concatenate([even, edges - eps, edges + eps]))
    z = z[(z > lo) & (z < hi)]
    rho = radial_outline(vertices, faces, z, N_THETA)
    tolerance = max(0.01, 1.5 * rings.sagitta)
    r, on_body = body_radius(rho, tolerance)
    r, on_body = _look_inside(vertices, faces, z, r, on_body, tolerance)
    return Outline(z, rho, r, on_body, tolerance, rings)


def _look_inside(vertices: np.ndarray, faces: np.ndarray, z: np.ndarray, r: np.ndarray, on_body: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Where no round body shows, use that of the neighbouring stations if its circle goes on inside."""
    clear, hidden = np.flatnonzero(on_body >= _AGREE), np.flatnonzero((r > 0) & (on_body < _AGREE))
    if len(clear) == 0 or len(hidden) == 0:
        return r, on_body
    r, on_body = r.copy(), on_body.copy()
    row, column, radius = ray_hits(vertices, faces, z[hidden], N_THETA)
    at = np.searchsorted(clear, hidden)
    for neighbour in (clear[np.maximum(at - 1, 0)], clear[np.minimum(at, len(clear) - 1)]):
        near = np.abs(radius - r[neighbour][row]) < tolerance * radius
        crossed = np.zeros((len(hidden), N_THETA), bool)
        crossed[row[near], column[near]] = True
        share = crossed.mean(1)
        found = (share >= _AGREE) & (on_body[hidden] < _AGREE)
        r[hidden[found]], on_body[hidden[found]] = r[neighbour[found]], share[found]
    return r, on_body


def body_radius(rho: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Body radius per station and the share of rays that end on it.

    The first idea is the middle of the narrowest band that holds 30 percent of the rays.
    Vertices of a faceted circle lie on it and its flats inside, so the reported radius is near
    the top of what lies within ``tolerance``, leaving room for rays that end on the foot of a fin.
    Where no such circle exists it is the radius of equal cross-section area, and where most
    rays hit nothing there is no body.
    """
    n = rho.shape[1]
    s = np.sort(rho, axis=1)
    hits = (s > 0).sum(1)
    m = int(_DENSE * n)
    width = s[:, m:] - s[:, :-m]
    width[np.arange(n - m)[None] < (n - hits)[:, None]] = np.inf
    start = width.argmin(1)
    rough = s[np.arange(len(s)), start + m // 2]
    near = np.abs(s - rough[:, None]) <= tolerance * rough[:, None]
    count = near.sum(1)
    share = count / n
    top = near.argmax(1) + (0.9 * np.maximum(count - 1, 0)).astype(int)
    r = np.where(share >= _AGREE, s[np.arange(len(s)), top], np.sqrt((s**2).mean(1)))
    exists = hits >= n // 2
    return np.where(exists, r, 0.0), np.where(exists, share, 0.0)


def nose_evidence(o: Outline, hints: list[float]) -> tuple[float, list[str]]:
    """Whether the nose is at the high end of z: log-odds (positive is yes) and the reasons.

    Args:
        o: outline of the whole vehicle.
        hints: stations of parts that are called nose something.
    """
    z, r = o.z[o.body], o.r[o.body]
    lo, hi, top = z[0], z[-1], r.max()
    middle, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    reasons = []

    (width_lo, taper_lo), (width_hi, taper_hi) = _end_shape(z - lo, r), _end_shape((hi - z)[::-1], r[::-1])
    point_lo, point_hi = (float(np.clip((0.45 - w) / 0.2, 0.0, 1.0)) for w in (width_lo, width_hi))
    score = 6.0 * (point_hi - point_lo)
    if abs(point_hi - point_lo) > 0.5:
        reasons.append("one end is pointed and the other cut off flat")
    elif point_lo + point_hi > 1.0:
        score += 2.0 * (taper_hi - taper_lo) / (taper_hi + taper_lo)
        reasons.append("both ends are pointed, and a nose usually tapers for longer than a tail")
    elif abs(width_hi - width_lo) > 0.03:
        score += np.sign(width_hi - width_lo)
        reasons.append("an end that narrows and is cut off flat is usually the tail")

    near = sweep = 0.0
    out, width = np.where(o.body, o.rho.max(1) - o.r, 0.0), np.gradient(o.z)
    if out.max() > 0.25 * top:
        near = 3.0 * (middle - float(np.average(o.z, weights=out * width))) / half
        # The sweep is that of the tallest fins; there may be others elsewhere.
        tallest, clear = int(out.argmax()), np.flatnonzero(out < 0.1 * out.max())
        fin = slice(clear[clear < tallest].max(initial=-1) + 1, clear[clear > tallest].min(initial=len(out)))
        tip, root = (float(np.average(o.z[fin], weights=width[fin] * (out[fin] > share * out.max()))) for share in (0.9, 0.0))
        sweep = 10.0 * (root - tip) / half
    named = sum(3.0 * float(np.clip((at - middle) / half, -1.0, 1.0)) for at in hints)
    score = float(score + near + sweep + named)

    if near or sweep:
        reasons.append({
            (True, True): "fins sit near the other end and sweep toward it", (True, False): "fins sit near the other end",
            (False, True): "fins sweep toward the other end", (False, False): "although the fins suggest the opposite",
        }[near * score > 0.0, sweep * score > 0.0])
    if hints:
        reasons.append("a part there is called nose" if named * score > 0.0 else "although a part at the other end is called nose")
    return score, reasons


def _end_shape(x: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    """Width of an end over that of the body within 1.5 calibres of it, and the distance to the full width. ``x`` counts from the end."""
    top = r.max()
    return float(np.interp(0.01 * top, x, r) / r[x <= 3.0 * top].max()), float(x[r > 0.97 * top][0])


def find_rings(vertices: np.ndarray, faces: np.ndarray, tol: float) -> Rings:
    """Groups of vertices at one station and one radius that go all the way around the axis.

    Edges of the mesh have to link most of them, because equal corners of many fins lie on a circle, too.
    """
    rho = np.hypot(vertices[:, 0], vertices[:, 1])
    order = np.argsort(vertices[:, 2], kind="stable")
    level = np.empty(len(order), np.int64)
    level[order] = np.cumsum(np.append(False, np.diff(vertices[order, 2]) > tol))
    order = np.lexsort((rho, level))
    new = (np.diff(level[order]) > 0) | (np.diff(rho[order]) > tol)
    start = np.append(0, np.flatnonzero(new) + 1)
    count = np.diff(np.append(start, len(order)))
    group = np.empty(len(order), np.int64)
    group[order] = np.repeat(np.arange(len(start)), count)
    edges = directed_edges(faces)
    edges = np.unique(np.sort(edges[group[edges[:, 0]] == group[edges[:, 1]]], axis=1), axis=0)
    links = np.bincount(group[edges[:, 0]], minlength=len(start))
    z, r, corners = [], [], []
    for k in np.flatnonzero((count >= 8) & (links > 0.75 * count)):
        idx = order[start[k] : start[k] + count[k]]
        if rho[idx[0]] <= 10 * tol:
            continue
        angle = np.sort(np.arctan2(vertices[idx, 1], vertices[idx, 0]))
        gaps = np.append(np.diff(angle), angle[0] + 2 * np.pi - angle[-1])
        if gaps.max() < np.radians(60.0):
            z.append(vertices[idx, 2].mean())
            r.append(rho[idx].mean())
            corners.append(np.count_nonzero(gaps > 1e-4))
    keep = np.argsort(z, kind="stable")
    return Rings(*(np.array(a, float)[keep] for a in (z, r, corners)))
