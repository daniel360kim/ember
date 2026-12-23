"""Turns the measured body outline into nose, tubes and transitions.

Stations tell where the pieces are. The mesh vertices on the body tell exactly how large they
are, because the vertices of a faceted CAD surface lie on the true surface. Curved pieces are
compared with the profile families of ``geometry.shapes``, so a recovered nose cone means the
same as one typed into a design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from ..geometry.shapes import nose_profile, resample, transition_profile
from .outline import Outline

SEGMENT_POINTS = 121
NAMED = 0.003           # rms misfit over the largest body radius up to which a family fits
_NOISE = 2e-4           # misfits below this do not tell families apart

# Families in order of preference, with the parameters people actually use.
_COMMON = (("conical", 1.0), ("ogive", 1.0), ("elliptical", 1.0), ("haack", 0.0), ("haack", 1 / 3), ("parabolic", 1.0), ("parabolic", 0.75), ("parabolic", 0.5), ("power", 0.5), ("power", 0.75))
_FREE = (("ogive", 0.01, 1.0), ("haack", 0.0, 1.0), ("parabolic", 0.0, 1.0), ("power", 0.2, 1.0))
_SMOOTH = (("ogive", 1.0), ("elliptical", 1.0), ("haack", 0.0), ("haack", 1 / 3), ("parabolic", 1.0))   # level at the base
_BLUNTED = ("conical", "ogive")


@dataclass
class Piece:
    """One stretch of the body."""

    kind: str                       # "nose" | "tube" | "transition"
    z: np.ndarray                   # (N,) ascending, m
    r: np.ndarray                   # (N,)
    shape: str = "conical"
    param: float = 1.0
    tip_radius: float = 0.0
    misfit: float = 0.0             # rms distance from the measured outline over the largest body radius

    @property
    def named(self) -> bool:
        """Whether ``shape`` describes the piece; otherwise it is only the nearest family."""
        return self.misfit <= NAMED


def body_span(vertices: np.ndarray, outline: Outline) -> tuple[float, float]:
    """Stations of the aft end and the front end of the body, to the vertex."""
    at = np.flatnonzero(outline.body)
    if len(at) == 0:
        raise ValueError("no body was found around the axis")
    first, last = at[0], at[-1]
    z, rho = vertices[:, 2], np.hypot(vertices[:, 0], vertices[:, 1])
    slack = 0.02 * outline.r.max()
    before = outline.z[first - 1] if first > 0 else -np.inf
    after = outline.z[last + 1] if last + 1 < len(outline.z) else np.inf
    aft = z[(z > before) & (z <= outline.z[first]) & (rho <= outline.r[first] + slack)]
    fore = z[(z < after) & (z >= outline.z[last]) & (rho <= outline.r[last] + slack)]
    return float(aft.min(initial=outline.z[first])), float(fore.max(initial=outline.z[last]))


def find_pieces(vertices: np.ndarray, outline: Outline) -> list[Piece]:
    """Split the body into pieces, tail to nose. A body that is mostly not round stays in one."""
    m = _Meridian(vertices, outline)
    if outline.round_share < 0.5:
        z = np.linspace(m.aft, m.tip, SEGMENT_POINTS)
        return [Piece("nose", z, np.interp(z, m.z, m.r), misfit=np.inf)]
    tubes = _tubes(m, 0.0025 * m.length)            # shorter gaps are chamfers and steps, not pieces of their own
    before, after = [m.aft, *(t.fore for t in tubes)], [*(t.aft for t in tubes), m.tip]
    for t, aft, fore in zip(tubes, before, after[1:]):
        if not t.exact:
            t.aft, t.fore = _smooth_joint(m, t.aft, aft, t.r), _smooth_joint(m, t.fore, fore, t.r)
    pieces: list[Piece] = []
    at = m.aft
    for t in tubes:
        if t.aft > at:
            pieces += _curved(m, at, t.aft)
        pieces.append(_tube_piece(t.aft, t.fore, t.r))
        at = t.fore
    if m.tip > at:
        pieces += _curved(m, at, m.tip)
    if pieces[-1].kind == "transition":
        pieces[-1].kind = "nose"
    return _merged_tubes(pieces, 0.002 * m.scale)


def _merged_tubes(pieces: list[Piece], tolerance: float) -> list[Piece]:
    """Neighbouring tubes of one diameter as a single piece."""
    out = pieces[:1]
    for p in pieces[1:]:
        q = out[-1]
        if p.kind == q.kind == "tube" and abs(p.r[0] - q.r[0]) < tolerance:
            longer = p if np.ptp(p.z) > np.ptp(q.z) else q
            out[-1] = _tube_piece(q.z[0], p.z[-1], longer.r[0])
        else:
            out.append(p)
    return out


class _Meridian:
    """The body outline between its ends: stations, and the exact points the mesh has on it."""

    def __init__(self, vertices: np.ndarray, o: Outline):
        self.aft, self.tip = body_span(vertices, o)
        self.length = self.tip - self.aft
        inside = o.body & (o.z > self.aft) & (o.z < self.tip)
        self.z = o.z[inside]
        self.r = _without_grooves(self.z, o.r[inside], 0.004 * self.length)
        self.scale = float(self.r.max())
        self.flat = max(0.005, 0.5 * o.rings.sagitta)   # measured radii fall this far short of the vertices at most
        self.eps = 3e-6 * float(o.z[-1] - o.z[0])       # just past the stations beside a ring
        vz, vr = vertices[:, 2], np.hypot(vertices[:, 0], vertices[:, 1])
        keep = self._on_body(vz, vr)
        order = np.argsort(vz[keep], kind="stable")
        self.vz, self.vr = vz[keep][order], vr[keep][order]
        keep = self._on_body(o.rings.z, o.rings.r)
        self.rz, self.rr = o.rings.z[keep], o.rings.r[keep]

    def _on_body(self, z: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Points on the outer surface of the body; at a step it may be that of either side."""
        off = np.minimum(np.abs(r - np.interp(z - self.eps, self.z, self.r)), np.abs(r - np.interp(z + self.eps, self.z, self.r)))
        return (off < np.maximum(self.flat * r, 1e-3 * self.scale)) & (z >= self.aft - self.eps) & (z <= self.tip + self.eps)

    def beside(self, z: float, side: int) -> float:
        """Exact body radius just aft (-1) or just fore (+1) of station ``z``."""
        near = np.abs(self.rz - z) <= self.eps
        if z >= self.tip - self.eps and not near.any():
            return 0.0                                  # a point or a rounded tip
        r = float(np.interp(z + side * self.eps, self.z, self.r))
        exact = self.rr[near & (np.abs(self.rr - r) < 0.01 * self.scale)]
        return float(exact[np.abs(exact - r).argmin()]) if len(exact) else r

    def points(self, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
        """Points of the outline strictly between two stations, exact ones when there are enough."""
        k = (self.vz > z0 + self.eps) & (self.vz < z1 - self.eps)
        if k.sum() >= 20:
            return self.vz[k], self.vr[k]
        k = (self.z > z0 + self.eps) & (self.z < z1 - self.eps)
        return self.z[k], self.r[k]

    def snap(self, z: float, reach: float) -> float:
        """Station of the nearest vertex ring within ``reach``, else ``z``."""
        k = np.abs(self.rz - z).argmin() if len(self.rz) else -1
        return float(self.rz[k]) if k >= 0 and abs(self.rz[k] - z) <= reach else z


def _without_grooves(z: np.ndarray, r: np.ndarray, width: float) -> np.ndarray:
    """Bridge the gaps between parts: dips narrower than ``width`` and deeper than 1 percent.

    Morphological closing: the least, over all windows around a station, of the largest radius
    in the window. It is enough to look at windows that start or end at a station.
    """
    slack = 1e-9 * width
    start = np.sort(np.concatenate([z, z - width]))
    largest = _over_ranges(np.maximum, r, np.searchsorted(z, start - slack), np.searchsorted(z, start + width + slack))
    closed = _over_ranges(np.minimum, largest, np.searchsorted(start, z - width - slack), np.searchsorted(start, z + slack))
    return np.where(closed - r > 0.01 * r.max(), closed, r)


def _over_ranges(op: np.ufunc, values: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """``op`` over ``values[lo[i]:hi[i]]`` for every i; no range may be empty."""
    return op.reduceat(np.append(values, values[-1]), np.column_stack([lo, hi]).ravel())[::2]


# --- tubes ----------------------------------------------------------------------------------


@dataclass
class _Tube:
    aft: float
    fore: float
    r: float
    exact: bool         # both ends are vertex rings


def _tube_piece(z0: float, z1: float, r: float) -> Piece:
    return Piece("tube", np.array([z0, z1]), np.array([r, r]))


def _tubes(m: _Meridian, short: float) -> list[_Tube]:
    """Every cylindrical stretch, tail to nose, joined where they nearly meet."""
    runs, todo = [], [(0, len(m.z))]
    while todo:
        a, b = todo.pop()
        i, j = _longest_level(m.z[a:b], m.r[a:b], 0.002 * m.scale)
        i, j = a + i, a + j
        if b > a and m.z[j] - m.z[i] >= max(0.02 * m.length, 0.25 * m.scale):
            runs.append(_exact_tube(m, float(m.z[i]), float(m.z[j]), float(np.median(m.r[i : j + 1]))))
            todo += [(a, i), (j + 1, b)]
    tubes: list[_Tube] = []
    for t in sorted(runs, key=lambda t: t.aft):
        if not tubes:
            t.aft = m.aft if t.aft - m.aft < short else t.aft
        elif t.aft - tubes[-1].fore < short:
            below = tubes[-1]
            if abs(below.r - t.r) < 0.002 * m.scale:    # one tube with a scratch
                t = _Tube(below.aft, t.fore, t.r, below.exact and t.exact)
                tubes.pop()
            else:
                t.aft = below.fore = 0.5 * (below.fore + t.aft)
        t.fore = m.tip if m.tip - t.fore < short else t.fore
        tubes.append(t)
    return tubes


def _longest_level(z: np.ndarray, r: np.ndarray, tol: float) -> tuple[int, int]:
    """First and last index of the longest stretch over which ``r`` varies by at most ``tol``."""
    best, longest = (0, 0), 0.0
    for i in range(len(r)):
        if z[-1] - z[i] <= longest:
            break
        level = np.maximum.accumulate(r[i:]) - np.minimum.accumulate(r[i:]) <= tol
        j = i + (len(level) if level.all() else int(level.argmin())) - 1
        if z[j] - z[i] > longest:
            best, longest = (i, j), float(z[j] - z[i])
    return best


def _exact_tube(m: _Meridian, z0: float, z1: float, r: float) -> _Tube:
    """Move the ends of a level stretch to the vertex rings that bound the cylinder in it.

    A level stretch also swallows the start of a smoothly joined nose, up to its tolerance. The
    rings there have ever smaller radii, while those of the cylinder share one and lie furthest
    apart.
    """
    margin, reach = 0.0025 * m.length, 0.1 * (z1 - z0)
    near = (m.rz >= z0 - margin) & (m.rz <= z1 + margin) & (np.abs(m.rr - r) < m.flat * m.scale)
    if near.any():
        order = np.argsort(m.rr[near], kind="stable")
        rz, rr = m.rz[near][order], m.rr[near][order]
        tol = max(1e-5 * r, 2e-8)
        a, b = np.searchsorted(rr, rr - tol), np.searchsorted(rr, rr + tol, side="right")
        first, last = _over_ranges(np.minimum, rz, a, b), _over_ranges(np.maximum, rz, a, b)
        k = int((last - first).argmax())
        if first[k] < z0 + reach and last[k] > z1 - reach:
            return _Tube(max(float(first[k]), m.aft), min(float(last[k]), m.tip), float(np.median(rr[a[k] : b[k]])), True)
    return _Tube(max(z0, m.aft), min(z1, m.tip), r, False)


def _smooth_joint(m: _Meridian, joint: float, far: float, r: float) -> float:
    """Better estimate of where a curve leaves a tube without a kink, when no vertex ring marks it.

    The curve is taken to be the family that fits best from some point of the tube, up to 15
    percent of its length beyond the first estimate, to its other end at ``far``.
    """
    length = abs(far - joint)
    if length < 0.02 * m.length:
        return joint
    fore = 1.0 if far > joint else -1.0
    z, q = m.points(*sorted((joint - 0.15 * fore * length, far)))
    end = m.beside(far, -int(fore))
    small, big = min(end, r), max(end, r)
    x = np.abs(z - far)

    def misfit(extra: float) -> float:
        fits = []
        for shape, k in _SMOOTH:
            xs, rs = _family(shape, k, length + extra, small, big)
            xs, rs = (xs, rs) if end <= r else ((length + extra - xs)[::-1], rs[::-1])
            fits.append(float(np.mean((np.interp(x, xs, rs) - q) ** 2)))
        return min(fits)

    best = minimize_scalar(misfit, bounds=(0.0, 0.15 * length), method="bounded", options={"xatol": 1e-4 * length})
    return joint - fore * float(best.x) if best.fun < (NAMED * m.scale) ** 2 else joint


# --- everything between the tubes -------------------------------------------------------------


def _curved(m: _Meridian, z0: float, z1: float, depth: int = 0) -> list[Piece]:
    """Pieces of a stretch that is not cylindrical, split at its corners until families fit."""
    r0, r1 = m.beside(z0, +1), m.beside(z1, -1)
    z, r = m.points(z0, z1)
    if len(z) < 3 or np.abs(np.append(r, (r0, r1)) - r0).max() < 0.002 * m.scale:
        return [_tube_piece(z0, z1, 0.5 * (r0 + r1))]
    piece = _identify(z, r, z0, z1, r0, r1, m.scale)
    corner = _corner(m, z0, z1) if depth < 5 and not piece.named else None
    if corner is None:
        return [piece]
    return _curved(m, z0, corner, depth + 1) + _curved(m, corner, z1, depth + 1)


def _corner(m: _Meridian, z0: float, z1: float) -> float | None:
    """Station of the sharpest bend or the largest step in a stretch, None when it is smooth."""
    k = (m.z > z0 + m.eps) & (m.z < z1 - m.eps)
    z, r = m.z[k], m.r[k]
    w = min(0.02 * m.length, 0.25 * (z1 - z0))
    inner = np.flatnonzero((z > z0 + w) & (z < z1 - w))
    if len(inner) < 4:
        return None
    jump = np.diff(r)[inner[:-1]]
    if np.abs(jump).max() > 0.02 * m.scale and np.diff(z)[inner[:-1]][np.abs(jump).argmax()] < 0.1 * w:
        i = inner[np.abs(jump).argmax()]
        return m.snap(0.5 * float(z[i] + z[i + 1]), m.eps)
    slope = lambda a, b: (np.interp(z[inner] + b, z, r) - np.interp(z[inner] + a, z, r)) / (b - a)  # noqa: E731
    bend = np.abs(np.arctan(slope(0.1 * w, w)) - np.arctan(slope(-w, -0.1 * w)))
    if bend.max() < np.radians(3.0):
        return None
    c = float(z[inner[bend.argmax()]])
    # The bend shows within w of the corner; straight lines through both sides meet at it.
    away = np.linspace(0.3, 1.0, 5) * w
    left, right = np.polyfit(-away, np.interp(c - away, z, r), 1), np.polyfit(away, np.interp(c + away, z, r), 1)
    meet = (left[1] - right[1]) / (right[0] - left[0]) if right[0] != left[0] else 0.0
    return m.snap(c + float(np.clip(meet, -0.3 * w, 0.3 * w)), 0.2 * w)


# --- shape families ---------------------------------------------------------------------------


def _family(shape: str, k: float, length: float, small: float, big: float, tip: float = 0.0, n: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Points of a profile family: distance from the narrow end, radius."""
    if small == 0.0:
        return nose_profile(shape, k, length, big, tip, n=n)
    return transition_profile(shape, k, length, small, big, n=n)


def _identify(z: np.ndarray, r: np.ndarray, z0: float, z1: float, r0: float, r1: float, scale: float) -> Piece:
    """The family that fits a stretch best, tail end (z0, r0), front end (z1, r1)."""
    narrow_fore = r1 <= r0
    length, small, big = z1 - z0, min(r0, r1), max(r0, r1)
    x = z1 - z if narrow_fore else z - z0                    # distance from the narrow end

    def misfit(shape: str, k: float, tip: float = 0.0) -> float:
        return float(np.sqrt(np.mean((np.interp(x, *_family(shape, k, length, small, big, tip)) - r) ** 2))) / scale

    error, shape, k, tip = _simplest(_candidates(misfit, x, r, big, blunt=small == 0.0))
    if error <= NAMED:
        xs, rs = resample(*_family(shape, k, length, small, big, tip, 2400), SEGMENT_POINTS)
        zs, rs = (z1 - xs[::-1], rs[::-1]) if narrow_fore else (z0 + xs, rs)
    else:
        zs = np.linspace(z0, z1, SEGMENT_POINTS)
        level, index = np.unique(np.round(z / (1e-7 * length)), return_inverse=True)
        mean = np.bincount(index, weights=r) / np.bincount(index)
        rs = np.interp(zs, np.r_[z0, level * 1e-7 * length, z1], np.r_[r0, mean, r1])
    zs[[0, -1]], rs[[0, -1]] = (z0, z1), (r0, r1)           # so that neighbours meet to the last digit
    return Piece("transition", zs, rs, shape, k, tip, error)


Fit = tuple[float, str, float, float]    # misfit, family, parameter, tip radius


def _candidates(misfit: Callable[..., float], x: np.ndarray, r: np.ndarray, big: float, *, blunt: bool) -> Iterator[list[Fit]]:
    """Fits from the simplest description to the most elaborate, in groups."""
    yield [(misfit(s, k), s, k, 0.0) for s, k in _COMMON]
    fits = []
    for s, lo, hi in _FREE:
        best = minimize_scalar(lambda k: misfit(s, k), bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
        fits.append((float(best.fun), s, float(best.x), 0.0))
    yield fits
    if not blunt:
        return
    # A sphere of radius t through the tip has x^2 + r^2 = 2 t x.
    front = np.argsort(x)[: max(5, len(x) // 50)]
    start = float(np.clip(np.median((x[front] ** 2 + r[front] ** 2) / (2 * np.maximum(x[front], 1e-12))), 1e-3 * big, 0.9 * big))
    fits = []
    for s in _BLUNTED:
        best = minimize_scalar(lambda t: misfit(s, 1.0, t), bounds=(0.0, min(3 * start, 0.98 * big)), method="bounded", options={"xatol": 1e-7})
        fits.append((float(best.fun), s, 1.0, float(best.x)))
    yield fits
    bounded = lambda p: misfit("ogive", float(np.clip(p[0], 0.01, 1.0)), float(np.clip(p[1], 0.0, 0.98)) * big)  # noqa: E731
    best = minimize(bounded, [0.7, fits[1][3] / big], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
    yield [(float(best.fun), "ogive", float(np.clip(best.x[0], 0.01, 1.0)), float(np.clip(best.x[1], 0.0, 0.98)) * big)]


def _simplest(groups: Iterator[list[Fit]]) -> Fit:
    """The first fit no other one beats clearly; later groups are only tried while none is good."""
    seen: list[Fit] = []
    for fits in groups:
        seen += fits
        best = min(f[0] for f in seen)
        if best < _NOISE:
            break
    return next(f for f in seen if f[0] <= max(1.5 * best, _NOISE))
