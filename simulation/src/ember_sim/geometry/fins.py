"""Fin outlines, section shapes and the mass properties that follow from them.

A fin is described in its own plane by ``x``, aft of the root leading edge, and ``y``, outward
from the body radius at that edge. Its outline starts at the root leading edge (0, 0), runs out
along the leading edge and back along the trailing edge, and closes along y = 0. On a tube that
line is the body surface; on a cone the fin goes on below it, or ends above it, and
:func:`planform` adds the difference. Meshes and mass integrals share the same planform, cut
into trapezoids by :func:`bands`, and the same :func:`half_thickness`.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..spec.materials import FINISHES
from ..spec.vehicle import FinSet
from .massprops import rotated
from .model import FinGeometry, MassItem, combine_mass

ELLIPSE_POINTS = 65  # polygon area is 0.04 percent below the ellipse

Surface = Callable[[np.ndarray], np.ndarray]  # body radius at given stations, 0 beyond the body


# --- outline ------------------------------------------------------------------------------


def root_chord(fin: FinSet) -> float:
    """Axial length of the root."""
    return float(_freeform_points(fin)[-1, 0]) if fin.shape == "freeform" else fin.root_chord


def fin_geometry(fin: FinSet, name: str, z_aft: float, surface: Surface, ends: tuple[float, float] = (-np.inf, np.inf)) -> FinGeometry:
    """The fin set with its root trailing edge at station ``z_aft``.

    A root that begins ahead of the body, or misses it, is as far out as the nearer of its ``ends``.
    """
    chord = root_chord(fin)
    fore, aft = _under_root(surface, z_aft + chord, chord, np.array([0.0, chord])).tolist()
    fore = fore or float(surface(np.clip(z_aft + chord, *ends)))
    outline = fin_outline(fin, drop=fore - aft if aft > 0.0 else 0.0)
    span = float(outline[:, 1].max())
    tip = outline[outline[:, 1] > span * (1.0 - 1e-9), 0]
    return FinGeometry(
        name=name, count=fin.count, z_root_le=z_aft + chord, root_chord=chord, tip_chord=float(np.ptp(tip)), span=span,
        sweep=float(tip.min()), outline=outline, thickness=fin.thickness, section=fin.section, body_radius=fore,
        cant=float(np.radians(fin.cant_deg)), rotation=float(np.radians(fin.rotation_deg)), roughness=FINISHES[fin.finish], control=fin.control,
    )


def fin_outline(fin: FinSet, drop: float = 0.0) -> np.ndarray:
    """Outline polygon (M, 2) in metres.

    ``drop`` is how much smaller the body radius is at the root trailing edge than at the
    leading edge. A straight or freeform trailing edge runs to the body there.
    """
    if fin.shape == "elliptical":
        t = np.linspace(0.0, np.pi, ELLIPSE_POINTS)
        return np.stack([0.5 * fin.root_chord * (1.0 - np.cos(t)), fin.span * np.sin(t) * (t < np.pi)], axis=1)
    if fin.shape == "trapezoidal":
        tip = (fin.sweep, fin.span), (fin.sweep + fin.tip_chord, fin.span)
        p = np.array([(0.0, 0.0), *tip[: 2 if fin.tip_chord > 0.0 else 1], (fin.root_chord, 0.0)])
    else:
        p = _freeform_points(fin)
    p[-1, 1] = -drop
    if p[-1, 1] > 0.0:
        p = np.vstack([p, [p[-1, 0], 0.0]])
    out = []
    for (x0, y0), (x1, y1) in zip(p, np.roll(p, -1, axis=0)):
        if y0 >= 0.0:
            out.append((x0, y0))
        if y0 * y1 < 0.0:
            out.append((x0 + (x1 - x0) * y0 / (y0 - y1), 0.0))
    return np.array(out)


def _freeform_points(fin: FinSet) -> np.ndarray:
    """The user's points from the root leading edge, put at the origin, to the root trailing edge."""
    p = np.array(fin.points, float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    if p[0, 0] > p[-1, 0]:
        p = p[::-1]
    p = p - p[0]
    if len(p) < 3 or p[-1, 0] <= 0.0 or p[:, 1].max() <= 0.0:
        raise ValueError(f"freeform fin {fin.name!r}: list the outline from the root leading edge (0, 0) outward and back to the body aft of it")
    if _crosses_itself(p):
        raise ValueError(f"freeform fin {fin.name!r}: the outline crosses itself; put the points in order around the fin")
    return p


def _crosses_itself(p: np.ndarray) -> bool:
    """Whether two edges of an outline properly intersect. The root is none of them: it follows the body, not a straight line."""
    a, b = p[:-1], p[1:]
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]  # noqa: E731
    side = lambda q: np.sign(cross((b - a)[:, None], q[None] - a[:, None]))  # noqa: E731  (edge, point)
    apart = side(a) * side(b) < 0
    return bool((apart & apart.T).any())


# --- planform on the body -----------------------------------------------------------------


def planform(fin: FinGeometry, surface: Surface) -> np.ndarray:
    """Outline closed along the line where the fin meets the body."""
    x = np.linspace(fin.root_chord, 0.0, 33)
    y = _body_line(fin, surface, x)
    if np.abs(y).max() < 1e-9:
        return fin.outline
    return np.vstack([fin.outline, np.stack([x, y], axis=1)[:-1]])


def buried_planform(fin: FinGeometry, surface: Surface) -> np.ndarray:
    """Outline that runs on to half the body radius, to overlap a faceted body whatever the cant."""
    x = np.linspace(0.0, fin.root_chord, 65)
    r = _under_root(surface, fin.z_root_le, fin.root_chord, x)
    if not (r > 0.0).any():
        return fin.outline
    fore, aft = x[r > 0.0][[0, -1]]
    depth = fin.body_radius - 0.5 * r[r > 0.0].min()
    end = min(float(_body_line(fin, surface, aft)), 0.0)
    return np.vstack([fin.outline, [(aft, end), (aft, -depth), (fore, -depth), (fore, 0.0)]])


def _body_line(fin: FinGeometry, surface: Surface, x) -> np.ndarray:
    """Height y of the body surface at ``x`` along the root; 0 where there is no body.

    The ends of a canted root stand off to the side, where the body curves away.
    """
    r = _under_root(surface, fin.z_root_le, fin.root_chord, x)
    aside = (x - 0.5 * fin.root_chord) * np.sin(fin.cant)
    return np.where(r > 0.0, np.sqrt(np.maximum(r**2 - aside**2, 0.0)) - fin.body_radius, 0.0)


def _under_root(surface: Surface, z_root_le: float, chord: float, x) -> np.ndarray:
    """Body radius at ``x`` along the root. Its ends are looked up just inside, in case the diameter steps there."""
    return surface(z_root_le - np.clip(x, 1e-9 * chord, (1.0 - 1e-9) * chord))


def bands(polygon: np.ndarray) -> np.ndarray:
    """Cut an outline, which runs up the leading and down the trailing edge, at the height of every corner into trapezoids.

    Returns (K, 6) rows ``y0, y1, le0, te0, le1, te1``: leading and trailing edge at the lower
    and the upper side. A fin with a notch has several trapezoids side by side at one height.
    There are none where the edges have changed places, because the fin is under the surface of
    the body, or where the outline doubles back on itself.
    """
    levels = np.unique(polygon[:, 1])
    levels = levels[np.append(True, np.diff(levels) > 1e-9 * np.ptp(levels))]
    a, b = polygon, np.roll(polygon, -1, axis=0)
    down = a[:, 1] > b[:, 1]
    lo, hi = np.where(down[:, None], b, a), np.where(down[:, None], a, b)
    rows = []
    for y0, y1 in zip(levels, levels[1:]):
        across = (lo[:, 1] < 0.5 * (y0 + y1)) & (hi[:, 1] > 0.5 * (y0 + y1))
        x = np.array([_edges_at(y, lo[across], hi[across]) for y in (y0, y1)])
        order = np.argsort(x.sum(axis=0))
        x, falls = x[:, order], down[across][order]
        rows += [(y0, y1, *x[0, i : i + 2], *x[1, i : i + 2]) for i in range(0, len(order), 2)
                 if falls[i + 1] and not falls[i] and np.ptp(x[:, i : i + 2], axis=1).max() > 1e-12]
    return np.array(rows)


def whole_chords(fin: FinGeometry, strips: np.ndarray) -> np.ndarray:
    """Edges of the fin itself where ``strips``, rows from ``bands``, are: (K, 4) rows ``le0, te0, le1, te1``.

    The surface of the body cuts some strips short, but leaves the section that they are part of as it is.
    """
    y0, y1, le0, te0, le1, te1 = bands(fin.outline).T
    edges = lambda y: (a + (b - a) * (y[:, None] - y0) / (y1 - y0) for a, b in ((le0, le1), (te0, te1)))  # noqa: E731
    y, x = strips[:, :2].mean(axis=1), strips[:, 2:].mean(axis=1)[:, None]
    le, te = edges(y)
    away = np.maximum(np.maximum(y0 - y[:, None], y[:, None] - y1), 0.0) + np.maximum(np.maximum(le - x, x - te), 0.0)
    nearest = np.arange(len(strips)), away.argmin(axis=1)
    return np.stack([edge[nearest] for y in strips[:, :2].T for edge in edges(y)], axis=1)


def _edges_at(y: float, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """x at height ``y`` on the edges from ``lo`` to ``hi``, (E, 2) each."""
    return lo[:, 0] + (hi[:, 0] - lo[:, 0]) * np.clip((y - lo[:, 1]) / (hi[:, 1] - lo[:, 1]), 0.0, 1.0)


# --- section ------------------------------------------------------------------------------


def half_thickness(fin: FinGeometry, x: np.ndarray, y: np.ndarray, le: np.ndarray, te: np.ndarray) -> np.ndarray:
    """Half thickness at (x, y) of a section from ``le`` to ``te``. Below y = 0 the root section goes on.

    square: a flat plate. rounded: a plate with semicircular leading and trailing edges.
    double_wedge: a diamond. airfoil: NACA four-digit thickness form with the trailing edge
    closed (last coefficient -0.1036). All but the plate become no thicker than their chord, so
    that pointed tips close.
    """
    if fin.section == "square":
        return np.full(np.shape(x), 0.5 * fin.thickness)
    behind = x - np.where(y < 0.0, 0.0, le)
    chord = np.broadcast_to(np.where(y < 0.0, max(fin.root_chord, fin.outline[-1, 0]), te - le), np.shape(x))
    half = 0.5 * np.minimum(fin.thickness, chord)
    u = np.clip(np.divide(behind, chord, out=np.zeros(np.shape(x)), where=chord > 0.0), 0.0, 1.0)
    if fin.section == "double_wedge":
        return half * (1.0 - np.abs(2.0 * u - 1.0))
    if fin.section == "airfoil":
        return half * 10.0 * (0.2969 * np.sqrt(u) + u * (-0.1260 + u * (-0.3516 + u * (0.2843 - 0.1036 * u))))
    if fin.section == "rounded":
        inset = np.maximum(half - np.minimum(u, 1.0 - u) * chord, 0.0)
        return np.sqrt(np.maximum(half**2 - inset**2, 0.0))
    raise ValueError(f"unknown fin section {fin.section!r}")


# --- in the body frame --------------------------------------------------------------------


def fin_poses(fin: FinGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Rotation of every fin (count, 3, 3) and the point on the axis they turn about.

    They apply to a fin drawn at roll angle zero: span along +x, chord along -z, thickness along
    y. Cant turns the leading edge toward increasing roll angle about the root mid-chord, so the
    airstream pushes the fin the same way and spins the rocket about +z.
    """
    c, s = np.cos(fin.cant), np.sin(fin.cant)
    cant = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
    roll = fin.rotation + 2.0 * np.pi * np.arange(fin.count) / fin.count
    turn = np.zeros((fin.count, 3, 3))
    turn[:, 0, 0] = turn[:, 1, 1] = np.cos(roll)
    turn[:, 1, 0], turn[:, 0, 1], turn[:, 2, 2] = np.sin(roll), -np.sin(roll), 1.0
    return turn @ cant, np.array([0.0, 0.0, fin.z_root_le - 0.5 * fin.root_chord])


def fin_set_mass(fin: FinGeometry, density: float, surface: Surface) -> MassItem:
    """All fins of a set, down to the body surface, from their planform, section and position.

    Gauss quadrature over each trapezoid. Along the chord there are two panels, because a double
    wedge has its crest in the middle, with a cosine spacing that absorbs the square-root
    leading edge of an airfoil. Across, two points would do if pointed tips did not thin out.
    """
    t, w = np.polynomial.legendre.leggauss(24)
    t = 0.25 * np.pi * np.concatenate([1.0 + t, 3.0 + t])
    u, du = 0.5 * (1.0 - np.cos(t)), 0.125 * np.pi * np.tile(w, 2) * np.sin(t)
    v, dv = np.polynomial.legendre.leggauss(8)
    v, dv = 0.5 * (1.0 + v)[:, None, None], 0.5 * dv[:, None, None]

    strips = bands(planform(fin, surface))
    if not len(strips):
        raise ValueError(f"{fin.name!r}: these fins are entirely under the surface of the body; give them more span or less sweep")
    y0, y1, le0, te0, le1, te1 = strips.T[..., None]
    y, le, te = y0 + (y1 - y0) * v, le0 + (le1 - le0) * v, te0 + (te1 - te0) * v
    x = le + (te - le) * u
    y = np.broadcast_to(y, x.shape)
    fore0, aft0, fore1, aft1 = whole_chords(fin, strips).T[..., None]
    h = half_thickness(fin, x, y, fore0 + (fore1 - fore0) * v, aft0 + (aft1 - aft0) * v)
    part = (2.0 * h * (te - le) * du * (y1 - y0) * dv).ravel()

    p = np.stack([fin.body_radius + y, np.zeros_like(x), fin.z_root_le - x], axis=-1).reshape(-1, 3)
    volume = part.sum()
    cg = part @ p / volume
    second = (p - cg).T * part @ (p - cg)
    second[1, 1] += (part * h.ravel() ** 2).sum() / 3.0
    one = MassItem(fin.name, density * volume, cg, density * (np.trace(second) * np.eye(3) - second))
    turns, pivot = fin_poses(fin)
    return combine_mass([rotated(one, turn, pivot) for turn in turns], fin.name)
