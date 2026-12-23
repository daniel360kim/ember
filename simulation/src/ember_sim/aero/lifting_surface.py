r"""Linear lifting-surface theory for one flat fin of any outline, at any Mach number.

Replaces the usual pair of closed forms (Diederich below Mach 1, two-dimensional Busemann
above) by one theory that holds for every planform and stays finite through Mach 1, where the
finite span, not the Prandtl-Glauert factor, limits the lift of a low-aspect-ratio fin:

* below Mach 1 a vortex lattice on the Prandtl-Glauert stretched planform (Margason and
  Lamar, NASA TN D-6142, 1971, gives the horseshoe-vortex velocities);
* above Mach 1 the Mach-box method: potential of a source sheet on boxes whose diagonals are
  Mach lines, with the upwash off the planform found from zero pressure jump there (Evvard's
  tip-region condition, NACA Report 951, 1950). It handles subsonic and supersonic edges alike.

The root is a reflection plane, so a fin is half of the wing formed by two joined panels, the
"wing alone" of NACA Report 1307. Fins are treated as flat plates: thickness does not enter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


#: Boxes by which the Mach-box lattice stops short of the tip. Without it the lift reads high in
#: inverse proportion to the number of boxes; this value removes that against the exact
#: rectangular wing, 4/beta (1 - 1/(2 beta A)), and does not touch pointed tips.
_TIP_INSET = 0.19
#: Rows of boxes along the root to aim for at most, and columns kept beside the tip per one on it.
_MOST_ROWS, _MARGIN = 60, 4


@dataclass(frozen=True)
class PanelLoad:
    """Linear loads on one fin panel, over dynamic pressure.

    The first three belong to unit incidence (rad), ``roll`` to unit helix rate p/V (rad/m), i.e.
    an incidence equal to the distance from the body axis.
    """

    area: float          # m^2, normal force per rad
    x: float             # m, its centre aft of the root leading edge
    y: float             # m, its centre outward from the root
    roll: float          # m^4, rolling moment about the body axis per unit p/V


def chord_line(outline: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leading and trailing edge positions of a closed polygon at spanwise stations ``y``.

    A notched outline is bridged from its foremost to its rearmost edge.
    """
    p = np.asarray(outline, float)
    q = np.roll(p, -1, axis=0)
    lo, hi = np.minimum(p[:, 1], q[:, 1]), np.maximum(p[:, 1], q[:, 1])
    y = np.clip(np.asarray(y, float), p[:, 1].min() + 1e-9, p[:, 1].max() - 1e-9)[:, None]
    dy = np.where(q[:, 1] == p[:, 1], 1.0, q[:, 1] - p[:, 1])
    x = p[:, 0] + (y - p[:, 1]) / dy * (q[:, 0] - p[:, 0])
    cut = (y >= lo) & (y <= hi) & (hi > lo)
    return np.where(cut, x, np.inf).min(1), np.where(cut, x, -np.inf).max(1)


def _horseshoe(x, y, x1, y1, x2, y2):
    """Upwash per unit circulation at (x, y, 0) of a planar horseshoe vortex, times 4 pi."""
    a, b, c, d = x - x1, y - y1, x - x2, y - y2
    r1, r2 = np.hypot(a, b), np.hypot(c, d)
    f, g = x2 - x1, y2 - y1
    twice_area = a * d - c * b
    # In line with the bound segment, as happens between rows of a swept fin, it induces nothing.
    aligned = np.abs(twice_area) < 1e-9 * (f * f + g * g)
    bound = np.where(aligned, 0.0, (f * a + g * b) / r1 - (f * c + g * d) / r2) / np.where(aligned, 1.0, twice_area)
    return bound - (1.0 + a / r1) / b + (1.0 + c / r2) / d


def subsonic(outline: np.ndarray, mach: float, axis: float, chordwise: int = 5, spanwise: int = 16) -> PanelLoad:
    """Vortex-lattice loads for ``mach < 1``. ``axis`` is the body radius at the root, m.

    The lattice stops a quarter panel short of the tip, which removes most of the
    discretization error (Hough, *J. Aircraft* 10(5), 1973).
    """
    beta = np.sqrt(1.0 - mach * mach)
    span = float(np.max(outline[:, 1]))
    ys = span * np.arange(spanwise + 1) / (spanwise + 0.25)
    le, te = chord_line(outline, ys)
    ym = 0.5 * (ys[1:] + ys[:-1])
    lem, tem = 0.5 * (le[1:] + le[:-1]), 0.5 * (te[1:] + te[:-1])
    n = (np.arange(chordwise) + 0.25)[:, None] / chordwise
    x1, x2 = le[:-1] + n * (te - le)[:-1], le[1:] + n * (te - le)[1:]
    xc = lem + (n + 0.5 / chordwise) * (tem - lem)
    y1, y2, yc = (np.broadcast_to(v, x1.shape).ravel() for v in (ys[:-1], ys[1:], ym))
    x1, x2, xc = (v.ravel() / beta for v in (x1, x2, xc))
    at = (xc[:, None], yc[:, None])
    w = _horseshoe(*at, x1, y1, x2, y2) + _horseshoe(*at, x2, -y2, x1, -y1)
    # Unit speed and incidence: the lattice must cancel an upwash of 1, or of the radius in roll.
    gamma = np.linalg.solve(-w / (4.0 * np.pi), np.stack([np.ones_like(yc), axis + yc], axis=1))
    lift = 2.0 * gamma * (y2 - y1)[:, None]  # Goethert's rule: the 1/beta cancels the area ratio
    total = lift[:, 0].sum()
    return PanelLoad(float(total), float(lift[:, 0] @ (0.5 * (x1 + x2))) * beta / total,
                     float(lift[:, 0] @ yc) / total, float(lift[:, 1] @ (axis + yc)))


def _box_influence(rows: int, cols: int) -> np.ndarray:
    """Integral of 1/sqrt(s^2 - t^2) over boxes ``rows`` upstream and ``cols`` to the side.

    Unit boxes in Mach-stretched coordinates; only the part inside the fore Mach cone counts.
    """

    def primitive(s, t):
        s_ = np.maximum(s, 1e-300)
        inside = s > np.abs(t)
        root = np.sqrt(np.maximum(s * s - t * t, 0.0))
        value = s * np.arcsin(np.clip(t / s_, -1.0, 1.0)) + t * np.log(np.maximum(s + root, 1e-300) / np.maximum(np.abs(t), 1e-300))
        return np.where(inside, value, 0.5 * np.pi * np.abs(s) * np.sign(t))

    s = np.arange(rows)[:, None].astype(float)
    t = np.arange(cols)[None, :].astype(float)
    s1, s0 = s + 0.5, np.maximum(s - 0.5, 0.0)
    return primitive(s1, t + 0.5) - primitive(s1, t - 0.5) - primitive(s0, t + 0.5) + primitive(s0, t - 0.5)


def supersonic(outline: np.ndarray, mach: float, axis: float, boxes: int = 14) -> PanelLoad:
    """Mach-box loads for ``mach > 1``. ``axis`` is the body radius at the root, m."""
    beta = np.sqrt(mach * mach - 1.0)
    x0, x1, span = float(outline[:, 0].min()), float(outline[:, 0].max()), float(outline[:, 1].max())
    # Boxes across the span: at least ``boxes`` along the chord, too, but on long fins few are
    # enough and the net would grow with the cube of their number.
    slenderness = beta * span / (x1 - x0)
    n = max(int(np.ceil(boxes * slenderness)), min(boxes, int(_MOST_ROWS * slenderness)), 2)
    dy = span / (n + _TIP_INSET)
    dx = beta * dy
    rows = int(np.ceil((x1 - x0) / dx)) + 1
    cols = n + min(rows // 2, _MARGIN * n) + 1          # the upwash beside the tip dies out quickly
    x, y = x0 + (np.arange(rows) + 0.5) * dx, (np.arange(cols) + 0.5) * dy
    fin = y < span
    le, te = np.where(fin, chord_line(outline, y), [[np.inf], [-np.inf]])

    a = _box_influence(rows, 2 * cols)
    j = np.arange(cols)
    kernel = a[:, np.abs(j[:, None] - j)] + a[:, j[:, None] + j + 1]  # with the mirror image
    wash = np.stack([np.ones(cols), axis + y], axis=1)
    source, phi = np.zeros((rows, cols, 2)), np.zeros((rows, cols, 2))
    shed = np.zeros((cols, 2))      # potential at the trailing edge, carried downstream
    for i in range(rows):
        past = np.einsum("njk,nkb->jb", kernel[1 : i + 1], source[i - 1 :: -1][:i]) if i else np.zeros((cols, 2))
        on = ((x[i] >= le) & (x[i] <= te))[:, None]
        source[i] = np.where(on, wash, (shed - past) / a[0, 0])
        phi[i] = np.where(on, past + a[0, 0] * wash, shed)
        # Edges fall inside boxes: extrapolate the potential from the box centre to the edge.
        leaving = on[:, 0] & (x[i] + dx > te)
        slope = phi[i] - (phi[i - 1] if i else 0.0)
        shed = np.where(leaving[:, None], phi[i] + (np.clip(te - x[i], 0.0, dx) / dx)[:, None] * slope, shed)
    # phi/U = (dx dy / beta dy) sum(...) / pi per unit downwash; loading 4 phi_x / U on both faces.
    scale = 4.0 * dy / np.pi * dy
    le, te, y, lift = le[fin], te[fin], y[fin], shed[fin] * scale
    covered = np.clip(te - x[:, None] + 0.5 * dx, 0.0, dx) - np.clip(le - x[:, None] + 0.5 * dx, 0.0, dx)
    area = float(lift[:, 0].sum())
    moment = float(te @ lift[:, 0] - (phi[:, fin, 0] * covered).sum() * scale)
    return PanelLoad(area, moment / area, float(lift[:, 0] @ y) / area, float(lift[:, 1] @ (axis + y)))


def carry_over(outline: np.ndarray, mach: float, radius: float, body_end: float, points: int = 40) -> tuple[float, float]:
    """Lift per radian (m^2) one fin hands to the body beside it above Mach 1, and its centre (m)
    aft of the root leading edge.

    The planar model of NACA Report 1307: the body is laid flat beside the fin as a plate of zero
    incidence, one diameter wide, and carries the pressure field of the root between the Mach
    lines from its leading and trailing edges, as far aft as ``body_end``. Tip effects are left
    out by continuing the fin beyond its tip; the model is only used where the tip's Mach line
    misses the root chord. The potential of the source sheet is integrated along the chord in
    closed form.
    """
    beta = np.sqrt(mach * mach - 1.0)
    nodes, weights = np.polynomial.legendre.leggauss(points)
    nodes, weights = 0.5 * (nodes + 1.0), 0.5 * weights
    root_te = float(chord_line(outline, np.zeros(1))[1][0])
    y = 2.0 * radius * nodes                                # across the body, from the root
    end = np.minimum(body_end, root_te + beta * y)
    reach = np.maximum((end - outline[:, 0].min()) / beta - y, 0.0)[:, None]
    eta = reach * nodes                                     # along the fin, as far as it is felt at (end, y)
    le, te = (edge.reshape(eta.shape) for edge in chord_line(outline, eta.ravel()))
    b = beta * (y[:, None] + eta)

    def potential(u):
        """Integrals of 1 / sqrt(u^2 - b^2) and of that integral again, from u = b."""
        c = np.arccosh(np.maximum(u / b, 1.0))
        return c, u * c - np.sqrt(np.maximum(u * u - b * b, 0.0)) * (u > b)

    (near, near2), (far, far2) = potential(end[:, None] - le), potential(end[:, None] - te)
    phi, phi2 = (((p - q) * reach) @ weights / np.pi for p, q in ((near, far), (near2, far2)))
    scale = 4.0 * 2.0 * radius * weights                    # loading 4 phi_x on both faces
    lift = float(scale @ phi)
    return lift, float(scale @ (end * phi - phi2)) / lift if lift > 0 else 0.0
