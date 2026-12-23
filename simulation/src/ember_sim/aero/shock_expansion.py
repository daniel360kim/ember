r"""Supersonic pressure and normal-force distribution of a slender body of revolution.

Second-order shock-expansion method (Syvertson and Dennis, *A Second-Order Shock-Expansion
Method Applicable to Bodies of Revolution Near Zero Lift*, NACA Report 1328, 1957). The
profile becomes conical elements. Behind each corner the flow turns by a Prandtl-Meyer
expansion; along an element pressure and lift relax exponentially toward the values of the
cone tangent to it. That recovery is what puts lift on the cylinder behind a nose, which
slender-body theory cannot do.

The method needs an attached shock. A blunt tip is replaced, up to the station where the
surface slope falls to what a cone can carry, by a cap with modified Newtonian pressure and
slender-body lift; the march starts behind it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .flow import GAMMA, MAX_CONE_ANGLE, area_ratio, cone_flow, detachment_angle, mach_after_turn, mach_from_pressure, pressure_ratio, stagnation_cp

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(6)

#: Surface slope handed from the blunt cap to the march, as a share of the detachment angle.
_HANDOVER = 0.8


@dataclass
class SupersonicBody:
    """Distribution at one Mach number on quadrature points ``x`` measured from the nose tip."""

    x: np.ndarray           # (Q,) m
    cp: np.ndarray          # (Q,) pressure coefficient at zero incidence
    d_drag: np.ndarray      # (Q,) m^2, weights whose sum with cp gives the drag area
    slope_area: float       # m^2, C_N_alpha S
    moment: float           # m^3, first moment of the normal force about the nose tip


def _gradient_coefficient(p, m):
    return GAMMA * p * m * m / (2.0 * (m * m - 1.0))


def solve(mach: float, x: np.ndarray, r: np.ndarray) -> SupersonicBody | None:
    """March the method along the profile ``(x, r)`` from the nose tip aft.

    Returns None when the method does not apply: a detached shock over most of the nose, or
    flow turned back to subsonic by a flare.
    """
    x, r = np.asarray(x, float), np.asarray(r, float)
    dx, dr = np.diff(x), np.diff(r)
    slope = np.arctan2(dr, dx)
    limit = min(_HANDOVER * detachment_angle(mach), MAX_CONE_ANGLE)
    start = int(np.argmax(slope <= limit))
    if slope[start] > limit or r[start] > 0.75 * r.max():
        return None
    q_inf = 0.5 * GAMMA * mach * mach
    pts, cps, drag, lift = [], [], [], []

    # Cap: modified Newtonian pressure, slender-body lift.
    if start > 0 or r[0] > 0:
        cp0 = float(stagnation_cp(mach))
        if r[0] > 0:
            pts.append([x[0]])
            cps.append([0.9 * cp0])  # mean over a flat face behind a bow shock (Hoerner p. 16-13)
            drag.append([np.pi * r[0] ** 2])
            lift.append([2.0 * np.pi * r[0] ** 2])
        for i in range(start):
            area = np.pi * (r[i + 1] ** 2 - r[i] ** 2)
            pts.append([0.5 * (x[i] + x[i + 1])])
            cps.append([cp0 * np.sin(slope[i]) ** 2])
            drag.append([area])
            lift.append([2.0 * area])

    d1 = max(slope[start], 1e-4)
    p_end, m_end, lift_c = (float(v) for v in cone_flow(mach, d1))
    total = p_end / float(pressure_ratio(m_end))
    grad, load, prev = 0.0, np.tan(d1) * lift_c, d1
    for i in range(start, len(dx)):
        if dx[i] <= 0:
            continue
        d2 = slope[i]
        # A closing element has no tangent cone; free-stream pressure and the slender-body
        # slope stand in for it (the report's footnote 8).
        p_c, _, slope_c = (float(v) for v in cone_flow(mach, min(d2, limit)))
        if i == start:
            p2, grad2, load2 = p_end, 0.0, load
        else:
            m2 = float(mach_after_turn(m_end, prev - d2))
            if m2 <= 1.02:
                return None
            p2 = total * float(pressure_ratio(m2))
            b1, b2 = _gradient_coefficient(p_end, m_end), _gradient_coefficient(p2, m2)
            o1, o2 = float(area_ratio(m_end)), float(area_ratio(m2))
            grad2 = b2 / max(r[i], 1e-9) * (o1 / o2 * np.sin(prev) - np.sin(d2)) + b2 * o1 / (b1 * o2) * grad
            lam1 = p_end * m_end**2 / np.sqrt(m_end**2 - 1.0)
            lam2 = p2 * m2**2 / np.sqrt(m2**2 - 1.0)  # 2 gamma p / sin(2 mu), up to a constant
            load2 = lam2 / lam1 * load
        gap = p_c - p2
        rate = grad2 / (gap * np.cos(d2)) if abs(gap) > 1e-9 else 0.0
        rate = max(rate, 0.0)  # recovery away from the tangent cone: fall back to constant pressure
        s = 0.5 * dx[i] * (_NODES + 1.0)
        decay = np.exp(-np.minimum(rate * s, 60.0))
        rad = r[i] + np.tan(d2) * s
        p = p_c - gap * decay
        load_s = (1.0 - decay) * np.tan(d2) * slope_c + decay * load2
        w = 0.5 * dx[i] * _WEIGHTS
        pts.append(x[i] + s)
        cps.append((p - 1.0) / q_inf)
        drag.append(2.0 * np.pi * rad * np.tan(d2) * w)
        lift.append(2.0 * np.pi * load_s * rad * w)
        fade = float(np.exp(-min(rate * dx[i], 60.0)))
        p_end = p_c - gap * fade
        m_end = float(mach_from_pressure(p_end / total))
        if m_end <= 1.02:
            return None
        grad = grad2 * fade if rate > 0 else 0.0
        load = (1.0 - fade) * np.tan(d2) * slope_c + fade * load2
        prev = d2
    xq, cp, dd, dl = (np.concatenate([np.asarray(a, float) for a in v]) for v in (pts, cps, drag, lift))
    return SupersonicBody(xq, cp, dd, float(dl.sum()), float(dl @ xq))
