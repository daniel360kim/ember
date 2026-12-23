"""Exact compressible-flow relations used to build the aerodynamic tables (numpy, gamma = 1.4).

Everything here is textbook gas dynamics (NACA Report 1135, *Equations, Tables, and Charts
for Compressible Flow*, 1953) evaluated directly rather than through curve fits.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..core.constants import GAMMA_AIR as GAMMA

_G1 = 0.5 * (GAMMA - 1.0)
_G2 = 0.5 * (GAMMA + 1.0)
_PM = np.sqrt(_G2 / _G1)

#: Steepest cone tabulated by :func:`cone_flow`, rad. Steeper surfaces are treated as blunt.
MAX_CONE_ANGLE = np.radians(35.0)


def smoothstep(x, lo: float, hi: float) -> np.ndarray:
    """0 below ``lo``, 1 above ``hi``, a cubic with flat ends between. Fairs one regime into the next."""
    t = np.clip((np.asarray(x, float) - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def stagnation_cp(mach) -> np.ndarray:
    """Pressure coefficient where the flow is brought to rest.

    Isentropic below Mach 1, behind a normal shock above it (Rayleigh pitot formula,
    NACA 1135 eqs. 44 and 100). Tends to 1 at rest and to 1.84 at high Mach number.
    """
    m = np.maximum(np.asarray(mach, float), 1e-2)
    m2 = m * m
    ratio = (1.0 + _G1 * m2) ** (GAMMA / (GAMMA - 1.0))
    sup = np.maximum(m2, 1.0)
    pitot = (_G2 * sup) ** (GAMMA / (GAMMA - 1.0)) * (_G2 / (GAMMA * sup - _G1)) ** (1.0 / (GAMMA - 1.0))
    return (np.where(m2 > 1.0, pitot, ratio) - 1.0) / (0.5 * GAMMA * m2)


def pressure_ratio(mach) -> np.ndarray:
    """Static over total pressure in isentropic flow (NACA 1135 eq. 44)."""
    return (1.0 + _G1 * np.asarray(mach, float) ** 2) ** (-GAMMA / (GAMMA - 1.0))


def mach_from_pressure(ratio) -> np.ndarray:
    """Inverse of :func:`pressure_ratio`."""
    r = np.clip(np.asarray(ratio, float), 1e-12, 1.0)
    return np.sqrt((r ** (-(GAMMA - 1.0) / GAMMA) - 1.0) / _G1)


def area_ratio(mach) -> np.ndarray:
    """Stream-tube area over its area at Mach 1 (NACA 1135 eq. 80)."""
    m = np.asarray(mach, float)
    return ((1.0 + _G1 * m * m) / _G2) ** (_G2 / (2.0 * _G1)) / m


def prandtl_meyer(mach) -> np.ndarray:
    """Prandtl-Meyer angle, rad (NACA 1135 eq. 171c); zero at and below Mach 1."""
    b = np.sqrt(np.maximum(np.asarray(mach, float) ** 2 - 1.0, 0.0))
    return _PM * np.arctan(b / _PM) - np.arctan(b)


@lru_cache(maxsize=1)
def _pm_table() -> tuple[np.ndarray, np.ndarray]:
    m = 1.0 + np.linspace(0.0, 5.0, 6001) ** 2
    return prandtl_meyer(m), m


def mach_after_turn(mach, turn) -> np.ndarray:
    """Mach number after an isentropic turn, positive for expansion, rad.

    Compression that would go subsonic is held at Mach 1.
    """
    nu, m = _pm_table()
    return np.interp(prandtl_meyer(mach) + np.asarray(turn, float), nu, m)


#: Power that crowds integration steps toward the shock.
_CLUSTER = 5


def _cone_rates(theta, y, entropy):
    """Rates of the axisymmetric cone flow and of its first-order change with incidence.

    ``y = (u, v, u1, v1, W)`` in units of the maximum speed: radial and polar velocity, their
    perturbations (times alpha cos phi), and ``W = u1 + w1 sin(theta)`` with w1 the azimuthal
    one. The last three have a trailing axis of two basis solutions. ``entropy`` is the
    perturbation of p / rho^gamma, uniform behind the shock (Stone, *J. Math. Phys.* 27, 1948;
    rederived here from the Euler equations in conical coordinates).
    """
    u, v, u1, v1, w = y
    a2 = _G1 * (1.0 - u * u - v * v)
    cot, sin = 1.0 / np.tan(theta), np.sin(theta)
    dv = (v * v * u - a2 * (2.0 * u + v * cot)) / (a2 - v * v)
    accel = v * (u + dv)                       # -(1/rho) dp/dtheta
    da2 = -2.0 * _G1 * accel
    u_, v_, dv_, a2_ = (q[..., None] for q in (u, v, dv, a2))
    work = (u_ * u1 + v_ * v1) / a2_
    source = (v_ * (v_ * u1 + u_ * v1 + dv_ * v1) - v_ * work * da2[..., None] + accel[..., None] * v1) / a2_
    dv1 = (source - 2.0 * u1 - v1 * cot[..., None] - (w - u1) / sin[..., None] ** 2) / (1.0 - v_ * v_ / a2_)
    dw = -(entropy / (GAMMA * (GAMMA - 1.0)) * a2_ + u_ * w) / v_
    return v, dv, v1, dv1, dw


def _integrate_cones(mach: float, shock: np.ndarray, steps: int = 60):
    """March from the shock toward the axis until the flow is tangent to a cone.

    Returns cone half-angle, surface over free-stream pressure, surface Mach number and
    normal-force slope on the base area, for each shock half-angle (rad).
    """
    sin_s, cos_s = np.sin(shock), np.cos(shock)
    mn2 = (mach * sin_s) ** 2
    p_s = 1.0 + 2.0 * GAMMA / (GAMMA + 1.0) * (mn2 - 1.0)
    speed = 1.0 / np.sqrt(1.0 + 1.0 / (_G1 * mach * mach))
    squeeze = (GAMMA - 1.0) / (GAMMA + 1.0) + 2.0 / ((GAMMA + 1.0) * mn2)  # normal velocity ratio
    u, v = speed * cos_s, -speed * sin_s * squeeze
    # Shock conditions perturbed by incidence (first column) and by the unknown tilt of the
    # shock cone relative to the body axis (second column).
    a2 = _G1 * (1.0 - u * u - v * v)
    dv = (v * v * u - a2 * (2.0 * u + v / np.tan(shock))) / (a2 - v * v)
    dp = -GAMMA * p_s / a2 * v * (u + dv)
    k_v = (GAMMA - 1.0) / (GAMMA + 1.0) - 2.0 / ((GAMMA + 1.0) * mn2)
    jump = 4.0 * GAMMA / (GAMMA + 1.0) * mach**2 * sin_s * cos_s
    u1 = np.stack([speed * sin_s, -speed * sin_s - v], axis=-1)
    v1 = np.stack([k_v * speed * cos_s, -k_v * speed * cos_s - dv], axis=-1)
    w1 = np.stack([np.full_like(u, -speed), (speed * sin_s + v) / sin_s], axis=-1)
    p1 = np.stack([-jump, jump - dp], axis=-1)
    entropy = -(GAMMA - 1.0) * (p1 / p_s[:, None] + GAMMA * (u[:, None] * u1 + v[:, None] * v1) / a2[:, None])
    y = (u, v, u1, v1, u1 + w1 * sin_s[:, None])

    # The surface is where v reaches zero. Stepping in log(-v) lands on it without a search:
    # theta(v) is smooth there. The last sliver is closed with the known slope dv/dtheta = -2u.
    # Steps start small because behind a weak shock the equation is nearly singular.
    angle = shock.copy()
    knots = np.log(1e-5) * np.linspace(0.0, 1.0, steps + 1) ** _CLUSTER

    def rates(theta, state):
        r = _cone_rates(theta, state, entropy)
        dt = state[1] / r[1]                   # d(theta) / d(log -v)
        return dt, tuple(q * (dt if q.ndim == 1 else dt[:, None]) for q in r)

    def shifted(k, f):
        return angle + f * k[0], tuple(q + f * d for q, d in zip(y, k[1]))

    for h in np.diff(knots):
        k1 = rates(angle, y)
        k2 = rates(*shifted(k1, h / 2))
        k3 = rates(*shifted(k2, h / 2))
        k4 = rates(*shifted(k3, h))
        angle = angle + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y = tuple(q + h / 6 * (a + 2 * b + 2 * c + d) for q, a, b, c, d in zip(y, k1[1], k2[1], k3[1], k4[1]))
    u, v, u1, v1, _ = y
    angle = angle + v / (2.0 * u)
    a2 = _G1 * (1.0 - u * u)
    tilt = -v1[:, 0] / v1[:, 1]                # tangency of the perturbed flow at the surface
    combine = lambda q: q[:, 0] + tilt * q[:, 1]  # noqa: E731
    p_c = p_s * (a2 / (_G1 * (1.0 - (speed * cos_s) ** 2 - (speed * sin_s * squeeze) ** 2))) ** (GAMMA / (GAMMA - 1.0))
    p1_c = p_c * (-GAMMA * u * combine(u1) / a2 - combine(entropy) / (GAMMA - 1.0))
    slope = -p1_c / (np.tan(angle) * GAMMA * mach**2)
    return angle, p_c, u / np.sqrt(a2), slope


@lru_cache(maxsize=256)
def _cone_table(mach: float, points: int = 60):
    """Attached-shock cones at one Mach number: half-angle, pressure ratio, Mach, lift slope."""
    mu = np.arcsin(1.0 / mach)
    shock = mu + (np.radians(68.0) - mu) * np.linspace(0.05, 1.0, points) ** 4  # slender cones hug the Mach angle
    angle, p, m, slope = _integrate_cones(mach, shock)
    top = int(np.argmax(angle)) + 1            # beyond the maximum angle lies the strong-shock branch
    first = np.array([0.0]), np.array([1.0]), np.array([mach]), np.array([2.0])
    return tuple(np.concatenate([z, a[:top]]) for z, a in zip(first, (angle, p, m, slope)))


def cone_flow(mach: float, angle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cone with half-angle ``angle`` (rad) near zero incidence.

    Returns surface pressure over free-stream pressure, surface Mach number, and the
    normal-force slope per radian on the base area, from the Taylor-Maccoll equation and its
    first-order perturbation. NaN where the shock is detached; the free stream for angles
    of zero or less.
    """
    a, p, m, s = _cone_table(round(float(mach), 6))
    d = np.maximum(np.asarray(angle, float), 0.0)
    out = d > min(a[-1], MAX_CONE_ANGLE)
    # Pressure rise grows like angle^2 near zero, so interpolate its square root.
    rise = np.interp(d, a, np.sqrt(p - 1.0)) ** 2
    return tuple(np.where(out, np.nan, q) for q in (1.0 + rise, np.interp(d, a, m), np.interp(d, a, s)))


def detachment_angle(mach: float) -> float:
    """Largest cone half-angle with an attached shock at this Mach number, rad."""
    return float(min(_cone_table(round(float(mach), 6))[0][-1], MAX_CONE_ANGLE))


def standard_air(altitude) -> dict[str, np.ndarray]:
    """US Standard Atmosphere 1976 below 47 km, for comparisons at a given altitude.

    Returns density kg/m^3, pressure Pa, temperature K, sound_speed m/s and viscosity Pa s
    (Sutherland's law, the standard's eq. 51).
    """
    base = np.array([0.0, 11e3, 20e3, 32e3, 47e3])
    lapse = np.array([-6.5e-3, 0.0, 1.0e-3, 2.8e-3])
    g_r = 9.80665 / 287.05287
    h = np.asarray(altitude, float)
    h = 6356766.0 * h / (6356766.0 + h)
    t_b, p_b = [288.15], [101325.0]
    for i, k in enumerate(lapse):
        dh = base[i + 1] - base[i]
        t = t_b[-1] + k * dh
        p_b.append(p_b[-1] * (np.exp(-g_r * dh / t_b[-1]) if k == 0 else (t / t_b[-1]) ** (-g_r / k)))
        t_b.append(t)
    i = np.clip(np.searchsorted(base, h, side="right") - 1, 0, len(lapse) - 1)
    k, dh, tb, pb = lapse[i], h - base[i], np.asarray(t_b)[i], np.asarray(p_b)[i]
    t = tb + k * dh
    safe = np.where(k == 0, 1.0, k)
    p = pb * np.where(k == 0, np.exp(-g_r * dh / tb), (t / tb) ** (-g_r / safe))
    return {
        "density": p / (287.05287 * t),
        "pressure": p,
        "temperature": t,
        "sound_speed": np.sqrt(GAMMA * 287.05287 * t),
        "viscosity": 1.458e-6 * t**1.5 / (t + 110.4),
    }
