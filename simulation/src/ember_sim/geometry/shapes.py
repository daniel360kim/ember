"""Meridian profiles of nose cones and transitions.

A profile is a pair of arrays ``(x, r)`` in metres: distance aft of the component's fore end,
ascending, and outer radius. The families follow S. Niskanen, *OpenRocket technical
documentation*, appendix A, where the equations are published; the usual original source is
G. A. Crowell, *The Descriptive Geometry of Nose Cones* (1996).
"""

from __future__ import annotations

import numpy as np

from ..spec.vehicle import BodyComponent, NoseShape

DEFAULT_PARAM: dict[NoseShape, float] = {"conical": 1.0, "ogive": 1.0, "elliptical": 1.0, "power": 0.5, "parabolic": 1.0, "haack": 0.0}

DENSE = 2400  # points of a profile that feeds an integral; polygon error of a volume is then about 1e-7


def component_profile(c: BodyComponent) -> tuple[np.ndarray, np.ndarray]:
    """Outer profile of a body component, from its fore end aft."""
    if c.type == "nose_cone":
        return nose_profile(c.shape, c.shape_param, c.length, 0.5 * c.diameter, c.tip_radius)
    if c.type == "transition":
        return transition_profile(c.shape, c.shape_param, c.length, 0.5 * c.fore_diameter, 0.5 * c.aft_diameter)
    return np.array([0.0, c.length]), np.full(2, 0.5 * c.diameter)


def nose_profile(shape: NoseShape, param: float | None, length: float, radius: float, tip_radius: float = 0.0, *,
                 n: int = DENSE) -> tuple[np.ndarray, np.ndarray]:
    """Nose cone from its tip (x = 0) to its base (x = ``length``).

    ``tip_radius`` replaces the tip by a tangent sphere. The pointed curve underneath is
    stretched so that the finished part still measures ``length``. A profile that is already
    blunter than the sphere is left alone.
    """
    k = DEFAULT_PARAM[shape] if param is None else param
    if tip_radius >= radius:
        raise ValueError(f"nose tip radius {tip_radius * 1e3:g} mm must be smaller than the base radius {radius * 1e3:g} mm")
    pointed, contact, centre = _tangent_sphere(shape, k, length, radius, tip_radius)
    if contact == 0.0:
        x = length * _clustered(n)
        return x, _curve(shape, k, x, length, radius)[0]
    x = contact + (pointed - contact) * _clustered(n - n // 4 + 1)
    r = _curve(shape, k, x, pointed, radius)[0]
    angle = np.linspace(0.0, np.arctan2(r[0], centre - contact), n // 4)
    x = np.concatenate([tip_radius * (1.0 - np.cos(angle)), x[1:] - (centre - tip_radius)])
    x[-1] = length
    return x, np.concatenate([tip_radius * np.sin(angle), r[1:]])


def transition_profile(shape: NoseShape, param: float | None, length: float, r_fore: float, r_aft: float, *,
                       n: int = DENSE) -> tuple[np.ndarray, np.ndarray]:
    """Flare or boat-tail.

    An ogive or parabolic transition is the nose curve standing on the smaller radius; with the
    default parameter it leaves the wider tube without a kink. The other families would start
    with a blunt face that way, so they are cut from a whole nose cone with the larger end as
    its base, at the point where its radius equals the smaller end. OpenRocket draws them the
    same unless a shape is set to be "not clipped".
    """
    k = DEFAULT_PARAM[shape] if param is None else param
    small, big = sorted((r_fore, r_aft))
    if big - small < 1e-9 * big:
        return np.array([0.0, length]), np.array([r_fore, r_aft])
    x = length * _clustered(n)
    if shape in ("conical", "ogive", "parabolic"):
        r = small + _curve(shape, k, x, length, big - small)[0]
    else:
        from scipy.optimize import brentq    # takes a quarter of a second to load

        # A fraction f of the whole nose is cut away, so the whole nose is length / (1 - f) long.
        missing = lambda f: float(_curve(shape, k, f * length / (1 - f), length / (1 - f), big)[0]) - small  # noqa: E731
        whole = length / (1 - brentq(missing, 0.0, 1.0 - 1e-12, xtol=1e-15))
        r = _curve(shape, k, whole - length + x, whole, big)[0]
    r[0], r[-1] = small, big
    return (x, r) if r_fore < r_aft else ((length - x)[::-1], r[::-1])


def resample(x: np.ndarray, r: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` points on a dense profile, closer together where it bends.

    The error of a chord goes as curvature times length squared, so half of the points are
    placed in proportion to the square root of curvature and half evenly along the arc.
    """
    dx, dr = np.diff(x), np.diff(r)
    ds = np.hypot(dx, dr)
    turn = np.abs(np.diff(np.arctan2(dr, dx)))
    weight = ds / ds.sum()
    if turn.sum() > 1e-6:
        bend = np.sqrt(np.append(turn, 0.0) * ds) + np.sqrt(np.append(0.0, turn) * ds)
        weight = 0.5 * (weight + bend / bend.sum())
    along = np.append(0.0, np.cumsum(weight))
    want = np.linspace(0.0, along[-1], n)
    return np.interp(want, along, x), np.interp(want, along, r)


def _clustered(n: int) -> np.ndarray:
    """``n`` fractions from 0 to 1, spaced quadratically at 0 where blunt tips are steep."""
    f = 1.0 - np.cos(np.linspace(0.0, 0.5 * np.pi, n))
    f[-1] = 1.0
    return f


def _curve(shape: NoseShape, k: float, x, length: float, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Radius ``r`` and subnormal ``r dr/dx`` of a pointed nose at distance ``x`` from its tip."""
    x = np.asarray(x, float)
    s = np.clip(x / length, 0.0, 1.0)
    steep = radius**2 / length
    if shape == "conical" or (shape == "ogive" and k < 1e-6):
        return radius * s, steep * s
    if shape == "ogive":
        # The front fraction k of a tangent ogive L / k long: an arc through the tip and the base
        # edge with its centre L / k aft of the tip and ``drop`` below the axis. A nose too
        # stubby for drop >= 0 would curl back at the tip, so the limiting shape (a hemisphere
        # for k = 1) is squashed instead.
        squash = min(1.0, length / radius * np.sqrt(2.0 / k - 1.0))
        x, length = x / squash, length / squash
        drop = max((length**2 * (2.0 / k - 1.0) - radius**2) / (2.0 * radius), 0.0)
        ahead = length / k - x
        p = x * (length / k + ahead)
        root = np.sqrt(drop**2 + p)
        if drop == 0.0:
            return root, ahead / squash
        r = p / (root + drop)
        return r, r * ahead / root / squash
    if shape == "elliptical":
        return radius * np.sqrt(s * (2.0 - s)), steep * (1.0 - s)
    if shape == "power":
        k = max(k, 1e-6)  # the limit k = 0 is a flat-faced cylinder
        with np.errstate(divide="ignore"):
            return radius * s**k, k * steep * s ** (2.0 * k - 1.0)
    if shape == "parabolic":
        return radius * s * (2.0 - k * s) / (2.0 - k), steep * s * (2.0 - k * s) * (2.0 - 2.0 * k * s) / (2.0 - k) ** 2
    if shape == "haack":
        th = 2.0 * np.arcsin(np.sqrt(s))
        area = th - 0.5 * np.sin(2.0 * th) + k * np.sin(th) ** 3
        return radius * np.sqrt(np.maximum(area, 0.0) / np.pi), steep / np.pi * np.sin(th) * (2.0 + 3.0 * k * np.cos(th))
    raise ValueError(f"unknown profile family {shape!r}")


def _tangent_sphere(shape: NoseShape, k: float, length: float, radius: float, tip_radius: float) -> tuple[float, float, float]:
    """Length of the pointed curve, contact station and centre of a tangent tip sphere.

    The normal at x meets the axis at ``c = x + r r'`` after a distance ``hypot(r, r r')``. A
    sphere centred at c touches the curve when its radius is that distance, and moves the tip
    from 0 to ``c - tip_radius``. A contact station of 0 means that no sphere is needed.
    """
    from scipy.optimize import brentq    # as above

    def touch(pointed: float) -> tuple[float, float]:
        gap = lambda x: float(np.hypot(*_curve(shape, k, x, pointed, radius))) - tip_radius  # noqa: E731
        if gap(0.0) >= 0.0:
            return 0.0, tip_radius
        x = brentq(gap, 0.0, pointed, xtol=1e-15)
        return x, x + float(_curve(shape, k, x, pointed, radius)[1])

    shortfall = lambda pointed: length + touch(pointed)[1] - tip_radius - pointed  # noqa: E731
    if shortfall(length) <= 0.0:
        return length, 0.0, tip_radius
    upper = 2.0 * length
    while shortfall(upper) > 0.0:
        upper *= 2.0
    pointed = brentq(shortfall, length, upper, xtol=1e-15)
    return pointed, *touch(pointed)
