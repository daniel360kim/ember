"""How the burning surface of a propellant grain moves.

The surface recedes everywhere at the same rate along its own normal, so after burning to a
depth ``x`` the propellant left is exactly the set of points farther than ``x`` from the
initial surface (Huygens' construction). For a prismatic grain that splits into

  * the cross-section, where the distance to the port outline is known in closed form for
    every port shape, and
  * the ends, where each exposed face shortens the grain by ``x``.

A straight line to the nearest burning point never leaves the propellant, because the case is
convex and a closer point would otherwise exist, so no fast-marching solver is needed. The
only discretization is the area integral over a grid, which is exact for flat fronts and
second order for curved ones.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..spec.vehicle import Grain

#: Entries of ``Grain.params`` that each geometry needs, with their meaning. Lengths in metres.
GRAIN_PARAMETERS: dict[str, dict[str, str]] = {
    "bates": {},
    "endburner": {},
    "star": {
        "points": "number of star points",
        "point_diameter": "tip-to-tip diameter; core_diameter is the valley-to-valley diameter",
    },
    "finocyl": {
        "fins": "number of slots around the core",
        "fin_width": "slot width",
        "fin_length": "slot depth, measured outward from the core surface",
    },
    "moonburner": {"core_offset": "distance of the core axis from the grain axis"},
    "c_slot": {
        "slot_width": "slot width",
        "slot_depth": "slot depth, measured inward from the outer surface",
    },
    "rod_tube": {"rod_diameter": "diameter of the central rod; core_diameter is the bore of the tube"},
}

_RADIAL_CELLS = 200
_DEPTHS = 200

#: ``depth(x, y)``: distance from a point to the initial burning surface, negative in the port.
DepthField = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _circle(x, y, radius, cx=0.0):
    return np.hypot(x - cx, y) - radius


def _slot(x, y, start, stop, half_width):
    """Rectangle ``start <= x <= stop``, ``|y| <= half_width``."""
    dx = np.abs(x - 0.5 * (start + stop)) - 0.5 * (stop - start)
    dy = np.abs(y) - half_width
    return np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0)) + np.minimum(np.maximum(dx, dy), 0.0)


def _star_edge(x, y, tip, valley, half_angle):
    """Edge from a tip on the +x axis to the neighbouring valley at ``half_angle``."""
    ex, ey = valley * np.cos(half_angle) - tip, valley * np.sin(half_angle)
    t = np.clip(((x - tip) * ex + y * ey) / (ex * ex + ey * ey), 0.0, 1.0)
    outside = ex * y - ey * (x - tip) < 0.0
    return np.where(outside, 1.0, -1.0) * np.hypot(x - tip - t * ex, y - t * ey)


def _require(ok: bool, grain: Grain, problem: str) -> None:
    if not ok:
        raise ValueError(f"{grain.geometry} grain: {problem}")


def _parameters(grain: Grain) -> dict[str, float]:
    known = GRAIN_PARAMETERS[grain.geometry]
    wanted = ", ".join(f"{k} ({v})" for k, v in known.items()) or "none"
    missing, extra = known.keys() - grain.params.keys(), grain.params.keys() - known.keys()
    _require(not missing, grain, f"params is missing {', '.join(sorted(missing))}; it needs {wanted}")
    _require(not extra, grain, f"params has unknown entries {', '.join(sorted(extra))}; it takes {wanted}")
    _require(all(v > 0 for k, v in grain.params.items() if k != "core_offset"), grain, "every entry of params must be positive")
    return grain.params


def port_shape(grain: Grain) -> tuple[int, DepthField]:
    """Rotational symmetry and depth field of a grain's port.

    The first of the ``n`` identical sectors is centred on +x and is its own mirror image, so
    the field only has to be right for polar angles in ``[0, pi / n]``.
    """
    p = _parameters(grain)
    wall, core = 0.5 * grain.outer_diameter, 0.5 * grain.core_diameter
    kind = grain.geometry
    _require(core < wall, grain, "core_diameter must be smaller than outer_diameter")
    if kind != "c_slot":
        _require(core > 0, grain, "core_diameter must be positive; use 'endburner' for a grain without a port")
    if kind == "bates":
        return 8, lambda x, y: _circle(x, y, core)  # any symmetry holds; a narrow sector is cheap
    if kind == "rod_tube":
        rod = 0.5 * p["rod_diameter"]
        _require(rod < core, grain, "rod_diameter must be smaller than core_diameter")
        return 8, lambda x, y: np.maximum(-_circle(x, y, rod), _circle(x, y, core))
    if kind == "moonburner":
        offset = abs(p["core_offset"])
        _require(offset + core <= wall, grain, "the offset core cuts through the outer surface; reduce core_offset or core_diameter")
        return 1, lambda x, y: _circle(x, y, core, offset)
    if kind == "c_slot":
        half, depth = 0.5 * p["slot_width"], p["slot_depth"]
        _require(depth < 2 * wall and half < wall, grain, "the slot is larger than the grain")
        slot = lambda x, y: _slot(x, y, wall - depth, 2 * wall, half)  # noqa: E731
        return 1, slot if core == 0 else lambda x, y: np.minimum(slot(x, y), _circle(x, y, core))
    if kind == "finocyl":
        n, half, tip = _count(grain, "fins"), 0.5 * p["fin_width"], core + p["fin_length"]
        _require(tip <= wall, grain, "fins reach past the outer surface; reduce fin_length")
        return n, lambda x, y: np.minimum(_circle(x, y, core), _slot(x, y, 0.0, tip, half))
    n, tip = _count(grain, "points"), 0.5 * p["point_diameter"]
    _require(n >= 3, grain, "a star needs at least 3 points")
    _require(core < tip <= wall, grain, "point_diameter must lie between core_diameter and outer_diameter")
    return n, lambda x, y: _star_edge(x, y, tip, core, np.pi / n)


def _count(grain: Grain, name: str) -> int:
    value = grain.params[name]
    _require(value == int(value) and value >= 1, grain, f"{name} must be a whole number")
    return int(value)


class CrossSection:
    """Propellant cross-section after its port has burned outward to a depth ``x``."""

    def __init__(self, wall: float, symmetry: int, depth: DepthField):
        half = np.pi / symmetry
        # Square cells at the wall.
        r = np.linspace(0.0, wall, _RADIAL_CELLS + 1)
        a = np.linspace(0.0, half, int(np.ceil(half * _RADIAL_CELLS)) + 1)
        x, y = r[:, None] * np.cos(a), r[:, None] * np.sin(a)
        d = depth(x, y)

        def corners(f):
            """Values at the three corners of every triangle, (T, 3)."""
            p00, p10, p01, p11 = f[:-1, :-1], f[1:, :-1], f[:-1, 1:], f[1:, 1:]
            return np.concatenate([np.stack([p00, p10, p11], -1).reshape(-1, 3), np.stack([p00, p11, p01], -1).reshape(-1, 3)])

        tx, ty = corners(x), corners(y)
        area = 0.5 * np.abs((tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (tx[:, 2] - tx[:, 0]) * (ty[:, 1] - ty[:, 0]))
        polar = area * (tx.mean(1) ** 2 + ty.mean(1) ** 2)
        # The triangles fill a polygon; scale them to fill the circle exactly.
        weights = np.stack([area * (np.pi * wall**2 / area.sum()), polar * (0.5 * np.pi * wall**4 / polar.sum())], axis=1)

        #: depth at which the last propellant disappears, m
        self.web = float(d.max())
        depths = np.linspace(0.0, self.web, _DEPTHS + 1)
        left = _integral_beyond(corners(d), weights, depths)
        self._area = PchipInterpolator(depths, left[:, 0])
        self._perimeter = self._area.derivative()
        self._polar = PchipInterpolator(depths, left[:, 1])

    def area(self, x):
        """Propellant area, m^2."""
        return self._area(np.minimum(x, self.web))

    def perimeter(self, x):
        """Length of the burning outline, m: exactly ``-d(area)/dx``."""
        return np.where(np.less(x, self.web), -self._perimeter(np.minimum(x, self.web)), 0.0)

    def polar_moment(self, x):
        """Second moment of area about the grain axis, m^4."""
        return self._polar(np.minimum(x, self.web))


class SolidDisc:
    """Cross-section of an end burner: no port, constant while it burns."""

    web = float("inf")

    def __init__(self, wall: float):
        self.radius = wall

    def area(self, x):
        return np.full(np.shape(x), np.pi * self.radius**2)

    def perimeter(self, x):
        return np.zeros(np.shape(x))

    def polar_moment(self, x):
        return np.full(np.shape(x), 0.5 * np.pi * self.radius**4)


def _integral_beyond(depth: np.ndarray, weights: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Integral of each weight over ``depth > level``, for depth linear on every triangle.

    Args:
        depth: (T, 3) corner values.
        weights: (T, C) integral of each integrand over the whole triangle.
        levels: (L,) ascending.
    """
    depth = np.sort(depth, axis=1)
    order = np.argsort(depth[:, 0])
    (lo, mid, hi), weights = depth[order].T, weights[order]
    from_here_on = np.concatenate([np.cumsum(weights[::-1], axis=0)[::-1], np.zeros((1, weights.shape[1]))])
    first = np.searchsorted(lo, levels - (hi - lo).max())
    last = np.searchsorted(lo, levels)
    out = from_here_on[last]
    for k, level in enumerate(levels):
        cut = slice(first[k], last[k])
        a, b, c = lo[cut], mid[cut], hi[cut]
        with np.errstate(divide="ignore", invalid="ignore"):
            below_mid = 1.0 - (level - a) ** 2 / ((b - a) * (c - a))
            above_mid = (c - level) ** 2 / ((c - a) * (c - b))
        fraction = np.where(level >= c, 0.0, np.where(level < b, below_mid, above_mid))
        out[k] += fraction @ weights[cut]
    return out


class BurningGrain:
    """Volume, burning area and mass moments of one grain against burned depth ``x``.

    Exposed end faces recede with the port. With one inhibited end the forward face is taken
    to be the inhibited one. An end burner burns on its aft face only.
    """

    def __init__(self, spec: Grain):
        wall = 0.5 * spec.outer_diameter
        if spec.geometry == "endburner":
            _parameters(spec)
            _require(spec.core_diameter == 0, spec, "an end burner has no port; set core_diameter to 0 or choose another geometry")
            _require(spec.count == 1, spec, "stacked end burners shield each other; describe them as one longer grain")
            self.section, self.burning_ends = SolidDisc(wall), 1
        else:
            self.section, self.burning_ends = CrossSection(wall, *port_shape(spec)), 2 - spec.inhibited_ends
        self.initial_length = spec.length
        self.envelope_area = np.pi * wall**2
        #: depth at which the grain is gone, m
        self.burnout_depth = min(self.section.web, spec.length / self.burning_ends if self.burning_ends else np.inf)

    def length(self, x):
        return np.maximum(self.initial_length - self.burning_ends * np.asarray(x, float), 0.0)

    def volume(self, x):
        return self.section.area(x) * self.length(x)

    def burning_area(self, x):
        """m^2: exactly ``-d(volume)/dx``, so burning conserves mass."""
        area = self.section.perimeter(x) * self.length(x) + self.burning_ends * self.section.area(x)
        return np.where(np.less(x, self.burnout_depth), area, 0.0)

    def centre_shift(self, x):
        """Forward movement of the grain's centroid, m."""
        return 0.5 * (self.initial_length - self.length(x)) if self.burning_ends == 1 else np.zeros(np.shape(x))
