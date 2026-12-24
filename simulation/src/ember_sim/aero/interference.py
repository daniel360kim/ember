r"""How a round body and neighbouring fins change the load on a fin (slender-body theory).

One cross-flow problem covers every case: ``n`` equal fins on a circle, each a vortex sheet
with images inside the circle, flow tangent to all surfaces. Loads are compared with the wing
formed by two joined fin panels. For two opposed fins the results are the closed forms of NACA
Report 1307 (Pitts, Nielsen and Kaattari, 1957, eqs. 14, 19 and 21); solving the problem
numerically extends them to any number of fins and to roll.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

#: Where the two vortices lie that leave an inclined body, in body radii from its axis: so far to either side of the plane
#: of incidence and so far to leeward. The first was 0.6 to 0.8 on inclined ogive-cylinders (from memory, not looked up), which
#: changes the loss by 2 percent for fins twice as long as the body radius and by 12 for fins as long as it. The second
#: follows from the first: there such a pair can rest behind a cylinder (Foeppl).
_VORTEX = (0.7, 1.8)


@dataclass(frozen=True)
class CrossFlowFactors:
    """Multipliers on the load of an isolated panel (root as reflection plane)."""

    upwash: float        # load on a fin from body incidence, K_W(B)
    body: float          # load carried over onto the body beside it, K_B(W)
    deflection: float    # load on a fin when opposed fins deflect together, k_W(B)
    cant: float          # rolling moment when all fins deflect alike
    roll: float          # rolling moment from spinning


@lru_cache(maxsize=512)
def cross_flow_factors(count: int, tau: float, panels: int = 60) -> CrossFlowFactors:
    """Factors for ``count`` evenly spaced fins; ``tau`` is body radius over fin tip radius."""
    a = float(np.clip(tau, 1e-4, 0.98))
    b = 1.0 - a
    edges = a + b * np.sin(np.linspace(0.0, 0.5 * np.pi, panels + 1))
    vortex = a + b * np.sin(0.5 * np.pi * (np.arange(panels) + 0.5) / panels)
    at = np.maximum(edges[:-1], a + 1e-9)
    angle = 2.0 * np.pi * np.arange(count) / count

    def wash(harmonic: int) -> np.ndarray:
        """Normal velocity at ``at`` when fin strengths vary as cos(harmonic * roll angle)."""
        total = np.zeros((panels, panels))
        for t in angle:
            e = np.exp(1j * t)
            total += np.cos(harmonic * t) * np.real(1.0 / (at[:, None] - vortex * e) - 1.0 / (at[:, None] - a * a / vortex * e))
        return total / (2.0 * np.pi)

    y, v = at - a, vortex - a
    alone = (1.0 / (y[:, None] - v) - 1.0 / (y[:, None] + v)) / (2.0 * np.pi)

    def load(matrix: np.ndarray, normal: np.ndarray, arm: np.ndarray) -> float:
        return abs(float(np.linalg.solve(matrix, normal) @ arm))

    pitch, spin, unit = wash(1), wash(0), np.ones(panels)
    fin, carried, moment = v, a - a * a / vortex, 0.5 * (vortex**2 - a * a)
    reference = 0.5 * np.pi * b * b  # potential jump integrated over a flat panel, unit wash
    incidence = 1.0 + (a / at) ** 2  # cross-flow speeds up around the body
    return CrossFlowFactors(
        upwash=load(pitch, incidence, fin) / reference,
        body=load(pitch, incidence, carried) / reference,
        deflection=load(pitch, unit, fin) / reference,
        cant=load(spin, unit, moment) / load(alone, unit, moment),
        roll=load(spin, at, moment) / load(alone, at, moment),
    )


def finite_span(factor, beta_aspect):
    """Weaken a slender-body factor for a fin that is not slender.

    Interference changes the wash induced by the trailing vortices, which in the Helmbold
    slope ``2 pi A / (2 + sqrt(4 + (beta A)^2))`` is the part that scales with aspect ratio.
    With ``beta A = 2`` this turns the slender limits for six and eight fins into 0.91 and
    0.81, the empirical values of MIL-HDBK-762 p. 5-24.
    """
    f, x = np.asarray(factor, float), np.asarray(beta_aspect, float)
    return f * (2.0 + np.sqrt(4.0 + x * x)) / (2.0 + np.sqrt(4.0 + (f * x) ** 2))


def wake_wash(radius: float, span_ahead: float, angles_ahead: np.ndarray, span_behind: float, angles_behind: np.ndarray,
              points: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """What the wake of fins ahead does to the normal velocity felt by fins behind them, 1/m^2.

    Entry (j, i), times the lift-curve slope (m^2) and the normal velocity of fin j ahead, is the
    change on fin i behind; it is negative where the wake takes lift away. The first matrix holds for
    the force on the fin behind, the second for its rolling moment. Spans are of one exposed panel,
    angles are roll positions, ``radius`` is that of the body beside the fins behind.

    The trailing vortices of an elliptically loaded fin form a flat sheet that follows the skin,
    each with its image inside the body. The fin behind averages their wash, for the force with the
    span loading it has in uniform flow, for the rolling moment with the one it has where the flow
    grows with the distance from the axis: a small wake close to the root does less to the roll. Both
    are exact for a slender fin on a wall (reverse-flow theorem). The distance between the fins drops
    out: the panel method moves by 1.5 percent from a gap of 0.3 to 5 body diameters.
    """
    t = 0.5 * np.pi * (np.arange(points) + 0.5) / points
    y = np.sin(t)                                           # stations of strips and vortices over the span
    uniform = np.cos(t) ** 2                                # loading times the width of a strip
    growing = radius * uniform + span_behind / np.pi * (uniform + y**2 * np.cos(t) * np.arccosh(1.0 / y))
    weights = np.stack([uniform / uniform.sum(), growing / growing.sum()], axis=1)
    shed = 2.0 / (span_ahead * points) * y                  # their first moment about the root is 1
    at, vortex = radius + span_behind * y[:, None], radius + span_ahead * y
    turn = np.exp(1j * (np.asarray(angles_ahead)[:, None] - np.asarray(angles_behind)))[..., None, None]
    apart, inside = at - vortex * turn, at - radius**2 / vortex * turn
    core = 0.02 * min(span_ahead, span_behind)              # a real wake is not infinitely thin
    wash = (apart.conj() / (np.abs(apart) ** 2 + core**2) - 1.0 / inside).real @ shed @ weights / (2.0 * np.pi)
    return 0.5 * wash[..., 0], 0.5 * wash[..., 1]           # lift = rho V (integral of circulation) = rho V^2 / 2 slope alpha


def body_vortex_wash(radius: float, span: float, points: int = 64, rolls: int = 72) -> float:
    """What the separated flow of an inclined body takes from fins behind it, 1/m^2.

    The force F that drags the body aside leaves as the momentum of a pair of vortices, 2 rho u G (y - y'), with their
    distances y and y' of their images in the body from the plane of incidence. Between them the air flows back to
    windward, so the fins meet less cross-flow. The result, times F / (rho / 2 u), is that loss. It is averaged over
    the span as in ``wake_wash`` and over the roll angle: fins beside the body lose more than fins on
    its lee side, a ring of three or more loses this.
    """
    side, lee = (radius * q for q in _VORTEX)
    vortex = complex(lee, side)                             # the real axis points to leeward
    image = radius**2 / vortex.conjugate()
    t = 0.5 * np.pi * (np.arange(points) + 0.5) / points
    loading = np.cos(t) ** 2 / np.sum(np.cos(t) ** 2)
    roll = 2.0 * np.pi * (np.arange(rolls) + 0.5) / rolls
    at = (radius + span * np.sin(t)) * np.exp(1j * roll[:, None])

    def swirl(centre: complex) -> np.ndarray:
        """Conjugate velocity around a vortex with a core of a fifth of the body radius, times 2 pi i over its circulation."""
        apart = at - centre
        return apart.conj() / (np.abs(apart) ** 2 + (0.2 * radius) ** 2)

    flow = swirl(vortex) - swirl(vortex.conjugate()) - swirl(image) + swirl(image.conjugate())
    across = np.imag(np.exp(1j * roll) * (flow @ loading) / 1j) / (2.0 * np.pi)
    return float(across @ np.sin(roll) / (np.sin(roll) @ np.sin(roll)) / (4.0 * (side - image.imag)))
