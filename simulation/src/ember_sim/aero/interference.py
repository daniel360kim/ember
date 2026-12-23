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
