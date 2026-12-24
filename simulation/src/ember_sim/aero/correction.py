"""Corrects the engineering model with samples from a panel method, CFD or a wind tunnel.

What is stored is the difference between a sample and the engineering model at the same Mach
number, flow angle, roll angle and Reynolds number. It is added to the engineering model where
the flight is near the samples and fades out away from them, so damping, unsampled angles and
unsampled speeds are always covered. A coefficient that a source does not know, such as the axial
force of an inviscid panel method, is NaN in the sample and stays uncorrected.

Samples of an inviscid solver are compared with the engineering model without its viscous parts.
Otherwise the correction would take those away: the crossflow drag of the body, the vortex lift and
stall of the fins, the widening of the body by its boundary layer. They count at small incidence only.
Beyond it air leaves the edges of the fins and the sides of the body. The panel method knows nothing of
that, and the solvers on a grid develop a part of it by numerical error, which would count twice.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch import Tensor, nn

from ..core.interp import TableND
from .database import AeroDatabase, AeroPoint
from .flow import smoothstep

#: ``AeroPoint.source`` of solvers that know neither friction nor separation. Their axial force is
#: left out for that reason.
INVISCID = ("panel", "euler", "su2-euler")
#: Largest incidence at which such a sample counts.
ATTACHED = np.radians(5.0)

#: Distance beyond the last sample over which the correction dies out.
FADE_ALPHA = np.radians(10.0)
FADE_MACH = 0.2
#: Samples at or below this Mach number are used down to rest: the flow is incompressible there.
INCOMPRESSIBLE = 0.5
#: Samples at or below this incidence are used down to zero: the flow is attached there, and loads
#: grow in proportion. A sample broadside to the wind says nothing about the slope at zero.
PROPORTIONAL = np.radians(15.0)
#: Below this incidence a sample says nothing about the normal-force slope.
_MIN_ALPHA = np.radians(0.25)
#: Samples closer than this in Mach number belong to one sweep in incidence.
_SAME_MACH = 5e-3
#: Table spacing where there are no samples; fine enough to draw the fades.
_STEP_ALPHA, _STEP_MACH = np.radians(2.5), 0.05

#: Coefficients of the engineering model at a list of samples.
Baseline = Callable[[list[AeroPoint]], dict[str, np.ndarray]]


class DatabaseCorrection(nn.Module):
    """Bilinear table of coefficient differences in Mach number and incidence.

    Lateral forces and their moments are stored over ``sin(alpha)``, which makes the
    correction linear in the cross-flow and smooth at zero incidence.
    """

    def __init__(self, machs: np.ndarray, alphas: np.ndarray, values: np.ndarray, ref_length: float):
        super().__init__()
        self.table = TableND([machs, alphas], values)
        self.ref_length = float(ref_length)
        self.register_buffer("quarter_turn", torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64))  # (x, y) @ it = (-y, x)

    def forward(self, mach: Tensor, alpha: Tensor, direction: Tensor, zc: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """``direction``: lateral velocity over speed (B, 2). Returns force and first moment
        about ``zc`` per q S (B, 2), axial and rolling coefficient differences (B, 1)."""
        force, moment, ca, cl = self.table(mach, alpha).split([2, 2, 1, 1], dim=-1)      # normal, side; the same about z = 0
        axes = torch.stack([direction, direction @ self.quarter_turn], dim=1)            # (B, 2, 2), rows normal and side
        lateral = torch.stack([force, moment * self.ref_length - force * zc], dim=1) @ axes
        return lateral[:, 0], lateral[:, 1], ca, cl

    def slopes(self, machs: np.ndarray) -> np.ndarray:
        """(2, M): change of the slope of the normal force and of its first moment about z = 0 (m)
        at zero incidence, over ``q S``."""
        mach = torch.as_tensor(machs, dtype=self.table.flat.dtype, device=self.table.flat.device)
        at_rest = self.table(mach, torch.zeros_like(mach)).double().cpu().numpy()
        return np.stack([at_rest[:, 0], at_rest[:, 2] * self.ref_length])


def is_inviscid(source: str, meta: Mapping[str, Any]) -> bool:
    """Whether a sample knows neither friction nor separation. ``meta`` is that of an ``AeroPoint``: the lattice Boltzmann solver
    resolves the boundary layer only at Reynolds numbers far below those of a flight, and says there whether it did."""
    return source in INVISCID or meta.get("friction_resolved") is False


def _baseline(points: list[AeroPoint], viscous: Baseline, inviscid: Baseline) -> dict[str, np.ndarray]:
    """What the engineering model says to the same question: with or without viscosity, like the source. NaN where it does not count."""
    full, attached = viscous(points), inviscid(points)
    without = np.array([is_inviscid(p.source, p.meta) for p in points])
    beyond = np.array([p.alpha for p in points]) > ATTACHED + 1e-6
    return {k: np.where(without, np.where(beyond | (k == "ca"), np.nan, attached[k]), full[k]) for k in full}


def _differences(database: AeroDatabase, ours: dict[str, np.ndarray]) -> np.ndarray:
    """(P, 8): Mach, alpha and the six differences, NaN where a sample has nothing to say."""
    change = {name: database.array(name) - ours[name] for name in ("cn", "cy", "cm", "cs", "ca", "cl")}
    sine = np.sin(database.array("alpha"))
    sine = np.where(sine > np.sin(_MIN_ALPHA), sine, np.nan)
    for name in ("cn", "cy", "cm", "cs"):
        change[name] = change[name] / sine
    # Without the nozzle size a power-on sample cannot be separated from its base drag.
    change["ca"][[p.power_on and not p.exhaust_area > 0.0 for p in database.points]] = np.nan
    return np.stack([database.array("mach"), database.array("alpha"), *change.values()], axis=1)


def _nodes(samples: np.ndarray, end: float, step: float) -> np.ndarray:
    """All sampled values and an even grid from 0 to ``end`` that keeps clear of them."""
    samples = np.unique(np.round(samples, 6))
    grid = np.linspace(0.0, end, int(np.ceil(end / step)) + 1)
    clear = np.abs(grid[:, None] - samples).min(axis=1) > 1e-3
    return np.sort(np.concatenate([samples, grid[clear]]))


def _across(at: np.ndarray, curves: np.ndarray, machs: np.ndarray) -> np.ndarray:
    """Curves at ``machs``: linear between the sampled Mach numbers ``at``, fading out beyond them."""
    if len(at) == 0:
        return np.zeros((len(machs), curves.shape[1]))
    hi = np.clip(np.searchsorted(at, machs), 0, len(at) - 1)
    lo = np.maximum(hi - 1, 0)
    t = np.clip((machs - at[lo]) / np.where(hi > lo, at[hi] - at[lo], 1.0), 0.0, 1.0)
    weight = 1.0 - smoothstep(machs, at[-1], at[-1] + FADE_MACH)
    if at[0] > INCOMPRESSIBLE:
        weight = weight * smoothstep(machs, at[0] - FADE_MACH, at[0])
    return weight[:, None] * (curves[lo] + t[:, None] * (curves[hi] - curves[lo]))


def _sweeps(rows: np.ndarray, column: int) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Samples of one coefficient by Mach number, ascending: the Mach numbers, and the incidences and
    differences sampled at each. Repeated samples are averaged."""
    good = rows[np.isfinite(rows[:, column])]
    machs, alphas, values = [], [], []
    while len(good):
        same = np.abs(good[:, 0] - good[:, 0].min()) <= _SAME_MACH
        here, good = good[same], good[~same]
        a = np.unique(np.round(here[:, 1], 6))
        machs.append(here[:, 0].mean())
        alphas.append(a)
        values.append(np.array([here[np.abs(here[:, 1] - x) < 2e-6, column].mean() for x in a]))
    return np.array(machs), alphas, values


def _supported(machs: np.ndarray, curves: np.ndarray, trust: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Replace every curve, as far as it is not to be trusted, by what those before it in ``order``
    say at its Mach number."""
    curves, done = curves.copy(), np.zeros(0, int)
    for i in order:
        others = _across(machs[done], curves[done], machs[i : i + 1])[0]
        curves[i] = trust[i] * curves[i] + (1.0 - trust[i]) * others
        done = np.sort(np.append(done, i))
    return curves


def _curves(rows: np.ndarray, column: int, alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One curve in incidence per sampled Mach number, on the nodes ``alphas``.

    Beyond its last sample a curve fades toward what sweeps that reach further say at this Mach
    number, so scattered samples support each other. Below its first one it is held, or, if that
    is at a large incidence, fades in the same way toward sweeps that start lower.
    """
    machs, sampled, values = _sweeps(rows, column)
    if len(machs) == 0:
        return machs, np.zeros((0, len(alphas)))
    first, last = (np.array([a[k] for a in sampled])[:, None] for k in (0, -1))
    curves = np.stack([np.interp(alphas, a, v) for a, v in zip(sampled, values)])
    curves = _supported(machs, curves, 1.0 - smoothstep(alphas - last, 0.0, FADE_ALPHA), np.argsort(-last[:, 0], kind="stable"))
    begins = np.where(first > PROPORTIONAL, smoothstep(alphas - first, -FADE_ALPHA, 0.0), 1.0)
    return machs, _supported(machs, curves, begins, np.argsort(first[:, 0], kind="stable"))


def fit_correction(database: AeroDatabase, viscous: Baseline, inviscid: Baseline, ref_area: float, ref_diameter: float) -> DatabaseCorrection | None:
    """Tabulate the differences of a database from the engineering model.

    Works for a full grid, a single sweep or scattered points: samples are first joined along
    incidence at each Mach number, then across Mach number. Repeated samples, including several
    roll angles, are averaged. A sample is reproduced exactly unless another one lies within
    0.005 of its Mach number, which makes the two one sweep, or it is inviscid: then what viscosity
    does is added to it, and beyond ``ATTACHED`` it is left out.

    Args:
        viscous: coefficients of the engineering model as it flies.
        inviscid: the same without friction and separation.
    """
    if not database.points:
        return None
    for p in database.points:
        if not (np.isfinite(p.mach) and np.isfinite(p.alpha) and p.mach >= 0 and -1e-9 <= p.alpha <= np.pi + 1e-9):
            raise ValueError(f"aero database sample with Mach {p.mach} and incidence {p.alpha} rad is out of range")
    database = AeroDatabase(ref_area, ref_diameter).merged(database)
    rows = _differences(database, _baseline(database.points, viscous, inviscid))
    alphas = _nodes(rows[:, 1], np.pi, _STEP_ALPHA)
    machs = _nodes(rows[:, 0], rows[:, 0].max() + FADE_MACH, _STEP_MACH)
    values = np.stack([_across(*_curves(rows, 2 + k, alphas), machs) for k in range(6)], axis=2)
    return DatabaseCorrection(machs, alphas, values, ref_diameter)
