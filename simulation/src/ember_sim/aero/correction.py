"""Corrects the engineering model with samples from a panel method, CFD or a wind tunnel.

What is stored is the difference between a sample and the engineering model at the same Mach
number, flow angle, roll angle and Reynolds number. It is added to the engineering model where
the flight is near the samples and fades out away from them, so damping, unsampled angles and
unsampled speeds are always covered. A coefficient that a source does not know, such as the axial
force of an inviscid panel method, is NaN in the sample and stays uncorrected.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torch import Tensor, nn

from ..core.interp import TableND
from .database import AeroDatabase, AeroPoint
from .flow import smoothstep

#: Distance beyond the last sample over which the correction dies out.
FADE_ALPHA = np.radians(10.0)
FADE_MACH = 0.2
#: Samples at or below this Mach number are used down to rest: the flow is incompressible there.
INCOMPRESSIBLE = 0.5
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

    Normal force and pitching moment are stored over ``sin(alpha)``, which makes the
    correction linear in the cross-flow and smooth at zero incidence. Side force is not
    corrected: the database has no yawing moment to go with it.
    """

    def __init__(self, machs: np.ndarray, alphas: np.ndarray, values: np.ndarray, ref_length: float):
        super().__init__()
        self.table = TableND([machs, alphas], values)
        self.ref_length = float(ref_length)

    def forward(self, mach: Tensor, alpha: Tensor, direction: Tensor, zc: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """``direction``: lateral velocity over speed (B, 2). Returns force and first moment
        about ``zc`` per q S (B, 2), axial and rolling coefficient differences (B, 1)."""
        cn, cm, ca, cl = self.table(mach, alpha).split(1, dim=-1)
        return cn * direction, (cm * self.ref_length - cn * zc) * direction, ca, cl


def _differences(database: AeroDatabase, baseline: Baseline, ref_area: float, ref_diameter: float) -> np.ndarray:
    """(P, 6): Mach, alpha and the four differences, NaN where a sample has nothing to say."""
    for p in database.points:
        if not (np.isfinite(p.mach) and np.isfinite(p.alpha) and p.mach >= 0 and -1e-9 <= p.alpha <= np.pi + 1e-9):
            raise ValueError(f"aero database sample with Mach {p.mach} and incidence {p.alpha} rad is out of range")
    ours = baseline(database.points)
    ka = database.ref_area / ref_area
    kd = ka * database.ref_diameter / ref_diameter
    alpha = database.array("alpha")
    sine = np.sin(alpha)
    sine = np.where(sine > np.sin(_MIN_ALPHA), sine, np.nan)
    # Without the nozzle size a power-on sample cannot be separated from its base drag.
    power_off = np.where([p.power_on for p in database.points], np.nan, 1.0)
    return np.stack([
        database.array("mach"), alpha,
        (database.array("cn") * ka - ours["cn"]) / sine,
        (database.array("cm") * kd - ours["cm"]) / sine,
        (database.array("ca") * ka - ours["ca"]) * power_off,
        database.array("cl") * kd - ours["cl"],
    ], axis=1)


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


def _curves(rows: np.ndarray, column: int, alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One curve in incidence per sampled Mach number, on the nodes ``alphas``.

    A curve is held below its first sample. Beyond its last one it fades toward what sweeps
    that reach further say at this Mach number, so scattered samples support each other.
    """
    good = rows[np.isfinite(rows[:, column])]
    sweeps = []
    while len(good):
        same = np.abs(good[:, 0] - good[:, 0].min()) <= _SAME_MACH
        here, good = good[same], good[~same]
        a = np.unique(np.round(here[:, 1], 6))
        sweeps.append((float(here[:, 0].mean()), a, np.array([here[np.abs(here[:, 1] - x) < 2e-6, column].mean() for x in a])))
    machs, curves = np.zeros(0), np.zeros((0, len(alphas)))
    for m, a, v in sorted(sweeps, key=lambda sweep: -sweep[1][-1]):
        own = 1.0 - smoothstep(alphas, a[-1], a[-1] + FADE_ALPHA)
        curve = own * np.interp(alphas, a, v) + (1.0 - own) * _across(machs, curves, np.array([m]))[0]
        i = np.searchsorted(machs, m)
        machs, curves = np.insert(machs, i, m), np.insert(curves, i, curve, axis=0)
    return machs, curves


def fit_correction(database: AeroDatabase, baseline: Baseline, ref_area: float, ref_diameter: float) -> DatabaseCorrection | None:
    """Tabulate the differences of a database from ``baseline``.

    Works for a full grid, a single sweep or scattered points: samples are first joined along
    incidence at each Mach number, then across Mach number. Repeated samples, including several
    roll angles, are averaged. A sample is reproduced exactly unless another one lies within
    0.005 of its Mach number, which makes the two one sweep.
    """
    if not database.points:
        return None
    rows = _differences(database, baseline, ref_area, ref_diameter)
    alphas = _nodes(rows[:, 1], np.pi, _STEP_ALPHA)
    machs = _nodes(rows[:, 0], rows[:, 0].max() + FADE_MACH, _STEP_MACH)
    values = np.stack([_across(*_curves(rows, 2 + k, alphas), machs) for k in range(4)], axis=2)
    return DatabaseCorrection(machs, alphas, values, ref_diameter)
