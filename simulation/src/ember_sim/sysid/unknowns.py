"""What a calibration estimates: episode parameters of the simulator, and the errors of the instruments."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

from ..core.param_defs import PARAM_INDEX, ParamDef
from ..sim.result import ENU, XYZ

#: Parameters that say how much chance there is, or that belong to the simulated flight computer, not to the flight.
_NOT_IN_A_RECORD = {
    "gust_seed": "gusts are drawn at random, so there is nothing to find",
    "turbulence_scale": "gusts are drawn at random, so a single flight cannot be fitted with them",
    "sensor_noise_scale": "the noise of the record is always estimated",
}
_FARTHEST = 8.0             # times the usual spread; nothing real lies beyond
_LONGEST_DELAY = 0.05       # s, sim.loop.MAX_EXTRA_DELAY
_WEIGHED = 0.01             # doubt of a mass that comes from a scale, as a fraction
_FORECAST = 1.5             # m/s, of a wind that comes from weather data; docs/validation.md takes the same


@dataclass(frozen=True)
class Unknown:
    """One number to estimate. Before the record is known, ``z`` is standard normal.

    ``value(z)`` is ``usual + spread z``, or for a factor ``usual exp(spread z)``, because half and
    double are equally far from one.
    """

    name: str                       # "wind_offset.east", "barometer lag"
    unit: str
    usual: float
    spread: float
    factor: bool = False
    limits: tuple[float, float] = (-math.inf, math.inf)
    parameter: str | None = None    # episode parameter it is part of; None for the error of an instrument
    component: int = 0

    def value(self, z: np.ndarray | float) -> np.ndarray | float:
        return self.usual * np.exp(self.spread * z) if self.factor else self.usual + self.spread * z

    @property
    def bounds(self) -> tuple[float, float]:
        """Limits of ``z``."""
        low, high = ((v - self.usual) / self.spread if not self.factor else math.log(v / self.usual) / self.spread if v > 0 else -math.inf for v in self.limits)
        return max(low, -_FARTHEST), min(high, _FARTHEST)


def components(p: ParamDef) -> tuple[str, ...]:
    """Names of the components of a parameter, none for a single number."""
    return () if p.size == 1 else ENU if p.name == "wind_offset" else XYZ[:p.size]


def episode_unknowns(names: Sequence[str], spreads: Mapping[str, tuple[float, float]]) -> list[Unknown]:
    """The components of episode parameters by name: ``thrust_scale``, ``wind_offset`` for all three of it, ``wind_offset.east`` for one.

    ``spreads`` are the usual ones of the vehicle, see ``sim.dispersion.usual_spreads``.
    """
    found: dict[str, Unknown] = {}
    for name in names:
        whole, _, part = name.partition(".")
        p = PARAM_INDEX.get(whole)
        if p is None:
            raise ValueError(f"unknown episode parameter {whole!r}; known are {', '.join(PARAM_INDEX)}")
        if whole in _NOT_IN_A_RECORD:
            raise ValueError(f"{whole!r} cannot be estimated: {_NOT_IN_A_RECORD[whole]}")
        if p.group == "sensor":
            raise ValueError(f"{whole!r} belongs to the simulated flight computer. Lag and scale of the instruments behind a record are estimated in any case")
        parts = components(p)
        if part and part not in parts:
            raise ValueError(f"{whole!r} has {f'the components {", ".join(parts)}' if parts else 'no components'}, not {part!r}")
        for k, label in enumerate(parts or [""]):
            if not part or part == label:
                unknown = _unknown(p, spreads[whole], f"{whole}.{label}" if label else whole, k)
                found[unknown.name] = unknown
    return list(found.values())


def given_unknowns(asked: Sequence[Unknown], spreads: Mapping[str, tuple[float, float]], *, weighed: bool, weather_known: bool) -> list[Unknown]:
    """What a simulation takes from the vehicle file and the weather report, but nobody knows exactly: mass, wind and rail.

    Whoever takes them for exact blames thrust and drag for them. What only shows in combination with something
    asked for, such as the inertia behind the effect of a nozzle, is left out: the answer refers to the vehicle file.
    """
    names = {u.name for u in asked}
    doubts = {"dry_mass_scale": _WEIGHED if weighed else None, "wind_offset.east": _FORECAST if weather_known else None,
              "wind_offset.north": _FORECAST if weather_known else None, "launch_tilt.x": None, "launch_tilt.y": None}
    return [u if (spread := doubts[u.name]) is None else replace(u, spread=spread) for u in episode_unknowns(list(doubts), spreads) if u.name not in names]


def _unknown(p: ParamDef, spread: tuple[float, float], name: str, component: int) -> Unknown:
    """The usual ``spread`` of a parameter, as given for randomization, counts as one standard deviation."""
    low, high = spread
    if p.unit == "x" and low > 0.0:
        return Unknown(name, "x", p.nominal, max(abs(math.log(low)), abs(math.log(high))), True, (0.0, math.inf), p.name, component)
    # Delays, free play and wind factors cannot be negative.
    limits = (0.0 if low == 0.0 else -math.inf, _LONGEST_DELAY if p.name == "control_delay" else math.inf)
    return Unknown(name, p.unit, p.nominal, max(high - p.nominal, p.nominal - low), False, limits, p.name, component)
