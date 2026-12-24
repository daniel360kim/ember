"""What differs between the flights of a batch."""

from __future__ import annotations

import math
import zlib

import numpy as np
import torch

from ..aero.coefficients import centre_doubt, side_force_doubt
from ..core.param_defs import PARAM_INDEX, PARAMS, ParamDef
from ..core.params import EpisodeParams
from ..geometry.model import VehicleGeometry
from ..spec.mission import Dispersion, DispersionSpec


def usual_spreads(geometry: VehicleGeometry) -> dict[str, tuple[float, float]]:
    """Limits (low, high) between which every episode parameter usually lies for a rocket of this shape.

    How well motor, masses and sensors are known does not depend on it. How well the forces across the rocket are known does, and
    ``aero`` gives standard deviations for that. A uniform distribution between these limits has the same.
    """
    force, centre = (float(f"{math.sqrt(3.0) * doubt:.2g}") for doubt in (side_force_doubt(geometry), centre_doubt(geometry) * geometry.ref_diameter))
    own = {"cn_scale": (1.0 - force, 1.0 + force), "cp_shift": (-centre, centre)}
    return {p.name: own.get(p.name, p.spread) for p in PARAMS}


def usual_dispersions(geometry: VehicleGeometry, *idle: str) -> DispersionSpec:
    """Every parameter varied over its usual spread, for flights that nobody has said more about.

    ``idle`` are groups of parameters that make no difference to these flights. The air as a whole moves sideways but does not rise
    or sink.
    """
    parameters = {name: Dispersion(low=low, high=high) for name, (low, high) in usual_spreads(geometry).items() if PARAM_INDEX[name].group not in idle}
    wind = parameters["wind_offset"]
    parameters["wind_offset"] = Dispersion(low=[wind.low, wind.low, 0.0], high=[wind.high, wind.high, 0.0])
    return DispersionSpec(parameters=parameters)


def sample_dispersions(spec: DispersionSpec, flights: int, seed: int = 0, *, dtype=torch.float64, device=None) -> EpisodeParams:
    """Episode parameters of ``flights`` flights. The first one is the nominal flight: all is as the vehicle and the weather say, unless a
    dispersion brings a ``nominal`` value of its own, because a calibration has found another one and the flights vary around that.

    Every parameter draws from its own random stream, set by the seed and the parameter's name, and
    flight ``n`` gets its ``n``-th row. A flight therefore stays the same when more flights are
    added, when the batch is split, and when another parameter is dispersed as well.

    A parameter with the distribution 'fixed' is not a dispersion but a correction. It holds for every
    flight, the first one included.
    """
    ep = EpisodeParams.nominal(flights, dtype=torch.float64)
    if spec.enabled and spec.parameters:
        ep = ep.replace(**{name: torch.as_tensor(_draw(PARAM_INDEX[name], d, flights, seed)) for name, d in spec.parameters.items()})
    return ep.to(dtype=dtype, device=device)


def _draw(p: ParamDef, d: Dispersion, flights: int, seed: int) -> np.ndarray:
    """(flights, p.size) values of one parameter."""
    low = _bounds(p, "low", d.low)
    if d.distribution == "fixed":
        return np.tile(low, (flights, 1))
    if d.high is None:
        raise ValueError(f"dispersion of {p.name!r}: a {d.distribution} distribution needs 'high' as well as 'low'")
    high = _bounds(p, "high", d.high)
    if (high < low).any():
        raise ValueError(f"dispersion of {p.name!r}: 'high' ({d.high}) lies below 'low' ({d.low})")
    rng = np.random.default_rng([seed % 2**32, zlib.crc32(p.name.encode())])
    if d.distribution == "uniform":
        values = low + (high - low) * rng.random((flights, p.size))
    else:  # normal, with low and high two standard deviations from the mean
        values = 0.5 * (low + high) + 0.25 * (high - low) * rng.standard_normal((flights, p.size))
    values[0] = p.nominal if d.nominal is None else _bounds(p, "nominal", d.nominal)
    return values if p.largest is None else values.clip(max=p.largest)


def _bounds(p: ParamDef, which: str, value: float | list[float]) -> np.ndarray:
    """One value for every component, or one each."""
    v = np.atleast_1d(np.asarray(value, float))
    if len(v) not in (1, p.size):
        raise ValueError(f"dispersion of {p.name!r}: '{which}' has {len(v)} values, but the parameter has {p.size}")
    return np.broadcast_to(v, (p.size,))
