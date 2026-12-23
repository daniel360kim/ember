"""What differs between the flights of a batch."""

from __future__ import annotations

import zlib

import numpy as np
import torch

from ..core.param_defs import PARAM_INDEX, ParamDef
from ..core.params import EpisodeParams
from ..spec.mission import Dispersion, DispersionSpec


def sample_dispersions(spec: DispersionSpec, flights: int, seed: int = 0, *, dtype=torch.float64, device=None) -> EpisodeParams:
    """Episode parameters of ``flights`` flights. The first one is nominal.

    Every parameter draws from its own random stream, set by the seed and the parameter's name, and
    flight ``n`` gets its ``n``-th row. A flight therefore stays the same when more flights are
    added, when the batch is split, and when another parameter is dispersed as well.

    A parameter with the distribution 'fixed' is not a dispersion but a correction, for example
    the result of a calibration. It holds for every flight, the first one included.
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
    values[0] = p.nominal
    return values


def _bounds(p: ParamDef, which: str, value: float | list[float]) -> np.ndarray:
    """One value for every component, or one each."""
    v = np.atleast_1d(np.asarray(value, float))
    if len(v) not in (1, p.size):
        raise ValueError(f"dispersion of {p.name!r}: '{which}' has {len(v)} values, but the parameter has {p.size}")
    return np.broadcast_to(v, (p.size,))
