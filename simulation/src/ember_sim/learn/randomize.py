"""What differs between training episodes."""

from __future__ import annotations

import torch

from ..core.param_defs import PARAM_INDEX, param_slice
from ..core.params import EpisodeParams
from ..sim.dispersion import sample_dispersions
from ..spec.mission import DispersionSpec


def sample_episodes(
    spec: DispersionSpec, episodes: int, generator: torch.Generator, *, fraction: float = 1.0, dtype=torch.float32, device=None,
) -> EpisodeParams:
    """Parameters of ``episodes`` episodes, drawn from the same distributions as a Monte Carlo batch.

    Args:
        fraction: 0 gives nominal rockets, 1 the full spread, values between shrink every
            deviation from nominal. Corrections, which the nominal rocket has as well, always hold in full.

    Every episode also gets its own turbulence, whether or not ``spec`` mentions ``gust_seed``.
    A realisation is a label rather than a deviation, so ``fraction`` does not touch it either.
    """
    seed = int(torch.randint(2**31 - 1, (1,), generator=generator, device=generator.device))
    nominal, drawn = sample_dispersions(spec, episodes + 1, seed, dtype=torch.float64).data.split([1, episodes])
    ep = EpisodeParams(nominal + fraction * (drawn - nominal))
    if spec.enabled and "gust_seed" in spec.parameters:
        gusts = drawn[:, param_slice("gust_seed")]
    else:
        gusts = torch.rand(episodes, 1, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return ep.replace(gust_seed=gusts).to(dtype=dtype, device=device)


def largest(spec: DispersionSpec, name: str) -> float:
    """Upper end of a parameter's spread, three standard deviations for a normal distribution."""
    d = spec.parameters.get(name) if spec.enabled else None
    if d is None:
        return PARAM_INDEX[name].nominal
    top = lambda v: max(v) if isinstance(v, list) else v  # noqa: E731
    if d.distribution == "fixed" or d.high is None:
        return float(top(d.low))
    low, high = float(top(d.low)), float(top(d.high))
    return high + 0.25 * (high - low) if d.distribution == "normal" else high


def ramp(iteration: int, length: int) -> float:
    """Share of the full randomisation at a training iteration, growing linearly over the first ``length``."""
    return 1.0 if length <= 0 else min(1.0, iteration / length)
