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
            deviation from nominal. Parameters with the distribution 'fixed' are corrections, not
            spread, and always hold in full.

    Every episode also gets its own turbulence, whether or not ``spec`` mentions ``gust_seed``.
    A realisation is a label rather than a deviation, so ``fraction`` does not touch it either.
    """
    seed = int(torch.randint(2**31 - 1, (1,), generator=generator, device=generator.device))
    drawn = sample_dispersions(spec, episodes + 1, seed, dtype=torch.float64).index(slice(1, None))  # flight 0 is the nominal one
    nominal = EpisodeParams.nominal(episodes, dtype=torch.float64)
    ep = EpisodeParams(nominal.data + fraction * (drawn.data - nominal.data))
    kept = [name for name, d in spec.parameters.items() if spec.enabled and (d.distribution == "fixed" or name == "gust_seed")]
    ep = ep.replace(**{name: drawn.data[:, param_slice(name)] for name in kept})
    if "gust_seed" not in kept:
        ep = ep.replace(gust_seed=torch.rand(episodes, 1, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    return ep.to(dtype=dtype, device=device)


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
