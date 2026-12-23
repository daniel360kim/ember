"""Mean wind against height, and discrete gusts.

Vectors are the velocity *of the air* in the launch-site frame (east, north, up). People give
wind by the compass direction it comes *from*; :func:`blowing_from` is the only place that
conversion is made.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from ..spec.environment import EnvironmentSpec, Gust, Wind


def blowing_from(from_deg: float) -> np.ndarray:
    """Unit velocity of air arriving from a compass direction (0 north, 90 east)."""
    a = math.radians(from_deg)
    return np.array([-math.sin(a), -math.cos(a), 0.0])


def mean_wind(spec: EnvironmentSpec, height: np.ndarray) -> np.ndarray:
    """Mean wind velocity, (N, 3) m/s, at ``height`` (N,) metres above the launch site."""
    height = np.atleast_1d(np.asarray(height, float))
    if spec.wind.model == "none":
        return np.zeros((len(height), 3))
    if spec.wind.model == "profile":
        return _sounding_wind(spec, height)
    return _speed(spec.wind, height)[:, None] * blowing_from(spec.wind.from_deg)


def _speed(wind: Wind, height: np.ndarray) -> np.ndarray:
    """Boundary-layer profiles, zero at the ground and constant above the gradient height."""
    if wind.model == "constant":
        return np.full_like(height, wind.speed)
    h, reference = np.clip(height, 0.0, wind.gradient_height), min(wind.reference_height, wind.gradient_height)
    if wind.model == "power_law":
        return wind.speed * (h / reference) ** wind.exponent
    # Neutral log law U = (u*/kappa) ln(h/z0), which is zero at the roughness length.
    z0 = wind.roughness_length
    if wind.reference_height <= z0:
        raise ValueError(
            f"wind.reference_height ({wind.reference_height:g} m) must be above wind.roughness_length ({z0:g} m) for the 'log' model"
        )
    return wind.speed * np.log(np.maximum(h, z0) / z0) / math.log(reference / z0)


def _sounding_wind(spec: EnvironmentSpec, height: np.ndarray) -> np.ndarray:
    """Linear between the levels of the sounding, held at the end values beyond them."""
    if not spec.atmosphere.profile:
        raise ValueError("wind model 'profile' reads atmosphere.profile, which is empty. Import a sounding or choose another wind model")
    levels = sorted(spec.atmosphere.profile, key=lambda level: level.altitude)
    z = [level.altitude for level in levels]
    velocity = np.array([(level.wind_east, level.wind_north, level.wind_up) for level in levels])
    return np.column_stack([np.interp(spec.site.elevation + height, z, component) for component in velocity.T])


class DiscreteGusts(nn.Module):
    """Sum of one-minus-cosine gusts, each fixed to a layer of air.

    ``u = V/2 (1 - cos(2 pi x))`` for ``x`` from 0 to 1 through the layer: the shape of
    14 CFR 25.341, whose gradient distance is half of ``thickness``. Evaluated exactly
    instead of being tabulated, because a layer may be thinner than the table spacing.
    """

    def __init__(self, gusts: list[Gust]):
        super().__init__()
        buffer = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)  # noqa: E731
        velocity = np.stack([g.speed * blowing_from(g.from_deg) for g in gusts])
        self.register_buffer("start", buffer([[g.altitude for g in gusts]]))
        self.register_buffer("rate", buffer([[2 * math.pi / g.thickness for g in gusts]]))
        self.register_buffer("amplitude", buffer(velocity.T / 2))

    def forward(self, height: Tensor) -> Tensor:
        """Gust velocity (B, 3) at ``height`` (B, 1) metres above the launch site."""
        phase = ((height - self.start) * self.rate).clamp(0.0, 2 * math.pi)
        return nn.functional.linear(1.0 - phase.cos(), self.amplitude)
