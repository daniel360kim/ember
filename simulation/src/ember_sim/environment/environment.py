"""The air, wind and gravity a rocket meets, compiled from an ``EnvironmentSpec``.

Everything that depends only on height is computed once in numpy and stored in one table, so
a sample costs a single lookup. The table is uniform in ``asinh(height / 20 m)``: a few
centimetres between rows at the ground, where wind shear is strong, 2 m at 1 km and 20 m at
10 km. Pressure and density are stored as logarithms, which are nearly linear in height.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from ..core.constants import G0, GAMMA_AIR, R_AIR
from ..core.interp import Table1D
from ..core.params import EpisodeParams
from ..core.types import AirState
from ..spec.environment import EnvironmentSpec
from .atmosphere import air_column
from .gravity import earth_rate_enu, normal_gravity
from .turbulence import FrozenTurbulence, relative_intensity, scale_lengths
from .wind import DiscreteGusts, mean_wind

# Table rows: uniform in asinh(height / _STRETCH), with one exactly at the ground, where the
# wind profile has its kink. From 990 m below the site to 200 km above; held beyond.
_STRETCH = 20.0                 # m
_ROWS = np.arange(-2600, 5601) * np.arcsinh(200e3 / _STRETCH) / 5600

# Sutherland's law with the constants of the 1976 standard.
_SUTHERLAND_BETA = 1.458e-6     # kg/(m s K^0.5)
_SUTHERLAND_S = 110.4           # K


def build_environment(spec: EnvironmentSpec) -> "Environment":
    """Compile a validated spec into the model the plant samples."""
    return Environment(spec)


class Environment(nn.Module):
    """Satisfies ``dynamics.interfaces.EnvironmentModel``.

    Attributes:
        elevation: launch site height above mean sea level, m. ``pos_w`` z is above the site.
        earth_rate_w: (3,) rad/s, Earth rotation in ENU, zeros when switched off.
        turbulence: :class:`FrozenTurbulence` or None.
    """

    def __init__(self, spec: EnvironmentSpec):
        super().__init__()
        self.elevation = float(spec.site.elevation)
        height = _STRETCH * np.sinh(_ROWS)
        air = air_column(spec.atmosphere, self.elevation, self.elevation + height)
        gravity = np.zeros((len(height), 3))
        gravity[:, 2] = -G0 if spec.gravity == "constant" else -normal_gravity(spec.site.latitude_deg, self.elevation + height)
        columns = [np.log(air.pressure), np.log(air.density), air.temperature, air.virtual_temperature, mean_wind(spec, height), gravity]
        self._split = [2, 2, 3, 3]  # how ``sample`` takes a row apart again

        self.gusts = DiscreteGusts(spec.gusts) if spec.gusts else None
        self.turbulence = FrozenTurbulence(spec) if spec.turbulence.model != "none" else None
        if self.turbulence is not None:
            columns.append(self.turbulence.height_factors(height))
            self._split.append(self.turbulence.columns)
        self.table = Table1D(_ROWS, np.column_stack(columns))
        rate = earth_rate_enu(spec.site.latitude_deg) if spec.earth_rotation else np.zeros(3)
        self.register_buffer("earth_rate_w", torch.as_tensor(rate, dtype=torch.float64))

    def sample(self, t: Tensor, pos_w: Tensor, ep: EpisodeParams) -> AirState:
        """Air, wind and gravity at time ``t`` (B, 1) and position ``pos_w`` (B, 3).

        ``temperature_offset`` acts on the speed of sound and viscosity only. Density has its
        own multiplier, so the two can be dispersed or identified independently.
        """
        height = pos_w[:, 2:3]
        row = self.table(torch.asinh(height / _STRETCH))
        logarithms, temperatures, mean, gravity, *gust_factors = row.split(self._split, dim=-1)
        pressure, density = logarithms.exp().split(1, dim=-1)
        temperature, virtual = (temperatures + ep.temperature_offset).split(1, dim=-1)
        wind = mean * ep.wind_scale + ep.wind_offset
        if self.gusts is not None:
            wind = wind + self.gusts(height)
        if self.turbulence is not None:
            wind = wind + self.turbulence(*gust_factors, t, pos_w, ep)
        return AirState(
            density=density * ep.density_scale,
            pressure=pressure,
            temperature=temperature,
            sound_speed=(GAMMA_AIR * R_AIR * virtual).sqrt(),
            viscosity=_SUTHERLAND_BETA * temperature * temperature.sqrt() / (temperature + _SUTHERLAND_S),
            wind_w=wind,
            gravity_w=gravity,
        )


def profile_table(environment: Environment, heights: np.ndarray, ep: EpisodeParams | None = None) -> dict[str, np.ndarray]:
    """Environment against height, for plots and reports.

    Read back through ``Environment.sample``, so a plot shows what the rocket flies in. Wind
    includes discrete gusts but not turbulence, whose statistics are separate columns.

    Args:
        heights: (N,) metres above the launch site.
        ep: one row of episode parameters, nominal when omitted.

    Returns:
        SI arrays of length N keyed by quantity; ``wind_from_deg`` is a compass direction.
        The ``gust_*`` columns are present only when the environment has turbulence.
    """
    heights = np.atleast_1d(np.asarray(heights, float))
    like = environment.earth_rate_w
    if ep is None:
        ep = EpisodeParams.nominal(1, device=like.device, dtype=like.dtype)
    pos = torch.as_tensor(heights, dtype=like.dtype, device=like.device)[:, None] * like.new_tensor([[0.0, 0.0, 1.0]])
    with torch.no_grad():
        calm = ep.index([0] * len(heights)).replace(turbulence_scale=0.0)
        air = environment.sample(torch.zeros_like(pos[:, :1]), pos, calm)
    out = {"height": heights, "altitude": environment.elevation + heights}
    for name in ("temperature", "pressure", "density", "sound_speed", "viscosity"):
        out[name] = getattr(air, name)[:, 0].cpu().numpy()
    out["gravity"] = -air.gravity_w[:, 2].cpu().numpy()
    east, north, up = air.wind_w.T.cpu().numpy()
    out["wind_east"], out["wind_north"], out["wind_up"] = east, north, up
    out["wind_speed"] = np.hypot(east, north)
    out["wind_from_deg"] = np.degrees(np.arctan2(-east, -north)) % 360
    if (gusts := environment.turbulence) is not None:
        sigma = float(gusts.sigma(ep)[0])
        horizontal, vertical = relative_intensity(heights, gusts.reference_height)
        out["gust_sigma_horizontal"], out["gust_sigma_vertical"] = sigma * horizontal, sigma * vertical
        out["gust_length_horizontal"], out["gust_length_vertical"] = scale_lengths(gusts.model, heights)
    return out
