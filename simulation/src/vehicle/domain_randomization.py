"""Domain randomization: episode-level plant perturbations for sim-to-real training.

Nominal vehicle YAML stays untouched. Each episode samples an
``EpisodePerturbation`` and applies it through component ``set_perturbation``
hooks. Identity perturbations are a no-op so tests/eval keep the baseline plant.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
import yaml


def _as_range(value: Any) -> tuple[float, float] | None:
    """Parse ``[lo, hi]``, ``null``, or a single number (→ symmetric ±)."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return (-v, v) if v >= 0 else (v, -v)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        lo, hi = float(value[0]), float(value[1])
        return (lo, hi) if lo <= hi else (hi, lo)
    raise ValueError(f"Expected null, number, or [lo, hi], got {value!r}")


def _uniform(
    batch: int,
    lo: float,
    hi: float,
    generator: torch.Generator | None,
    *,
    shape: tuple[int, ...] = (1,),
) -> torch.Tensor:
    out_shape = (batch, *shape)
    u = torch.rand(out_shape, generator=generator)
    return lo + (hi - lo) * u


@dataclass(frozen=True)
class DomainRandomizationConfig:
    """Parsed DR ranges. ``enabled=False`` always samples identity."""

    enabled: bool = False
    seed: int | None = None

    # Wind: horizontal speed magnitude [lo,hi]; vertical half-range → U(-v, v)
    wind_horizontal_speed_mps: tuple[float, float] | None = None
    wind_vertical_speed_mps: float | None = None

    thrust_scale: tuple[float, float] | None = None
    thrust_time_scale: tuple[float, float] | None = None
    ignition_delay_s: tuple[float, float] | None = None

    gimbal_tau_scale: tuple[float, float] | None = None
    gimbal_rate_limit_deg_s: tuple[float, float] | None = None
    gimbal_misalign_deg: float | None = None  # per-axis U(-a, a)
    gimbal_bias_deg: float | None = None

    airframe_mass_scale: tuple[float, float] | None = None
    cg_offset_m: float | None = None  # per-axis U(-a, a)

    aero_density_scale: tuple[float, float] | None = None
    aero_drag_scale: tuple[float, float] | None = None
    aero_normal_scale: tuple[float, float] | None = None
    aero_damping_scale: tuple[float, float] | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> DomainRandomizationConfig:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def disabled(cls) -> DomainRandomizationConfig:
        return cls(enabled=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DomainRandomizationConfig:
        wind = data.get("wind") or {}
        thrust = data.get("thrust") or {}
        gimbal = data.get("gimbal") or {}
        mass = data.get("mass") or {}
        aero = data.get("aero") or {}

        vert = wind.get("vertical_speed_mps")
        if isinstance(vert, (list, tuple)):
            # Allow [0, v] meaning half-range v, or use max abs
            vert = max(abs(float(vert[0])), abs(float(vert[1])))

        misalign = gimbal.get("misalign_deg")
        if isinstance(misalign, (list, tuple)):
            misalign = max(abs(float(misalign[0])), abs(float(misalign[1])))

        bias = gimbal.get("bias_deg")
        if isinstance(bias, (list, tuple)):
            bias = max(abs(float(bias[0])), abs(float(bias[1])))

        cg = mass.get("cg_offset_m")
        if isinstance(cg, (list, tuple)):
            cg = max(abs(float(cg[0])), abs(float(cg[1])))

        return cls(
            enabled=bool(data.get("enabled", False)),
            seed=data.get("seed"),
            wind_horizontal_speed_mps=_as_range(wind.get("horizontal_speed_mps")),
            wind_vertical_speed_mps=float(vert) if vert is not None else None,
            thrust_scale=_as_range(thrust.get("scale")),
            thrust_time_scale=_as_range(thrust.get("time_scale")),
            ignition_delay_s=_as_range(thrust.get("ignition_delay_s")),
            gimbal_tau_scale=_as_range(gimbal.get("tau_scale")),
            gimbal_rate_limit_deg_s=_as_range(gimbal.get("rate_limit_deg_s")),
            gimbal_misalign_deg=float(misalign) if misalign is not None else None,
            gimbal_bias_deg=float(bias) if bias is not None else None,
            airframe_mass_scale=_as_range(mass.get("airframe_scale")),
            cg_offset_m=float(cg) if cg is not None else None,
            aero_density_scale=_as_range(aero.get("density_scale")),
            aero_drag_scale=_as_range(aero.get("drag_scale")),
            aero_normal_scale=_as_range(aero.get("normal_scale")),
            aero_damping_scale=_as_range(aero.get("damping_scale")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serializable snapshot for run logging."""
        out: dict[str, Any] = {"enabled": self.enabled, "seed": self.seed}
        if self.wind_horizontal_speed_mps is not None or self.wind_vertical_speed_mps is not None:
            out["wind"] = {
                "horizontal_speed_mps": list(self.wind_horizontal_speed_mps)
                if self.wind_horizontal_speed_mps
                else None,
                "vertical_speed_mps": self.wind_vertical_speed_mps,
            }
        if any(
            x is not None
            for x in (self.thrust_scale, self.thrust_time_scale, self.ignition_delay_s)
        ):
            out["thrust"] = {
                "scale": list(self.thrust_scale) if self.thrust_scale else None,
                "time_scale": list(self.thrust_time_scale) if self.thrust_time_scale else None,
                "ignition_delay_s": list(self.ignition_delay_s) if self.ignition_delay_s else None,
            }
        if any(
            x is not None
            for x in (
                self.gimbal_tau_scale,
                self.gimbal_rate_limit_deg_s,
                self.gimbal_misalign_deg,
                self.gimbal_bias_deg,
            )
        ):
            out["gimbal"] = {
                "tau_scale": list(self.gimbal_tau_scale) if self.gimbal_tau_scale else None,
                "rate_limit_deg_s": list(self.gimbal_rate_limit_deg_s)
                if self.gimbal_rate_limit_deg_s
                else None,
                "misalign_deg": self.gimbal_misalign_deg,
                "bias_deg": self.gimbal_bias_deg,
            }
        if self.airframe_mass_scale is not None or self.cg_offset_m is not None:
            out["mass"] = {
                "airframe_scale": list(self.airframe_mass_scale)
                if self.airframe_mass_scale
                else None,
                "cg_offset_m": self.cg_offset_m,
            }
        if any(
            x is not None
            for x in (
                self.aero_density_scale,
                self.aero_drag_scale,
                self.aero_normal_scale,
                self.aero_damping_scale,
            )
        ):
            out["aero"] = {
                "density_scale": list(self.aero_density_scale)
                if self.aero_density_scale
                else None,
                "drag_scale": list(self.aero_drag_scale) if self.aero_drag_scale else None,
                "normal_scale": list(self.aero_normal_scale) if self.aero_normal_scale else None,
                "damping_scale": list(self.aero_damping_scale)
                if self.aero_damping_scale
                else None,
            }
        return out


# Large rate limit ≈ no saturation when DR leaves rate limits unset.
_IDENTITY_RATE_LIMIT_RAD_S = 1.0e6


@dataclass
class EpisodePerturbation:
    """Batched plant offsets for one episode. All tensors are shape (B, …)."""

    wind_world: torch.Tensor  # (B, 3) m/s
    thrust_scale: torch.Tensor  # (B, 1)
    thrust_time_scale: torch.Tensor  # (B, 1)
    ignition_delay_s: torch.Tensor  # (B, 1)
    gimbal_tau_scale: torch.Tensor  # (B, 1)
    gimbal_rate_limit_rad_s: torch.Tensor  # (B, 1)
    gimbal_misalign_rad: torch.Tensor  # (B, 2)
    gimbal_bias_rad: torch.Tensor  # (B, 2)
    airframe_mass_scale: torch.Tensor  # (B, 1)
    cg_offset: torch.Tensor  # (B, 3) m
    aero_density_scale: torch.Tensor  # (B, 1)
    aero_drag_scale: torch.Tensor  # (B, 1)
    aero_normal_scale: torch.Tensor  # (B, 1)
    aero_damping_scale: torch.Tensor  # (B, 1)

    @classmethod
    def identity(cls, batch: int = 1, *, device=None, dtype=torch.float32) -> EpisodePerturbation:
        one = torch.ones(batch, 1, device=device, dtype=dtype)
        zero1 = torch.zeros(batch, 1, device=device, dtype=dtype)
        return cls(
            wind_world=torch.zeros(batch, 3, device=device, dtype=dtype),
            thrust_scale=one.clone(),
            thrust_time_scale=one.clone(),
            ignition_delay_s=zero1.clone(),
            gimbal_tau_scale=one.clone(),
            gimbal_rate_limit_rad_s=torch.full(
                (batch, 1), _IDENTITY_RATE_LIMIT_RAD_S, device=device, dtype=dtype
            ),
            gimbal_misalign_rad=torch.zeros(batch, 2, device=device, dtype=dtype),
            gimbal_bias_rad=torch.zeros(batch, 2, device=device, dtype=dtype),
            airframe_mass_scale=one.clone(),
            cg_offset=torch.zeros(batch, 3, device=device, dtype=dtype),
            aero_density_scale=one.clone(),
            aero_drag_scale=one.clone(),
            aero_normal_scale=one.clone(),
            aero_damping_scale=one.clone(),
        )

    def to_log_dict(self, batch_idx: int = 0) -> dict[str, float]:
        """Flat scalars for metrics.jsonl (first env by default)."""
        i = batch_idx
        return {
            "dr_wind_x": float(self.wind_world[i, 0]),
            "dr_wind_y": float(self.wind_world[i, 1]),
            "dr_wind_z": float(self.wind_world[i, 2]),
            "dr_thrust_scale": float(self.thrust_scale[i, 0]),
            "dr_thrust_time_scale": float(self.thrust_time_scale[i, 0]),
            "dr_ignition_delay_s": float(self.ignition_delay_s[i, 0]),
            "dr_gimbal_tau_scale": float(self.gimbal_tau_scale[i, 0]),
            "dr_gimbal_rate_limit_deg_s": float(
                torch.rad2deg(self.gimbal_rate_limit_rad_s[i, 0])
            ),
            "dr_gimbal_misalign_x_deg": float(torch.rad2deg(self.gimbal_misalign_rad[i, 0])),
            "dr_gimbal_misalign_y_deg": float(torch.rad2deg(self.gimbal_misalign_rad[i, 1])),
            "dr_gimbal_bias_x_deg": float(torch.rad2deg(self.gimbal_bias_rad[i, 0])),
            "dr_gimbal_bias_y_deg": float(torch.rad2deg(self.gimbal_bias_rad[i, 1])),
            "dr_airframe_mass_scale": float(self.airframe_mass_scale[i, 0]),
            "dr_cg_offset_x_m": float(self.cg_offset[i, 0]),
            "dr_cg_offset_y_m": float(self.cg_offset[i, 1]),
            "dr_cg_offset_z_m": float(self.cg_offset[i, 2]),
            "dr_aero_density_scale": float(self.aero_density_scale[i, 0]),
            "dr_aero_drag_scale": float(self.aero_drag_scale[i, 0]),
            "dr_aero_normal_scale": float(self.aero_normal_scale[i, 0]),
            "dr_aero_damping_scale": float(self.aero_damping_scale[i, 0]),
        }


class DomainRandomizer:
    """Samples ``EpisodePerturbation`` from a ``DomainRandomizationConfig``."""

    def __init__(
        self,
        config: DomainRandomizationConfig,
        *,
        generator: torch.Generator | None = None,
    ):
        self.config = config
        self.generator = generator
        if generator is None and config.seed is not None:
            self.generator = torch.Generator()
            self.generator.manual_seed(int(config.seed))

    @classmethod
    def from_yaml(cls, path: str | Path, **kwargs) -> DomainRandomizer:
        return cls(DomainRandomizationConfig.from_yaml(path), **kwargs)

    def sample(self, batch: int = 1, *, device=None, dtype=torch.float32) -> EpisodePerturbation:
        if not self.config.enabled:
            return EpisodePerturbation.identity(batch, device=device, dtype=dtype)

        cfg = self.config
        g = self.generator
        ident = EpisodePerturbation.identity(batch, device=device, dtype=dtype)

        wind = ident.wind_world.clone()
        if cfg.wind_horizontal_speed_mps is not None:
            lo, hi = cfg.wind_horizontal_speed_mps
            speed = _uniform(batch, lo, hi, g, shape=(1,)).to(device=device, dtype=dtype)
            # Random heading in the horizontal plane
            heading = _uniform(batch, 0.0, 2.0 * torch.pi, g, shape=(1,)).to(
                device=device, dtype=dtype
            )
            wind[:, 0:1] = speed * torch.cos(heading)
            wind[:, 1:2] = speed * torch.sin(heading)
        if cfg.wind_vertical_speed_mps is not None:
            v = cfg.wind_vertical_speed_mps
            wind[:, 2:3] = _uniform(batch, -v, v, g, shape=(1,)).to(device=device, dtype=dtype)

        def scale_or_one(r: tuple[float, float] | None) -> torch.Tensor:
            if r is None:
                return torch.ones(batch, 1, device=device, dtype=dtype)
            return _uniform(batch, r[0], r[1], g, shape=(1,)).to(device=device, dtype=dtype)

        def delay_or_zero(r: tuple[float, float] | None) -> torch.Tensor:
            if r is None:
                return torch.zeros(batch, 1, device=device, dtype=dtype)
            return _uniform(batch, r[0], r[1], g, shape=(1,)).to(device=device, dtype=dtype)

        if cfg.gimbal_rate_limit_deg_s is not None:
            lo, hi = cfg.gimbal_rate_limit_deg_s
            rate_deg = _uniform(batch, lo, hi, g, shape=(1,)).to(device=device, dtype=dtype)
            rate_rad = torch.deg2rad(rate_deg)
        else:
            rate_rad = ident.gimbal_rate_limit_rad_s.clone()

        def axis_offset_deg(max_deg: float | None, n_axes: int) -> torch.Tensor:
            if max_deg is None:
                return torch.zeros(batch, n_axes, device=device, dtype=dtype)
            return torch.deg2rad(
                _uniform(batch, -max_deg, max_deg, g, shape=(n_axes,)).to(
                    device=device, dtype=dtype
                )
            )

        if cfg.cg_offset_m is not None:
            a = cfg.cg_offset_m
            cg = _uniform(batch, -a, a, g, shape=(3,)).to(device=device, dtype=dtype)
        else:
            cg = torch.zeros(batch, 3, device=device, dtype=dtype)

        return EpisodePerturbation(
            wind_world=wind,
            thrust_scale=scale_or_one(cfg.thrust_scale),
            thrust_time_scale=scale_or_one(cfg.thrust_time_scale),
            ignition_delay_s=delay_or_zero(cfg.ignition_delay_s),
            gimbal_tau_scale=scale_or_one(cfg.gimbal_tau_scale),
            gimbal_rate_limit_rad_s=rate_rad,
            gimbal_misalign_rad=axis_offset_deg(cfg.gimbal_misalign_deg, 2),
            gimbal_bias_rad=axis_offset_deg(cfg.gimbal_bias_deg, 2),
            airframe_mass_scale=scale_or_one(cfg.airframe_mass_scale),
            cg_offset=cg,
            aero_density_scale=scale_or_one(cfg.aero_density_scale),
            aero_drag_scale=scale_or_one(cfg.aero_drag_scale),
            aero_normal_scale=scale_or_one(cfg.aero_normal_scale),
            aero_damping_scale=scale_or_one(cfg.aero_damping_scale),
        )
