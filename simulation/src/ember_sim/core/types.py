"""Data passed between subsystems inside one dynamics evaluation.

All tensors are batch-first. Suffix ``_w`` is the world (ENU) frame, ``_b`` the body
frame. Body-frame points are measured from the aft end of the vehicle along +z (nose).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import Tensor


@dataclass
class AirState:
    density: Tensor       # (B, 1) kg/m^3
    pressure: Tensor      # (B, 1) Pa
    temperature: Tensor   # (B, 1) K
    sound_speed: Tensor   # (B, 1) m/s
    viscosity: Tensor     # (B, 1) Pa s, dynamic
    wind_w: Tensor        # (B, 3) m/s, velocity OF the air (mean + gust)
    gravity_w: Tensor     # (B, 3) m/s^2


@dataclass
class PropulsionState:
    """Motors, vectorized over K motors."""

    thrust: Tensor        # (B, K) N, ambient-pressure corrected, >= 0
    mdot: Tensor          # (B, K) kg/s of exhaust, >= 0
    prop_mass: Tensor     # (B, K) kg remaining
    prop_cg_z: Tensor     # (B, K) m, propellant CG along the motor axis from the motor aft end
    prop_cg_rate: Tensor  # (B, K) m/s
    prop_inertia: Tensor  # (B, K, 2) kg m^2 about own CG: (transverse, axial)
    prop_inertia_rate: Tensor  # (B, K, 2)
    burning: Tensor       # (B, K) fraction of the nozzle exit filled by exhaust, 0 to 1; use burn_time to detect burnout


@dataclass
class MassState:
    mass: Tensor          # (B, 1) kg
    cg: Tensor            # (B, 3) m, body frame from the aft end
    cg_rate: Tensor       # (B, 3) m/s, motion of the CG relative to the airframe
    inertia: Tensor       # (B, 3, 3) kg m^2 about the CG
    inertia_rate: Tensor  # (B, 3, 3) from propellant burn


@dataclass
class Loads:
    """A force and the moment it produces about the vehicle CG, both in body axes."""

    force_b: Tensor       # (B, 3) N
    moment_b: Tensor      # (B, 3) N m
    aux: dict[str, Tensor] = field(default_factory=dict)

    def __add__(self, other: "Loads") -> "Loads":
        return Loads(self.force_b + other.force_b, self.moment_b + other.moment_b, {**self.aux, **other.aux})


@dataclass
class PlantOutput:
    """Everything known at one instant; sensors and logging read this."""

    xdot: Tensor
    air: AirState
    mass: MassState
    propulsion: PropulsionState
    aero: Loads
    thrust: Loads
    accel_w: Tensor         # (B, 3) m/s^2, rate of change of the velocity state
    omega_dot: Tensor       # (B, 3) body angular acceleration
    specific_force_b: Tensor  # (B, 3) non-gravitational acceleration at the CG (what an ideal IMU there reads)
    aux: dict[str, Tensor] = field(default_factory=dict)
