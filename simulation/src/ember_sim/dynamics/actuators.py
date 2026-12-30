"""Gimbal servo dynamics."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..core.params import EpisodeParams
from ..spec.vehicle import Gimbal, PolarMount


def rotation(mount: PolarMount) -> tuple[float, tuple[float, float]]:
    """Where a polar mount rests, rad from body x toward body y, and how far it turns from there to either stop."""
    low, high = map(math.radians, mount.range_deg)
    rest = min(max(0.0, low), high)
    return rest, (low - rest, high - rest)


def gimbal_servo(spec: Gimbal) -> "GimbalServo":
    return PolarServo(spec) if spec.mount.type == "polar" else GimbalServo(spec)


class GimbalServo(nn.Module):
    """Position servo per axis: position loop, rate limit, rate loop.

    In its linear range the second-order model is exactly
    ``d'' = wn^2 (cmd - d) - 2 zeta wn d'``; limiting the *rate reference* rather than the
    state keeps the right-hand side Lipschitz, so adaptive steps and gradients behave.
    Free play, quantization and transport delay act on the command stream between control
    ticks and live in the closed loop (``sim``), not here.

    The first-order model is v1's. Its speed jumps with the command, which would take an infinite
    torque, so the airframe's reaction to the accelerating motor is left out with it.
    """

    polar = False
    spin_inertia = 0.0      # kg m^2 that turns about the axis of the rocket

    def __init__(self, spec: Gimbal):
        super().__init__()
        self.spec = spec
        self.limit = math.radians(spec.limit_deg)
        self.rate_limit = math.radians(spec.rate_limit_deg_s) if spec.rate_limit_deg_s else float("inf")
        self.accel_limit = math.radians(spec.accel_limit_deg_s2) if spec.accel_limit_deg_s2 else float("inf")
        self.first_order = spec.model == "first_order"
        self._set_stops((-self.limit, self.limit), (-self.limit, self.limit))
        self.register_buffer("zero", torch.tensor([[math.radians(a) for a in spec.zero_deg]], dtype=torch.float64))
        self.register_buffer("travel", torch.tensor([spec.travel], dtype=torch.float64))

    def _set_stops(self, *ends: tuple[float, float]) -> None:
        """Between which angles each servo moves, rad."""
        self.register_buffer("lowest", torch.tensor([[low for low, _ in ends]], dtype=torch.float64))
        self.register_buffer("highest", torch.tensor([[high for _, high in ends]], dtype=torch.float64))

    def held(self, angle: Tensor) -> Tensor:
        """The angles (B, 2) of the servos, no further than their stops."""
        return torch.minimum(torch.maximum(angle, self.lowest), self.highest)

    def gain(self, ep: EpisodeParams) -> Tensor:
        """(B, 2) how far the nozzle turns for each radian that the servos do."""
        return self.travel * ep.gimbal_gain

    def nozzle(self, angle: Tensor, ep: EpisodeParams) -> Tensor:
        """(B, 2) where the linkage puts the nozzle, rad, with the servos at ``angle``."""
        return self.deflection(angle) * self.gain(ep) + self.zero + ep.gimbal_bias

    def deflection(self, angle: Tensor) -> Tensor:
        """(B, 2) toward body x and y, rad, through a perfect linkage."""
        return angle

    def motion(self, angle: Tensor, rate: Tensor, accel: Tensor, ep: EpisodeParams) -> tuple[Tensor, Tensor]:
        """Angular rate and acceleration of the nozzle toward body x and y, for those of the servos."""
        gain = self.gain(ep)
        return rate * gain, accel * gain

    def longest_travel(self) -> float:
        """s from stop to stop."""
        return 2.0 * self.limit / self.rate_limit

    def rates(self, angle: Tensor, rate: Tensor, command: Tensor, ep: EpisodeParams) -> tuple[Tensor, Tensor]:
        """Time derivatives of (deflection, deflection rate)."""
        return self._follow(angle, rate, command.clamp(-self.limit, self.limit), ep, self.spec.time_constant, self.spec.damping_ratio, self.rate_limit, self.accel_limit)

    def _follow(self, angle: Tensor, rate: Tensor, cmd: Tensor, ep: EpisodeParams, time_constant: float, zeta: float, rate_limit: float,
                accel_limit: float = math.inf) -> tuple[Tensor, Tensor]:
        tau = time_constant * ep.gimbal_tau_scale
        r_max = rate_limit * ep.gimbal_rate_scale
        if self.first_order:
            want = (cmd - angle) / tau
            return want.clamp(-r_max, r_max), rate * 0.0
        want = ((cmd - angle) / (2.0 * zeta * tau)).clamp(-r_max, r_max)
        acc = (2.0 * zeta / tau) * (want - rate)
        if math.isfinite(accel_limit):
            acc = acc.clamp(-accel_limit, accel_limit)
        return rate, acc


class PolarServo(GimbalServo):
    """The servos of a mount that one of them turns about the axis of the rocket and in which the other tilts the motor.

    The angles are (rotation from where it rests, tilt to either side). ``sim.loop`` works them out from the deflection that
    a controller wants. At rest both are zero, as with crossed axes. The mount rests where it tilts the motor along body x,
    or at the stop next to that.
    """

    polar = True

    def __init__(self, spec: Gimbal):
        super().__init__(spec)
        self.rest, self.turned = rotation(spec.mount)
        self.spin_inertia = spec.mount.spin_inertia
        self.turn_limit = math.radians(spec.mount.rate_limit_deg_s)
        self._set_stops(self.turned, (-self.limit, self.limit))

    def _plane(self, angle: Tensor) -> tuple[Tensor, Tensor]:
        """Unit vectors in which the motor tilts, and at right angles to it, where it goes when the mount turns."""
        heading = angle[:, :1] + self.rest
        c, s = heading.cos(), heading.sin()
        return torch.cat([c, s], dim=-1), torch.cat([-s, c], dim=-1)

    def deflection(self, angle: Tensor) -> Tensor:
        return angle[:, 1:] * self._plane(angle)[0]

    def motion(self, angle: Tensor, rate: Tensor, accel: Tensor, ep: EpisodeParams) -> tuple[Tensor, Tensor]:
        along, across = self._plane(angle)
        tilt, (turning, tilting), (turning_dot, tilting_dot) = angle[:, 1:], rate.split(1, dim=-1), accel.split(1, dim=-1)
        gain = self.gain(ep)
        velocity = tilting * along + tilt * turning * across
        change = (tilting_dot - tilt * turning**2) * along + (2.0 * tilting * turning + tilt * turning_dot) * across
        return velocity * gain, change * gain

    def longest_travel(self) -> float:
        return max(super().longest_travel(), (self.turned[1] - self.turned[0]) / self.turn_limit)

    def rates(self, angle: Tensor, rate: Tensor, command: Tensor, ep: EpisodeParams) -> tuple[Tensor, Tensor]:
        spec, mount = self.spec, self.spec.mount
        (turned, tilt), (turning, tilting), (to, by) = angle.split(1, dim=-1), rate.split(1, dim=-1), command.split(1, dim=-1)
        turn = self._follow(turned, turning, to.clamp(*self.turned), ep, mount.time_constant, mount.damping_ratio, self.turn_limit)
        lean = self._follow(tilt, tilting, by.clamp(-self.limit, self.limit), ep, spec.time_constant, spec.damping_ratio, self.rate_limit, self.accel_limit)
        return torch.cat([turn[0], lean[0]], dim=-1), torch.cat([turn[1], lean[1]], dim=-1)
