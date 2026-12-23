"""Attitude references for every type of :class:`~ember_sim.spec.control.GuidanceSpec`.

All of them say where the nose should point and leave the roll angle alone, because a gimbal cannot
control it: the reference is the attitude reached from the present one by the shortest turn. The
error seen by a controller is then a pure tilt, whatever the rocket has rolled.

A reference that moves also gives the body rate that goes with the motion, in the axes of the
vehicle, so a controller can damp the difference and does not fight the manoeuvre.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.interpolate import CubicHermiteSpline
from torch import Tensor

from ..core.interp import pchip_slopes
from ..core.math3d import body_axis_w, cross, dot, quat_from_two_vectors, quat_mul, quat_rotate, quat_rotate_inv
from ..spec.control import AttitudeKnot, GuidanceSpec
from .base import NavState, Reference
from .guidance_base import Guidance, HoldVertical


def build_guidance(spec: GuidanceSpec) -> Guidance:
    if spec.type == "launch_attitude":
        return HoldLaunchAttitude()
    if spec.type == "attitude_profile":
        return AttitudeProfile(spec.profile)
    if spec.type == "return_to_pad":
        return ReturnToPad(spec.position_gain, spec.velocity_gain, math.radians(spec.max_lean_deg))
    return HoldVertical()


def point_nose(quat: Tensor, direction_w: Tensor) -> Tensor:
    """The attitude nearest to ``quat`` whose nose points along ``direction_w`` (B, 3)."""
    return quat_mul(quat_from_two_vectors(body_axis_w(quat), direction_w), quat)


def lean_direction(lean: Tensor, lean_rate: Tensor) -> tuple[Tensor, Tensor]:
    """Nose direction for a lean vector, and the angular velocity (rad/s) of its motion, both ENU.

    The lean vector (B, 2) points east and north, where the nose tips to, and is as long as the
    tilt in radians. Unlike tilt and azimuth it has no singular point at the vertical.
    """
    tilt2 = dot(lean, lean)
    tilt = torch.sqrt(tilt2 + 1e-12)
    ratio, up = torch.sinc(tilt / math.pi), torch.cos(tilt)     # sin(tilt) / tilt
    turning = dot(lean, lean_rate)
    direction = torch.cat([lean * ratio, up], dim=-1)
    # d(ratio)/dt = (cos - ratio) / tilt^2 * turning; the offset only matters where the term vanishes.
    change = torch.cat([lean_rate * ratio + lean * turning * (up - ratio) / (tilt2 + 1e-9), -turning * ratio], dim=-1)
    return direction, cross(direction, change)


def follow(nav: NavState, lean: Tensor, lean_rate: Tensor) -> Reference:
    direction, turn_w = lean_direction(lean, lean_rate)
    return Reference(point_nose(nav.quat, direction), quat_rotate_inv(nav.quat, turn_w))


class HoldLaunchAttitude(Guidance):
    """Nose where it pointed at launch, for a tilted rail."""

    def forward(self, nav: NavState, launch_quat: Tensor) -> Reference:
        return Reference(point_nose(nav.quat, body_axis_w(launch_quat)), torch.zeros_like(nav.omega))


class AttitudeProfile(Guidance):
    """Tilt and azimuth against time.

    The lean vector is interpolated by monotone cubics. The tilt does not overshoot the knots, the
    azimuth goes the short way round, and the motion starts and ends at rest, so the rate has no
    jumps. The first and last attitude are held before and after the schedule.
    """

    def __init__(self, knots: list[AttitudeKnot]):
        super().__init__()
        if not knots:
            raise ValueError("guidance 'attitude_profile' needs at least one entry in its profile")
        time = np.array([k.time for k in knots])
        if np.any(np.diff(time) <= 0):
            raise ValueError("the times of the attitude profile must increase from entry to entry")
        tilt, azimuth = np.radians([k.tilt_deg for k in knots]), np.radians([k.azimuth_deg for k in knots])
        lean = np.column_stack([tilt * np.sin(azimuth), tilt * np.cos(azimuth)])
        if len(knots) == 1:
            time, lean = np.array([time[0], time[0] + 1.0]), np.repeat(lean, 2, axis=0)
        slopes = pchip_slopes(time, lean)
        slopes[0] = slopes[-1] = 0.0
        # Cubic of each interval in the time since its start, highest power first: (interval, power, 2)
        cubics = CubicHermiteSpline(time, lean, slopes).c.transpose(1, 0, 2)
        self.register_buffer("time", torch.as_tensor(time, dtype=torch.float64))
        self.register_buffer("cubics", torch.as_tensor(cubics, dtype=torch.float64))

    def forward(self, nav: NavState, launch_quat: Tensor) -> Reference:
        t = nav.time.clamp(self.time[0], self.time[-1])
        i = (torch.searchsorted(self.time, t[:, 0].detach().contiguous(), right=True) - 1).clamp(0, len(self.time) - 2)
        s = t - self.time[i].unsqueeze(-1)
        c3, c2, c1, c0 = self.cubics[i].unbind(1)
        return follow(nav, ((c3 * s + c2) * s + c1) * s + c0, (3 * c3 * s + 2 * c2) * s + c1)


class ReturnToPad(Guidance):
    """Lean against horizontal position and velocity, so that thrust pushes the rocket back over the pad.

    The lean approaches its limit smoothly. It needs an estimator that knows the horizontal motion.
    """

    def __init__(self, position_gain: float, velocity_gain: float, max_lean: float):
        """Gains in rad/m and rad s/m, ``max_lean`` in rad."""
        super().__init__()
        self.position_gain, self.velocity_gain, self.max_lean = position_gain, velocity_gain, max_lean

    def forward(self, nav: NavState, launch_quat: Tensor) -> Reference:
        velocity = nav.velocity[:, :2]
        acceleration = quat_rotate(nav.quat, nav.accel)[:, :2]      # gravity has no part in it
        wish = -self.position_gain * nav.position[:, :2] - self.velocity_gain * velocity
        wish_rate = -self.position_gain * velocity - self.velocity_gain * acceleration
        size2 = self.max_lean**2 + dot(wish, wish) + 1e-12
        share = self.max_lean / torch.sqrt(size2)
        share_rate = -share * dot(wish, wish_rate) / size2
        return follow(nav, share * wish, share * wish_rate + share_rate * wish)
