"""What a policy sees.

Every feature comes from the navigation state, the reference and what the flight software itself
remembers, never from the simulator's truth, so the flight computer can compute all of them. Each
is divided by a fixed scale that brings an ordinary flight to about one. Fixed scales, unlike
running statistics, mean the same in every checkpoint and leave nothing to copy to the firmware.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import torch
from torch import Tensor, nn

from ..control.base import NavState, Reference
from ..core.math3d import quat_error

INTEGRAL_LIMIT = 0.5    # rad s, clamp on the integrated attitude error


@dataclass
class Signals:
    """What features are computed from, at one control tick."""

    nav: NavState
    ref: Reference
    error: Tensor           # (B, 2) rad, rotation about body x and y that would restore the reference
    integral: Tensor        # (B, 2) rad s
    action: Tensor          # (B, A) the previous action
    burn: Tensor            # (B, 1) fraction of the burn of the steered motor that has passed
    mount: Tensor | None = None     # (B, 2) rad, rotation asked of a polar mount: from body x, and from the middle of its range


@dataclass(frozen=True)
class FeatureDef:
    parts: tuple[str, ...]  # one label per number; empty means one per action channel
    scale: float            # divides the value
    unit: str
    doc: str
    value: Callable[[Signals], Tensor]


def heading_axes(quat: Tensor, v_w: Tensor) -> Tensor:
    """World vectors (B, 3) in axes that roll with the rocket but stay level.

    They coincide with the body axes while the rocket stands straight, so "drifting toward +x"
    tells a policy which way to push whatever the heading, and tilt does not mix the large
    vertical component into the horizontal ones.
    """
    z, w = quat[:, 2:3], quat[:, 3:4]
    n = z * z + w * w + 1e-12
    cosine, sine = (w * w - z * z) / n, 2.0 * z * w / n
    x, y, up = v_w.split(1, dim=-1)
    return torch.cat([cosine * x + sine * y, cosine * y - sine * x, up], dim=-1)


def mount_axes(s: Signals, v: Tensor) -> Tensor:
    """Components (B, 2) of a rotation vector about body x and y: about the axis the motor tilts around now, and about the one across.

    The motor tilts toward the direction ``r`` of body x and y, which turns the rocket about the axis at right angles to it.
    """
    c, sn = s.mount[:, :1].cos(), s.mount[:, :1].sin()
    x, y = v[:, :1], v[:, 1:2]
    return torch.cat([y * c - x * sn, x * c + y * sn], dim=-1)


#: What only a rocket with a polar mount can tell.
MOUNT_FEATURES = ("mount_rotation", "mount_attitude_error", "mount_body_rate", "mount_attitude_integral")

#: All features a policy can ask for (``PolicyNetSpec.observations``).
FEATURES: dict[str, FeatureDef] = {
    "attitude_error": FeatureDef(("x", "y"), math.radians(10.0), "rad", "rotation from the actual to the reference attitude, body axes", lambda s: s.error),
    "body_rate": FeatureDef(("x", "y", "z"), 1.0, "rad/s", "angular rate, body axes", lambda s: s.nav.omega),
    "attitude_integral": FeatureDef(("x", "y"), 0.1, "rad s", f"time integral of attitude_error, held within {INTEGRAL_LIMIT} rad s", lambda s: s.integral),
    "previous_action": FeatureDef((), 1.0, "", "what the policy put out one tick earlier", lambda s: s.action),
    "time": FeatureDef(("",), 10.0, "s", "time since the launch command", lambda s: s.nav.time),
    "burn_fraction": FeatureDef(("",), 1.0, "", "share of the nominal burn that has passed, 0 before ignition and 1 after burnout", lambda s: s.burn),
    "altitude": FeatureDef(("",), 50.0, "m", "height", lambda s: s.nav.altitude),
    "vertical_speed": FeatureDef(("",), 20.0, "m/s", "climb rate", lambda s: s.nav.velocity[:, 2:3]),
    "velocity": FeatureDef(("x", "y", "up"), 10.0, "m/s", "velocity, heading axes", lambda s: heading_axes(s.nav.quat, s.nav.velocity)),
    "position": FeatureDef(("x", "y", "up"), 10.0, "m", "position relative to the pad, heading axes", lambda s: heading_axes(s.nav.quat, s.nav.position)),
    "specific_force": FeatureDef(("x", "y", "z"), 20.0, "m/s^2", "accelerometer reading, body axes", lambda s: s.nav.accel),
    "reference_rate": FeatureDef(("x", "y"), 1.0, "rad/s", "body rate the reference turns at", lambda s: s.ref.omega[:, :2]),
    "mount_rotation": FeatureDef(("",), math.radians(90.0), "rad", "rotation asked of a polar mount, from the middle of its range", lambda s: s.mount[:, 1:2]),
    "mount_attitude_error": FeatureDef(("in", "across"), math.radians(10.0), "rad", "attitude_error that the mount can correct as it stands, and the rest", lambda s: mount_axes(s, s.error)),
    "mount_body_rate": FeatureDef(("in", "across"), 1.0, "rad/s", "body_rate that the mount can change as it stands, and the rest", lambda s: mount_axes(s, s.nav.omega)),
    "mount_attitude_integral": FeatureDef(("in", "across"), 0.1, "rad s", "attitude_integral, split in the same way", lambda s: mount_axes(s, s.integral)),
}


class Observer(nn.Module):
    """``obs, memory = observer(nav, ref, burn, memory)``.

    An observation is the scaled features of this tick followed by those of the ``history - 1``
    ticks before, newest first. Ticks before the start of the episode count as zeros, which is
    what an empty buffer on the flight computer holds.

    The memory holds the previous action, the integrated attitude error and the past features;
    :meth:`remember` puts the action in once the policy has chosen it.

    Attributes:
        size: numbers in an observation.
        labels: name of every number, such as ``body_rate.x`` or ``body_rate.x@-1`` one tick ago.
        scales: what the numbers of one tick are divided by, by label.
    """

    def __init__(self, features: Sequence[str], *, actions: int, dt: float, history: int = 1):
        super().__init__()
        if not features:
            raise ValueError("a policy needs at least one observation; add some to policy.observations")
        self.features, self.history, self.dt = tuple(dict.fromkeys(features)), history, dt
        self.scales = {
            f"{name}.{part}".rstrip("."): FEATURES[name].scale
            for name in self.features for part in FEATURES[name].parts or map(str, range(actions))
        }
        self.labels = [label + (f"@-{age}" if age else "") for age in range(history) for label in self.scales]
        self.size = len(self.labels)
        self.register_buffer("gain", 1.0 / torch.tensor([list(self.scales.values())], dtype=torch.float64))
        self._memory = [actions, 2, self.size - len(self.scales)]
        self.memory_size = sum(self._memory)

    def adopt(self, scales: Mapping[str, float]) -> None:
        """Use the scales a policy was trained with, should those in :data:`FEATURES` have changed since."""
        if list(scales) != list(self.scales):
            raise ValueError(f"the policy was trained on {', '.join(scales)}, but this program would show it {', '.join(self.scales)}")
        self.scales = dict(scales)
        self.gain = 1.0 / self.gain.new_tensor([list(scales.values())])

    def forward(self, nav: NavState, ref: Reference, burn: Tensor, memory: Tensor, mount: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """``burn`` (B, 1) is the fraction of the burn that has passed, ``mount`` that of :class:`Signals`."""
        action, integral, past = memory.split(self._memory, dim=-1)
        error = 2.0 * quat_error(nav.quat, ref.quat)[:, :2]
        integral = (integral + self.dt * error).clamp(-INTEGRAL_LIMIT, INTEGRAL_LIMIT)
        signals = Signals(nav, ref, error, integral, action, burn, mount)
        now = torch.cat([FEATURES[name].value(signals) for name in self.features], dim=-1) * self.gain
        obs = torch.cat([now, past], dim=-1)
        return obs, torch.cat([action, integral, obs[:, : past.shape[1]]], dim=-1)

    def remember(self, action: Tensor, memory: Tensor) -> Tensor:
        return torch.cat([action, memory[:, action.shape[1]:]], dim=-1)
