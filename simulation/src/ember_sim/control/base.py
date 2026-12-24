"""The interface every controller implements, classical, learned or compiled firmware.

Controllers see only a :class:`NavState`, the batched equivalent of the firmware's
``ctrl::CtrlInput``: what the flight computer believes, never the simulator's truth.
Internal memory (integrators, filters, network state) is one ``(B, n)`` tensor passed in
and out, so rows can be reset independently and gradients can flow through time.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn


@dataclass
class NavState:
    time: Tensor            # (B, 1) s since launch was detected (since ignition in simulation)
    quat: Tensor            # (B, 4) estimated attitude, body -> world, scalar-last
    omega: Tensor           # (B, 3) bias-corrected body rates, rad/s
    accel: Tensor           # (B, 3) body specific force, m/s^2
    altitude: Tensor        # (B, 1) m above the pad
    velocity: Tensor        # (B, 3) world velocity, m/s (only z is observable with baro plus IMU)
    position: Tensor        # (B, 3) world position relative to the pad, m (x, y need GPS)

    def replace(self, **kw) -> "NavState":
        return replace(self, **kw)

    def detach(self) -> "NavState":
        return NavState(**{k: v.detach() for k, v in self.__dict__.items()})


@dataclass
class Reference:
    quat: Tensor            # (B, 4) attitude to hold
    omega: Tensor           # (B, 3) feed-forward body rate


@dataclass(frozen=True)
class Orders:
    """What a controller has decided besides where the nozzle goes.

    Each is the flight time (B, 1), s, for which it was ordered, ``dynamics.interfaces.NEVER`` until
    then, or None from a controller that does not decide this at all.
    """

    recovery: Tensor | None = None      # open the recovery devices
    ignition: Tensor | None = None      # light the motors whose ignition event is 'command'


class Controller(nn.Module):
    """``u, memory = controller(nav, ref, memory)``.

    ``u`` starts with the commanded nozzle deflection ``(dx, dy)`` in radians (sign
    convention in docs/architecture.md), followed by any extra channels of the plant's
    ``ControlLayout``. Commands are not clamped here; the actuator chain does that.
    """

    #: control period the controller was designed for, s
    dt: float = 0.01
    #: width of the memory tensor
    memory_size: int = 0
    #: whether the memory holds numbers; a heap of bytes has no slope, so ``control.analysis`` can say nothing about the loop
    numeric_memory: bool = True
    #: names of the states its flight software goes through, for one that is more than a control law
    states: tuple[str, ...] = ()

    def initial_memory(self, batch: int, *, device=None, dtype=None) -> Tensor:
        return torch.zeros(batch, self.memory_size, device=device, dtype=dtype)

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    def orders(self, memory: Tensor) -> Orders:
        """What it has ordered by now, read off the memory it returned last.

        An order stands once it is given, and which orders a controller gives does not depend on the memory.
        The instant may lie some milliseconds ahead of the tick at which it is given, or behind it.
        """
        return Orders()

    def timeline(self, memory: Tensor, row: int = 0) -> list[tuple[str, float]]:
        """Which of ``states`` one row of the batch has been in, and when it entered them, s since the launch command."""
        return []


class ZeroController(Controller):
    """Gimbal centred: an unguided rocket."""

    def __init__(self, channels: int = 2):
        super().__init__()
        self.channels = channels

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        return nav.omega.new_zeros(nav.omega.shape[0], self.channels), memory
