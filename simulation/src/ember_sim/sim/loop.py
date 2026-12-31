"""The flight computer's control tick, shared by flight analysis and training.

One tick is: sample sensors, update the estimator, evaluate guidance and controller, push
the command through the actuator chain. A policy is therefore trained, evaluated and
compared with classical control through exactly the same code.

The loop holds no state of its own. Everything that persists between ticks is in
:class:`LoopMemory`, batched like the plant state, so vectorised environments can reset
single rows and gradients can run through many ticks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..control.base import Controller, NavState, Reference
from ..control.guidance_base import Guidance
from ..core.params import PARAM_INDEX, EpisodeParams
from ..core.types import PlantOutput
from ..dynamics.actuators import rotation
from ..dynamics.interfaces import EpisodeContext
from ..estimation.base import Estimator
from ..sensors.base import SensorSuite
from ..spec.vehicle import Gimbal

MAX_EXTRA_DELAY = PARAM_INDEX["control_delay"].largest      # s; the command history has room for no more


@dataclass
class LoopMemory:
    sensors: Tensor
    estimator: Tensor
    controller: Tensor
    chain: Tensor
    command: Tensor         # (B, nu) last command issued by the controller, before the chain
    launch_quat: Tensor     # (B, 4) attitude at launch as the estimator found it, for guidance

    def where(self, mask: Tensor, other: "LoopMemory") -> "LoopMemory":
        m = mask.reshape(-1, 1)
        return LoopMemory(*(torch.where(m, getattr(other, k), getattr(self, k)) for k in self.__dataclass_fields__))

    def detach(self) -> "LoopMemory":
        return LoopMemory(*(getattr(self, k).detach() for k in self.__dataclass_fields__))


def straight_through(exact: Tensor, smooth: Tensor) -> Tensor:
    """Value of ``exact`` with the gradient of ``smooth``."""
    return smooth + (exact - smooth).detach()


class ActuatorChain(nn.Module):
    """Limits, quantisation, deadband, free play and transport delay between controller and servo.

    The delay may be any fraction of a tick: during the interval after tick k the servo sees
    ``c[k-n-1]`` for the first ``f dt`` and ``c[k-n]`` for the rest (delay = (n + f) dt), and
    the chain returns that average. Servos respond far slower than one tick, so holding the
    average is indistinguishable from switching mid-interval, and it stays differentiable.
    """

    def __init__(self, gimbal: Gimbal | None, *, channels: int = 2, dt: float = 0.01, compute_delay: float = 0.0):
        super().__init__()
        self.dt, self.channels = dt, channels
        g = gimbal
        self.limit = math.radians(g.limit_deg) if g else float("inf")
        self.step = math.radians(g.resolution_deg) if g else 0.0
        self.deadband = math.radians(g.deadband_deg) if g else 0.0
        self.backlash = math.radians(g.backlash_deg) if g else 0.0
        self.delay = compute_delay + (g.command_delay if g else 0.0)
        self.depth = math.ceil((self.delay + MAX_EXTRA_DELAY) / dt) + 2
        self.memory_size = 4 + self.depth * channels
        self.exact_play = False     # whether gradients see the free play
        self.mount = g.mount if g and g.mount.type == "polar" else None

    def initial_memory(self, batch: int, *, device=None, dtype=None) -> Tensor:
        return torch.zeros(batch, self.memory_size, device=device, dtype=dtype)

    def forward(self, command: Tensor, ep: EpisodeParams, memory: Tensor) -> tuple[Tensor, Tensor]:
        sent, play, hist = memory[:, 0:2], memory[:, 2:4], memory[:, 4:].unflatten(1, (self.depth, self.channels))
        if self.mount is None:
            return self._send(command[:, :2].clamp(-self.limit, self.limit), None, command, ep, sent, play, hist)
        turned, tilt = self._polar(command[:, :2], sent[:, :1])
        return self._send(tilt, turned, command, ep, sent[:, 1:], play[:, 1:], hist)

    def _polar(self, wanted: Tensor, turned: Tensor) -> tuple[Tensor, Tensor]:
        """Rotation from where the mount rests, and tilt, for a deflection (B, 2), as the firmware works them out.

        The motor tilts to both sides, so half a turn reaches every direction, and the mount never has to turn by more than
        90 degrees unless a stop is in the way. While it turns, the tilt is the part of the deflection in the plane that the
        mount has reached, so the thrust never pushes to the wrong side.

        Gradients follow the rotation where the mount gets all the way to the wanted direction within the tick. Elsewhere it
        turns as fast as it can, or not at all, whatever small change the command sees.

        Args:
            turned: rotation asked for in the last tick (B, 1).
        """
        mount, (rest, (low, high)) = self.mount, rotation(self.mount)
        step = math.radians(mount.rate_limit_deg_s) * self.dt
        size = torch.sqrt((wanted * wanted).sum(-1, keepdim=True) + 1e-24)
        wanted = wanted * (self.limit / size).clamp(max=1.0)
        with torch.no_grad():
            x, y = wanted.split(1, dim=-1)
            c, s = (turned + rest).cos(), (turned + rest).sin()
            along, across = x * c + y * s, y * c - x * s
            near = turned + torch.atan2(torch.where(along < 0.0, -across, across), along.abs())
            far = torch.where(near > high, near - math.pi, near + math.pi)
            beyond, far_beyond = ((angle - angle.clamp(low, high)).abs() for angle in (near, far))
            # Between two stops that are equally far away, rounding must not send it to and fro.
            round_ = (beyond > math.radians(mount.overrun_deg)) & (far_beyond < beyond - 0.01)
            target = torch.where(round_, far, near).clamp(low, high)
            target = torch.where(size > math.radians(mount.hold_deg), target, turned)
            reached = turned + (target - turned).clamp(-step, step)
            arrives = (size > math.radians(mount.hold_deg)) & ((target - turned).abs() <= step) & (target > low) & (target < high)
            plane = torch.cat([(reached + rest).cos(), (reached + rest).sin()], dim=-1)
        along = (wanted * plane).sum(-1, keepdim=True)
        if not (wanted.requires_grad or turned.requires_grad):
            return reached, along
        across = wanted[:, 1:2] * plane[:, :1] - wanted[:, :1] * plane[:, 1:]
        lead = torch.where(arrives, across / torch.where(arrives, along, 1.0).detach(), 0.0)    # change of direction, by its derivative
        return reached + torch.where(arrives, lead - lead.detach(), turned - turned.detach()), along

    def _send(self, g: Tensor, turned: Tensor | None, command: Tensor, ep: EpisodeParams, sent: Tensor, play: Tensor, hist: Tensor) -> tuple[Tensor, Tensor]:
        """Angles ``g`` on their way through step size, deadband, free play and delay. ``turned`` goes ahead of them as it is."""
        if self.step > 0:
            g = straight_through((g / self.step).round() * self.step, g)
        if self.deadband > 0:
            g = straight_through(torch.where((g - sent).abs() > self.deadband, g, sent), g)
        # The linkage trails the command by its free play. The gradient leaves that out: small commands
        # would otherwise have none at all, and an untrained policy, which gives only those, could not learn.
        # But then it does not know either that high gains make a loose linkage hunt. To tune a controller
        # that already works, set ``exact_play``.
        half = 0.5 * (self.backlash + ep.gimbal_backlash)
        slack = play - g if self.exact_play else (play - g).detach()
        moved = g + slack.clamp(-half, half)
        if turned is not None:
            g, moved = torch.cat([turned, g], dim=-1), torch.cat([turned, moved], dim=-1)
        hist = torch.cat([torch.cat([moved, command[:, 2:]], dim=-1).unsqueeze(1), hist[:, :-1]], dim=1)
        lag = ((self.delay + ep.control_delay.clamp(0.0, MAX_EXTRA_DELAY)) / self.dt)
        n = lag.detach().floor().clamp(max=self.depth - 2)
        frac = (lag - n).unsqueeze(-1)
        idx = n.long().unsqueeze(-1).expand(-1, 1, self.channels)
        out = ((1 - frac) * hist.gather(1, idx) + frac * hist.gather(1, idx + 1)).squeeze(1)
        return out, torch.cat([g, moved, hist.flatten(1)], dim=-1)


class ClosedLoop(nn.Module):
    """Sensors, estimator, guidance, controller and actuator chain at a fixed tick."""

    def __init__(self, *, sensors: SensorSuite, estimator: Estimator, guidance: Guidance, chain: ActuatorChain, controller: Controller | None = None):
        super().__init__()
        self.sensors, self.estimator, self.guidance, self.chain, self.controller = sensors, estimator, guidance, chain, controller
        self.dt = chain.dt

    def initial_memory(self, t: Tensor, out: PlantOutput, x: Tensor, ctx: EpisodeContext) -> LoopMemory:
        """Alignment before launch. ``out`` is the plant evaluated at ``x``."""
        b, like = x.shape[0], dict(device=x.device, dtype=x.dtype)
        sens = self.sensors.initial_memory(out, x, ctx.ep)
        meas = self.sensors.at_rest(t, out, x, ctx.ep, sens)
        est = self.estimator.initial_memory(meas, x)
        return LoopMemory(
            sensors=sens,
            estimator=est,
            controller=self.controller.initial_memory(b, **like) if self.controller is not None else x.new_zeros(b, 0),
            chain=self.chain.initial_memory(b, **like),
            command=x.new_zeros(b, self.chain.channels),
            launch_quat=self.estimator(t, meas, x, est)[0].quat,
        )

    def observe(self, t: Tensor, out: PlantOutput, x: Tensor, ctx: EpisodeContext, mem: LoopMemory,
                noise: Tensor | torch.Generator | None = None) -> tuple[NavState, Reference, LoopMemory]:
        """Sensors, estimator and guidance. ``noise`` is that of the sensors; see :class:`~ember_sim.sensors.base.SensorSuite`."""
        meas, sens = self.sensors(t, out, x, ctx.ep, mem.sensors, noise)
        nav, est = self.estimator(t, meas, x, mem.estimator)
        ref = self.guidance(nav, mem.launch_quat)
        return nav, ref, LoopMemory(sens, est, mem.controller, mem.chain, mem.command, mem.launch_quat)

    def actuate(self, command: Tensor, ep: EpisodeParams, mem: LoopMemory) -> tuple[Tensor, LoopMemory]:
        u, chain = self.chain(command, ep, mem.chain)
        return u, LoopMemory(mem.sensors, mem.estimator, mem.controller, chain, command, mem.launch_quat)

    def tick(self, t: Tensor, out: PlantOutput, x: Tensor, ctx: EpisodeContext, mem: LoopMemory,
             noise: Tensor | torch.Generator | None = None) -> tuple[Tensor, NavState, Reference, LoopMemory]:
        """Full control step with the built-in controller; returns the plant input ``u``."""
        nav, ref, mem = self.observe(t, out, x, ctx, mem, noise)
        command, c = self.controller(nav, ref, mem.controller)
        mem.controller = c
        u, mem = self.actuate(command, ctx.ep, mem)
        return u, nav, ref, mem
