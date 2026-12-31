"""Policies: the network, what its outputs mean, and how it flies.

::

    navigation state -> PolicyInterface.observe -> ActorNet -> PolicyInterface.command -> nozzle

The training environment and :class:`PolicyController`, which flies a finished policy inside
``sim.loop.ClosedLoop``, go through the same :class:`PolicyInterface`. A policy therefore meets in
flight what it was trained with, down to the last bit.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import torch
import yaml
from torch import Tensor, nn

from ..control.base import Controller, NavState, Orders, Reference
from ..control.linearize import reference_plant, require_gimbal
from ..core.interp import Table1D
from ..core.params import EpisodeParams
from ..dynamics.actuators import rotation
from ..dynamics.interfaces import NEVER
from ..files import replace_file
from ..spec.training import PolicyNetSpec
from .observations import FEATURES, MOUNT_FEATURES, Observer

if TYPE_CHECKING:
    from ..dynamics.plant import Plant
    from ..runs import RunStore
    from ..sim.vehicle import Vehicle
    from ..spec.vehicle import Gimbal

FORMAT = "ember.policy/1"

_G = 9.81               # m/s^2, to look one tick ahead while falling
_TORQUE_KNOTS = 64
_WEAKEST = 0.2          # of the largest torque per radian; below it a torque command stops growing
_UNLIMITED_RATE = 20.0  # gimbal limits per second, taken for the rate limit of a servo that has none

_ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}


# --- network -----------------------------------------------------------------------------


class ActorNet(nn.Module):
    """``action, memory = actor(obs, memory)`` with actions in [-1, 1].

    The output layer starts a hundred times smaller than usual, so that an untrained policy
    leaves the nozzle near the centre instead of flinging the rocket over before it has learned
    anything. The memory is the state of the recurrent layer, zero columns wide without one.
    """

    def __init__(self, spec: PolicyNetSpec, obs_dim: int, act_dim: int):
        super().__init__()
        self.spec, self.obs_dim, self.act_dim = spec, obs_dim, act_dim
        widths = [] if spec.type == "linear" else list(spec.hidden)
        if spec.type == "gru" and not widths:
            raise ValueError("a gru policy needs at least one hidden size; the last one is that of the recurrent layer")
        recurrent = widths.pop() if spec.type == "gru" else 0
        layers: list[nn.Module] = []
        size = obs_dim
        for width in widths:
            layers += [nn.Linear(size, width), _ACTIVATIONS[spec.activation]()]
            size = width
        self.body = nn.Sequential(*layers)
        self.cell = nn.GRUCell(size, recurrent) if recurrent else None
        self.head = nn.Linear(recurrent or size, act_dim)
        self.memory_size = recurrent
        with torch.no_grad():
            self.head.weight.mul_(0.01)
            self.head.bias.zero_()

    def initial_memory(self, batch: int, *, device=None, dtype=None) -> Tensor:
        return torch.zeros(batch, self.memory_size, device=device, dtype=dtype)

    def latent(self, obs: Tensor, memory: Tensor) -> tuple[Tensor, Tensor]:
        """Output before squashing, for algorithms that explore there."""
        h = self.body(obs)
        if self.cell is not None:
            h = memory = self.cell(h, memory)
        return self.head(h), memory

    def forward(self, obs: Tensor, memory: Tensor) -> tuple[Tensor, Tensor]:
        latent, memory = self.latent(obs, memory)
        return torch.tanh(latent), memory


# --- what the flight software knows --------------------------------------------------------


@dataclass(frozen=True)
class LandingBurn:
    """When to light a landing motor: at which height, for every descent speed."""

    speeds: tuple[float, ...]       # m/s downward, rising
    heights: tuple[float, ...]      # m, aft end above the ground
    centre: float                   # m, centre of mass above the aft end before ignition
    authority: float = 0.0          # share of the height by which a third action may shift it


@dataclass(frozen=True)
class MountFacts:
    """A polar mount: angles from body x toward body y, rad."""

    rest: float
    low: float
    high: float
    rate: float                     # rad/s
    hold: float                     # rad, deflections up to this size do not turn it
    overrun: float                  # rad, how far a direction may lie beyond a stop before the mount turns to the other side


@dataclass(frozen=True)
class VehicleFacts:
    """What the flight software is told about the rocket it steers.

    Plain numbers, stored with every policy, so a policy can be flown without the vehicle file
    it was trained on.
    """

    vehicle: str                    # name
    dt: float                       # s, control period
    channels: int                   # width of the plant input; the first two are the nozzle
    gimbal_limit: float             # rad
    gimbal_rate: float              # rad/s, the servo's limit
    ignition_delay: float           # s from the command until the steered motor lights
    burn_time: float                # s, nominal, of the steered motor
    torque_per_radian: tuple[float, ...]  # N m per rad of deflection, evenly spaced from ignition to burnout
    full_torque: float              # N m asked for by an action of 1 in 'torque' mode
    landing: LandingBurn | None = None
    mount: MountFacts | None = None         # None for a gimbal with crossed axes


def launch_schedule(vehicle: "Vehicle") -> list[float]:
    """When each motor of the launch configuration lights, s after the launch command.

    NEVER for motors that wait for something other than time to pass.
    """
    return [
        m.spec.ignition.delay if m.spec.ignition.event in ("launch", "time") else NEVER
        for m in vehicle.configurations[0].mounts for _ in range(m.motors.start, m.motors.stop)
    ]


def steered_motors(vehicle: "Vehicle") -> list[int]:
    """Motors that swing with the gimbal."""
    require_gimbal(vehicle)
    return [k for m in vehicle.configurations[0].mounts if m.spec.gimbal is not None for k in range(m.motors.start, m.motors.stop)]


def vehicle_facts(vehicle: "Vehicle", *, dt: float, schedule: Sequence[float] | None = None) -> VehicleFacts:
    """Read the facts off a compiled vehicle.

    Args:
        schedule: when each motor lights on one common clock, s; the launch schedule when omitted.
    """
    gimbal, plant, motors = require_gimbal(vehicle), reference_plant(vehicle), steered_motors(vehicle)
    schedule = launch_schedule(vehicle) if schedule is None else schedule
    ignition = min(schedule[k] for k in motors)
    if ignition >= NEVER:
        raise ValueError(f"the steered motor of {vehicle.spec.name!r} waits for an event to light it, so there is nothing to steer from launch; "
                         "give its mount the ignition event 'launch' or 'time'")
    burn_time = float(plant.propulsion.burn_time[motors].max())
    torque = _torque_per_radian(plant, motors, schedule, ignition + np.linspace(0.0, burn_time, _TORQUE_KNOTS))
    limit = math.radians(gimbal.limit_deg)
    mounts = vehicle.configurations[0].mounts
    return VehicleFacts(
        vehicle=vehicle.spec.name,
        dt=dt,
        channels=plant.controls.dim,
        gimbal_limit=limit,
        gimbal_rate=math.radians(gimbal.rate_limit_deg_s) if gimbal.rate_limit_deg_s else _UNLIMITED_RATE * limit,
        ignition_delay=next(m.spec.ignition.delay for m in mounts if m.spec.gimbal is not None),
        burn_time=burn_time,
        torque_per_radian=tuple(torque.tolist()),
        full_torque=limit * float(torque.mean()),
        mount=_mount_facts(gimbal),
    )


def _mount_facts(gimbal: "Gimbal") -> MountFacts | None:
    mount = gimbal.mount
    if mount.type != "polar":
        return None
    rest, (low, high) = rotation(mount)
    return MountFacts(rest, rest + low, rest + high, math.radians(mount.rate_limit_deg_s), math.radians(mount.hold_deg), math.radians(mount.overrun_deg))


def _torque_per_radian(plant: "Plant", motors: list[int], schedule: Sequence[float], times: np.ndarray) -> np.ndarray:
    """Thrust of the steered motors times their distance from pivot to centre of mass, nominal."""
    t = torch.as_tensor(times)[:, None]
    n = len(times)
    ctx = plant.context(EpisodeParams.nominal(n, dtype=t.dtype))
    ctx = ctx.replace(t_ignite=t.new_tensor([list(schedule)]).expand(n, -1), on_rail=torch.zeros_like(ctx.on_rail))
    with torch.no_grad():
        out = plant.evaluate(t, plant.layout.zeros(n, dtype=t.dtype), t.new_zeros(n, plant.controls.dim), ctx)
    lever = out.mass.cg[:, 2] - plant.mass.pivot[0, 2]
    if lever.min() <= 0:
        raise ValueError("the centre of mass lies below the gimbal pivot; check the pivot station and the mass of the vehicle")
    return (out.propulsion.thrust[:, motors].sum(1) * lever).numpy()


# --- actions to nozzle angles ----------------------------------------------------------------


class ActionMap(nn.Module):
    """``angles, memory = action_map(action, nav, ref, clock, memory)``: what the outputs of a policy mean.

    ``action`` is (B, 2), ``angles`` the commanded nozzle deflections (B, 2) in radians, ``clock``
    (B, 1) the time since the steered motor lit. ``invert`` answers which action would have led
    to given angles; imitation learning turns the commands of an expert into targets with it.
    """

    memory_size = 0

    def initial_memory(self, batch: int, *, device=None, dtype=None) -> Tensor:
        return torch.zeros(batch, self.memory_size, device=device, dtype=dtype)

    def forward(self, action: Tensor, nav: NavState, ref: Reference, clock: Tensor, memory: Tensor) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    def invert(self, angles: Tensor, nav: NavState, ref: Reference, clock: Tensor, memory: Tensor) -> Tensor:
        raise NotImplementedError


class NozzleAngle(ActionMap):
    """1 is the deflection limit."""

    def __init__(self, limit: float):
        super().__init__()
        self.limit = limit

    def forward(self, action, nav, ref, clock, memory):
        return self.limit * action, memory

    def invert(self, angles, nav, ref, clock, memory):
        return angles / self.limit


class NozzleRate(ActionMap):
    """1 is the rate limit of the servo. The commanded angle is what accumulates, held within its limit."""

    memory_size = 2

    def __init__(self, limit: float, rate: float, dt: float):
        super().__init__()
        self.limit, self.step = limit, rate * dt

    def forward(self, action, nav, ref, clock, memory):
        angles = (memory + self.step * action).clamp(-self.limit, self.limit)
        return angles, angles

    def invert(self, angles, nav, ref, clock, memory):
        return (angles - memory) / self.step


class BodyTorque(ActionMap):
    """Torque about body x and y, as v1's policies put out, turned into angles with the nominal thrust and lever arm.

    v1 divided by the thrust however small it was, which drove the nozzle to its stop at ignition
    and at burnout. Here the divisor stays above a fifth of its peak.
    """

    def __init__(self, facts: VehicleFacts):
        super().__init__()
        self.full = facts.full_torque
        torque = np.maximum(facts.torque_per_radian, _WEAKEST * max(facts.torque_per_radian))
        self.per_radian = Table1D(np.linspace(0.0, facts.burn_time, len(torque)), torque)

    def forward(self, action, nav, ref, clock, memory):
        x, y = (self.full * action / self.per_radian(clock)).split(1, dim=-1)
        return torch.cat([-y, x], dim=-1), memory

    def invert(self, angles, nav, ref, clock, memory):
        dx, dy = (angles * self.per_radian(clock) / self.full).split(1, dim=-1)
        return torch.cat([dy, -dx], dim=-1)


class MountMotion(ActionMap):
    """How fast a polar mount turns, 1 being its top speed, and how far it tilts the motor, 1 being the limit.

    The other maps say where the thrust should point and leave the mount to follow, which takes it up to a quarter of a second.
    This one steers the mount itself, so a policy can learn when turning is worth it. Its commands are still nozzle
    angles, in the plane the mount reaches within the tick, so the flight software drives the servos as it always does. That
    ignores deflections too small to have a direction, so the tilt never stops within them.

    With a ``base`` controller the action corrects what the mount would do to follow its command: 1 is ``authority`` times
    the tilt limit, and twice that share of the top speed, so that full authority can turn it the other way.

    It remembers the rotation it asked for, and what the base controller remembers.
    """

    def __init__(self, mount: MountFacts, limit: float, dt: float, base: Controller | None = None, authority: float = 1.0):
        super().__init__()
        self.mount, self.limit, self.dt = mount, limit, dt
        self.least = 1.05 * mount.hold
        self.base, self.authority = base.requires_grad_(False) if base is not None else None, authority
        self.memory_size = 1 + (base.memory_size if base is not None else 0)

    def initial_memory(self, batch, *, device=None, dtype=None):
        turned = torch.full((batch, 1), self.mount.rest, device=device, dtype=dtype)
        return turned if self.base is None else torch.cat([turned, self.base.initial_memory(batch, device=device, dtype=dtype)], dim=-1)

    def forward(self, action, nav, ref, clock, memory):
        if self.base is None:
            return self._move(action, memory)
        command, theirs = self.base(nav, ref, memory[:, 1:])
        angles, turned = self._move(self._follow(command[:, :2], memory[:, :1]) + action * self._scale(action), memory[:, :1])
        return angles, torch.cat([turned, theirs], dim=-1)

    def invert(self, angles, nav, ref, clock, memory):
        action = self._follow(angles, memory[:, :1])
        if self.base is None:
            return action
        return (action - self._follow(self.base(nav, ref, memory[:, 1:])[0][:, :2], memory[:, :1])) / self._scale(action)

    def _scale(self, like: Tensor) -> Tensor:
        return like.new_tensor([[2.0 * self.authority, self.authority]])

    def _move(self, action: Tensor, memory: Tensor) -> tuple[Tensor, Tensor]:
        m = self.mount
        turned = (memory + 0.999 * m.rate * self.dt * action[:, :1].clamp(-1.0, 1.0)).clamp(m.low, m.high)
        tilt = self.limit * action[:, 1:2]
        some = torch.where(tilt < 0.0, tilt.clamp(max=-self.least), tilt.clamp(min=self.least))
        tilt = tilt + (some - tilt).detach()
        return tilt * torch.cat([turned.cos(), turned.sin()], dim=-1), turned

    def _follow(self, angles: Tensor, memory: Tensor) -> Tensor:
        """The action that turns the mount toward a deflection the shorter way, with the part of it that the mount can give."""
        m = self.mount
        angles = angles * (self.limit / angles.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)
        x, y = angles.split(1, dim=-1)
        c, s = memory.cos(), memory.sin()
        along, across = x * c + y * s, y * c - x * s
        turn = torch.atan2(torch.where(along < 0.0, -across, across), along.abs())
        beyond, other = (((memory + a) - (memory + a).clamp(m.low, m.high)).abs() for a in (turn, turn - math.pi * turn.sign()))
        turn = torch.where((beyond > m.overrun) & (other < beyond - 0.01), turn - math.pi * turn.sign(), turn)
        turn = (memory + turn).clamp(m.low, m.high) - memory
        turn = torch.where(angles.norm(dim=-1, keepdim=True) > m.hold, turn, 0.0)
        step = turn.clamp(-m.rate * self.dt, m.rate * self.dt)
        new = memory + step
        return torch.cat([step / (m.rate * self.dt), (x * new.cos() + y * new.sin()) / self.limit], dim=-1)


class Correction(ActionMap):
    """Added to the command of a classical controller; 1 is ``authority`` radians."""

    def __init__(self, base: Controller, authority: float):
        super().__init__()
        self.base, self.authority = base.requires_grad_(False), authority
        self.memory_size = base.memory_size

    def initial_memory(self, batch, *, device=None, dtype=None):
        return self.base.initial_memory(batch, device=device, dtype=dtype)

    def forward(self, action, nav, ref, clock, memory):
        command, memory = self.base(nav, ref, memory)
        return command[:, :2] + self.authority * action, memory

    def invert(self, angles, nav, ref, clock, memory):
        return (angles - self.base(nav, ref, memory)[0][:, :2]) / self.authority


class IgnitionRule(nn.Module):
    """``lit_at = rule(nav, shift, lit_at)``: lights the landing motor when the rocket has fallen to the right height.

    A tick of 10 ms is 20 cm of fall at 20 m/s, as much as the whole margin for a soft touchdown,
    so the instant is worked out within the tick instead of rounding it to the next one.
    """

    def __init__(self, burn: LandingBurn, dt: float):
        super().__init__()
        self.centre, self.authority, self.dt = burn.centre, burn.authority, dt
        self.height = Table1D(burn.speeds, burn.heights, method="pchip")

    def forward(self, nav: NavState, shift: Tensor | None, lit_at: Tensor) -> Tensor:
        """``shift`` (B, 1), limited to [-1, 1], raises or lowers the height by up to ``authority`` of it."""
        factor = 1.0 if shift is None else 1.0 + self.authority * shift.clamp(-1.0, 1.0)
        fall = -nav.velocity[:, 2:3]
        height = nav.altitude - self.centre
        spare = height - factor * self.height(fall)
        left = height - self.dt * (fall + 0.5 * _G * self.dt) - factor * self.height(fall + _G * self.dt)
        wait = self.dt * (spare / (spare - left).clamp_min(1e-6)).clamp(0.0, 1.0)
        due = (left <= 0.0) & (lit_at >= NEVER)
        return torch.where(due, nav.time + wait, lit_at)


# --- both sides of the network ------------------------------------------------------------------


class PolicyInterface(nn.Module):
    """From the navigation state to the inputs of a network, and from its outputs to the plant input.

    Everything it remembers between ticks is one tensor: when the steered motor was lit, then the
    memory of the :class:`Observer`, then that of the :class:`ActionMap`.

    Args:
        base: the classical controller a 'residual' policy corrects.

    Attributes:
        obs_dim, act_dim: width of observations and actions. A landing burn with ``authority``
            adds a third action that shifts the ignition height.
    """

    def __init__(self, spec: PolicyNetSpec, facts: VehicleFacts, base: Controller | None = None):
        super().__init__()
        self.spec, self.facts = spec, facts
        self.rule = IgnitionRule(facts.landing, facts.dt) if facts.landing else None
        self.act_dim = 3 if facts.landing and facts.landing.authority > 0 else 2
        self.observer = Observer(spec.observations, actions=self.act_dim, dt=facts.dt, history=spec.history)
        self.actions = _action_map(spec, facts, base)
        self.obs_dim = self.observer.size
        self._memory = [1, self.observer.memory_size, self.actions.memory_size]
        self.memory_size = sum(self._memory)

    def initial_memory(self, batch: int, *, device=None, dtype=None) -> Tensor:
        like = dict(device=device, dtype=dtype)
        lit_at = torch.full((batch, 1), 0.0 if self.rule is None else NEVER, **like)
        return torch.cat([lit_at, torch.zeros(batch, self.observer.memory_size, **like), self.actions.initial_memory(batch, **like)], dim=-1)

    def lit_at(self, memory: Tensor) -> Tensor:
        """(B, 1) s, flight time of the ignition command, NEVER before it is given."""
        return memory[:, :1]

    def observe(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        """Observation for the network and the new memory; once per tick, before :meth:`command`."""
        lit_at, seen, acted = memory.split(self._memory, dim=-1)
        burn = (self._clock(nav, lit_at) / self.facts.burn_time).clamp(0.0, 1.0)
        obs, seen = self.observer(nav, ref, burn, seen, self._mount(acted))
        return obs, torch.cat([lit_at, seen, acted], dim=-1)

    def command(self, action: Tensor, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        """Plant input (B, channels) for an action, and the new memory."""
        lit_at, seen, acted = memory.split(self._memory, dim=-1)
        if self.rule is not None:
            lit_at = self.rule(nav, action[:, 2:3] if self.act_dim > 2 else None, lit_at)
        angles, acted = self.actions(action[:, :2], nav, ref, self._clock(nav, lit_at), acted)
        others = angles.new_zeros(angles.shape[0], self.facts.channels - 2)
        return torch.cat([angles, others], dim=-1), torch.cat([lit_at, self.observer.remember(action, seen), acted], dim=-1)

    def label(self, command: Tensor, nav: NavState, ref: Reference, memory: Tensor) -> Tensor:
        """The action (B, act_dim) that comes closest to a plant input someone else would give now.

        Call it with the memory that :meth:`command` would get. The ignition is left as it is.
        """
        lit_at, _, acted = memory.split(self._memory, dim=-1)
        action = self.actions.invert(command[:, :2], nav, ref, self._clock(nav, lit_at), acted).clamp(-1.0, 1.0)
        return torch.cat([action, action.new_zeros(action.shape[0], self.act_dim - 2)], dim=-1)

    def _mount(self, acted: Tensor) -> Tensor | None:
        if not isinstance(self.actions, MountMotion):
            return None
        m, acted = self.facts.mount, acted[:, :1]
        return torch.cat([acted, acted - 0.5 * (m.low + m.high)], dim=-1)

    def _clock(self, nav: NavState, lit_at: Tensor) -> Tensor:
        return nav.time - lit_at - self.facts.ignition_delay


def _action_map(spec: PolicyNetSpec, facts: VehicleFacts, base: Controller | None) -> ActionMap:
    if spec.action != "mount" and (seen := [name for name in spec.observations if name in MOUNT_FEATURES]):
        raise ValueError(f"only a policy with the action 'mount' knows how the mount stands; leave out {', '.join(seen)}")
    if spec.action == "gimbal":
        return NozzleAngle(facts.gimbal_limit)
    if spec.action == "gimbal_rate":
        return NozzleRate(facts.gimbal_limit, facts.gimbal_rate, facts.dt)
    if spec.action == "mount":
        if facts.mount is None:
            raise ValueError("a 'mount' policy steers a polar mount, but the gimbal of this vehicle has crossed axes; choose another policy.action")
        return MountMotion(facts.mount, facts.gimbal_limit, facts.dt, base, spec.residual_scale)
    if spec.action == "torque":
        return BodyTorque(facts)
    if base is None:
        raise ValueError("a 'residual' policy corrects a classical controller, but none was given")
    return Correction(base, spec.residual_scale * facts.gimbal_limit)


def build_interface(spec: PolicyNetSpec, facts: VehicleFacts, vehicle: "Vehicle | None" = None, *, base_dir: Path | None = None) -> PolicyInterface:
    """The interface a policy specification asks for. Only 'residual' needs the vehicle, for its base controller."""
    if spec.action != "residual" and (spec.action != "mount" or spec.residual_base is None):
        return PolicyInterface(spec, facts)
    if spec.residual_base is None:
        raise ValueError("policy.action is 'residual'; say which controller to correct in policy.residual_base")
    if vehicle is None:
        raise ValueError(f"this policy corrects a {spec.residual_base.type!r} controller, which has to be designed for the rocket; pass the vehicle as well")
    from ..control.factory import build_controller

    return PolicyInterface(spec, facts, build_controller(spec.residual_base, vehicle, dt=facts.dt, base_dir=base_dir))


class PolicyController(Controller):
    """A trained network as a flight controller.

    Give it to ``ClosedLoop`` like any other. It repeats exactly what the training environment did
    between the navigation state and the nozzle command.
    """

    def __init__(self, actor: ActorNet, interface: PolicyInterface):
        super().__init__()
        if (actor.obs_dim, actor.act_dim) != (interface.obs_dim, interface.act_dim):
            raise ValueError(f"the network takes {actor.obs_dim} numbers and gives {actor.act_dim}, "
                             f"but this interface has {interface.obs_dim} observations and {interface.act_dim} actions")
        self.actor, self.interface = actor, interface
        self.dt = interface.facts.dt
        self.memory_size = interface.memory_size + actor.memory_size

    def initial_memory(self, batch: int, *, device=None, dtype=None) -> Tensor:
        like = dict(device=device, dtype=dtype)
        return torch.cat([self.interface.initial_memory(batch, **like), self.actor.initial_memory(batch, **like)], dim=-1)

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        flight, network = memory.split([self.interface.memory_size, self.actor.memory_size], dim=-1)
        obs, flight = self.interface.observe(nav, ref, flight)
        action, network = self.actor(obs, network)
        command, flight = self.interface.command(action, nav, ref, flight)
        return command, torch.cat([flight, network], dim=-1)

    def orders(self, memory: Tensor) -> Orders:
        """A policy that lands lights the motor itself; see :class:`IgnitionRule`."""
        return Orders(ignition=self.interface.lit_at(memory)) if self.interface.rule is not None else Orders()


# --- files ---------------------------------------------------------------------------------------


def save_policy(path: str | Path, controller: PolicyController, **extra: Any) -> None:
    """Write a checkpoint that :func:`load_policy` can fly without anything else.

    ``extra`` holds whatever the training algorithm wants to find again, such as the state of its
    optimiser: tensors, numbers, strings, and lists and dictionaries of them.
    """
    interface = controller.interface
    checkpoint = {
        "format": FORMAT,
        "policy": interface.spec.model_dump(mode="json"),
        "facts": asdict(interface.facts),
        "scales": interface.observer.scales,
        "actor": {k: v.detach().cpu() for k, v in controller.actor.state_dict().items()},
        "extra": extra,
    }
    path = Path(path)
    partial = path.with_name(path.name + ".partial")  # the Studio may look at the file at any moment
    torch.save(checkpoint, partial)
    replace_file(partial, path)


def load_policy(source: str | Path, vehicle: "Vehicle | None" = None, *, store: "RunStore | None" = None) -> PolicyController:
    """A controller from a checkpoint file or from the best checkpoint of a run.

    Args:
        source: path of a ``.pt`` file, or a run id.
        vehicle: needed for 'residual' policies and for checkpoints of the v1 prototype, which
            did not record what they were trained on.
        store: where run ids are looked up; the default run folder when omitted.
    """
    path = checkpoint_path(source, store)
    checkpoint = read_checkpoint(path)
    if checkpoint.get("format") == FORMAT:
        spec = PolicyNetSpec.model_validate(checkpoint["policy"])
        interface = build_interface(spec, _facts(checkpoint["facts"]), vehicle)
        interface.observer.adopt(checkpoint["scales"])
        weights = checkpoint["actor"]
    elif (weights := _v1_weights(checkpoint)) is not None:
        interface, weights = _v1_policy(weights, path, vehicle)
    else:
        raise ValueError(f"{path} is not a policy checkpoint of this program")
    actor = ActorNet(interface.spec, interface.obs_dim, interface.act_dim)
    actor.load_state_dict(weights)
    return PolicyController(actor, interface)


def checkpoint_path(source: str | Path, store: "RunStore | None" = None) -> Path:
    """The file behind a path or a run id: the best checkpoint of the run, or else its newest."""
    path = Path(source).expanduser()
    if path.is_file():
        return path
    from ..runs import RunStore

    store = store or RunStore()
    try:
        folder = store.get(str(source)).path / "checkpoints"
    except KeyError:
        raise FileNotFoundError(f"{str(source)!r} is neither a checkpoint file nor a run in {store.root}") from None
    files = sorted(folder.glob("*.pt"), key=lambda f: f.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"run {str(source)!r} has not saved a checkpoint yet")
    return folder / "best.pt" if folder / "best.pt" in files else files[-1]


def read_checkpoint(path: str | Path) -> dict[str, Any]:
    """The contents of a checkpoint. Only plain data is accepted, so a file from a stranger cannot run code."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{path} is not a policy checkpoint of this program")
    return checkpoint


def _facts(data: Mapping[str, Any]) -> VehicleFacts:
    landing = data.get("landing")
    facts = {**data, "torque_per_radian": tuple(data["torque_per_radian"])}
    if landing is not None:
        facts["landing"] = LandingBurn(**{**landing, "speeds": tuple(landing["speeds"]), "heights": tuple(landing["heights"])})
    if facts.get("mount") is not None:
        facts["mount"] = MountFacts(**facts["mount"])
    return VehicleFacts(**facts)


# --- v1 checkpoints --------------------------------------------------------------------------------

_V1_MAX_OUTPUT = 0.5    # N m, in legacy/src/runners/train_runner.py; the checkpoint itself does not say


def _v1_weights(checkpoint: Mapping[str, Any]) -> dict[str, Tensor] | None:
    weights = checkpoint.get("policy_state_dict", checkpoint)
    return dict(weights) if "network.4.weight" in weights else None


def _v1_policy(weights: dict[str, Tensor], path: Path, vehicle: "Vehicle | None") -> tuple[PolicyInterface, dict[str, Tensor]]:
    """v1's multilayer perceptron in today's terms.

    It saw the vector part of the quaternion error, which is half the angle, and rates in rad/s.
    Scaling the columns of its first layer absorbs the units of today's features.
    """
    if vehicle is None:
        raise ValueError(f"{path} comes from the v1 prototype, which did not record its vehicle; pass the vehicle to fly it on")
    first = weights["network.0.weight"]
    spec = PolicyNetSpec(type="mlp", hidden=[first.shape[0], weights["network.2.weight"].shape[0]], activation="relu",
                         observations=["attitude_error", "body_rate"], action="torque")
    facts = replace(vehicle_facts(vehicle, dt=1.0 / vehicle.spec.avionics.control_rate), full_torque=_v1_max_output(path))
    units = first.new_tensor([0.5 * FEATURES["attitude_error"].scale] * 2 + [FEATURES["body_rate"].scale] * 3)
    names = {"network.0": "body.0", "network.2": "body.2", "network.4": "head"}
    new = {f"{names[k.rpartition('.')[0]]}.{k.rpartition('.')[2]}": v for k, v in weights.items()}
    new["body.0.weight"] = first * units
    return PolicyInterface(spec, facts), new


def _v1_max_output(path: Path) -> float:
    """v1 wrote the torque limit to the configuration of the run the checkpoint lies in."""
    config = path.resolve().parent.parent / "config.yaml"
    if config.is_file():
        policy = (yaml.safe_load(config.read_text(encoding="utf-8")) or {}).get("policy") or {}
        return float(policy.get("max_output", _V1_MAX_OUTPUT))
    return _V1_MAX_OUTPUT
