"""What an episode is about: where it starts, what it costs, when it ends.

A task knows nothing about sensors, networks or how the environment batches its rows. It judges
the true state; what a policy sees of it is the business of the navigation filter.

The cost of a step is the running cost times the control period. Each term is smooth in the state
and the command, so gradient methods can differentiate it and reinforcement learning can use the
same number as a penalty. When an episode ends, the state terms of its last instant count for one
more second, times ``weights.terminal``: where a rocket is left matters as much as how it got there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch
from torch import Tensor, nn

from ..control.base import NavState, Reference
from ..control.linearize import reference_plant, vertical_flight
from ..core.constants import G0
from ..core.interp import Table1D
from ..core.math3d import body_axis_w, quat_error, quat_exp, quat_from_two_vectors, quat_mul, quat_rotate
from ..core.params import EpisodeParams
from ..core.state import S
from ..core.types import PlantOutput
from ..dynamics.interfaces import NEVER, EpisodeContext
from ..dynamics.plant import Plant
from ..spec import training as spec
from ..spec.control import GuidanceSpec
from ..spec.mission import DispersionSpec
from .policy import LandingBurn, VehicleFacts, launch_schedule, steered_motors, vehicle_facts
from .randomize import largest

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

_SPENT = -1.0e6         # s, ignition time of a motor that burnt out long ago
_CLEAR = 1.0            # m, lowest height at which an episode starts in flight
_LATEST_START = 0.9     # of the burn; the rest leaves time to show whether the policy can hold on
_BELOW_GROUND = -0.05   # m, aft end; tilting on the pad may lower it by a few millimetres


@dataclass
class Verdict:
    """Which episodes are over, each (N,) bool."""

    failed: Tensor          # the vehicle is lost
    terminated: Tensor      # nothing after this instant matters
    truncated: Tensor       # over, but the flight as such would go on
    success: Tensor


def squared(v: Tensor) -> Tensor:
    return (v * v).sum(dim=-1)


def attitude_miss(nav: NavState, ref: Reference) -> Tensor:
    """(N,) squared angle between the nose and where it should point, rad^2.

    Exactly ``4 sin^2(angle / 2)``: within 3 percent of the squared angle up to 30 degrees, smooth at
    zero, and blind to roll.
    """
    return 4.0 * squared(quat_error(nav.quat, ref.quat)[:, :2])


def _miss_at(degrees: float) -> float:
    return 4.0 * math.sin(math.radians(degrees) / 2) ** 2


class Task(nn.Module):
    """Common part of all tasks.

    Attributes:
        facts: what the flight software knows; it belongs to the policy interface.
        guidance: attitude reference during the episode.
        longest: s, limit on the length of an episode.
        guided: whether some episodes start on the pad.
        ignition: (1, K) s, when each motor lights; the landing motor is lit by the policy interface.
        goal: what a rocket is, in a word, when its episode was a success.
    """

    guidance: GuidanceSpec
    facts: VehicleFacts
    longest: float
    guided = False
    lights_motor = False
    goal = "held"

    def __init__(self, task: "spec.AscentTask | spec.LandingTask", schedule: list[float], steered: list[int]):
        super().__init__()
        if task.initial_tilt_deg >= task.max_tilt_deg:
            raise ValueError(f"episodes may start {task.initial_tilt_deg:g} degrees off, but end as failures at {task.max_tilt_deg:g}; "
                             "lower task.initial_tilt_deg or raise task.max_tilt_deg")
        self.spec, self.weights = task, task.weights
        self._too_far = _miss_at(task.max_tilt_deg)
        self.register_buffer("ignition", torch.tensor([schedule], dtype=torch.float64))
        self.register_buffer("steered", torch.tensor([[float(k in steered) for k in range(len(schedule))]], dtype=torch.float64))

    # -- to implement -----------------------------------------------------------------------

    def start(self, plant: Plant, ep: EpisodeParams, generator: torch.Generator, difficulty: float) -> tuple[Tensor, Tensor, EpisodeContext]:
        """Flight time (N, 1), state and context of fresh episodes.

        The position in the state is that of the *aft end*. The caller moves it to the centre of
        mass, which it has to ask the plant for anyway.
        """
        raise NotImplementedError

    def judge(self, t: Tensor, x: Tensor, out: PlantOutput, ctx: EpisodeContext, miss: Tensor) -> Verdict:
        """Which episodes are over at state ``x``, whose nose is off by :func:`attitude_miss`."""
        raise NotImplementedError

    def arrival_cost(self, x: Tensor, miss: Tensor) -> Tensor:
        """(N,) what the final state costs beyond the terms of :meth:`state_cost`."""
        return torch.zeros_like(miss)

    # -- costs --------------------------------------------------------------------------------

    def state_cost(self, nav: NavState, ref: Reference, miss: Tensor) -> dict[str, Tensor]:
        """Cost per second of being in a state, by term, each (N,). ``nav`` is the truth."""
        w, rate = self.weights, nav.omega - ref.omega
        terms = {"tilt": w.tilt * miss, "rate": w.rate * squared(rate[:, :2])}
        if w.roll_rate:
            terms["roll_rate"] = w.roll_rate * squared(rate[:, 2:])
        if w.drift:
            terms["drift"] = w.drift * squared(nav.position[:, :2])
        if w.drift_velocity:
            terms["drift_velocity"] = w.drift_velocity * squared(nav.velocity[:, :2])
        return terms

    def action_cost(self, command: Tensor, previous: Tensor) -> dict[str, Tensor]:
        """Cost per second of commanding ``command`` one tick after ``previous``, plant inputs (N, nu)."""
        w, facts = self.weights, self.facts
        return {
            "gimbal": w.gimbal * squared(command[:, :2] / facts.gimbal_limit),
            "gimbal_rate": w.gimbal_rate * squared((command - previous)[:, :2] / (facts.gimbal_rate * facts.dt)),
        }

    # -- helpers --------------------------------------------------------------------------------

    def _context(self, plant: Plant, ep: EpisodeParams, on_rail: Tensor) -> EpisodeContext:
        return plant.context(ep).replace(t_ignite=self.ignition.expand(ep.batch, -1), on_rail=on_rail)

    def _burnout(self, ctx: EpisodeContext) -> Tensor:
        """(N,) flight time at which the last steered motor of each row is burnt out."""
        end = ctx.t_ignite + ctx.ep.ignition_delay + self.facts.burn_time * ctx.ep.burn_time_scale
        return (end * self.steered - NEVER * (1.0 - self.steered)).amax(dim=-1)


# --- random attitudes ------------------------------------------------------------------------


def in_disc(u: Tensor, radius: float) -> Tensor:
    """Points (N, 2) spread evenly over a disc, from uniform numbers (N, 2)."""
    r, angle = radius * u[:, :1].sqrt(), 2.0 * math.pi * u[:, 1:2]
    return torch.cat([r * angle.cos(), r * angle.sin()], dim=-1)


def in_ball(u: Tensor, radius: float) -> Tensor:
    """Points (N, 3) spread evenly over a ball, from uniform numbers (N, 3)."""
    up = 2.0 * u[:, 1:2] - 1.0
    direction = torch.cat([in_disc(torch.cat([1.0 - up * up, u[:, 2:3]], dim=-1), 1.0), up], dim=-1)
    return radius * u[:, :1] ** (1.0 / 3.0) * direction


def attitude(nose_w: Tensor, heading: Tensor) -> Tensor:
    """Quaternion that points the nose along ``nose_w`` (N, 3) after rolling by ``heading`` (N, 1) rad."""
    zero = torch.zeros_like(heading)
    up = torch.cat([zero, zero, torch.ones_like(heading)], dim=-1)
    return quat_mul(quat_from_two_vectors(up, nose_w), quat_exp(torch.cat([zero, zero, heading], dim=-1)))


def tilted(tilt: Tensor) -> Tensor:
    """Nose direction (N, 3) after turning the vertical by the rotation vector ``tilt`` (N, 2) about east and north."""
    return body_axis_w(quat_exp(torch.cat([tilt, torch.zeros_like(tilt[:, :1])], dim=-1)))


# --- ascent ------------------------------------------------------------------------------------


class Ascent(Task):
    """Hold the attitude reference until the motor is burnt out.

    Episodes start on the pad at the ignition command, or somewhere in the burn with the speed
    and height of the nominal climb. A tilted rocket in flight moves in a random direction between
    straight up, as after a gust, and along its own axis, as after a tilted launch.

    Burnout ends an episode as *truncated*, not terminated. Nothing bad happens then, and a policy
    that does not observe the clock cannot see it coming, so a learner should value the last state as
    if the flight went on.
    """

    def __init__(self, task: spec.AscentTask, vehicle: "Vehicle", *, dt: float, randomization: DispersionSpec):
        schedule = launch_schedule(vehicle)
        super().__init__(task, schedule, steered_motors(vehicle))
        self.guidance = task.guidance
        self.facts = vehicle_facts(vehicle, dt=dt, schedule=schedule)
        self.guided = task.start != "flight"
        if self.guided and vehicle.plant.guide is None:
            raise ValueError("episodes that start on the pad need a vehicle compiled with a LaunchSpec of mode 'pad' or 'rail'; or use start: flight")
        burn = self.facts.burn_time * largest(randomization, "burn_time_scale")
        self.longest = self.facts.ignition_delay + largest(randomization, "ignition_delay") + burn

        clock = np.linspace(0.0, self.facts.burn_time, 200)     # s since the steered motor lit
        climb = vertical_flight(vehicle, self.facts.ignition_delay + clock).state
        height = (climb[:, 2] - climb[0, 2]).numpy()
        if height.max() < 2 * _CLEAR:
            raise ValueError(f"{vehicle.spec.name!r} does not get off the pad: the motor lifts it by {height.max():.2f} m. Check motor and mass")
        self.climb = Table1D(clock, np.column_stack([height, climb[:, S.VEL.stop - 1].numpy()]))
        self._first = float(clock[np.argmax(height > _CLEAR)])

    def start(self, plant, ep, generator, difficulty):
        n, like = ep.batch, ep.data
        u = torch.rand(n, 9, generator=generator, device=like.device, dtype=like.dtype)
        tilt = in_disc(u[:, 0:2], difficulty * math.radians(self.spec.initial_tilt_deg))
        chance = {"pad": 1.0, "flight": 0.0, "mixed": 0.5}[self.spec.start]
        on_pad = (u[:, 2:3] < chance).to(like.dtype)

        # On the pad: standing at rest on ground that is not level.
        ground = ep.replace(launch_tilt=ep.launch_tilt + on_pad * tilt)
        # In flight: some way into the burn, at the nominal speed.
        clock = self._first + u[:, 3:4] * (_LATEST_START * self.facts.burn_time - self._first)
        height, speed = self.climb(clock).split(1, dim=-1)
        lean = tilted(tilt)
        path = tilted(u[:, 4:5] * tilt)
        rate = in_ball(u[:, 5:8], difficulty * math.radians(self.spec.initial_rate_deg_s))
        nose = lean if plant.guide is None else torch.where(on_pad > 0.5, plant.guide.direction(ground), lean)
        aloft = 1.0 - on_pad
        up = lean.new_tensor([[0.0, 0.0, 1.0]])
        foot = height * up if plant.guide is None else torch.where(on_pad > 0.5, plant.guide.origin, plant.guide.origin + height * up)

        x = plant.layout.zeros(n, device=like.device, dtype=like.dtype)
        x = torch.cat([foot, attitude(nose, 2.0 * math.pi * u[:, 8:9]), aloft * speed * path, aloft * rate, x[:, S.GIMBAL.start:]], dim=-1)
        t = aloft * (self.facts.ignition_delay + ep.ignition_delay + clock * ep.burn_time_scale)
        return t, x, self._context(plant, ground, on_pad)

    def judge(self, t, x, out, ctx, miss):
        crashed = (aft_height(x, out) < _BELOW_GROUND) & (ctx.on_rail[:, 0] < 0.5)
        failed = (miss > self._too_far) | crashed
        done = (t[:, 0] >= self._burnout(ctx)) & ~failed
        return Verdict(failed=failed, terminated=failed, truncated=done, success=done)


def aft_height(x: Tensor, out: PlantOutput) -> Tensor:
    """(N,) m, height of the aft end above the launch site."""
    return x[:, 2] - quat_rotate(x[:, S.QUAT], out.mass.cg)[:, 2]


# --- landing --------------------------------------------------------------------------------------


class Landing(Task):
    """Fall tail first, light the landing motor at the right height and touch down softly on the pad.

    The steered motor is the landing motor; any other motor that lights at launch has burnt out
    before the episode begins. A solid motor cannot be throttled, so the height of ignition decides
    how fast the rocket arrives, and tilting the thrust away is the only correction afterwards.
    The estimate behind that height (:func:`landing_burn`) assumes the nominal rocket, upright, in
    calm air.

    The episode ends at the first contact of the aft end with the ground. What a motor that is
    still burning would do to the standing rocket is not simulated.
    """

    lights_motor = True
    goal = "landed"

    def __init__(self, task: spec.LandingTask, vehicle: "Vehicle", *, dt: float, randomization: DispersionSpec):
        steered = steered_motors(vehicle)
        others = [_SPENT if lit < NEVER else NEVER for lit in launch_schedule(vehicle)]
        super().__init__(task, [NEVER if k in steered else lit for k, lit in enumerate(others)], steered)
        self.guidance = GuidanceSpec()
        burning = [0.0 if k in steered else lit for k, lit in enumerate(others)]
        facts = vehicle_facts(vehicle, dt=dt, schedule=burning)
        burn = landing_burn(vehicle, burning, facts, arrival=0.5 * task.touchdown_speed, authority=task.ignition_authority)
        self.facts = replace(facts, landing=burn)
        self._level = _miss_at(task.touchdown_tilt_deg)
        self._check_reachable(burn)
        # Long enough to fall all the way and then to burn out. Who is still up by then has bounced.
        ignition = facts.ignition_delay + largest(randomization, "ignition_delay")
        self.longest = math.sqrt(2.0 * max(task.altitude) / G0) + ignition + facts.burn_time * largest(randomization, "burn_time_scale")

    def _check_reachable(self, burn: LandingBurn) -> None:
        height, speed = min(self.spec.altitude), max(self.spec.descent_speed)
        needed = float(np.interp(speed, burn.speeds, burn.heights))
        if height < needed:
            raise ValueError(f"from {height:g} m at {speed:g} m/s this motor cannot stop the rocket any more: it needs {needed:.1f} m. "
                             "Raise task.altitude or lower task.descent_speed")

    def start(self, plant, ep, generator, difficulty):
        n, like, task = ep.batch, ep.data, self.spec
        u = torch.rand(n, 7, generator=generator, device=like.device, dtype=like.dtype)
        spread = lambda ends, v: 0.5 * (ends[0] + ends[1]) + difficulty * (ends[1] - ends[0]) * (v - 0.5)  # noqa: E731
        height, fall = spread(task.altitude, u[:, 0:1]), spread(task.descent_speed, u[:, 1:2])
        nose = tilted(in_disc(u[:, 2:4], difficulty * math.radians(task.initial_tilt_deg)))
        aside = in_disc(u[:, 4:6], difficulty * task.lateral_offset)
        x = plant.layout.zeros(n, device=like.device, dtype=like.dtype)
        x = torch.cat([aside, height, attitude(nose, 2.0 * math.pi * u[:, 6:7]), torch.zeros_like(aside), -fall, x[:, S.OMEGA.start:]], dim=-1)
        return torch.zeros_like(height), x, self._context(plant, ep, torch.zeros_like(height))

    def judge(self, t, x, out, ctx, miss):
        lost = miss > self._too_far
        down = aft_height(x, out) <= 0.0
        soft = down & (x[:, S.VEL.stop - 1].abs() <= self.spec.touchdown_speed) & (miss <= self._level)
        return Verdict(failed=lost | (down & ~soft), terminated=lost | down, truncated=torch.zeros_like(lost), success=soft)

    def arrival_cost(self, x, miss):
        """How hard the touchdown is, relative to what counts as a landing.

        Quadratic for a soft landing and linear for a crash, so that a wreck does not drown
        everything else a gradient has to say.
        """
        speed = x[:, S.VEL.stop - 1] / self.spec.touchdown_speed
        return torch.sqrt(1.0 + speed**2) - 1.0 + torch.sqrt(1.0 + miss / self._level) - 1.0


def landing_burn(vehicle: "Vehicle", schedule: list[float], facts: VehicleFacts, *, arrival: float, authority: float) -> LandingBurn:
    """At which height to light the landing motor so that the rocket meets the ground at ``arrival`` m/s.

    Lets the nominal rocket fall straight down from a range of speeds. Aiming for a stop exactly at
    the ground would be a mistake, because a motor that still pushes harder than the weight lifts a
    rocket that stopped a little too high up again.

    Args:
        schedule: ignition time of each motor when the landing motor lights at zero, s.
    """
    t, slowing, fastest, centre = _powered_fall(vehicle, schedule, facts)
    start = np.linspace(0.0, fastest, 80)
    speed, drop = np.tile(start, (len(t), 1)), np.zeros((len(t), len(start)))
    for i, step in enumerate(np.diff(t)):
        brake = slowing(i, speed[i])
        speed[i + 1] = speed[i] - 0.5 * step * (brake + slowing(i + 1, speed[i] - step * brake))
        drop[i + 1] = drop[i] + 0.5 * step * (speed[i] + speed[i + 1])
    # It still gains speed until the thrust has built up. After that, when is it slow enough?
    past_peak = np.arange(len(t))[:, None] >= speed.argmax(axis=0)
    slow = past_peak & (speed <= arrival)
    stops = slow.any(axis=0)
    if not stops.any():
        raise ValueError(f"the steered motor of {vehicle.spec.name!r} is too weak to land it; it needs more thrust than weight")
    height = drop[slow.argmax(axis=0), np.arange(len(start))]
    # Beyond the last speed it can stop from, the motor is lit at once, whatever the height.
    speeds, heights = np.append(start[stops], 1.001 * start[stops][-1]), np.append(height[stops], 1e5)
    return LandingBurn(tuple(speeds.tolist()), tuple(heights.tolist()), centre=centre, authority=authority)


def _powered_fall(vehicle: "Vehicle", schedule: list[float], facts: VehicleFacts) -> tuple[np.ndarray, Callable[[int, np.ndarray], np.ndarray], float, float]:
    """The vertical motion of the nominal rocket in calm air while its landing motor burns.

    Thrust and mass against time and drag against speed are read off the plant in two evaluations.

    Returns:
        Instants since the ignition command (s), a function that gives the deceleration (m/s^2) at
        the ``i``-th of them for fall speeds (m/s), the speed the motor takes away without gravity
        (m/s), and the height of the centre of mass above the aft end at the start (m).
    """
    plant, end = reference_plant(vehicle), facts.ignition_delay + facts.burn_time
    corners = [facts.ignition_delay + plant.propulsion.motors[k].time for k in steered_motors(vehicle)]     # where thrust bends or jumps
    t = np.unique(np.concatenate([np.linspace(0.0, end, math.ceil(end / 0.002) + 1), *corners]))
    n = len(t)
    ctx = plant.context(EpisodeParams.nominal(n, dtype=torch.float64).replace(wind_scale=0.0, turbulence_scale=0.0))
    lit = facts.ignition_delay + torch.tensor([schedule], dtype=torch.float64).expand(n, -1)
    ctx = ctx.replace(t_ignite=lit, on_rail=torch.zeros_like(ctx.on_rail))
    clock, x, u = torch.as_tensor(t)[:, None], plant.layout.zeros(n, dtype=torch.float64), torch.zeros(n, plant.controls.dim, dtype=torch.float64)
    with torch.no_grad():
        rest = plant.evaluate(clock, x, u, ctx)
        thrust, mass, gravity = (v.numpy() for v in (rest.thrust.force_b[:, 2], rest.mass.mass[:, 0], -rest.air.gravity_w[:, 2]))
        fastest = float(np.trapezoid(thrust / mass, t))
        fall = np.linspace(-0.2 * fastest, 1.2 * fastest, n)
        x[:, S.VEL.stop - 1] = torch.as_tensor(-fall)
        drag = plant.evaluate(torch.full_like(clock, 0.5 * end), x, u, ctx).aero.force_b[:, 2].numpy()
    slowing = lambda i, speed: (thrust[i] + np.interp(speed, fall, drag)) / mass[i] - gravity[i]  # noqa: E731
    return t, slowing, fastest, float(rest.mass.cg[0, 2])


def build_task(task: "spec.AscentTask | spec.LandingTask", vehicle: "Vehicle", *, dt: float, randomization: DispersionSpec) -> Task:
    kind = Landing if task.type == "landing" else Ascent
    return kind(task, vehicle, dt=dt, randomization=randomization)
