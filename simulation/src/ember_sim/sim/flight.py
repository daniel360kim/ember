"""Whole flights, from the ignition command to the ground.

The plant knows how a rocket moves while nothing switches. This module supplies what does:
motors light and burn out, the rail ends, the flight computer issues a new command, stages
drop off, parachutes open.

A flight is a chain of *legs*, each one call of the integrator:

  guided    on the pad or the rail, until released
  climbing  until the top of the trajectory
  falling   until the ground, or until a motor makes the rocket climb again

A stage separation also ends a leg, because what is left has its own plant and its own body
frame. Rockets of a batch whose legs end differently go on in separate groups, so no leg has to
look out for something that cannot happen in it.

Whatever happens at a fixed delay after an event is an :class:`Action`. :class:`Timeline` turns
the events seen so far into the times of all actions, and the integrator steps on these exactly.

An order of the flight computer (``control.base.Orders``) is such an event, too. The simulator hears
of it at the control tick at which it is given and takes the instant it names for that of the event.
A landing policy names one that is still to come within the tick, and its motor lights exactly then.
The firmware decides a thousand times per second and may name one that has passed since the last
tick. The canopy then opens as of that instant, only what it would have done to the rocket until the
tick, when it has hardly begun to fill, is left out.

While integrating, only states, commands and switching times are recorded. The channels of
``sim.result`` then come from one evaluation of the plant for all recorded instants together,
which costs little more than evaluating it for one.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from ..control.base import Orders
from ..core.constants import G0, P_SL
from ..core.math3d import cross, matvec, quat_error, quat_exp, quat_from_two_vectors, quat_mul, quat_rotate, quat_to_matrix, safe_norm, tilt_angle
from ..core.params import EpisodeParams
from ..core.state import S
from ..core.types import PlantOutput
from ..dynamics.compiled import CompiledFunctions, native_threads_only, threads
from ..dynamics.interfaces import NEVER, EpisodeContext
from ..dynamics.plant import LaunchGuide, Plant
from ..dynamics.recovery import RecoveryModule
from ..geometry.build import component_names
from ..propulsion import MotorData
from ..sensors.noise import FlightNoise
from ..spec.environment import LaunchSpec
from ..spec.simulation import SimulationSpec
from ..spec.vehicle import Ignition, RecoveryTrigger
from .adaptive import RK4, Event, IntegrationError, Samples, Solution, integrate, next_tick
from .loop import MAX_EXTRA_DELAY, ClosedLoop, LoopMemory
from .native import FOR_PYTHON, MARKED, QUIET, SOURCES, TICK, NativeLeg, NativeLegs
from .result import CHANNELS, Flight, FlightEvent
from .statistics import GENTLE, crash, derived_events, hard_opening, headline_numbers
from .vehicle import Configuration, Vehicle, compass_direction

Rhs = Callable[[Tensor, Tensor, Tensor, EpisodeContext], Tensor]
Progress = Callable[[float, str], None]
LegKind = Literal["guided", "climbing", "falling"]

_SLIDING = 0.01         # m/s down the rail that count as sliding back, well above integration errors
_DIP = 0.01             # m by which the tail may swing below ground level while the rocket climbs off its pad
_HOP = 1e-3             # m to climb from standstill before turning around counts as an apogee
_LONG_STEPS = 10.0      # steps on the way down may be this many times longer than ``dt_max``
_SETTLED = 20.0         # time constants after which a servo has arrived
_LOOK_EVERY = 0.25      # s of wall time between progress reports and looks at the stop request
_INSTANTS = 16384       # charted together, about; more would not fit the processor's cache
_BENDS = 16             # of every thrust curve on which the integrator steps exactly


class FlightStopped(Exception):
    """The flights were given up because ``should_stop`` said so."""


# --- what happens when ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Action:
    """Lighting a mount, dropping a stage or opening a recovery device, ``delay`` seconds after an event."""

    name: str
    event: int | None           # column of ``Timeline.seen``; None: never, or after a burnout
    after: tuple[int, ...] = () # mounts whose burnout it waits for
    first: bool = False         # the first of these to burn out counts, not the last
    delay: float = 0.0


class Timeline:
    """When motors light, stages drop off and recovery devices open, from the events seen so far.

    ``seen`` (B, E) holds the time at which each event was first seen, NEVER before that. Its
    columns are the launch command, liftoff, what the flight computer orders (to release the
    recovery devices, to light motors), apogee, and the descent through each of ``heights``.
    A burnout needs no column: it is known as soon as the motor is lit.

    A flight computer that decides about recovery takes the place of the apogee as a trigger. The
    delay after the apogee in the vehicle file then does not count, because it stands for the time a
    flight computer takes to notice the apogee. ``ep.deploy_delay`` is that of the mechanism and
    counts from the order.

    Args:
        orders: those that are not None may be given.
    """

    LAUNCH, LIFTOFF, RELEASE, COMMAND, APOGEE = range(5)

    def __init__(self, vehicle: Vehicle, orders: Orders = Orders()):
        stages, stack = vehicle.spec.stages, vehicle.configurations[0]
        self.orders = orders
        self.names = component_names(stages)
        self.heights: list[float] = []
        self.where = [(s, m) for s, stage in enumerate(stages) for m in stage.motors]
        self.burn_times = [m.motor.burn_time for m in stack.mounts]
        self.bends = [_sharpest_bends(m.motor) for m in stack.mounts]
        self.mounts = [self._action(self.names[s][m.name], s, m.ignition, own=k) for k, (s, m) in enumerate(self.where)]
        self._order = self._resolve_order()
        #: by configuration: what makes its lowest stage drop off
        self.separations = [self._action(stages[s].name, s, stages[s].separation) for s in range(len(stages) - 1, 0, -1)]
        home = {names[p.name]: s for s, (stage, names) in enumerate(zip(stages, self.names)) for p in stage.parts}
        self.devices = [self._action(item.name, home[item.name], item.trigger) for item in stack.built.recovery]

    @property
    def event_count(self) -> int:
        """Columns of ``seen``."""
        return self.height_column(len(self.heights))

    @staticmethod
    def height_column(k: int) -> int:
        return Timeline.APOGEE + 1 + k

    @property
    def waiting_mounts(self) -> list[str]:
        """Those that are lit by an order of the flight computer."""
        return [a.name for a in self.mounts if a.event == self.COMMAND]

    @property
    def waiting_devices(self) -> list[str]:
        """Those that open on an order of the flight computer."""
        return [a.name for a in self.devices if a.event == self.RELEASE]

    def may_burn(self, k: int) -> bool:
        """Whether mount ``k`` is ever lit."""
        a = self.mounts[k]
        return a.event is not None or any(map(self.may_burn, a.after))

    def resolve(self, seen: Tensor, ep: EpisodeParams) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Times at which mounts light, mounts burn out, stages drop off and devices open.

        Each is (B, n), NEVER while its event has not been seen.
        """
        lit: list[Tensor] = [seen[:, :1]] * len(self.mounts)
        out = list(lit)
        for k in self._order:
            lit[k] = self._time(self.mounts[k], seen, out)
            out[k] = torch.where(lit[k] < NEVER, lit[k] + ep.ignition_delay + self.burn_times[k] * ep.burn_time_scale, NEVER)
        drops = [self._time(a, seen, out) for a in self.separations]
        opens = [self._time(a, seen, out, ep.deploy_delay) for a in self.devices]
        return tuple(torch.cat([seen[:, :0], *times], dim=-1) for times in (lit, out, drops, opens))

    @staticmethod
    def _time(a: Action, seen: Tensor, burnouts: list[Tensor], extra: Tensor | float = 0.0) -> Tensor:
        if a.after:
            ends = torch.cat([burnouts[k] for k in a.after], dim=-1)
            start = ends.amin(-1, keepdim=True) if a.first else ends.amax(-1, keepdim=True)
        elif a.event is None:
            return torch.full_like(seen[:, :1], NEVER)
        else:
            start = seen[:, a.event:a.event + 1]
        return torch.where(start < NEVER, start + a.delay + extra, NEVER)

    # -- reading the specification ---------------------------------------------------

    def _action(self, name: str, stage: int, trigger: Ignition | RecoveryTrigger, own: int | None = None) -> Action:
        """``own`` is the mount this is about, if it is one."""
        chute = isinstance(trigger, RecoveryTrigger)
        match trigger.event:
            case "time" if chute:
                return Action(name, self.LIFTOFF, delay=trigger.time + trigger.delay)
            case "launch" | "time":
                return Action(name, self.LAUNCH, delay=trigger.delay)
            case "apogee" if chute and self.orders.recovery is not None:
                return Action(name, self.RELEASE)
            case "command" if own is not None and self.orders.ignition is not None:
                return Action(name, self.COMMAND, delay=trigger.delay)
            case "apogee":
                return Action(name, self.APOGEE, delay=trigger.delay)
            case "altitude":
                if trigger.altitude not in self.heights:
                    self.heights.append(trigger.altitude)
                return Action(name, self.height_column(self.heights.index(trigger.altitude)), delay=trigger.delay)
            case "burnout":
                if trigger.after:
                    after = [self._mount_called(trigger.after, name, stage, own)]
                else:   # a motor follows the stage below it, anything else the motors of its own stage
                    after = [k for k, (s, _) in enumerate(self.where) if s == (stage + 1 if own is not None else stage)]
                if not after:
                    raise ValueError(f"{name!r} waits for a burnout, but it is not clear of which motor; set 'after' to the name of a motor mount")
                return Action(name, None, tuple(after), first=chute, delay=trigger.delay)
            case _:     # "never", or "command" with nobody to give it
                return Action(name, None)

    def _mount_called(self, name: str, waiting: str, stage: int, own: int | None) -> int:
        """Mount names are unique within a stage only: look there first, then below, then above."""
        nearest = sorted(range(len(self.names)), key=lambda s: (s < stage, abs(s - stage)))
        for s in nearest:
            for k, (where, mount) in enumerate(self.where):
                if where == s and k != own and name in (mount.name, self.names[s][mount.name]):
                    return k
        known = ", ".join(repr(self.names[s][m.name]) for k, (s, m) in enumerate(self.where) if k != own)
        raise ValueError(f"{waiting!r} waits for the burnout of {name!r}, but the other motor mounts are called {known or 'nothing, there are none'}")

    def _resolve_order(self) -> list[int]:
        """Mounts in an order in which each comes after those it waits for."""
        order: list[int] = []

        def visit(k: int, path: tuple[int, ...]) -> None:
            if k in path:
                circle = ", ".join(repr(self.mounts[i].name) for i in path)
                raise ValueError(f"the motor mounts {circle} wait for each other's burnout; light one of them by another event")
            if k not in order:
                for parent in self.mounts[k].after:
                    visit(parent, (*path, k))
                order.append(k)

        for k in range(len(self.mounts)):
            visit(k, ())
        return order


# --- the simulator --------------------------------------------------------------------------------


class FlightSimulator:
    """Flies batches of one vehicle.

    Args:
        vehicle: from ``compile_vehicle``. It brings the environment and the pad or rail.
        settings: integrator, duration and output.
        launch: what the vehicle was compiled with. Needed for a start in mid-air (mode "free")
            and for a roll angle on the pad.
        loop: the flight computer, built for the complete vehicle. It runs from the ignition
            command to the last burnout, or until the first recovery device opens if there are
            fins, brakes or a wheel to drive. One that decides when the recovery devices open runs
            and moves the nozzle down to the ground. A stage separation ends the steering, and the
            rest as well, unless there may be orders: these come from the uppermost stage.
        rhs: turns a plant into the function ``(t, x, u, ctx) -> x_dot`` that is integrated, for
            example ``dynamics.compiled.CompiledPlant``. If the result also has the methods
            ``evaluate`` or ``run`` of that, the sensors and the integrator make use of them, and
            with ``native`` whole stretches of a flight are flown in native code (``sim.native``).
        ground_time: s for which the flight computer is watched after the end of a flight, next to
            the rocket that lies still. The firmware takes five to be sure that it has landed.
    """

    def __init__(self, vehicle: Vehicle, settings: SimulationSpec | None = None, launch: LaunchSpec | None = None,
                 loop: ClosedLoop | None = None, *, rhs: Callable[[Plant], Rhs] | None = None, ground_time: float = 0.0):
        plant = vehicle.plant
        if loop is not None and loop.chain.channels != plant.controls.dim:
            raise ValueError(f"the control loop has {loop.chain.channels} command channels but the vehicle {plant.controls.dim}; "
                             "build the loop for this vehicle")
        self.vehicle, self.settings, self.loop = vehicle, settings or SimulationSpec(), loop
        self.launch, self.ground_time = launch or LaunchSpec(mode="pad" if plant.guide is not None else "free"), ground_time
        self.warnings = [*vehicle.warnings]
        controller = loop.controller if loop is not None else None
        self.timeline = timeline = Timeline(vehicle, controller.orders(controller.initial_memory(1)) if controller is not None else Orders())
        self.listens = timeline.orders.recovery is not None or timeline.orders.ignition is not None
        mounts, devices = range(len(timeline.mounts)), range(len(timeline.devices))
        #: What can switch, in the order in which switches due at the same instant are dealt with.
        self.switches = [
            ("control_end", 0), ("servos_rest", 0), *(("burnout", k) for k in mounts), *(("separation", k) for k in range(len(timeline.separations))),
            *(("ignition", k) for k in mounts), ("liftoff", 0), *(("deploy", k) for k in devices), *(("open", k) for k in devices),
            *(("bend", k) for k in mounts for _ in timeline.bends[k]),
        ]
        self.control_end, self.burnouts = slice(0, 1), slice(2, 2 + len(mounts))    # their columns
        self.settling = _settling_time(plant)
        self.lit_mounts = [k for k in mounts if timeline.may_burn(k)]
        self.bodies = [_Body(self, c, i, rhs) for i, c in enumerate(vehicle.configurations)]
        if timeline.orders.ignition is None:
            waiting = [a.name for a, (_, m) in zip(timeline.mounts, timeline.where) if m.ignition.event == "command"]
            self.warnings += [f"{name!r} is lit by a command, which nothing on board gives, so it stays unlit" for name in waiting]
        elif not timeline.waiting_mounts:
            self.warnings.append("the controller decides when to light a motor, but no motor waits for its command; "
                                 "give the mount of the motor it should light the ignition event 'command'")

    def fly(self, ep: EpisodeParams, *, seed: int = 0, numbers: Sequence[int] | None = None, progress: Progress | None = None,
            should_stop: Callable[[], bool] | None = None) -> list[Flight]:
        """One flight for every row of ``ep``, which needs the dtype and device of the vehicle.

        A flight does not depend on what else is in the batch. A rocket whose integration fails is
        taken out and the others go on; its flight ends early and says so in its warnings. If it is
        alone, the ``IntegrationError`` is raised.

        Args:
            seed: of the sensor noise.
            numbers: which flights these are, if they are part of a larger campaign; 0, 1, 2, ... by
                default. Every number has noise of its own, so flight 17 can be flown again alone.
            progress: called a few times per second with a fraction from 0 to 1 and a text.

        Raises:
            FlightStopped: ``should_stop`` returned true.
        """
        with torch.inference_mode(), native_threads_only() if self.bodies[0].legs is not None else nullcontext():
            for body in self.bodies:
                body.refresh(self)
            batch = _Batch(self, ep, seed, range(ep.batch) if numbers is None else numbers, progress, should_stop)
            legs = [batch.launch()]
            while legs:
                legs += batch.fly(legs.pop(0))
            return batch.flights()

    def schedule(self, ctx: _Context, body: _Body) -> _Context:
        """The context with everything that follows from the events seen so far."""
        ep = ctx.plant.ep
        lit, burnout, separation, deploy = self.timeline.resolve(ctx.seen, ep)
        if self.loop is None or self.timeline.orders.recovery is not None:
            control_end = torch.full_like(ctx.going, NEVER)
        elif body.plant.controls.extra:
            control_end = torch.cat([torch.full_like(ctx.going, NEVER), deploy], dim=-1).amin(-1, keepdim=True)
        else:
            control_end = torch.cat([torch.zeros_like(ctx.going), burnout[:, self.lit_mounts]], dim=-1).amax(-1, keepdim=True)
        ignition = torch.where(lit < NEVER, lit + ep.ignition_delay, NEVER)
        bends = [ignition[:, k:k + 1] + ep.burn_time_scale * ignition.new_tensor([times]) for k, times in enumerate(self.timeline.bends)]
        opened = deploy + ctx.fill_time
        switches = torch.cat([control_end, control_end + self.settling, burnout, separation, ignition, ctx.liftoff, deploy, opened, *bends], dim=-1)
        plant = ctx.plant.replace(t_ignite=lit[:, body.mount_of_motor], t_deploy=deploy[:, :body.devices], fill_time=ctx.fill_time[:, :body.devices])
        return replace(ctx, plant=plant, switches=torch.where(body.concerns, switches, NEVER))


class _Body:
    """One configuration of the vehicle.

    Mounts and recovery devices are numbered from the uppermost stage down, so those of a later
    configuration are the first ones of the complete vehicle.
    """

    def __init__(self, sim: FlightSimulator, configuration: Configuration, index: int, rhs: Callable[[Plant], Rhs] | None):
        self.configuration, self.plant = configuration, configuration.plant
        self.mounts, self.devices = len(configuration.mounts), len(configuration.built.recovery)
        self.mount_of_motor = [k for k, m in enumerate(configuration.mounts) for _ in range(m.motors.start, m.motors.stop)]
        self.recovery = next((m for m in self.plant.modules_ if isinstance(m, RecoveryModule)), None)
        self.length = configuration.built.geometry.length
        self.steered = sim.loop is not None and index == 0
        self.watched = self.steered or sim.listens      # by a flight computer that may only have orders to give
        self.tail = sim.vehicle.configurations[0].built.stage_offsets[len(configuration.stages) - 1]     # m, its station in the complete vehicle
        here = {"burnout": self.mounts, "ignition": self.mounts, "bend": self.mounts, "deploy": self.devices, "open": self.devices,
                "control_end": self.steered, "servos_rest": self.steered, "liftoff": self.plant.guide is not None}
        concerns = [k == index if kind == "separation" else k < here[kind] for kind, k in sim.switches]
        self.concerns = torch.tensor([concerns], device=self.plant.mass.air_mass.device)
        self._f = rhs(self.plant) if rhs is not None else None
        self.fastest = self._f if hasattr(self._f, "evaluate") and hasattr(self._f, "launch_state") else self.plant
        self.evaluate = (self._f if hasattr(self._f, "evaluate") else self.plant).evaluate
        if hasattr(self._f, "run") and not hasattr(self._f, "native"):      # the integrator hands over whole steps; see integrate
            self.run = lambda function, inputs, ctx, **structure: self._f.run(function, inputs, ctx.u, ctx.plant, **structure)
        self.computer = _Computer(sim, self) if self.watched else None
        self.laws = _Laws(sim, self)
        stops = [{"bend": MARKED, "open": QUIET}.get(what, FOR_PYTHON) for what, _ in sim.switches] + [TICK] * self.watched
        self.legs = NativeLegs(self._f, self.laws, self.computer, stops, lambda ctx: ctx.switched) if hasattr(self._f, "native") else None
        self.chart, self.charted = _Chart(self), None
        self.last: tuple[Tensor, Tensor, PlantOutput] | None = None     # what the plant worked out most recently, and where

    def ask(self, t: Tensor, x: Tensor, ctx: _Context) -> None:
        """Look up native code for what comes after the flight, or start building it, given an instant for example."""
        if self.charted is None:
            example = x, ctx.heard, ctx.plant.ep, self.evaluate(t, x, ctx.u, ctx.plant)
            self.charted = CompiledFunctions("channels", self.chart, {"channels": _channels}, {"channels": example}, sources=SOURCES, **self._f.build_options)

    def refresh(self, sim: FlightSimulator) -> None:
        """Take note of what the owner of the simulator has changed since the last flight."""
        self.laws.ground_height = sim.settings.ground_height
        if self.legs is not None:
            self.legs.refresh()

    def __call__(self, t: Tensor, x: Tensor, ctx: _Context) -> Tensor:
        """Right-hand side for the integrator."""
        if self._f is not None:
            return self._f(t, x, ctx.u, ctx.plant)
        self.last = t, x, self.evaluate(t, x, ctx.u, ctx.plant)
        return self.last[2].xdot

    def tick(self, *now: Any) -> tuple[Tensor, _Context]:
        """What the flight computer makes of these arguments."""
        if self.legs is None or not self.legs.wanted:
            return self.computer(*now)
        self.legs.ask_for_ticks(*now)
        return self.legs.ticks("tick", *now)

    def channels(self, t: Tensor, x: Tensor, held: Tensor, ep: EpisodeParams) -> dict[str, Tensor]:
        """The channels of ``sim.result`` that this configuration has, at instants with states ``x`` and with ``held`` from :meth:`_Laws.observe`."""
        widths = [self.plant.controls.dim, self.plant.propulsion.count, 1, self.devices, self.devices, sum(_HEARD)]
        u, t_ignite, on_rail, t_deploy, fill_time, heard = held.split(widths, dim=-1)
        out = self.evaluate(t, x, u, EpisodeContext(ep, t_ignite, on_rail, t_deploy, fill_time))
        return self.charted("channels", x, heard, ep, out) if self.charted is not None else _channels(self.chart, x, heard, ep, out)

    def output(self, t: Tensor, x: Tensor, ctx: _Context, rows: Tensor) -> PlantOutput:
        """Everything the plant knows at this instant, valid for the marked ``rows`` (B, 1).

        The integrator has usually just been there, because the last stage of a step is the
        derivative at its end.
        """
        if self.last is not None and self.last[1].shape == x.shape:
            then, there, out = self.last
            close = 1e-9 + 32.0 * torch.finfo(t.dtype).eps * t
            if bool((((there == x).all(-1, keepdim=True) & ((t - then).abs() <= close)) | ~rows).all()):
                return out
        self.last = t, x, self.evaluate(t, x, ctx.u, ctx.plant)
        return self.last[2]


class _End(IntEnum):
    """Why a leg ended for a rocket."""

    RELEASED = 1        # from the pad or the rail
    TOPPED = 2          # passed the highest point
    CLIMBS = 3          # a motor turned the fall around
    SEPARATED = 4       # dropped a stage
    OVER = 5            # landed, or nothing more to simulate


_HEARD = (2, 4, 4, 1, 1)    # widths of the parts of _Context.heard


@dataclass
class _Context:
    """What the integrator carries along besides the state, one row per rocket."""

    u: Tensor                   # (B, nu) plant input
    plant: EpisodeContext
    liftoff: Tensor             # (B, 1) s, when thrust first exceeds weight; NEVER if it does not, or without a pad
    seen: Tensor                # (B, E) see Timeline
    fill_time: Tensor           # (B, D) s, of every recovery device of the vehicle
    switches: Tensor            # (B, N) s, when each of FlightSimulator.switches is due
    switched: Tensor            # (B, N) bool, whether that has been dealt with
    going: Tensor               # (B, 1) 1 while the leg goes on, then minus the _End
    cg: Tensor                  # (B, 1) m, station of the centre of gravity at the last control tick, or where the leg began
    top: Tensor                 # (B, 1) m, height above which turning around counts as an apogee
    memory: LoopMemory | None   # of the flight computer, once it has started
    heard: Tensor               # (B, 12) from its last tick, else NaN: nozzle command, reference attitude, estimated attitude, altitude and vertical speed

    def rows(self, keep: Tensor) -> _Context:
        p, m = self.plant, self.memory
        return _Context(
            self.u[keep], EpisodeContext(p.ep.index(keep), p.t_ignite[keep], p.on_rail[keep], p.t_deploy[keep], p.fill_time[keep]),
            *(getattr(self, k)[keep] for k in ("liftoff", "seen", "fill_time", "switches", "switched", "going", "cg", "top")),
            LoopMemory(*(getattr(m, k)[keep] for k in m.__dataclass_fields__)) if m is not None else None, self.heard[keep],
        )


@dataclass
class _Leg:
    """Rockets with the same configuration that look out for the same events."""

    kind: LegKind
    stage: int                  # index of the configuration
    rows: Tensor                # (b,) which flights of the batch these are
    t: Tensor
    x: Tensor
    ctx: _Context

    def only(self, keep: Tensor) -> _Leg:
        return _Leg(self.kind, self.stage, self.rows[keep], self.t[keep], self.x[keep], self.ctx.rows(keep))


@dataclass
class _Mark:
    """What holds from an event on, for one or more rockets of a leg."""

    name: str                   # of the event; empty for a sample at an instant that is not called one
    detail: str
    rows: Tensor                # positions in the leg
    t: Tensor
    x: Tensor
    held: Tensor                # see _LegRun.observe


@dataclass
class _Piece:
    """Everything recorded during one leg."""

    body: _Body
    rows: Tensor
    samples: Samples
    marks: list[_Mark]


class _Laws(nn.Module):
    """What the integrator asks for at every step of a leg, as functions of time, state and context and of the numbers of one configuration.

    They consist of torch operators and look at none of their arguments in Python, so that ``sim.native`` can translate them.
    """

    def __init__(self, sim: FlightSimulator, body: _Body):
        super().__init__()
        self.guide, self.propulsion, self.mass = body.plant.guide, body.plant.propulsion, body.plant.mass
        self.on_rail = self.guide is not None and self.guide.length > 0
        self.length, self.ground_height, self.heights = body.length, sim.settings.ground_height, tuple(sim.timeline.heights)     # m
        self.burnouts, self.control_end, self.motors = sim.burnouts, sim.control_end, bool(sim.lit_mounts)
        self.tick = sim.loop.dt if body.watched else None       # s

    def events(self, kind: LegKind) -> list[Event]:
        """Only what can happen in this kind of leg, so that no function needs to be switched off."""
        events = [Event("leg_end", lambda t, x, ctx: ctx.going, -1, terminal=True)]
        rate = lambda x: x[:, S.VEL][:, 2:3]  # noqa: E731
        if kind == "guided":
            if self.on_rail:    # a pad lets go at liftoff, which is known in advance
                events.append(Event("rail_exit", lambda t, x, ctx: self.travel(t, x, ctx) - self.guide.length, 1, terminal=True))
                events.append(Event("slides_back", lambda t, x, ctx: (x[:, S.VEL] * self.guide.direction(ctx.plant.ep)).sum(-1) + _SLIDING, -1, terminal=True))
            return events
        if kind == "climbing":
            return [*events, Event("landing", lambda t, x, ctx: self.clearance(t, x, ctx) + _DIP, -1, terminal=True),
                    Event("apogee", lambda t, x, ctx: torch.where(x[:, 2:3] > ctx.top, rate(x), 1.0), -1, terminal=True)]
        events.append(Event("landing", self.clearance, -1, terminal=True))
        for k, height in enumerate(self.heights):
            column = Timeline.height_column(k)
            above = lambda t, x, ctx, at=slice(column, column + 1), height=height: torch.where(ctx.seen[:, at] < NEVER, 1.0, x[:, 2:3] - height)  # noqa: E731
            events.append(Event(f"height {k}", above, -1))
        if self.motors:
            events.append(Event("climb", lambda t, x, ctx: torch.where(self.burnt_out(t, ctx), -1.0, rate(x)), 1, terminal=True))
        return events

    def clearance(self, t: Tensor, x: Tensor, ctx: _Context) -> Tensor:
        """Height of the lower end of the airframe above the ground it lands on, m (B, 1)."""
        q = x[:, S.QUAT]
        upright = 1.0 - 2.0 * (q[:, 0:1] ** 2 + q[:, 1:2] ** 2)     # vertical component of the body axis
        tail = -ctx.cg * upright
        return x[:, 2:3] - self.ground_height + torch.minimum(tail, tail + self.length * upright)

    def travel(self, t: Tensor, x: Tensor, ctx: _Context) -> Tensor:
        """Distance the tail has moved along the rail, m (B, 1).

        The state follows the centre of gravity, which also moves inside the airframe while
        propellant burns: by 12 mm on the 5 m rail of a large motor.
        """
        ep = ctx.plant.ep
        motors = self.propulsion.sample(t, ctx.plant.t_ignite, torch.full_like(t, P_SL), ep)
        return self.guide.travel(x[:, S.POS], self.mass(motors, torch.zeros_like(x[:, S.GIMBAL]), ep)[0].cg, ep)

    def burnt_out(self, t: Tensor, ctx: _Context) -> Tensor:
        """Rows (B, 1) in which every motor lit so far, or about to be, has burnt out."""
        burnouts = ctx.switches[:, self.burnouts]
        return ~((burnouts > t + 1e-9) & (burnouts < NEVER)).any(-1, keepdim=True)

    def stops(self, t: Tensor, ctx: _Context) -> Tensor:
        """The switches, and the next control tick as the last column if there is a flight computer."""
        if self.tick is None:
            return ctx.switches
        tick, end = next_tick(t, self.tick), ctx.switches[:, self.control_end]
        return torch.cat([ctx.switches, torch.where(tick < end - 1e-9, tick, NEVER)], dim=-1)

    def observe(self, t: Tensor, x: Tensor, ctx: _Context) -> Tensor:
        """What the plant needs besides the state to be evaluated again, and what the flight computer said."""
        p = ctx.plant
        return torch.cat([ctx.u, p.t_ignite, p.on_rail, p.t_deploy, p.fill_time, ctx.heard], dim=-1)


class _Computer(nn.Module):
    """The flight computer at work on one configuration of the vehicle. What is said of :class:`_Laws` holds here, too, if it holds for the controller."""

    def __init__(self, sim: FlightSimulator, body: _Body):
        super().__init__()
        self.loop, self.steers, self.listens = sim.loop, body.steered, sim.listens
        self.tail = body.tail if body.tail > 0.0 else None

    def forward(self, t: Tensor, x: Tensor, ctx: _Context, out: PlantOutput, noise: Tensor) -> tuple[Tensor, _Context]:
        """A control tick for every row, whether it has given an order that is not in ``ctx.seen`` yet (B, 1), and the new context.

        ``out`` is what the plant says at this instant, ``noise`` the random numbers of the sensors.
        """
        u, sensed = ctx.u, self.sensed(out)
        if self.loop.controller is None:
            nav, ref, memory = self.loop.observe(t, sensed, x, ctx.plant, ctx.memory, noise)
        else:
            command, nav, ref, memory = self.loop.tick(t, sensed, x, ctx.plant, ctx.memory, noise)
            u = command if self.steers else u
        heard = torch.cat([memory.command[:, :2], ref.quat, nav.quat, nav.altitude, nav.velocity[:, 2:3]], dim=-1)
        ctx = replace(ctx, u=u, memory=memory, heard=heard, cg=out.mass.cg[:, 2:3])
        return (self.seen(ctx) != ctx.seen).any(-1, keepdim=True) if self.listens else torch.zeros_like(t), ctx

    def sensed(self, out: PlantOutput) -> PlantOutput:
        """With stations counted from the aft end of the complete vehicle, like the places of the sensors."""
        if self.tail is None:
            return out
        cg = out.mass.cg
        return replace(out, mass=replace(out.mass, cg=torch.cat([cg[:, :2], cg[:, 2:3] + self.tail], dim=-1)))

    def seen(self, ctx: _Context) -> Tensor:
        """``ctx.seen`` with what the flight computer has ordered by now."""
        orders, columns = self.loop.controller.orders(ctx.memory.controller), list(ctx.seen.split(1, dim=-1))
        for column, instant in ((Timeline.RELEASE, orders.recovery), (Timeline.COMMAND, orders.ignition)):
            if instant is not None:
                columns[column] = instant
        return torch.cat(columns, dim=-1)


class _Chart(nn.Module):
    """What :func:`_channels` has to know about a configuration."""

    def __init__(self, body: _Body):
        super().__init__()
        self.plant, self.steered, self.watched = body.plant, body.steered, body.watched


class _LegRun:
    """What the integrator calls back while one leg is flown."""

    def __init__(self, batch: _Batch, leg: _Leg):
        self.batch, self.sim, self.kind = batch, batch.sim, leg.kind
        self.body = self.sim.bodies[leg.stage]
        self.body.last = None
        if self.body.legs is not None:
            self.body.legs.begin()
        self.laws, self.loop = self.body.laws, self.sim.loop if self.body.watched else None
        self.rows = leg.rows
        self.marks: list[_Mark] = []

    def begin(self, leg: _Leg) -> _Leg:
        """Deal with what is already past, or due, when the leg starts."""
        t, x, everyone = leg.t, leg.x, torch.ones_like(leg.t, dtype=torch.bool)
        ctx = replace(leg.ctx, going=torch.ones_like(t))
        if self.kind == "falling":      # the top is behind, and so is every trigger height above it
            heights = x.new_tensor([self.sim.timeline.heights]).expand(len(t), -1)
            past = torch.cat([*[~everyone] * Timeline.APOGEE, everyone, x[:, 2:3] <= heights], dim=-1)
            ctx = replace(ctx, seen=torch.where(past & (ctx.seen >= NEVER), t, ctx.seen))
        ctx = self.sim.schedule(ctx, self.body)
        if self.kind == "guided":
            ctx = self.sim.schedule(replace(ctx, liftoff=self._liftoff_time(t, x, ctx)), self.body)
        out = self.body.output(t, x, ctx, everyone)
        ctx = replace(ctx, cg=out.mass.cg[:, 2:3])
        if self.loop is not None and ctx.memory is None:
            ctx = self._tick(t, x, replace(ctx, memory=self.loop.initial_memory(t, out, x, ctx.plant)), everyone)
            ctx = self._listen(t, x, ctx) if self.sim.listens else ctx
        x, ctx = self._switch(t, x, ctx)
        if self.kind == "guided":
            ctx = self._give_up(everyone, t, x, ctx)
        elif self.kind == "falling":    # it may have toppled over where it stood
            ctx = self._finish("landing", "", self.laws.clearance(t, x, ctx) <= 0.0, t, x, ctx)
            if self.sim.settings.stop == "apogee":
                ctx = self._end(_End.OVER, everyone, ctx)
        # At liftoff thrust and weight balance, so for some microseconds a rocket may as well sink.
        ctx = replace(ctx, top=torch.where(x[:, S.VEL][:, 2:3] < 0.01, x[:, 2:3] + _HOP, -math.inf))
        self.mark("", "", everyone, t, x, ctx)      # the uniform output need not include this instant
        return replace(leg, x=x, ctx=ctx)

    def _liftoff_time(self, t: Tensor, x: Tensor, ctx: _Context) -> Tensor:
        """When thrust first exceeds weight along the pad or rail (B, 1), NEVER if it does not.

        Until then nothing moves, so the net force depends on time only and can be searched in
        advance. The integrator then steps on the moment at which the rocket breaks loose
        instead of groping for the kink in its motion.
        """
        ep, n = ctx.plant.ep, 64
        burnouts = ctx.switches[:, self.sim.burnouts]
        low, high = t, torch.cat([t, torch.where(burnouts < NEVER, burnouts, t)], dim=-1).amax(-1, keepdim=True)
        rows = torch.arange(len(t), device=t.device).repeat_interleave(n)
        free = ctx.rows(rows).plant.replace(on_rail=t.new_zeros(len(rows), 1))
        along = self.body.plant.guide.direction(ep).unsqueeze(1)
        for _ in range(3):      # each round narrows the bracket at least 32 times
            grid = low + (high - low) * torch.linspace(0.0, 1.0, n, device=t.device, dtype=t.dtype) ** 2     # dense at the start, where igniters spike
            force = (self.body.evaluate(grid.reshape(-1, 1), x[rows], ctx.u[rows], free).accel_w.unflatten(0, (-1, n)) * along).sum(-1)
            first = (force > 0).long().argmax(-1, keepdim=True).clamp_min(1)
            lifts = (force > 0).any(-1, keepdim=True)
            low, high = grid.gather(1, first - 1), grid.gather(1, first)
        before, after = force.gather(1, first - 1), force.gather(1, first)
        share = (before / (before - after)).clamp(0.0, 1.0)       # thrust is linear between its samples
        return torch.where(lifts, low + share.nan_to_num(0.0) * (high - low), NEVER)

    # -- events ---------------------------------------------------------------------------

    def events(self) -> list[Event]:
        """Those of the laws. Of these the first is asked for in every step, however small, while the next sample may be minutes away."""
        going, *others = self.laws.events(self.kind)
        return [replace(going, fn=self._goes_on), *others]

    def _goes_on(self, t: Tensor, x: Tensor, ctx: _Context) -> Tensor:
        self.batch.look(self.kind, t, x, ctx)
        return ctx.going

    def on_event(self, t: Tensor, x: Tensor, ctx: _Context, fired: dict[str, Tensor]) -> tuple[Tensor, _Context]:
        for name, rows in fired.items():
            if name == "leg_end" or not bool(rows.any()):
                continue
            if name == "rail_exit":
                ctx = self._release(rows, ctx)
                self.mark("rail_exit", "", rows, t, x, ctx)
            elif name == "slides_back":
                ctx = self._finish("no_liftoff", "stopped on the rail and slides back", rows, t, x, ctx)
            elif name == "apogee":
                self.mark("apogee", "", rows, t, x, ctx)
                ctx = self._end(_End.TOPPED, rows, ctx)
            elif name == "landing":
                ctx = self._finish("landing", "", rows, t, x, ctx)
            elif name == "climb":
                ctx = self._end(_End.CLIMBS, rows, ctx)
            else:
                ctx = self._see(self.sim.timeline.height_column(int(name.split()[1])), rows, t, ctx)
        return self._switch(t, x, self.sim.schedule(ctx, self.body))

    # -- stops ----------------------------------------------------------------------------

    def on_stop(self, t: Tensor, x: Tensor, ctx: _Context, hit: Tensor) -> tuple[Tensor, _Context]:
        if self.loop is not None:
            hit, tick = hit[:, :-1], hit[:, -1:]
            if bool(tick.any()):
                ctx = self._tick(t, x, ctx, tick)
            if self.sim.listens:        # also to what a tick in native code has ordered
                ctx = self._listen(t, x, ctx)
        return self._switch(t, x, ctx) if self.sim.listens or bool(hit.any()) else (x, ctx)

    def _tick(self, t: Tensor, x: Tensor, ctx: _Context, rows: Tensor) -> _Context:
        """One step of the flight computer for the marked rows."""
        _, after = self.body.tick(t, x, ctx, self.body.output(t, x, ctx, rows), self.batch.noise(self.rows, t))
        if bool(rows.all()):
            return after
        u, heard, cg = (torch.where(rows, new, old) for new, old in ((after.u, ctx.u), (after.heard, ctx.heard), (after.cg, ctx.cg)))
        return replace(ctx, u=u, memory=ctx.memory.where(rows, after.memory), heard=heard, cg=cg)

    def _listen(self, t: Tensor, x: Tensor, ctx: _Context) -> _Context:
        """Enter what the flight computer has ordered by now."""
        seen = self.body.computer.seen(ctx)
        new = seen != ctx.seen
        if not bool(new.any()):
            return ctx
        ctx = self.sim.schedule(replace(ctx, seen=seen), self.body)
        if self.kind == "guided":       # with this motor it may lift off
            liftoff = torch.where(new[:, Timeline.COMMAND:Timeline.COMMAND + 1], self._liftoff_time(t, x, ctx), ctx.liftoff)
            ctx = self.sim.schedule(replace(ctx, liftoff=liftoff), self.body)
        return ctx

    def _switch(self, t: Tensor, x: Tensor, ctx: _Context) -> tuple[Tensor, _Context]:
        """Deal with every switch that is due, also with those that only become due by it."""
        now = t + 1e-9 + 32.0 * torch.finfo(t.dtype).eps * t
        while bool((due := (ctx.switches <= now) & ~ctx.switched & (ctx.going > 0)).any()):
            column = int(due.any(0).nonzero()[0])
            rows, switched = due[:, column:column + 1], ctx.switched.clone()
            switched[:, column:column + 1] |= rows
            x, ctx = self._act(*self.sim.switches[column], rows, t, x, replace(ctx, switched=switched))
        return x, ctx

    def _act(self, what: str, k: int, rows: Tensor, t: Tensor, x: Tensor, ctx: _Context) -> tuple[Tensor, _Context]:
        timeline = self.sim.timeline
        if what == "burnout":
            self.mark("burnout", timeline.mounts[k].name, rows, t, x, ctx)
            if self.kind == "guided":
                ctx = self._give_up(rows, t, x, ctx)
            if self.sim.settings.stop == "burnout":
                ctx = self._end(_End.OVER, rows & self.laws.burnt_out(t, ctx), ctx)
        elif what == "control_end":
            # The nozzle stays where it was sent; fins, brakes and wheel are let go.
            u = torch.cat([ctx.u[:, :2], torch.zeros_like(ctx.u[:, 2:])], dim=-1)
            ctx = replace(ctx, u=torch.where(rows, u, ctx.u), heard=torch.where(rows, math.nan, ctx.heard))
        elif what == "servos_rest":
            parked, u = _parked(self.body.plant, x, ctx.u)
            x, ctx = torch.where(rows, parked, x), replace(ctx, u=torch.where(rows, u, ctx.u))
        elif what == "separation":
            self.mark("separation", timeline.separations[k].name, rows, t, x, ctx)
            ctx = self._end(_End.SEPARATED, rows, ctx)
        elif what == "ignition":
            self.mark("ignition", timeline.mounts[k].name, rows, t, x, ctx)
            below = self.body.configuration.stages[timeline.where[k][0] + 1:]
            if below:
                self.batch.note(self.rows[rows[:, 0]], f"{timeline.mounts[k].name!r} is lit while stage {below[-1].name!r} is still attached; "
                                                       "its exhaust is taken to escape freely")
        elif what == "liftoff":
            ctx = self._see(Timeline.LIFTOFF, rows, t, ctx)
            if self.body.plant.guide.length == 0:       # a pad lets go at once, a rail goes on guiding
                ctx = self._release(rows, ctx)
            ctx = self.sim.schedule(ctx, self.body)
            self.mark("liftoff", "", rows, t, x, ctx)
        elif what == "deploy":
            out, then = self.body.output(t, x, ctx, rows), torch.minimum(t, ctx.plant.t_deploy[:, k:k + 1])
            there = x - (t - then) * out.xdot       # an order may be some milliseconds old
            airspeed = safe_norm(there[:, S.VEL] - out.air.wind_w)
            fill_time = ctx.fill_time.clone()
            fill_time[:, k:k + 1] = torch.where(rows, self.body.recovery.fill_time(airspeed)[:, k:k + 1], fill_time[:, k:k + 1])
            ctx = self.sim.schedule(replace(ctx, fill_time=fill_time), self.body)
            self.mark("deploy", timeline.devices[k].name, rows, then, there, ctx)
        elif what == "bend":    # thrust may peak here, between two samples
            self.mark("", "", rows, t, x, ctx)
        # "open": the drag of the canopy stops growing, for which the integrator only has to end a step
        return x, ctx

    # -- small steps ----------------------------------------------------------------------

    def _give_up(self, rows: Tensor, t: Tensor, x: Tensor, ctx: _Context) -> _Context:
        """Nothing left will lift a rocket that still stands on its pad without a burning motor, or one that waits for an order."""
        stands = rows & self.laws.burnt_out(t, ctx) & (ctx.seen[:, Timeline.LIFTOFF:Timeline.LIFTOFF + 1] >= NEVER)
        if self.sim.timeline.waiting_mounts:
            stands = stands & (ctx.seen[:, Timeline.COMMAND:Timeline.COMMAND + 1] < NEVER)
        return self._finish("no_liftoff", "no motor is lit" if self._never_lit(ctx) else "thrust stayed below weight", stands, t, x, ctx)

    def _never_lit(self, ctx: _Context) -> bool:
        return not bool((ctx.switches[:, self.sim.burnouts] < NEVER).any())

    def _finish(self, name: str, detail: str, rows: Tensor, t: Tensor, x: Tensor, ctx: _Context) -> _Context:
        self.mark(name, detail, rows, t, x, ctx)
        return self._end(_End.OVER, rows, ctx)

    @staticmethod
    def _end(why: _End, rows: Tensor, ctx: _Context) -> _Context:
        return replace(ctx, going=torch.where(rows & (ctx.going > 0), -float(why), ctx.going))

    @staticmethod
    def _see(event: int, rows: Tensor, t: Tensor, ctx: _Context) -> _Context:
        seen = ctx.seen.clone()
        seen[:, event:event + 1] = torch.where(rows & (seen[:, event:event + 1] >= NEVER), t, seen[:, event:event + 1])
        return replace(ctx, seen=seen)

    @staticmethod
    def _release(rows: Tensor, ctx: _Context) -> _Context:
        on_rail = torch.where(rows, 0.0, ctx.plant.on_rail)
        return replace(_LegRun._end(_End.RELEASED, rows, ctx), plant=ctx.plant.replace(on_rail=on_rail))

    # -- recording ------------------------------------------------------------------------

    def observe(self, t: Tensor, x: Tensor, ctx: _Context) -> Tensor:
        self.batch.look(self.kind, t, x, ctx)
        return self.laws.observe(t, x, ctx)

    def mark(self, name: str, detail: str, rows: Tensor, t: Tensor, x: Tensor, ctx: _Context) -> None:
        keep = rows[:, 0].nonzero()[:, 0]
        if len(keep):
            self.marks.append(_Mark(name, detail, keep, t[keep], x[keep], self.observe(t, x, ctx)[keep]))

    # -- in native code -------------------------------------------------------------------

    def shortcut(self, leg: _Leg) -> NativeLeg | None:
        """Flies the leg from one switch with consequences to the next, if the plant is native code."""
        if self.body.legs is None:
            return None
        if self.body.legs.wanted:
            self.body.legs.ask(leg.t, leg.x, leg.ctx)
            self.body.ask(leg.t, leg.x, leg.ctx)
        return NativeLeg(self.body.legs, self.kind, self)

    def random_numbers(self, t: Tensor, ctx: _Context) -> list[np.ndarray]:
        return self.batch.coming_noise(self.rows, self.laws.stops(t, ctx)[:, -1])

    def catch_up(self, t: Tensor, x: Tensor, ctx: _Context, marks: tuple[Tensor, ...]) -> None:
        self.batch.look(self.kind, t, x, ctx)
        if len(marks[0]):
            self.marks.append(_Mark("", "", *marks))


class _Batch:
    """One call of :meth:`FlightSimulator.fly`."""

    def __init__(self, sim: FlightSimulator, ep: EpisodeParams, seed: int, numbers: Sequence[int], progress: Progress | None,
                 should_stop: Callable[[], bool] | None):
        if len(numbers) != ep.batch:
            raise ValueError(f"{len(numbers)} flight numbers for {ep.batch} flights")
        if (delay := float(ep.control_delay.max())) > 1.000001 * MAX_EXTRA_DELAY:      # single precision rounds the limit itself up
            raise ValueError(f"there is no room for a control_delay of {delay:.3g} s, only for {MAX_EXTRA_DELAY:g} s; a longer one belongs into command_delay of the gimbal")
        self.sim = sim
        # A fresh object: it caches views, and those made in inference mode would break autograd elsewhere.
        self.ep = EpisodeParams(ep.data)
        precision = np.float64 if ep.data.dtype == torch.float64 else np.float32
        self._noise = FlightNoise(seed, numbers, sim.loop.sensors.draws, precision) if sim.loop is not None else None
        self.progress, self.should_stop, self._looked, self._fraction, self._top = progress, should_stop, 0.0, 0.0, 0.0
        self.notes: list[list[str]] = [list(sim.warnings) for _ in range(ep.batch)]
        self.events: list[list[FlightEvent]] = [[] for _ in range(ep.batch)]
        self.computer: list[list[tuple[str, str, float]]] = [[] for _ in range(ep.batch)]   # its events: name, detail and time, s
        self.pieces: list[_Piece] = []

    # -- legs ------------------------------------------------------------------------------

    def launch(self) -> _Leg:
        """Everybody at the ignition command, t = 0."""
        sim, plant, launch, ep = self.sim, self.sim.bodies[0].fastest, self.sim.launch, self.ep
        b, like, n = ep.batch, ep.data, len(sim.switches)
        context, seen = plant.context(ep), like.new_full((b, sim.timeline.event_count), NEVER)
        seen[:, Timeline.LAUNCH] = 0.0
        if plant.guide is not None:
            kind, x = "guided", plant.launch_state(context, math.radians(launch.roll_deg))
        else:
            kind, x = "climbing" if launch.velocity[2] > 0 else "falling", _state_in_flight(plant, context, launch)
            seen[:, Timeline.LIFTOFF] = 0.0
        ctx = _Context(
            plant=context, liftoff=like.new_full((b, 1), NEVER), seen=seen, fill_time=like.new_ones(b, len(sim.timeline.devices)),
            switches=like.new_full((b, n), NEVER), switched=torch.zeros(b, n, dtype=torch.bool, device=like.device),
            going=like.new_ones(b, 1), cg=like.new_zeros(b, 1), top=like.new_zeros(b, 1), u=like.new_zeros(b, plant.controls.dim),
            memory=None, heard=like.new_full((b, sum(_HEARD)), math.nan),
        )
        return _Leg(kind, 0, torch.arange(b, device=like.device), like.new_zeros(b, 1), x, ctx)

    def fly(self, leg: _Leg) -> list[_Leg]:
        """Integrate one leg. Returns those that follow it."""
        while len(leg.rows):
            try:
                return self._attempt(leg)
            except IntegrationError as e:
                if self.ep.batch == 1:
                    raise
                # Fly the leg again without the rocket that cannot go on.
                lost = torch.arange(len(leg.rows), device=leg.rows.device) == e.row
                row, x = int(leg.rows[e.row]), leg.x[e.row]
                self.events[row].append(FlightEvent("failed", float(leg.t[e.row]), float(x[2]), float(x[S.VEL].norm()), "somewhere after this"))
                self.notes[row].append(f"the integration failed: {e}")
                leg = leg.only(~lost)
        return []

    def _attempt(self, leg: _Leg) -> list[_Leg]:
        s, run = self.sim.settings, _LegRun(self, leg)
        leg = run.begin(leg)
        if s.integrator == "rk4":
            stepping = dict(method=RK4, dt0=s.dt, dt_max=s.dt)
        else:
            stepping = dict(rtol=s.rtol, atol=s.atol, dt0=s.dt, dt_max=s.dt_max * (_LONG_STEPS if leg.kind == "falling" else 1.0))
        end = integrate(
            run.body, leg.t, leg.x, leg.ctx, t_end=torch.where(leg.ctx.going > 0, leg.t.clamp_min(s.t_max), leg.t), layout=run.body.plant.layout,
            events=run.events(), on_event=run.on_event, stops=run.laws.stops, on_stop=run.on_stop, observe=run.observe,
            sample_dt=1.0 / s.output_rate, sample_from=torch.ceil(leg.t * s.output_rate - 1e-9) / s.output_rate, shortcut=run.shortcut(leg), **stepping,
        )
        self._time_is_up(run, end)
        if run.loop is not None and getattr(run.loop.controller, "states", ()):
            self._debrief(run, _Leg(leg.kind, leg.stage, leg.rows, end.t, end.x, end.ctx))
        self.pieces.append(_Piece(run.body, leg.rows, end.samples, run.marks))
        for mark in filter(lambda m: m.name, run.marks):
            speeds = mark.x[:, S.VEL].norm(dim=-1)
            for row, t, altitude, speed in zip(leg.rows[mark.rows].tolist(), mark.t[:, 0].tolist(), mark.x[:, 2].tolist(), speeds.tolist()):
                self.events[row].append(FlightEvent(mark.name, t, altitude, speed, mark.detail))
        return self._follow(_Leg(leg.kind, leg.stage, leg.rows, end.t, end.x, end.ctx))

    def _debrief(self, run: _LegRun, leg: _Leg) -> None:
        """Write down what the flight computers have been through by the end of a leg, and what those that are down still do."""
        controller, memory, over = run.loop.controller, leg.ctx.memory.controller, (leg.ctx.going == -float(_End.OVER))[:, 0]
        if self.sim.ground_time > 0 and bool(over.any()):
            memory = memory.index_put((over,), self._lie_still(run, leg.only(over)))
        released = controller.orders(memory).recovery
        for i, row in enumerate(leg.rows.tolist()):
            self.computer[row] = [("flight_computer", state, t) for state, t in controller.timeline(memory, i)]
            if released is not None and (t := released[i].item()) < NEVER:
                self.computer[row].append(("release", "", t))

    def _lie_still(self, run: _LegRun, leg: _Leg) -> Tensor:
        """Memory of the controllers after ``ground_time`` s next to rockets that do not move any more."""
        loop, t, x, ctx = run.loop, leg.t, leg.x.clone(), leg.ctx
        x[:, S.VEL] = x[:, S.OMEGA] = 0.0
        out = run.body.evaluate(t, x, ctx.u, ctx.plant)
        weight = -matvec(quat_to_matrix(x[:, S.QUAT]).transpose(1, 2), out.air.gravity_w)
        out, memory = replace(out, omega_dot=torch.zeros_like(weight), specific_force_b=weight, aux={}), ctx.memory
        for _ in range(round(self.sim.ground_time / loop.dt)):
            t = next_tick(t, loop.dt)
            *_, memory = loop.tick(t, run.body.computer.sensed(out), x, ctx.plant, memory, self.noise(leg.rows, t))
        return memory.controller

    def _time_is_up(self, run: _LegRun, end: Solution) -> None:
        """Note the final state of rockets that are still flying at ``t_max``."""
        s, flying = self.sim.settings, end.ctx.going > 0
        if bool(flying.any()):
            run.mark("" if s.stop == "time" else "timeout", "", flying, end.t, end.x, end.ctx)
            if s.stop != "time":
                self.note(run.rows[flying[:, 0]], f"still in the air after {s.t_max:g} s, when the simulation gave up (simulation.t_max)")

    def _follow(self, leg: _Leg) -> list[_Leg]:
        """Sort the rockets of a finished leg into the legs they fly next."""
        end = -leg.ctx.going[:, 0]
        ends = lambda why: bool((end == why).any())  # noqa: E731
        legs = [replace(leg.only(end == why), kind=kind)
                for why, kind in ((_End.RELEASED, "climbing"), (_End.CLIMBS, "climbing"), (_End.TOPPED, "falling")) if ends(why)]
        if ends(_End.SEPARATED):
            rest = self._separate(leg.only(end == _End.SEPARATED))
            up = rest.x[:, S.VEL][:, 2] > 0
            legs += [replace(rest.only(some), kind=kind) for some, kind in ((up, "climbing"), (~up, "falling")) if bool(some.any())]
        return legs

    def noise(self, rows: Tensor, t: Tensor) -> Tensor:
        """Random numbers (b, n) for the sensors at the control tick at time ``t`` (b, 1) of these flights."""
        ticks = (t[:, 0] / self.sim.loop.dt).round().long()
        return torch.as_tensor(self._noise.at(rows.cpu().numpy(), ticks.cpu().numpy())).to(t)

    def coming_noise(self, rows: Tensor, tick: Tensor) -> list[np.ndarray]:
        """The same for many ticks of each of these flights, (T, n), from the one at the time ``tick`` (b,) on. Where that is NEVER any numbers will do."""
        nothing, dt = np.zeros((1, self._noise.draws), self._noise.dtype), self.sim.loop.dt
        return [self._noise.coming(row, round(t / dt)) if t < NEVER else nothing for row, t in zip(rows.tolist(), tick.tolist())]

    def note(self, rows: Tensor, text: str) -> None:
        """Add a warning to these flights."""
        for row in rows.tolist():
            self.notes[row].append(text)

    def _separate(self, leg: _Leg) -> _Leg:
        """The stages that stay together, moving on as they did when the lowest one let go.

        Attitude and body rates carry over. The state describes the centre of mass, which is now
        another point of the same rigid body, so position and velocity become those of that point.
        Together with the dropped stage this conserves momentum. Whatever pushes the stages apart
        is left out.
        """
        old, new = self.sim.bodies[leg.stage], self.sim.bodies[leg.stage + 1]
        t, ctx, dropped = leg.t, leg.ctx, old.configuration.stages[-1].name
        self.note(leg.rows, f"stage {dropped!r} is not followed after it drops off")
        if old.steered:
            self.note(leg.rows[~ctx.switched[:, self.sim.control_end][:, 0]],
                      f"the flight computer stops steering when {dropped!r} drops off, because its control loop was built for the complete vehicle")
        x_old, u_old = _parked(old.plant, leg.x, ctx.u)
        before = old.evaluate(t, x_old, u_old, ctx.plant)

        x, u = new.plant.layout.zeros(len(t), device=t.device, dtype=t.dtype), ctx.u.new_zeros(len(t), new.plant.controls.dim)
        x[:, S.QUAT], x[:, S.OMEGA] = x_old[:, S.QUAT], x_old[:, S.OMEGA]
        if new.configuration.gimbal is old.configuration.gimbal:
            x[:, S.GIMBAL], u[:, :2] = x_old[:, S.GIMBAL], u_old[:, :2]
        for name, commands in new.plant.controls.extra.items():     # the fins that stay are the first ones
            states = new.plant.layout[name]
            x[:, states] = x_old[:, old.plant.layout[name]][:, :states.stop - states.start]
            u[:, commands] = u_old[:, old.plant.controls[name]][:, :commands.stop - commands.start]
        if not new.watched:
            ctx = replace(ctx, memory=None, heard=torch.full_like(ctx.heard, math.nan))
        ctx = self.sim.schedule(replace(ctx, u=u), new)
        after = new.evaluate(t, x, u, ctx.plant)

        arm, rot = after.mass.cg - before.mass.cg, quat_to_matrix(x[:, S.QUAT])
        arm[:, 2] += old.configuration.built.stage_offsets[len(new.configuration.stages) - 1]
        # While a motor burns, the velocity in the state is not quite that of the airframe; see dynamics.plant.
        airframe = before.air.wind_w + matvec(rot, before.aux["v_air_b"] + cross(x[:, S.OMEGA], arm))
        x[:, S.POS] = leg.x[:, S.POS] + matvec(rot, arm)
        x[:, S.VEL] = airframe - after.air.wind_w - matvec(rot, after.aux["v_air_b"])   # evaluated at zero velocity
        return _Leg(leg.kind, leg.stage + 1, leg.rows, t, x, ctx)

    def look(self, kind: LegKind, t: Tensor, x: Tensor, ctx: _Context) -> None:
        """Now and then, report progress and honour a request to stop."""
        now = time.monotonic()
        if now - self._looked < _LOOK_EVERY:
            return
        self._looked = now
        if self.should_stop is not None and self.should_stop():
            raise FlightStopped
        if self.progress is not None:
            self._fraction = max(self._fraction, self._share_done(kind, t, x, ctx))
            self.progress(self._fraction, f"{kind}, {float(t.mean()):.1f} s")

    def _share_done(self, kind: LegKind, t: Tensor, x: Tensor, ctx: _Context) -> float:
        """A guess, on average over the batch: the way up counts 0.6 by time, the way down 0.4 by height."""
        height = float(x[:, 2].mean())
        self._top = max(self._top, height)
        if kind == "falling":
            return 1.0 - 0.4 * min(max(height / max(self._top, 1.0), 0.0), 1.0)
        burnouts = ctx.switches[:, self.sim.burnouts]
        thrust_end = torch.cat([t, torch.where(burnouts < NEVER, burnouts, 0.0)], dim=-1).amax(-1, keepdim=True)
        top = thrust_end + x[:, S.VEL][:, 2:3].clamp_min(0.0) / G0       # s, as if there were no drag
        return 0.6 * float((t / top.clamp_min(1e-3)).mean())

    # -- results ---------------------------------------------------------------------------

    def flights(self) -> list[Flight]:
        """Put the pieces of every flight together."""
        legs = [[piece for piece in self.pieces if piece.body is body] for body in self.sim.bodies]
        records = [_Records(pieces) for pieces in legs if pieces]
        if not records:     # nobody got through the first leg
            return [self._flight(row, np.zeros(0), {}, given) for row, given in enumerate(self.ep.differing())]
        rows, times = np.concatenate([r.rows.cpu().numpy() for r in records]), np.concatenate([r.t[:, 0].cpu().double().numpy() for r in records])
        order = np.lexsort((times, rows))       # stable: samples at one instant stay in the order in which they were recorded
        # Of these the last one shows what holds from that instant on.
        same = (np.diff(rows[order]) == 0) & (np.diff(times[order]) < 1e-9 + 32.0 * torch.finfo(self.ep.data.dtype).eps * times[order][1:])
        order = order[np.append(~same, True)]
        times, starts = times[order], np.searchsorted(rows[order], np.arange(self.ep.batch + 1))

        def chart(some: range) -> list[dict[str, np.ndarray]]:
            first = starts[some.start]
            data = _charted(records, order[first:starts[some.stop]], self.ep)
            return [{k: v[starts[row] - first:starts[row + 1] - first].copy() for k, v in data.items()} for row in some]

        columns = [data for some in _in_threads(chart, _together(starts, _INSTANTS)) for data in some]
        return [self._flight(row, times[starts[row]:starts[row + 1]].copy(), *given) for row, given in enumerate(zip(columns, self.ep.differing()))]

    def _flight(self, row: int, times: np.ndarray, data: dict[str, np.ndarray], parameters: dict[str, float | list[float]]) -> Flight:
        events, notes = self.events[row], self.notes[row]
        if len(times) and not any(e.name == "no_liftoff" for e in events):
            events = events + derived_events(times, data)
        summary = headline_numbers(times, data, events)
        if (hit := crash(events)) is not None:
            notes = [*notes, f"hit the ground at {hit.speed:.1f} m/s without an open recovery device"]
        notes = notes + [hard_opening(e, summary["apogee_time"]) for e in events if e.name == "deploy" and e.speed > GENTLE]
        if len(times) and self.computer[row]:
            # From its own log, to the millisecond. A rocket that is watched beyond the end of the flight lies still.
            read = lambda name, t, after: float(np.interp(t, times, data[name], right=after))  # noqa: E731
            events = [FlightEvent(name, t, read("altitude", t, None), read("speed", t, 0.0), detail) for name, detail, t in self.computer[row]] + events
            data["computer_state"] = self._state_history(row, times, data)
        return Flight(times, data, sorted(events, key=lambda e: e.time), summary, parameters, notes)

    def _state_history(self, row: int, times: np.ndarray, data: dict[str, np.ndarray]) -> np.ndarray:
        """The channel ``computer_state``, NaN while the flight computer is not followed."""
        states = self.sim.loop.controller.states
        entered = sorted((t, states.index(state)) for name, state, t in self.computer[row] if name == "flight_computer")
        instants, numbers = np.array(entered, np.float64).reshape(-1, 2).T
        last = np.searchsorted(instants, times + 1e-9, side="right") - 1        # -1 before the first
        return np.where(np.isfinite(data["nav_altitude"]), np.append(numbers, np.nan)[last], np.nan)


# --- helpers --------------------------------------------------------------------------------------


def _sharpest_bends(motor: MotorData) -> list[float]:
    """Times after ignition, s, at which the slope of the thrust changes most.

    Between its samples thrust is a straight line. A step across a corner loses the accuracy of
    the method, and finding the corner by trial and error costs several steps.
    """
    corner = np.abs(np.diff(np.diff(motor.thrust) / np.diff(motor.time)))
    sharpest = [i for i in np.argsort(-corner)[:_BENDS] if corner[i] > 0.01 * corner.max()]
    return sorted(motor.time[1:-1][sharpest].tolist())


def _state_in_flight(plant: Plant, ctx: EpisodeContext, launch: LaunchSpec) -> Tensor:
    """Start of a flight without pad or rail: tail at ``launch.height``, nose along the launch direction, moving."""
    ep = ctx.ep
    guide = LaunchGuide(compass_direction(launch.elevation_deg, launch.azimuth_deg), 0.0, (0.0, 0.0, launch.height)).to(ep.data)
    along, x = guide.direction(ep), plant.layout.zeros(ep.batch, device=ep.data.device, dtype=ep.data.dtype)
    up, roll = along.new_tensor([[0.0, 0.0, 1.0]]), along.new_tensor([[0.0, 0.0, math.radians(launch.roll_deg)]])
    x[:, S.QUAT] = quat_mul(quat_from_two_vectors(up.expand_as(along), along), quat_exp(roll).expand(ep.batch, 4))
    x[:, S.VEL] = along.new_tensor([launch.velocity])
    out = plant.evaluate(x.new_zeros(ep.batch, 1), x, x.new_zeros(ep.batch, plant.controls.dim), ctx)
    x[:, S.POS] = guide.origin + quat_rotate(x[:, S.QUAT], out.mass.cg)
    return x


def _parked(plant: Plant, x: Tensor, u: Tensor) -> tuple[Tensor, Tensor]:
    """State and command with every servo standing still where it is.

    Servos are by far the fastest thing on board. Left to follow their last command for ever,
    they would keep an explicit integrator at steps of a tenth of a second all the way down.
    """
    x, u = x.clone(), u.clone()
    if plant.servo is not None:
        x[:, S.GIMBAL] = plant.servo.held(x[:, S.GIMBAL])
    x[:, S.GIMBAL_RATE] = 0.0
    u[:, :2] = x[:, S.GIMBAL]
    for name, commands in plant.controls.extra.items():     # what follows the command is the last part of the block
        u[:, commands] = x[:, plant.layout[name]][:, commands.start - commands.stop:]
    return x, u


def _settling_time(plant: Plant) -> float:
    """Seconds after which every servo has practically reached its last command."""
    constants = [m.time_constant for m in plant.modules_ if hasattr(m, "time_constant")]
    slowest = max((float(torch.as_tensor(c).max()) for c in constants), default=0.0)
    if plant.servo is None:
        return _SETTLED * slowest
    spec = plant.servo.spec
    lag = max(spec.time_constant, spec.mount.time_constant) if plant.servo.polar else spec.time_constant
    return _SETTLED * max(slowest, lag) + 2.0 * plant.servo.longest_travel()


def _together(starts: np.ndarray, limit: int) -> list[range]:
    """Successive rows, of which row k has the elements from ``starts[k]`` to ``starts[k + 1]``, in groups with at most
    ``limit`` elements or only one row."""
    groups, rows = [], len(starts) - 1
    while (first := groups[-1].stop if groups else 0) < rows:
        groups.append(range(first, max(first + 1, int(np.searchsorted(starts, starts[first] + limit, side="right")) - 1)))
    return groups


def _in_threads(function: Callable[[range], list], tasks: list[range]) -> list[list]:
    """The results of ``function`` for every task, for which as many threads work side by side as native code may use."""
    workers = min(threads(), len(tasks))
    if workers <= 1:
        return [function(task) for task in tasks]

    def work(task: range) -> list:
        with torch.inference_mode(), native_threads_only(1):
            return function(task)

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(work, tasks))


class _Records:
    """Everything recorded with one configuration: leg by leg, samples first."""

    def __init__(self, pieces: Sequence[_Piece]):
        recorded = []
        for piece in pieces:
            s = piece.samples
            recorded += [(piece.rows[s.row], s.times.unsqueeze(-1), s.states, s.extras), *((piece.rows[m.rows], m.t, m.x, m.held) for m in piece.marks)]
        self.body = pieces[0].body
        self.rows, self.t, self.x, self.held = (torch.cat(column) for column in zip(*recorded))

    def channels(self, places: np.ndarray, ep: EpisodeParams) -> dict[str, np.ndarray]:
        """The channels at some of the instants. ``ep`` are the parameters of all flights."""
        parts = []
        for at in torch.as_tensor(places, device=self.rows.device).split(_INSTANTS):
            parts.append(self.body.channels(self.t[at], self.x[at], self.held[at], ep.index(self.rows[at])))
        return {name: (torch.cat([p[name] for p in parts]) if len(parts) > 1 else parts[0][name]).cpu().numpy() for name in parts[0]}


def _charted(records: Sequence[_Records], places: np.ndarray, ep: EpisodeParams) -> dict[str, np.ndarray]:
    """The channels of ``sim.result`` at these places in all records together, NaN for what a configuration does not have but another."""
    parts, first = [], 0
    for record in records:
        mine = (places >= first) & (places < first + len(record.rows))
        if mine.any():
            parts.append((mine, record.channels(places[mine] - first, ep)))
        first += len(record.rows)
    columns = {}
    for name in CHANNELS:
        known = [(mine, channels[name]) for mine, channels in parts if name in channels]
        if len(known) == len(parts) == 1:
            columns[name] = known[0][1]
        elif known:
            columns[name] = np.full((len(places), *known[0][1].shape[1:]), np.nan, known[0][1].dtype)
            for mine, values in known:
                columns[name][mine] = values
    return columns


def _channels(chart: _Chart, x: Tensor, heard: Tensor, ep: EpisodeParams, out: PlantOutput) -> dict[str, Tensor]:
    """The channels of ``sim.result`` that a configuration has, from what its plant says at the recorded instants."""
    plant = chart.plant
    quat, velocity, cg = x[:, S.QUAT], x[:, S.VEL], out.mass.cg[:, 2]
    channels = {
        "position": x[:, S.POS], "altitude": x[:, 2], "velocity": velocity, "speed": velocity.norm(dim=-1), "vertical_speed": velocity[:, 2],
        "acceleration": out.accel_w, "load_factor": out.specific_force_b.norm(dim=-1),
        "quaternion": quat, "tilt": tilt_angle(quat)[:, 0], "omega": x[:, S.OMEGA],
        "thrust": out.propulsion.thrust.sum(-1), "mass": out.mass.mass[:, 0], "cg": cg, "inertia": out.mass.inertia.diagonal(dim1=-2, dim2=-1),
        "wind": out.air.wind_w, "density": out.air.density[:, 0], "pressure": out.air.pressure[:, 0],
    }
    if plant.servo is not None:
        channels["gimbal"] = out.thrust.aux["nozzle"]
        if plant.servo.polar:
            channels["mount_rotation"], channels["mount_tilt"] = x[:, S.GIMBAL.start] + plant.servo.rest, x[:, S.GIMBAL.start + 1]
    if (aux := out.aero.aux):
        channels |= {k: aux[k][:, 0] for k in ("mach", "alpha", "dynamic_pressure")}
        channels["axial_force"], channels["normal_force"] = -out.aero.force_b[:, 2], out.aero.force_b[:, :2].norm(dim=-1)
        # Damping forces move the resultant of the air loads, too. The static margin is that of a rocket that does not rotate.
        still = plant.airloads(x, torch.zeros_like(x[:, S.OMEGA]), out.air, out.aux["v_air_b"], out.propulsion, out.mass.cg, ep)
        channels["cp"] = still.aux["cp"][:, 0]
        channels["stability"] = (cg - channels["cp"]) / plant.aero.ref_length
    if chart.watched:
        command, reference, estimate, altitude, climb = heard.split(_HEARD, dim=-1)
        if chart.steered and plant.servo is not None:
            channels["gimbal_command"] = command
        # A guidance says where the nose should point and leaves the roll angle alone. What a filter loses of that turns nothing.
        missed, mistaken = quat_error(quat, reference), quat_error(quat, estimate)
        channels["attitude_error"], channels["nav_tilt_error"] = tilt_angle(missed)[:, 0], tilt_angle(mistaken)[:, 0]
        channels["nav_attitude_error"] = 2.0 * torch.atan2(mistaken[:, :3].norm(dim=-1), mistaken[:, 3])
        channels["nav_altitude"], channels["nav_vertical_speed"] = altitude[:, 0], climb[:, 0]
    return channels
