"""Closed-loop flights of a vehicle on a fixed step, several controllers in one batch."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor

from ember_sim.control.base import Controller
from ember_sim.control.linearize import rows, vertical_flight
from ember_sim.core.integrate import euler_step, rk4_step
from ember_sim.core.math3d import quat_exp
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.io.v1_yaml import load_vehicle
from ember_sim.sim.assemble import build_loop
from ember_sim.sim.loop import ClosedLoop
from ember_sim.sim.vehicle import Vehicle, compile_vehicle
from ember_sim.spec import EnvironmentSpec, EstimatorSpec, GuidanceSpec, LaunchSpec, VehicleSpec, Wind

F64 = torch.float64
CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "vehicles"
DT = 0.01


def atlas_spec(**gimbal) -> VehicleSpec:
    """The Atlas, with some fields of its gimbal changed."""
    spec = load_vehicle(CONFIGS / "atlas.yaml")
    mount = spec.stages[0].motors[0]
    mount.gimbal = mount.gimbal.model_copy(update=gimbal)
    return spec


def atlas(wind: float = 0.0, launch: LaunchSpec | None = None, *, spec: VehicleSpec | None = None) -> Vehicle:
    """The Atlas in a west wind that grows with height, ``wind`` m/s at 2 m."""
    air = EnvironmentSpec(wind=Wind(model="power_law", speed=wind)) if wind else EnvironmentSpec()
    return compile_vehicle(spec or atlas_spec(), air, launch)


def nominal(batch: int, **changes) -> EpisodeParams:
    return EpisodeParams.nominal(batch, dtype=F64).replace(**changes)


class Team(Controller):
    """Lets every controller fly some rows of the batch."""

    def __init__(self, members: Sequence[Controller], each: int):
        super().__init__()
        self.members, self.each = torch.nn.ModuleList(members), each
        self.memory_size = max(m.memory_size for m in members)

    def forward(self, nav, ref, memory):
        command, after = [], []
        for i, member in enumerate(self.members):
            mine = slice(i * self.each, (i + 1) * self.each)
            c, m = member(rows(nav, mine), rows(ref, mine), memory[mine, : member.memory_size])
            command.append(c)
            after.append(torch.nn.functional.pad(m, (0, self.memory_size - member.memory_size)))
        return torch.cat(command), torch.cat(after)


def loop_of(vehicle: Vehicle, controller: Controller, estimator: str = "truth") -> ClosedLoop:
    return build_loop(vehicle, estimator=EstimatorSpec(type=estimator), guidance=GuidanceSpec(), controller=controller, dt=DT)


def fly(vehicle: Vehicle, loop: ClosedLoop, ep: EpisodeParams, end: float, *, generator: torch.Generator | None = None) -> Tensor:
    """States (T + 1, B, n) of flights from ignition on the pad to ``end`` seconds."""
    plant = vehicle.plant
    ctx = plant.context(ep, ignite=True)
    x = foot = plant.launch_state(ctx)
    t, u = x.new_zeros(ep.batch, 1), x.new_zeros(ep.batch, plant.controls.dim)
    states = [x]
    with torch.no_grad():
        memory = loop.initial_memory(t, plant.evaluate(t, x, u, ctx), x, ctx)
        for _ in range(round(end / loop.dt)):
            u, _, _, memory = loop.tick(t, plant.evaluate(t, x, u, ctx), x, ctx, memory, generator)
            # The midpoint rule tells who stays upright as well as RK4 does, for half the evaluations.
            middle = euler_step(lambda time, state: plant(time, state, u, ctx), t, x, 0.5 * loop.dt)
            x = euler_step(lambda time, _: plant(time + 0.5 * loop.dt, middle, u, ctx), t, x, loop.dt)
            t = t + loop.dt
            standing = (x[:, S.POS] - foot[:, S.POS]).norm(dim=-1, keepdim=True) < 1e-6
            ctx = ctx.replace(on_rail=ctx.on_rail * standing)
            states.append(x)
    return torch.stack(states)


def fly_frozen(vehicle: Vehicle, loop: ClosedLoop, time: float, ep: EpisodeParams, seconds: float, *, tilt: float = 0.0) -> Tensor:
    """Attitude motion as in a wind tunnel: time, velocity and position stand still at one instant of the
    nominal climb, and the full plant and the full control loop do the rest. Starts with ``tilt`` rad about
    body x. Returns (T + 1, B, n)."""
    plant = vehicle.plant
    start = rows(vertical_flight(vehicle, [time]), [0] * ep.batch)
    t, u, ctx = start.time, start.command, start.ctx.replace(ep=ep)
    x = torch.cat([start.state[:, S.POS], quat_exp(t.new_tensor([[tilt, 0.0, 0.0]])).expand(ep.batch, 4), start.state[:, S.VEL.start:]], dim=-1)
    free = torch.ones_like(x[:1])
    free[:, S.POS] = free[:, S.VEL] = 0.0
    states = [x]
    with torch.no_grad():
        memory = loop.initial_memory(t, plant.evaluate(t, x, u, ctx), x, ctx)
        for _ in range(round(seconds / loop.dt)):
            u, _, _, memory = loop.tick(t, plant.evaluate(t, x, u, ctx), x, ctx, memory)
            x = rk4_step(lambda _, state: free * plant(t, state, u, ctx), t, x, loop.dt)
            states.append(x)
    return torch.stack(states)
