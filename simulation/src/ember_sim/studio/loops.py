"""Control loops while somebody turns their gains: stability, gain schedules, and short flights.

Most of what an analysis needs does not depend on the gains: the compiled vehicle, its nominal climb, and
the linear models of rocket, servo, sensors and estimator along the burn. It takes some tenths of a
second to work out and is kept, and so are the last loops. What is left for new gains takes a tenth of a
second, and nothing for another look at a loop that is known.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np

from ..runs import RunStore, json_safe
from ..spec import (
    ControllerSpec, EnvironmentSpec, EstimatorSpec, FirmwareSpec, GuidanceSpec, MissionSpec, MppiSpec, PolicySpec, Turbulence, VehicleSpec,
)
from ..spec.base import F, Spec
from .configs import ConfigError
from .memo import Memo
from .simulators import simulator

if TYPE_CHECKING:
    from ..control.analysis import LoopModel, RoundTrip, Surroundings
    from ..control.base import Controller
    from ..sim.result import Flight
    from ..sim.vehicle import Vehicle

_INSTANTS = 33          # of the burn, a tenth of a second apart for the usual model rocket motor
_DIGITS = 5             # of the numbers in an answer


class LoopSpec(Spec):
    """A control loop to look at."""

    vehicle: Union[str, VehicleSpec] = F(..., "Vehicle file or an inline definition")
    environment: EnvironmentSpec = F(doc="Site and weather", default_factory=EnvironmentSpec)
    controller: ControllerSpec = F(..., "Controller")
    estimator: EstimatorSpec = F(doc="Navigation filter", default_factory=lambda: EstimatorSpec(type="mahony"))
    time: Optional[float] = F(None, "Instant to look at closely, rounded to one of those examined; blank for the worst one", unit="s", ge=0)


# --- what is kept --------------------------------------------------------------------------------------


@dataclass
class _Rocket:
    """A vehicle in the air of its nominal climb, and all of its control loop but the controller."""

    vehicle: "Vehicle"
    around: "Surroundings"

    @property
    def dt(self) -> float:
        return self.around.step.dt

    @cached_property
    def burn(self) -> dict[str, np.ndarray]:
        from ..control.limits import burn_facts

        return burn_facts(self.vehicle, self.around)


@dataclass
class _Loop:
    """A controller around that rocket."""

    rocket: _Rocket
    model: "LoopModel"
    _budgets: dict[int, dict[str, float] | None] = field(default_factory=dict)

    @cached_property
    def trips(self) -> list["RoundTrip"]:
        return [self.model.round_trip(i) for i in range(len(self.model.time))]

    @cached_property
    def sweep(self) -> dict[str, np.ndarray]:
        """Everything that is one number for each instant."""
        from ..control.limits import stable_gains

        rows = []
        for time, trip in zip(self.model.time, self.trips):
            row = {"time": float(time), "steers": bool(np.any(trip.c != 0.0)), **trip.scalars()}
            row["growth_rate"] = math.log(max(np.abs(trip.poles()[1]).max(initial=0.0), 1e-12)) / self.model.dt
            row["least_gain"], row["most_gain"] = (
                (10 ** (-row["gain_reduction_db"] / 20), 10 ** (row["gain_margin_db"] / 20)) if row["stable"] else stable_gains(trip))
            rows.append(row)
        return {name: np.array([row[name] for row in rows]) for name in rows[0]}

    def nearest(self, time: float | None) -> int:
        """Number of the instant closest to ``time``, or of the worst one: where a tilt grows fastest, or else the disc margin is smallest.
        Before the firmware has noticed the launch it does not steer, which says nothing about its gains."""
        if time is not None:
            return int(np.abs(self.model.time - time).argmin())
        steers, stable = self.sweep["steers"], self.sweep["stable"]
        judged = steers if steers.any() else ~steers
        badness = -self.sweep["disc_margin"] if stable[judged].all() else np.where(stable, -math.inf, self.sweep["growth_rate"])
        return int(np.where(judged, badness, -math.inf).argmax())

    def budget(self, i: int) -> dict[str, float] | None:
        from ..control.limits import phase_budget
        from ..control.linearize import nozzle_delay

        if i not in self._budgets:
            vehicle = self.rocket.vehicle
            self._budgets[i] = phase_budget(self.model, i, vehicle.gimbal, nozzle_delay(vehicle))
        return self._budgets[i]


_rockets: Memo[_Rocket] = Memo(6)
_loops: Memo[_Loop] = Memo(24)


def _calm(environment: EnvironmentSpec) -> EnvironmentSpec:
    """Without what passes: a linear model knows the mean wind only."""
    return environment.model_copy(update={"gusts": [], "turbulence": Turbulence()})


def _rocket(spec: LoopSpec) -> tuple[str, _Rocket]:
    from ..control.analysis import surroundings
    from ..control.linearize import steered_window
    from ..sim.assemble import build_loop
    from ..sim.vehicle import compile_vehicle

    environment = _calm(spec.environment)
    key = "\n".join(part.model_dump_json() for part in (spec.vehicle, environment, spec.estimator))

    def make() -> _Rocket:
        vehicle = compile_vehicle(spec.vehicle, environment)
        window = steered_window(vehicle)
        loop = build_loop(vehicle, estimator=spec.estimator, guidance=GuidanceSpec(), controller=None)
        return _Rocket(vehicle, surroundings(vehicle, loop, np.linspace(*window, _INSTANTS)))

    return key, _rockets.get(key, make)


def _controller(spec: LoopSpec, rocket: _Rocket, store: RunStore) -> tuple[str, "Controller"]:
    from ..control.factory import build_controller

    wanted, version = located(spec.controller, store), ""
    if isinstance(wanted, FirmwareSpec) and wanted.policy:
        # On board its memory is a heap of bytes, which has no slope. The network that was trained does the same.
        wanted = PolicySpec(checkpoint=wanted.policy)
    if isinstance(wanted, MppiSpec):
        # In ordinary flight its samples change nothing: the regulator inside steers alone. So a few of them do for small motions.
        wanted = wanted.model_copy(update={"samples": 8})
    elif wanted.type == "policy":
        version = str(Path(wanted.checkpoint).stat().st_mtime_ns)       # a training under way writes better ones
    elif wanted.type == "none":
        raise ConfigError.at("controller", "nothing moves the nozzle, so there is no loop to analyse")
    return wanted.model_dump_json() + version, build_controller(wanted, rocket.vehicle, dt=rocket.dt)


def located(controller: ControllerSpec, store: RunStore) -> ControllerSpec:
    """A policy named by its run gets the path of its checkpoint, because only the server knows its folder of runs."""
    from ..learn.policy import checkpoint_path

    field = {"policy": "checkpoint", "firmware": "policy"}.get(controller.type)
    name = field and getattr(controller, field)
    if not name:
        return controller
    try:
        return controller.model_copy(update={field: str(checkpoint_path(name, store))})
    except FileNotFoundError as e:
        raise ConfigError.at(f"controller.{field}", str(e)) from None


# --- answers ---------------------------------------------------------------------------------------------


def analyze(spec: LoopSpec, store: RunStore) -> dict[str, Any]:
    """The answer to ``POST /api/control/analyze``; docs/studio-api.md describes it."""
    from ..control.limits import growth

    place, rocket = _rocket(spec)
    name, controller = _controller(spec, rocket, store)
    loop = _loops.get(f"{place}\n{name}", lambda: _Loop(rocket, rocket.around.closed_by(controller)))
    sweep, i = loop.sweep, loop.nearest(spec.time)
    return compact({
        "time": loop.model.time[i], "stable": sweep["stable"][i], "worst": loop.model.time[loop.nearest(None)],
        "growth": growth(sweep["time"], sweep["growth_rate"]), "sweep": sweep, "burn": rocket.burn,
        **loop.trips[i].plots(), **loop.model.step_response(i), "phase": loop.budget(i),
    })


def gains(spec: LoopSpec, store: RunStore) -> dict[str, Any]:
    """The answer to ``POST /api/control/gains``."""
    _, rocket = _rocket(spec)
    _, controller = _controller(spec, rocket, store)
    if not hasattr(controller, "gain_schedule"):
        return {"time": [], "gains": {}}
    schedule = controller.gain_schedule()
    time = schedule.pop("time")
    if len(time) == 1:      # the same all the time
        time, schedule = rocket.around.step.time[[0, -1]], {name: np.repeat(values, 2) for name, values in schedule.items()}
    return compact({"time": time, "gains": schedule})


def fly(mission: MissionSpec, store: RunStore) -> "Flight":
    """The nominal flight of a mission, at once and without a run."""
    from ..core.params import EpisodeParams

    with simulator(mission.model_copy(update={"controller": located(mission.controller, store)})) as sim:
        like = sim.vehicle.plant.mass.air_mass
        return sim.fly(EpisodeParams.nominal(1, device=like.device, dtype=like.dtype), seed=mission.seed)[0]


def compact(value: Any) -> Any:
    """Plain JSON with as many digits as a chart can use, and null for what is not finite."""
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [compact(v) for v in value]
    if isinstance(value, np.ndarray):
        return compact(value.tolist())
    if isinstance(value, float):
        return float(f"{value:.{_DIGITS}g}") if math.isfinite(value) else None
    return json_safe(value)
