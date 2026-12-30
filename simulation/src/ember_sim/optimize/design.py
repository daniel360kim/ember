"""Design studies: the dimensions with which a rocket does best.

::

    study = optimize(OptimizationSpec(
        vehicle="sparrow", objective="maximize_apogee",
        variables=[{"path": "stages.0.parts.0.span", "low": 0.03, "high": 0.10}],
        constraints=[{"metric": "min_stability", "low": 1.5}]), base_dir=folder)
    study.vehicle                   # the best design, a VehicleSpec
    study.best.metrics["apogee"]

Every design is built from scratch and flies the nominal flight with the settings of a mission, so its numbers
are those that the same vehicle file shows anywhere else. That takes some tenths of a second on one core, most of it for the
flight. The shape of a rocket goes into its equations of motion, so different designs cannot share a batch of flights.
Long studies are spread over a few processes instead.

A vehicle with a gimbal is kept upright by an ideal autopilot (LQR with perfect sensors), designed anew for each design.
What the study finds is what the airframe can do; whether the real flight computer gets there is for a mission to show.
What such a rocket needs most is reserve. ``wind_limit`` tells how much it has: the strongest wind in which the rocket still
flies upright. To find it, copies of the design fly in stronger and stronger wind, all in one batch. The wind is steady, because
the limit then follows the dimensions smoothly. Of 14 layouts of Atlas drawn at random it puts the same ones first as the mean limit
in gusty wind does, and nearly the same as 200 flights each with the PID of the firmware and everything varied, by the share that
stays upright (rank correlation 0.8).

The metrics that can be a goal or a limit, in SI units, besides those of :func:`~ember_sim.sim.statistics.headline_numbers`:

    mass, length, thrust_to_weight  those of the design page: with motors, on the pad
    wind_limit                      m/s, 2 m above the ground, of a steady wind over open land in which the nose stays within
                                    30 degrees of the vertical until burnout, with everything else as planned
    nozzle_use                      largest share of the way to its stops that the nozzle needs on the nominal flight

The command line and the Studio go through :func:`run_job`, which leaves in the run directory

    artifacts/vehicle.yaml      the best design, a vehicle file
    artifacts/designs.json      all designs, see :meth:`Study.report`; renewed after every iteration
    artifacts/flights/<n>.npz   sim.result.Flight: 0 the vehicle as it was, 1 the best design
    artifacts/flights.json      their headline numbers, as for a mission

and a row of metrics per iteration: ``designs`` so far, the metrics and variables of the best one, and ``usable``, the
share of this iteration's designs that keep all limits.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
from pydantic import BaseModel, ValidationError
from scipy.optimize import nnls

from ..core.constants import G0
from ..core.notes import Note
from ..core.params import EpisodeParams
from ..environment.wind import mean_wind
from ..runs import Run, json_safe
from ..sim.flight import FlightSimulator
from ..sim.result import Flight
from ..sim.statistics import outcome, summary_row
from ..sim.vehicle import Vehicle, compile_vehicle, find_vehicle, relocate
from ..spec.control import EstimatorSpec, GuidanceSpec, LqrSpec
from ..spec.environment import EnvironmentSpec, Turbulence, Wind
from ..spec.jobs import DesignVariable, OptimizationSpec
from ..spec.simulation import SimulationSpec
from ..spec.vehicle import VehicleSpec
from .search import Search, best_of

#: The metric that each objective is about.
OBJECTIVES = {"maximize_apogee": "apogee", "target_apogee": "apogee", "minimize_mass": "mass", "minimize_drift": "drift", "maximize_wind": "wind_limit"}

#: Why a search ends.
ENDS = {"settled": "nothing better is to be found", "target": "the target is met", "iterations": "all iterations are done", "stopped": "stopped"}

_FROM_THE_DRAWING = {"mass", "length", "thrust_to_weight"}      # metrics that need no flight
_FROM_THE_LANDING = {"landing_speed", "drift"}                  # and those that need all of it
_WINDS = np.geomspace(1.0, 30.0, 32)                            # m/s, in which a design flies to find its limit
_LEAN = math.radians(30.0)      # that ends an upright flight. No launcher may lean further, says the safety code of the National Association of Rocketry
_ON_TARGET = 1e-4               # fraction of the wanted apogee that is close enough
_NUDGE = 0.02                   # of its range, by which a variable is changed to see what it does
_LOOSE = 1e-3                   # m that a part may stick out behind which did not before. The usual warning leaves more to motor tubes
_WORTH_PROCESSES = 60.0         # s of work left; starting a process takes some five seconds and half a gigabyte
_PROCESSES = 4                  # at most


# --- one design -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Variable:
    """A number in the vehicle that may change."""

    path: str
    label: str                  # for people, such as "fins span"
    unit: str
    display_unit: str
    display_scale: float
    low: float
    high: float
    now: float                  # in the vehicle as it was
    whole: bool                 # a count

    @classmethod
    def of(cls, vehicle: VehicleSpec, asked: DesignVariable) -> "Variable":
        """Raises ValueError with what there is instead if the path leads nowhere or not to a number."""
        node, info, owner, rest = vehicle, None, "", []
        keys = asked.path.split(".")
        for depth, key in enumerate(keys):
            place = ".".join(keys[:depth]) or "the vehicle"
            if isinstance(node, BaseModel):
                if key not in type(node).model_fields:
                    raise ValueError(f"variable {asked.path!r}: {place} has no {key!r}, only {', '.join(type(node).model_fields)}")
                info, node = type(node).model_fields[key], getattr(node, key)
                rest.append(key.replace("_", " "))
            elif isinstance(node, (list, tuple)):
                if not key.isdigit() or int(key) >= len(node):
                    entries = ", ".join(f"{i} {getattr(v, 'name', '')}".strip() for i, v in enumerate(node)) or "nothing"
                    raise ValueError(f"variable {asked.path!r}: {place} holds {entries}, but not {key!r}")
                node = node[int(key)]
            else:
                raise ValueError(f"variable {asked.path!r}: {place} is a single value")
            if getattr(node, "name", ""):
                owner, rest = f"{owner} {node.name}" if len(vehicle.stages) > 1 else node.name, []
        if node is None:
            raise ValueError(f"variable {asked.path!r}: it is blank; give it a value first, so that the search has a start")
        if isinstance(node, bool) or not isinstance(node, (int, float)):
            raise ValueError(f"variable {asked.path!r}: it is no number")
        whole, low, high = isinstance(node, int), asked.low, asked.high
        if whole:
            low, high = math.ceil(low), math.floor(high)
        if not low < high:
            raise ValueError(f"variable {asked.path!r}: between {asked.low:g} and {asked.high:g} there is nothing to choose from")
        extra = (info.json_schema_extra if info is not None else None) or {}
        unit = extra.get("unit", "")
        return cls(asked.path, " ".join([owner, *rest]).strip(), unit, extra.get("display_unit", unit), extra.get("display_scale", 1.0), low, high, node, whole)

    def value(self, x: float) -> float:
        """At a fraction ``x`` of the range, in five digits, which are micrometres for a fin."""
        v = self.low + x * (self.high - self.low)
        return int(round(v)) if self.whole else min(max(float(f"{v:.5g}"), self.low), self.high)

    def place(self, value: float) -> float:
        return (value - self.low) / (self.high - self.low)

    def shown(self, value: float) -> str:
        return f"{value * self.display_scale:.4g} {self.display_unit}".strip()


@dataclass(frozen=True)
class Design:
    values: tuple[float, ...]   # of the variables, SI
    metrics: dict[str, float]   # what is known about it
    problem: str                # why it is out of the question, blank if it is not
    iteration: int              # 0 for the vehicle as it was


class Bench:
    """Builds designs and flies them."""

    def __init__(self, spec: OptimizationSpec, base_dir: str | Path | None = None):
        self.original, self.folder = find_vehicle(spec.vehicle, base_dir)
        self.environment, self.storm, self.launch = spec.environment, _storm(spec.environment), spec.launch
        self.variables = [Variable.of(self.original, v) for v in spec.variables]
        self.asked = {OBJECTIVES[spec.objective], *(c.metric for c in spec.constraints)}
        before = self.built(self.original)
        self._known_warnings, self._known_tails = {_without_numbers(w) for w in before.warnings}, _tails(before)

    def vehicle(self, values: Sequence[float]) -> VehicleSpec:
        return self.original.with_values({variable.path: value for variable, value in zip(self.variables, values)})

    def measure(self, values: Sequence[float]) -> tuple[dict[str, float], str]:
        """Metrics of a design, and why it is out of the question or a blank."""
        try:
            vehicle = self.built(self.vehicle(values))
            if misfit := self._misfit(vehicle):
                return {}, misfit
            metrics = _drawing_metrics(vehicle)
            if self.asked <= _FROM_THE_DRAWING:
                return metrics, ""
            if "wind_limit" in self.asked:
                metrics["wind_limit"] = self.wind_limit(vehicle)
            flight = self.fly(vehicle, "landing" if self.asked & _FROM_THE_LANDING else "apogee")
        except ValidationError as e:
            first = e.errors()[0]
            return {}, f"{'.'.join(map(str, first['loc']))}: {first['msg']}"
        except (ValueError, ArithmeticError, RuntimeError) as e:
            return {}, str(e)
        metrics.update({name: value for name, value in flight.summary.items() if math.isfinite(value)})
        if (gimbal := vehicle.gimbal) is not None:
            servos = (np.degrees(flight.data["gimbal"]) - gimbal.zero_deg) / gimbal.travel      # which the stops hold, not the thrust
            used = np.linalg.norm(servos, axis=1) if gimbal.mount.type == "polar" else np.abs(servos)
            metrics["nozzle_use"] = float(used.max() / gimbal.limit_deg)
        missing = sorted(self.asked - metrics.keys())
        return metrics, f"{', '.join(missing)} cannot be told, the flight ended with {outcome(flight.events)!r}" if missing else ""

    def _misfit(self, vehicle: Vehicle) -> str:
        """What does not fit together though it did in the vehicle as it was. Blank if all does."""
        fresh = [w for w in vehicle.warnings if _without_numbers(w) not in self._known_warnings]
        out = [f"{name!r}: reaches {-1e3 * z:.1f} mm past the tail" for name, z in _tails(vehicle).items() if z < -_LOOSE <= self._known_tails[name]]
        return next(iter(fresh + out), "")

    def fly(self, vehicle: Vehicle, stop: str) -> Flight:
        """The nominal flight."""
        return self._simulator(vehicle, stop).fly(EpisodeParams.nominal(1, dtype=torch.float64))[0]

    def wind_limit(self, vehicle: Vehicle) -> float:
        """The wind up to which the rocket stays within ``_LEAN`` of the vertical, at most the strongest of ``_WINDS``.

        Many a rocket that is lost goes over at once, 10 degrees off in one wind and head down in the next. So a second batch looks
        more closely between the two winds around the limit. Otherwise it would jump from design to design, and mislead the search.
        """
        simulator = self._simulator(relocate(vehicle, self.storm, self.launch), "burnout")
        winds = _WINDS
        for closer in (True, False):
            ep = EpisodeParams.nominal(len(winds), dtype=torch.float64).replace(wind_scale=torch.as_tensor(winds)[:, None])
            tilts = np.array([flight.summary["max_tilt"] for flight in simulator.fly(ep)])
            if np.isnan(tilts[0]):
                raise ValueError("the rocket never leaves the ground")
            if (tilts <= _LEAN).all():
                return float(winds[-1])
            k = int(np.argmin(tilts <= _LEAN))
            if k == 0:
                return float(winds[0] * _LEAN / tilts[0])
            if closer:
                winds = np.linspace(winds[k - 1], winds[k], len(winds))
        # The tilt grows like 1 / (limit - wind), so its inverse is nearly straight.
        return float(np.interp(-1.0 / _LEAN, -1.0 / tilts[k - 1:k + 1], winds[k - 1:k + 1]))

    def _simulator(self, vehicle: Vehicle, stop: str) -> FlightSimulator:
        from ..dynamics.compiled import CompiledPlant

        return FlightSimulator(vehicle, SimulationSpec(stop=stop), self.launch, _autopilot(vehicle), rhs=lambda plant: CompiledPlant(plant, background=False))

    def built(self, vehicle: VehicleSpec) -> Vehicle:
        steered = any(m.gimbal for stage in vehicle.stages for m in stage.motors)
        return compile_vehicle(vehicle, self.environment, self.launch, base_dir=self.folder, computer=steered)

    def remarks(self) -> list[Note]:
        """What a study cannot see, for reasons that lie in the vehicle or in what may change."""
        notes = []
        if self.original.aero.database:
            notes.append(Note("fixed", f"the aerodynamic coefficients come from {self.original.aero.database} and do not follow changes of the shape; "
                                       "remove 'aero.database' to have them computed"))
        for stage in self.original.stages:
            if stage.measured is not None:
                notes.append(Note("fixed", f"the mass of {stage.name!r} is the measured one and does not follow changes of its parts; remove 'measured' to have it computed"))
        if any(m.gimbal for stage in self.original.stages for m in stage.motors):
            notes.append(Note("autopilot", "an ideal autopilot steers every design; fly the result with the real controller"))
        if any(".placement." in v.path for v in self.variables):
            notes.append(Note("collisions", "nobody looks whether a part that moves runs into another one; see where it has ended before you build it"))
        return notes


def _storm(weather: EnvironmentSpec) -> EnvironmentSpec:
    """The same place in a steady wind over open land from the same direction, 1 m/s at the height at which people measure it."""
    wind = Wind(model="power_law", speed=1.0)
    east, north, _ = mean_wind(weather, np.array([wind.reference_height]))[0]
    if east or north:
        wind.from_deg = math.degrees(math.atan2(-east, -north)) % 360.0
    return weather.model_copy(update={"wind": wind, "turbulence": Turbulence(), "gusts": []})


def _tails(vehicle: Vehicle) -> dict[str, float]:
    """Stations of the rear ends of all components of the complete rocket, m."""
    return {name: aft for name, (aft, _) in vehicle.configurations[0].built.stations.items()}


def _drawing_metrics(vehicle: Vehicle) -> dict[str, float]:
    """The numbers of the Studio's design page."""
    built, mounts = vehicle.configurations[0].built, vehicle.configurations[0].mounts
    count = [len(m.spec.positions) for m in mounts]
    mass = built.airframe.mass + sum(k * m.motor.total_mass for k, m in zip(count, mounts))
    thrust = sum(k * m.motor.average_thrust * math.cos(math.radians(m.spec.cant_deg)) for k, m in zip(count, mounts) if m.spec.ignition.event == "launch")
    return {"mass": mass, "length": built.geometry.length, "thrust_to_weight": thrust / (mass * G0)}


def _autopilot(vehicle: Vehicle):
    if vehicle.gimbal is None:
        return None
    from ..control.factory import build_controller
    from ..sim.assemble import build_loop

    dt = 1.0 / vehicle.spec.avionics.control_rate
    return build_loop(vehicle, estimator=EstimatorSpec(type="truth"), guidance=GuidanceSpec(), controller=build_controller(LqrSpec(), vehicle, dt=dt), dt=dt)


def _without_numbers(text: str) -> str:
    return re.sub(r"[-+]?\d+(\.\d+)?", "#", text)


# --- the study ------------------------------------------------------------------------------------


class Study:
    """All designs of a study and what they show. ``designs[0]`` is the vehicle as it was."""

    def __init__(self, spec: OptimizationSpec, base_dir: str | Path | None = None):
        if spec.objective == "target_apogee" and not spec.target:
            raise ValueError("the objective 'target_apogee' needs a 'target' in metres")
        for c in spec.constraints:
            if c.low is None and c.high is None:
                raise ValueError(f"the constraint on {c.metric} has neither 'low' nor 'high'")
        self.spec, self.bench = spec, Bench(spec, base_dir)
        self.objective, self.maximizes = OBJECTIVES[spec.objective], spec.objective.startswith("maximize")
        self.limits = [(c.metric, sign, bound) for c in spec.constraints for sign, bound in ((-1.0, c.low), (1.0, c.high)) if bound is not None]
        self.designs: list[Design] = []
        self.slopes: dict[str, list[float]] = {}        # of every metric by every variable at the best design, SI
        self._numbers: dict[tuple[float, ...], int] = {}
        self.finished = ""                              # key in ENDS, once the search has ended

    # -- judging designs -------------------------------------------------------------------

    def cost(self, d: Design) -> float:
        """What the search minimises; NaN if the design is out of the question."""
        if d.problem:
            return math.nan
        value = d.metrics[self.objective]
        if self.spec.objective == "target_apogee":
            return (value - self.spec.target) ** 2      # smooth at the target, unlike the distance to it
        return -value if self.maximizes else value

    def excess(self, d: Design) -> list[float]:
        """By how much each limit is exceeded, in the unit of its metric; negative if it is kept."""
        return [math.nan if d.problem else sign * (d.metrics[name] - bound) for name, sign, bound in self.limits]

    def usable(self, d: Design) -> bool:
        return not d.problem and all(e <= 0.0 for e in self.excess(d))

    @property
    def best(self) -> Design:
        """The best design within the bounds that keeps all limits. If there is none, the one that misses them least. Before anything
        within the bounds has been tried, the vehicle as it was."""
        inside = [d for d in self.designs if all(v.low <= x <= v.high for v, x in zip(self.bench.variables, d.values))]
        return inside[best_of(*self._judged(inside))] if inside else self.designs[0]

    def _judged(self, designs: Sequence[Design]) -> tuple[np.ndarray, np.ndarray]:
        return np.array([self.cost(d) for d in designs]), np.array([self.excess(d) for d in designs]).reshape(len(designs), len(self.limits))

    @property
    def vehicle(self) -> VehicleSpec:
        """The best design, renamed so that the two can be told apart in a list."""
        suffix = f" ({self.spec.name})"
        return self.bench.vehicle(self.best.values).model_copy(update={"name": self.bench.original.name.removesuffix(suffix) + suffix})

    # -- trying designs --------------------------------------------------------------------

    def explore(self, wanted: Sequence[tuple[float, ...]], iteration: int, measure: "Measure") -> list[Design]:
        """The designs with these values. What is not known yet is built and flown."""
        new = [values for values in dict.fromkeys(wanted) if values not in self._numbers]
        for values, (metrics, problem) in zip(new, measure(new)):
            self._numbers[values] = len(self.designs)
            self.designs.append(Design(values, metrics, problem, iteration))
        return [self.designs[self._numbers[values]] for values in wanted]

    def compare_neighbours(self, measure: "Measure") -> None:
        """Slopes at the best design, from designs with one variable changed a little to either side."""
        best, sides = self.best, []
        for k, v in enumerate(self.bench.variables):
            step = 1 if v.whole else _NUDGE * (v.high - v.low)
            for x in (best.values[k] - step, best.values[k] + step):
                sides.append((*best.values[:k], v.value(v.place(min(max(x, v.low), v.high))), *best.values[k + 1:]))
        found = [best if d.problem else d for d in self.explore(sides, self.designs[-1].iteration, measure)]
        for name in best.metrics:
            slopes = []
            for k, (a, b) in enumerate(zip(found[::2], found[1::2])):
                width = b.values[k] - a.values[k]
                slopes.append((b.metrics.get(name, math.nan) - a.metrics.get(name, math.nan)) / width if width else math.nan)
            self.slopes[name] = slopes

    # -- what comes out --------------------------------------------------------------------

    def prices(self) -> list[float]:
        """What giving way on each limit gains, in units of the objective for each unit of the limited metric.

        At a constrained optimum the slope of the cost is made up of slopes of the limits that hold the design back and of
        bounds that it touches. The shares of the limits are their prices (Karush-Kuhn-Tucker conditions).
        """
        variables, best = self.bench.variables, self.best
        if not self.slopes or not self.usable(best) or self.spec.objective == "target_apogee":
            return [math.nan] * len(self.limits)
        ranges = np.array([v.high - v.low for v in variables])
        slopes = {name: np.nan_to_num(np.array(s)) * ranges for name, s in self.slopes.items()}
        downhill = slopes[self.objective] * (1.0 if self.maximizes else -1.0)
        pushes = [sign * slopes[name] for name, sign, _ in self.limits]
        touching = [e > -_NUDGE * np.abs(push).sum() for e, push in zip(self.excess(best), pushes)]
        where = np.array([v.place(x) for v, x in zip(variables, best.values)])
        walls = np.diag((where > 1.0 - _NUDGE).astype(float)) - np.diag((where < _NUDGE).astype(float))
        held = np.column_stack([*(push * t for push, t in zip(pushes, touching)), walls])
        return [float(p) for p in nnls(held, downhill)[0][:len(self.limits)]]

    def front(self) -> list[int]:
        """Numbers of the designs that no other one beats: none is better in the objective without being worse in a limited metric."""
        numbers = [k for k, d in enumerate(self.designs) if not d.problem]
        costs, excesses = self._judged([self.designs[k] for k in numbers])
        scores = np.column_stack([costs, excesses])
        beaten = [((scores <= s).all(axis=1) & (scores < s).any(axis=1)).any() for s in scores]
        return [k for k, b in zip(numbers, beaten) if not b]

    def notes(self) -> list[Note]:
        """What the user should know about the result."""
        best, notes = self.best, self.bench.remarks()
        if best.problem:
            return [*notes, Note("nothing", "no design could be built and flown")]
        if not self.usable(best):
            missed = [f"{name} is {best.metrics[name]:.4g} instead of {'at least' if sign < 0 else 'at most'} {bound:g}"
                      for (name, sign, bound), e in zip(self.limits, self.excess(best)) if e > 0.0]
            notes.append(Note("limits", f"no design keeps all limits. In the closest one {', '.join(missed)}"))
        for v, x in zip(self.bench.variables, best.values):
            if not v.whole and not _NUDGE / 10 < v.place(x) < 1.0 - _NUDGE / 10:
                notes.append(Note("edge", f"{v.label} ended at the {'upper' if v.place(x) > 0.5 else 'lower'} end of its range, {v.shown(x)}; with more room the design may get better"))
        problems = Counter(_without_numbers(d.problem) for d in self.designs if d.problem)
        if problems:
            text, _ = problems.most_common(1)[0]
            example = next(d.problem for d in self.designs if _without_numbers(d.problem) == text)
            notes.append(Note("problems", f"{sum(problems.values())} of {len(self.designs)} designs were out of the question, most of them because of this: {example}"))
        return notes

    def report(self) -> dict[str, Any]:
        """The content of ``designs.json``, in SI units.

        ``objective``
            ``name`` as in the configuration, the ``metric`` it is about, ``target``.
        ``variables``
            For each ``path``, ``label``, ``unit``, ``display_unit``, ``display_scale``, ``low``, ``high``.
        ``limits``
            For each ``metric`` and either ``low`` or ``high``; ``price`` is what the objective gains when the limit gives way by one
            unit of the metric, null while the search goes on.
        ``designs``
            In the order in which they were tried: ``iteration``, ``values`` of the variables, ``metrics``, ``usable`` (keeps all limits)
            and ``problem``, why it could not be built or flown. The first one is the vehicle as it was.
        ``best``, ``front``
            Number of the best design, and of all that no other one beats in objective and limited metrics at once.
        ``slopes``
            ``{metric: [...]}``: change of the metric for each variable, per unit of the variable, at the best design.
        ``finished``
            Why the search ended, a key of ``ENDS``; empty while it goes on.
        ``notes``
            ``[{key, text}]``, what the user should know.
        """
        best = self.best
        return json_safe({
            "objective": {"name": self.spec.objective, "metric": self.objective, "target": self.spec.target},
            "variables": [{k: getattr(v, k) for k in ("path", "label", "unit", "display_unit", "display_scale", "low", "high")} for v in self.bench.variables],
            "limits": [{"metric": name, "low" if sign < 0 else "high": bound, "price": price} for (name, sign, bound), price in zip(self.limits, self.prices())],
            "designs": [{"iteration": d.iteration, "values": d.values, "metrics": d.metrics, "usable": self.usable(d), "problem": d.problem} for d in self.designs],
            "best": self.designs.index(best), "front": self.front(), "slopes": self.slopes, "finished": self.finished,
            "notes": [asdict(note) for note in self.notes()],
        })


#: Values of designs -> for each, its metrics and why it is out of the question
Measure = Callable[[Sequence[tuple[float, ...]]], Iterator[tuple[dict[str, float], str]]]


def optimize(spec: OptimizationSpec, *, base_dir: str | Path | None = None, report: Callable[[int, Study], None] | None = None,
             should_stop: Callable[[], bool] | None = None, processes: int | None = 1) -> Study:
    """Search the best design.

    Args:
        base_dir: folder that relative file names start from.
        report: called after every iteration with its number and what has been found so far.
        should_stop: when it returns true, the search ends with what it has.
        processes: that build and fly designs. None starts some if the study is going to take long. A script that asks for
            more than one needs the usual ``if __name__ == "__main__":``.
    """
    study = Study(spec, base_dir)
    variables = study.bench.variables
    with _Crew(study.bench, (spec, base_dir), processes, should_stop or (lambda: False)) as crew:
        try:
            study.explore([tuple(v.now for v in variables)], 0, crew.measure)
            search = Search([v.place(v.now) for v in variables], spec.population, seed=spec.seed)
            for iteration in range(1, spec.iterations + 1):
                crew.left = (spec.iterations + 1 - iteration) * spec.population
                wanted = [tuple(v.value(x) for v, x in zip(variables, point)) for point in search.ask()]
                tried = study.explore(wanted, iteration, crew.measure)
                search.tell(np.array([[v.place(x) for v, x in zip(variables, d.values)] for d in tried]), *study._judged(tried))
                if all(d.problem for d in study.designs):
                    raise ValueError(f"none of the first {len(study.designs)} designs can be built and flown. The first one: {study.designs[0].problem}")
                if report is not None:
                    report(iteration, study)
                on_target = spec.objective == "target_apogee" and study.usable(study.best) and study.cost(study.best) <= (_ON_TARGET * spec.target) ** 2
                if on_target or search.settled:
                    study.finished = "target" if on_target else "settled"
                    break
            else:
                study.finished = "iterations"
            crew.left = 2 * len(variables)
            study.compare_neighbours(crew.measure)
        except _Stopped:
            study.finished = "stopped"
    return study


# --- the work -----------------------------------------------------------------------------


class _Stopped(Exception):
    pass


class _Crew:
    """Builds and flies designs, in this process as long as that does not take ages."""

    def __init__(self, bench: Bench, arguments: tuple[Any, ...], processes: int | None, should_stop: Callable[[], bool]):
        """``arguments`` make the same bench in another process."""
        self.bench, self.arguments, self.should_stop = bench, arguments, should_stop
        self.processes = processes or max(1, min(_PROCESSES, (os.cpu_count() or 1) - 1))
        self.at_once = processes is not None        # without waiting for how long a design takes
        self.left = 0                               # designs still to come, at most
        self._seconds: list[float] = []             # that designs took in this process
        self._pool: ProcessPoolExecutor | None = None

    def measure(self, designs: Sequence[tuple[float, ...]]) -> Iterator[tuple[dict[str, float], str]]:
        if self._pool is None and self.processes > 1 and (self.at_once or self._is_long()):
            self._pool = ProcessPoolExecutor(self.processes, get_context("spawn"), _join, self.arguments)
        if self._pool is not None:
            for found in self._pool.map(_measure, designs):
                if self.should_stop():
                    self._pool.shutdown(cancel_futures=True)
                    raise _Stopped
                yield found
            return
        for values in designs:
            if self.should_stop():
                raise _Stopped
            begin = time.monotonic()
            found = self.bench.measure(values)
            self._seconds.append(time.monotonic() - begin)
            yield found

    def _is_long(self) -> bool:
        return len(self._seconds) > 4 and float(np.median(self._seconds)) * self.left > _WORTH_PROCESSES

    def __enter__(self) -> "_Crew":
        return self

    def __exit__(self, *_: Any) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)


_bench: Bench | None = None         # of a process that works for another one


def _join(*arguments: Any) -> None:
    global _bench
    torch.set_num_threads(1)
    _bench = Bench(*arguments)


def _measure(values: tuple[float, ...]) -> tuple[dict[str, float], str]:
    return _bench.measure(values)


# --- as a job -----------------------------------------------------------------------------


def run_job(run: Run) -> dict[str, Any]:
    """The job "optimize" of ``jobs.py``."""
    spec = OptimizationSpec.model_validate(run.config)
    run.progress(0.0, "building the vehicle and flying it as it is")

    def watch(iteration: int, study: Study) -> None:
        best, latest = study.best, [d for d in study.designs if d.iteration == iteration]
        shown = dict.fromkeys([study.objective, *(name for name, _, _ in study.limits)])
        run.log(iteration=iteration, designs=len(study.designs), usable=float(np.mean([study.usable(d) for d in latest])) if latest else 0.0,
                **{name: best.metrics.get(name) for name in shown}, **{v.label: x for v, x in zip(study.bench.variables, best.values)})
        run.progress(0.95 * iteration / spec.iterations, f"iteration {iteration} of up to {spec.iterations}, {len(study.designs)} designs")
        run.save_json("designs.json", study.report())

    study = optimize(spec, report=watch, should_stop=run.should_stop, processes=None)
    if all(d.problem for d in study.designs):       # stopped before there was anything
        return {"finished": ENDS[study.finished]}
    run.progress(0.97, "flying the best design down to the ground")
    run.message(f"{ENDS[study.finished]}, after {len(study.designs)} designs")
    for note in study.notes():
        run.message(note.text, "warning")
    study.vehicle.to_yaml(run.file("artifacts", "vehicle.yaml"))
    run.save_json("designs.json", study.report())
    _save_flights(run, study)
    return _summary(study)


def _save_flights(run: Run, study: Study) -> None:
    """Of the vehicle as it was, unless it cannot fly, and of the best design, both down to the ground."""
    bench, rows, saved = study.bench, [], []
    for n, design in enumerate((study.designs[0], study.best)):
        if design.problem:
            rows.append({"outcome": "failed", "parameters": {}})
            continue
        flight = bench.fly(bench.built(bench.vehicle(design.values)), "landing")
        flight.save(run.file("artifacts", "flights", f"{n}.npz"))
        rows.append(summary_row(flight))
        saved.append(n)
    run.save_json("flights.json", {"flights": rows, "statistics": {}, "saved": saved})


def _summary(study: Study) -> dict[str, Any]:
    before, best = study.designs[0], study.best
    names = dict.fromkeys([study.objective, *(name for name, _, _ in study.limits)])
    return {
        "variables": {v.path: {"before": v.now, "after": x, "unit": v.unit} for v, x in zip(study.bench.variables, best.values)},
        "metrics": {name: {"before": before.metrics.get(name), "after": best.metrics.get(name)} for name in names},
        "usable": study.usable(best), "designs": len(study.designs), "finished": ENDS[study.finished],
    }
