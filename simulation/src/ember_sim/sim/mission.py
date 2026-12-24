"""Missions: one flight or a Monte Carlo batch, from the specification to the results.

    result = run_mission(MissionSpec.from_yaml(path), base_dir=path.parent)
    result.flights[0].summary["apogee"], result.statistics["landed_rate"]

The command line and the Studio go through :func:`run_job`, which leaves in the run directory

    artifacts/flights/<n>.npz   sim.result.Flight: 0 is the nominal flight, then as many as fit
    artifacts/flights.json      {"flights": [sim.statistics.summary_row, ...], one per flight
                                 "statistics": sim.statistics.batch_statistics,
                                 "saved": [n, ...], the flights that have a file}
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import torch

from ..core.params import EpisodeParams
from ..dynamics.plant import Plant
from ..files import replace_file
from ..runs import Run, json_safe
from ..spec import (BodyTube, DispersionSpec, EnvironmentSpec, EstimatorSpec, Gimbal, LaunchSpec, LqrSpec, MissionSpec, MotorMount, NoseCone, Parachute, SimulationSpec, Stage,
                    Turbulence, VehicleSpec)
from .dispersion import sample_dispersions, usual_dispersions
from .flight import FlightSimulator, FlightStopped, Progress, Rhs
from .loop import ClosedLoop
from .result import Flight
from .statistics import GENTLE, HEADLINES, WENT_WELL, altitude_history, band_clock, batch_statistics, summary_row
from .vehicle import Vehicle, compile_vehicle, find_vehicle

_BATCH = (16, 256)              # fewest flights integrated together, also at first, and most; more hardly raises the throughput
_SAMPLES_AT_ONCE = 500_000      # recorded instants of one batch held in memory, about 1 kB each
_KEPT_FLIGHTS = 200             # time histories kept besides those of flights in which something went wrong
_KEPT_FAILURES = 100
_KEPT_SAMPLES = 1_000_000       # over all of them, about 100 bytes each on disk


@dataclass
class MissionResult:
    flights: dict[int, Flight]      # time histories by flight number: 0, the nominal one, and as many as were kept
    rows: list[dict[str, Any]]      # headline numbers, outcome and dispersed parameters of every flight
    statistics: dict[str, Any]      # see sim.statistics.batch_statistics

    @property
    def nominal(self) -> Flight:
        return self.flights[0]


def run_mission(mission: MissionSpec, *, base_dir: str | Path | None = None, progress: Progress | None = None,
                should_stop: Callable[[], bool] | None = None) -> MissionResult:
    """Fly a mission.

    Args:
        base_dir: folder of the mission file, where relative file names start from.
        progress: called a few times per second with a fraction from 0 to 1 and a text.
        should_stop: when it returns true, the flights in progress are given up and the
            finished ones returned.
    """
    ep, batches = _campaign(mission, base_dir, progress, should_stop)
    tally, kept = _Tally(ep), {}
    for flights in batches:
        kept.update(tally.add(flights))
    return MissionResult(kept, tally.rows, tally.statistics())


def run_job(run: Run) -> dict[str, Any]:
    """The job "flight" of ``jobs.py``. Results appear while it runs, so a long one can be watched."""
    mission = MissionSpec.model_validate(run.config)
    ep, batches = _campaign(mission, None, run.progress, run.should_stop)
    if mission.flights > 1 and bool((ep.data == ep.data[:1]).all()):
        run.message("all flights have the same parameters; enable dispersions to see a spread", "warning")
    tally, saved, lines, statistics = _Tally(ep), [], [], {}
    for flights in batches:
        if not tally.rows:
            for warning in flights[0].warnings:
                run.message(f"nominal flight: {warning}", "warning")
        for n, flight in tally.add(flights):
            flight.save(run.file("artifacts", "flights", f"{n}.npz"))
            saved.append(n)
        if len(tally.rows) >= 1.1 * len(lines):     # not after each of hundreds of batches, because the file grows
            statistics = _write_results(run, tally, lines, saved)
    if len(lines) < len(tally.rows):
        statistics = _write_results(run, tally, lines, saved)
    if len(tally.rows) > 1 and (hard := [row["deployment_delay"] for row in tally.rows if row["deployment_speed"] > GENTLE]):
        run.message(f"{len(hard)} of {len(tally.rows)} flights open their first recovery device at more than {GENTLE:.0f} m/s, which may tear a thin canopy, "
                    f"{sum(delay < 0 for delay in hard)} of them before the apogee", "warning")
    return run_summary(tally.rows, statistics)


def run_summary(rows: list[dict[str, Any]], statistics: dict[str, Any]) -> dict[str, Any]:
    """The summary of a run: outcome and numbers of its only flight, or what a batch amounts to.

    The number that stands for a batch is the median ``p50``, next to the range from ``p5`` to ``p95`` that holds 90 percent of the
    flights. Those of the nominal flight are there under its own name.
    """
    if not rows:
        return {}
    nominal = {"outcome": rows[0]["outcome"], **{k: rows[0][k] for k in HEADLINES if math.isfinite(rows[0][k])}}
    if len(rows) == 1:
        return nominal
    shown = ("p50", "p5", "p95", "mean", "std")
    return {"flights": len(rows), **{k: statistics[k] for k in ("landed_rate", "outcomes") if k in statistics},
            "spread": {name: {k: spread[k] for k in shown} for name, spread in statistics["numbers"].items()}, "nominal": nominal}


def rehearsal(seconds: float) -> MissionSpec:
    """The first moments of a small steered rocket, to try something with."""
    rocket = VehicleSpec(name="rehearsal", stages=[Stage(
        body=[NoseCone(length=0.15, diameter=0.076), BodyTube(length=0.8, diameter=0.076)], parts=[Parachute(diameter=0.7)],
        motors=[MotorMount(motor="Estes F15", gimbal=Gimbal(pivot=0.07))],
    )])
    return MissionSpec(
        vehicle=rocket, environment=EnvironmentSpec(turbulence=Turbulence(model="dryden")), launch=LaunchSpec(mode="rail"),
        controller=LqrSpec(), estimator=EstimatorSpec(type="mahony"), simulation=SimulationSpec(t_max=seconds),
    )


@lru_cache(maxsize=1)
def prepare() -> None:
    """Fly a small rocket for a moment, so that the next flight in this process starts at once.

    This loads the modules that are only imported on the way to a flight or to the gains of its
    controller, and works out the tables that all vehicles share. Once is enough: further calls do
    nothing.
    """
    build_simulator(rehearsal(0.05), native=False).fly(EpisodeParams.nominal(1, dtype=torch.float64))


def build_simulator(mission: MissionSpec, *, base_dir: str | Path | None = None, native: bool = True) -> FlightSimulator:
    """The vehicle of a mission, its flight computer, and the simulator that flies them.

    On the CPU the plant is translated into native code. For a new kind of vehicle that takes some
    seconds, during which it already flies with the plant as it is; ``native=False`` leaves it at that.
    """
    from ..dynamics.compiled import CompiledPlant

    s, device = mission.simulation, torch.device(mission.simulation.device or "cpu")
    spec, folder = find_vehicle(mission.vehicle, base_dir)
    vehicle = compile_vehicle(spec, mission.environment, mission.launch, physics=s.physics, base_dir=folder, computer=needs_computer(mission))
    vehicle = vehicle.to(device=device, dtype=getattr(torch, s.dtype))
    return simulator_for(mission, vehicle, base_dir=base_dir, rhs=CompiledPlant if native and device.type == "cpu" else None)


def simulator_for(mission: MissionSpec, vehicle: Vehicle, *, base_dir: str | Path | None = None, rhs: Callable[[Plant], Rhs] | None = None) -> FlightSimulator:
    """The same for a vehicle that has been compiled for this mission already. ``rhs`` is that of :class:`FlightSimulator`."""
    return FlightSimulator(vehicle, mission.simulation, mission.launch, _flight_computer(mission, vehicle, base_dir), rhs=rhs)


def dispersions_of(mission: MissionSpec, vehicle: Vehicle) -> DispersionSpec:
    """What varies between the flights of a mission: what it says, or all that matters to them over its usual spread."""
    if mission.dispersions is not None:
        return mission.dispersions
    built = vehicle.configurations[0].built
    matters = {
        "gimbal": vehicle.gimbal is not None, "sensor": mission.controller.type != "none" and mission.estimator.type != "truth",
        "recovery": bool(built.recovery) and mission.simulation.stop in ("landing", "time"),
    }
    return usual_dispersions(built.geometry, *(group for group, does in matters.items() if not does))


def needs_computer(mission: MissionSpec) -> bool:
    """Whether something steers, or an attitude filter is watched. Else control ticks would change nothing and only hold up the integrator."""
    return mission.controller.type != "none" or mission.estimator.type != "truth"


def _flight_computer(mission: MissionSpec, vehicle: Vehicle, base_dir: str | Path | None) -> ClosedLoop | None:
    from ..control.factory import build_controller
    from .assemble import build_loop

    if not needs_computer(mission):
        return None
    dt = 1.0 / vehicle.spec.avionics.control_rate
    controller = build_controller(mission.controller, vehicle, dt=dt, base_dir=base_dir) if mission.controller.type != "none" else None
    return build_loop(vehicle, estimator=mission.estimator, guidance=mission.guidance, controller=controller, dt=dt)


def _campaign(mission: MissionSpec, base_dir: str | Path | None, progress: Progress | None,
              should_stop: Callable[[], bool] | None) -> tuple[EpisodeParams, Iterator[list[Flight]]]:
    """Episode parameters of all flights, and the flights batch by batch."""
    if progress is not None:
        progress(0.0, "building the vehicle")
    sim = build_simulator(mission, base_dir=base_dir)
    ep = drawn_for(mission, sim)
    return ep, _batches(sim, ep, mission.seed, progress, should_stop)


def drawn_for(mission: MissionSpec, sim: FlightSimulator) -> EpisodeParams:
    """The episode parameters of all flights of a mission."""
    like = sim.vehicle.plant.mass.air_mass
    return sample_dispersions(dispersions_of(mission, sim.vehicle), mission.flights, mission.seed, dtype=like.dtype, device=like.device)


def _batches(sim: FlightSimulator, ep: EpisodeParams, seed: int, progress: Progress | None, should_stop: Callable[[], bool] | None) -> Iterator[list[Flight]]:
    """Fly everybody, as many at a time as memory allows. Ends early when asked to stop."""
    total, done, size = ep.batch, 0, _BATCH[0]
    while done < total:
        end = min(done + size, total)

        def report(fraction: float, text: str) -> None:
            which = f"flights {done + 1} to {end} of {total}: " if total > 1 else ""
            progress((done + fraction * (end - done)) / total, which + text)

        try:
            flights = sim.fly(ep.index(slice(done, end)), seed=seed, numbers=range(done, end), progress=report if progress is not None else None,
                              should_stop=should_stop)
        except FlightStopped:
            return
        yield flights
        longest = max(len(f.time) for f in flights)
        done, size = end, int(np.clip(_SAMPLES_AT_ONCE // max(longest, 1), *_BATCH))


class _Tally:
    """Keeps what the statistics need of every flight and decides whose time history is worth keeping."""

    def __init__(self, ep: EpisodeParams):
        self.parameters = ep.data.cpu().double().numpy()
        self.rows: list[dict[str, Any]] = []
        self.clock: np.ndarray | None = None
        self.altitudes: list[np.ndarray] = []
        self.failures = self.samples = 0

    def add(self, flights: list[Flight]) -> list[tuple[int, Flight]]:
        """Count these flights. Returns those to keep, with their numbers."""
        if self.clock is None:
            self.clock = band_clock(flights)
        kept = []
        for n, flight in enumerate(flights, start=len(self.rows)):
            self.rows.append(summary_row(flight))
            self.altitudes.append(altitude_history(flight, self.clock))
            failed = self.rows[-1]["outcome"] not in WENT_WELL
            self.failures += failed
            if n == 0 or (self.samples < _KEPT_SAMPLES and (n < _KEPT_FLIGHTS or (failed and self.failures <= _KEPT_FAILURES))):
                self.samples += len(flight.time)
                kept.append((n, flight))
        return kept

    def statistics(self) -> dict[str, Any]:
        return batch_statistics(self.rows, self.parameters[:len(self.rows)], self.clock, np.array(self.altitudes)) if self.rows else {}


def _write_results(run: Run, tally: _Tally, lines: list[str], saved: list[int]) -> dict[str, Any]:
    """Write ``flights.json``, in one step because the Studio may be reading. ``lines`` are the flights already in it.
    Returns the statistics, which take a while with many flights."""
    lines += map(_compact, tally.rows[len(lines):])
    statistics, path = tally.statistics(), run.file("artifacts", "flights.json")
    draft = path.with_suffix(".tmp")
    draft.write_text(f'{{"flights": [{", ".join(lines)}], "statistics": {_compact(statistics)}, "saved": {saved}}}', encoding="utf-8")
    replace_file(draft, path)
    return statistics


def _compact(content: Any) -> str:
    """JSON with six significant digits, because there can be a hundred thousand flights."""
    def shorten(v: Any) -> Any:
        if isinstance(v, float):
            return float(f"{v:.6g}")
        if isinstance(v, dict):
            return {k: shorten(x) for k, x in v.items()}
        return [shorten(x) for x in v] if isinstance(v, (list, tuple)) else v

    return json.dumps(json_safe(shorten(content)))
