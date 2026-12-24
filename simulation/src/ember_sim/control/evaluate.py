"""Comparing controllers: each of them steers the same rockets through the same air.

::

    comparison = compare(EvaluationSpec.from_yaml(path), base_dir=path.parent)
    comparison.summary()["contenders"]["LQR"]["held_rate"]

Flight n has the same episode parameters, gusts and starting tilt for every contender, and its sensors
draw their noise from the same seed. So the contenders can be compared flight by flight, which tells
two controllers apart with far fewer flights than two averages would. (A simulator draws the noise of a
batch in one go. Once two contenders fly differently their rockets no longer get the same numbers. That
typically moves the RMS tilt of a flight by 0.01 degrees, where flights differ from each other by a degree or two.)

A flight counts as *held* if the nose stays within ``max_tilt_deg`` of where the guidance wants it while the rocket
is under power, that is from leaving the pad or rail to burnout. All flights go on to
the top of the trajectory. Flight 0 is the nominal rocket, launched without extra tilt. Parachutes open as the
vehicle file says for every contender, also for the firmware, whose own orders say nothing about its steering.

The job "evaluate" leaves in its run directory

    artifacts/comparison.json   :meth:`Comparison.report`; grows while flights are flown
    rollouts/<k>.npz            runs.Snapshot of the first flights of contender k, for the gym view

and :meth:`Comparison.summary` as its summary.
"""

from __future__ import annotations

import functools
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal, Mapping, Sequence

import numpy as np
import torch

from ..core.params import PARAMS, EpisodeParams, param_slice
from ..runs import Run, Snapshot
from ..spec.control import FirmwareSpec
from ..spec.jobs import Contender, EvaluationSpec
from ..spec.mission import DispersionSpec
from ..spec.simulation import SimulationSpec
from .factory import build_controller
from .linearize import require_gimbal

if TYPE_CHECKING:
    from ..sim.flight import FlightSimulator, Progress
    from ..sim.result import Flight

_BATCH = 100            # flights of one contender integrated together
_SHOWN = 64             # flights of each contender kept for the gym view
_FRAME = 0.02           # s between its pictures, and between the instants at which tilts are compared
_EXAMINED = 8           # lost flights of each contender that are flown again to find out why
_NAMED = 6              # causes listed for each contender
PERCENTILES = (5, 25, 50, 75, 95)


@dataclass(frozen=True)
class Measure:
    """One number of a flight by which controllers are compared."""

    label: str
    unit: str
    better: int     # 1 if more is better, -1 if less is


#: The angle between the nose and where the guidance wants it: the tilt, if that is up. A rocket that shall lean can be tilted a lot
#: and hardly be wrong, so there it has a name of its own.
Angle = Literal["tilt", "error"]


def measures(angle: Angle) -> dict[str, Measure]:
    """What is compared. The first one, the RMS of the angle, decides between contenders that hold as many flights."""
    name = {"tilt": "tilt", "error": "attitude error"}[angle]
    return {
        f"{angle}_rms_deg": Measure(f"RMS {name}", "deg", -1),
        f"{angle}_max_deg": Measure(f"Max {name}", "deg", -1),
        f"{angle}_end_deg": Measure(f"{name.capitalize()} at burnout", "deg", -1),
        "drift": Measure("Drift at burnout", "m", -1),
        "gimbal_rms_deg": Measure("RMS nozzle command", "deg", -1),
        "gimbal_speed_deg_s": Measure("Mean speed of the nozzle command", "deg/s", -1),
        "apogee": Measure("Apogee", "m", 1),
    }


# --- one flight -------------------------------------------------------------------------------------


@dataclass
class Judged:
    """What a flight amounts to."""

    outcome: str                # "held", "lost", or why it never came to that: "no_liftoff", "failed"
    lost_at: float              # s since the launch command, NaN if held
    numbers: dict[str, float]   # by the names of the ``measures``, NaN where there is nothing to measure
    history: np.ndarray         # (T,) float32, deg, the :data:`Angle` every _FRAME seconds from the launch command to the end of the steering


def judge(flight: "Flight", *, max_tilt: float, gimbal_limit: float, angle: Angle) -> Judged:
    """Measure a flight that recorded a sample at every multiple of ``_FRAME``.

    Args:
        max_tilt: rad, that the angle may reach before the rocket counts as lost.
        gimbal_limit: rad.
    """
    from ..sim.statistics import under_power

    nothing = dict.fromkeys(measures(angle), math.nan)
    names = {e.name for e in flight.events}
    if len(flight.time) == 0 or "no_liftoff" in names:
        return Judged("failed" if "failed" in names else "no_liftoff", math.nan, nothing, np.zeros(0))
    time, data = flight.time, flight.data
    steered, off = np.isfinite(data["attitude_error"]), np.degrees(data["tilt" if angle == "tilt" else "attitude_error"])
    boost = under_power(time, data, flight.events) & np.isfinite(off)
    on = steered & boost
    if not on.any():
        return Judged("failed", math.nan, nothing, np.zeros(0))

    lost = np.flatnonzero(boost & (off > math.degrees(max_tilt)))
    command = np.degrees(np.clip(data["gimbal_command"][on], -gimbal_limit, gimbal_limit))
    travelled = np.linalg.norm(np.diff(command, axis=0), axis=1).sum()
    numbers = {
        f"{angle}_rms_deg": math.sqrt(np.mean(off[boost] ** 2)), f"{angle}_end_deg": off[boost][-1],
        f"{angle}_max_deg": math.degrees(flight.summary["max_tilt"]) if angle == "tilt" else off[boost].max(),
        "drift": np.linalg.norm(data["position"][boost][-1, :2]), "gimbal_rms_deg": math.sqrt(np.mean((command**2).sum(axis=1))),
        "gimbal_speed_deg_s": travelled / max(np.ptp(time[on]), _FRAME), "apogee": flight.summary["apogee"],
    }
    outcome = "failed" if "failed" in names else "lost" if len(lost) else "held"
    history = np.interp(np.arange(0.0, time[steered][-1], _FRAME), time[steered], off[steered])
    return Judged(outcome, float(time[lost[0]]) if len(lost) else math.nan, {k: float(v) for k, v in numbers.items()}, history.astype(np.float32))


# --- all flights ------------------------------------------------------------------------------------------


@dataclass
class Entrant:
    """A contender with its simulator, and what it has flown so far."""

    name: str
    simulator: "FlightSimulator"
    judged: list[Judged]
    shown: list["Flight"]

    def held(self) -> np.ndarray:
        return np.array([j.outcome == "held" for j in self.judged], dtype=bool)

    def examined(self) -> np.ndarray:
        """Numbers of the lost flights that are flown again to find out why."""
        return np.flatnonzero(~self.held())[:_EXAMINED]

    def numbers(self, name: str) -> np.ndarray:
        return np.array([j.numbers[name] for j in self.judged])


class Comparison:
    """All contenders of an :class:`EvaluationSpec` and their flights.

    Nothing has been flown before :meth:`fly`. After every batch :meth:`report` and :meth:`summary` can be asked
    for what is there so far.
    """

    def __init__(self, spec: EvaluationSpec, *, base_dir: str | Path | None = None):
        from ..sim.dispersion import usual_dispersions
        from ..sim.vehicle import compile_vehicle, find_vehicle

        names = [c.name for c in spec.contenders]
        if len(set(names)) < len(names):
            raise ValueError(f"every contender needs a name of its own; given are {', '.join(map(repr, names))}")
        design, folder = find_vehicle(spec.vehicle, base_dir)
        self.spec = spec
        self.vehicle = compile_vehicle(design, spec.environment, spec.launch, base_dir=folder)
        self.gimbal_limit = math.radians(require_gimbal(self.vehicle).limit_deg)
        self.angle: Angle = "tilt" if spec.guidance.type == "vertical" else "error"
        self.measures, self.decisive = measures(self.angle), f"{self.angle}_rms_deg"
        self.parameters = starts(spec, spec.dispersions or usual_dispersions(self.vehicle.configurations[0].built.geometry, "recovery"))
        given = self.parameters.data
        self.varied = [p.name for p in PARAMS if bool((given[:, param_slice(p.name)] != given[:1, param_slice(p.name)]).any())]
        self.entrants = [Entrant(c.name, simulator, [], []) for c, simulator in zip(spec.contenders, self._simulators(base_dir))]
        self.causes: dict[str, dict[str, Any]] = {}

    def _simulators(self, base_dir: str | Path | None) -> Iterator["FlightSimulator"]:
        from ..dynamics.compiled import CompiledPlant
        from ..sim.assemble import build_loop
        from ..sim.flight import FlightSimulator

        spec, vehicle = self.spec, self.vehicle
        dt = 1.0 / vehicle.spec.avionics.control_rate
        # Waits for the compiler: were it to finish in the middle, contenders would be integrated with different steps.
        native = functools.cache(functools.partial(CompiledPlant, background=False))
        settings = SimulationSpec(rtol=1e-4, stop="apogee", output_rate=max(1.0 / dt, 1.0 / _FRAME))
        for c in spec.contenders:
            design = c.controller
            if isinstance(design, FirmwareSpec):
                # As long as it may order a parachute it is followed beyond burnout, and would be blamed for the tumbling there.
                design = design.model_copy(update={"opens_parachute": False})
            try:
                controller = build_controller(design, vehicle, dt=dt, base_dir=base_dir)
                loop = build_loop(vehicle, estimator=c.estimator or spec.estimator, guidance=spec.guidance, controller=controller, dt=dt)
            except (ValueError, OSError) as e:
                raise ValueError(f"contender {c.name!r}: {e}") from e
            yield FlightSimulator(vehicle, settings, spec.launch, loop, rhs=native)

    @property
    def flights(self) -> int:
        """Flights that every contender has completed."""
        return min(len(e.judged) for e in self.entrants)

    def fly(self, progress: "Progress | None" = None, should_stop: Callable[[], bool] | None = None, after_batch: Callable[[], None] | None = None) -> None:
        """Fly batch after batch, each with all contenders, then look into the flights that were lost.

        Args:
            progress: called a few times per second with a fraction from 0 to 1 and a text.
            should_stop: when it returns true, the batch in progress is given up and the finished ones count.
        """
        from ..sim.flight import FlightStopped

        total, done = self.spec.flights, 0
        tell = progress or (lambda fraction, text: None)

        def fly(entrant: Entrant, parameters: EpisodeParams, numbers: Sequence[int], text: str) -> list["Flight"]:
            """The flights with these numbers, which are also those of the noise in their sensors."""
            nonlocal done

            def report(fraction: float, _: str) -> None:
                tell((done + fraction * parameters.batch) / self._work(), f"{entrant.name}, {text}")

            flights = entrant.simulator.fly(parameters, seed=self.spec.seed, numbers=numbers, progress=report, should_stop=should_stop)
            done += parameters.batch
            return flights

        try:
            for first in range(0, total, _BATCH):
                last = min(first + _BATCH, total)
                for entrant in self.entrants:
                    flights = fly(entrant, self.parameters.index(slice(first, last)), range(first, last), f"flights {first + 1} to {last} of {total}")
                    entrant.judged += map(self._judge, flights)
                    entrant.shown += flights[: _SHOWN - len(entrant.shown)]
                if after_batch is not None:
                    after_batch()
            for entrant in self.entrants:
                if len(entrant.examined()) and self.varied:
                    again = fly(entrant, self._mended(entrant), entrant.examined().repeat(len(self.varied)), "looking into the flights that were lost")
                    self.causes[entrant.name] = self._causes(entrant, again)
        except FlightStopped:
            pass

    def _work(self) -> int:
        """Flights of all contenders, and those that are flown again because they were lost: as many as there can be until a contender is through."""
        total = self.spec.flights
        lost = sum(len(e.examined()) if len(e.judged) == total else min(total, _EXAMINED) for e in self.entrants)
        return total * len(self.entrants) + lost * len(self.varied)

    def _judge(self, flight: "Flight") -> Judged:
        return judge(flight, max_tilt=math.radians(self.spec.max_tilt_deg), gimbal_limit=self.gimbal_limit, angle=self.angle)

    def _mended(self, entrant: Entrant) -> EpisodeParams:
        """Some lost flights, each as often as there are parameters, and each time with another one back at its nominal value."""
        again, nominal = self.parameters.data[torch.as_tensor(entrant.examined())].repeat_interleave(len(self.varied), dim=0), self.parameters.data[:1]
        for k, name in enumerate(self.varied):
            again[k :: len(self.varied), param_slice(name)] = nominal[:, param_slice(name)]
        return EpisodeParams(again)

    def _causes(self, entrant: Entrant, mended: Sequence["Flight"]) -> dict[str, Any]:
        """What the flights of :meth:`_mended` say.

        If the rocket is held with one parameter at its nominal value, it needed that parameter to be lost. Often it takes several
        bad ones together, and each of them is named. A rocket that a single parameter does not save has no cause here.
        """
        lost = entrant.examined()
        saved = np.array([self._judge(flight).outcome == "held" for flight in mended]).reshape(len(lost), len(self.varied)).mean(axis=0)
        found = [i for i in np.argsort(-saved, kind="stable") if saved[i] > 0][:_NAMED]
        return {"examined": lost.tolist(), "saved_by": [{"parameter": self.varied[i], "share": float(saved[i])} for i in found]}

    # -- results --------------------------------------------------------------------------------------------

    def report(self) -> dict[str, Any]:
        """Everything known, ready for JSON.

        Returns:
            ``flights``
                How many each contender has flown.
            ``measures``
                Label, unit and which way is better (1 more, -1 less) of the numbers below, see :func:`measures`.
            ``contenders``: a list in the order of the specification, each with
                ``name``, ``controller``, ``estimator``;
                ``held`` with ``count``, ``rate`` and the 95 % confidence ``interval`` (Wilson) of the rate;
                ``outcomes``, how many flights ended how; ``numbers``, for every measure ``mean``, ``p5`` ...
                ``p95`` and ``max``;
                ``tilt``, or ``error``, percentiles of the :data:`Angle` over the flights against ``time``, deg;
                ``influences`` of the episode parameters on being held and on the RMS of the angle, see
                ``sim.statistics.influences``;
                ``causes``: some of the lost flights, ``examined``, were flown again with one parameter at a time
                back at its nominal value. ``saved_by`` lists the ``parameter`` and the ``share`` of them it
                would have saved. None if no flight was lost.
            ``pairs``
                For every two contenders, see :func:`paired`.
            ``results``
                By name of the contender: ``outcome``, ``lost_at`` (s) and every measure, one value for each flight.
            ``parameters``
                For each flight the episode parameters that are not nominal. ``launch_tilt`` includes the starting tilt.
        """
        n = self.flights
        entrants = [Entrant(e.name, e.simulator, e.judged[:n], e.shown) for e in self.entrants]
        usual = EpisodeParams.nominal(1, dtype=torch.float64).to_dict()
        given = (self.parameters.to_dict(row) for row in range(n))
        return {
            "flights": n, "measures": {name: asdict(m) for name, m in self.measures.items()},
            "contenders": [self._standing(e, c) for e, c in zip(entrants, self.spec.contenders)] if n else [],
            "pairs": [paired(a, b, self.measures) for i, a in enumerate(entrants) for b in entrants[i + 1:]] if n else [],
            "results": {e.name: {"outcome": [j.outcome for j in e.judged], "lost_at": [j.lost_at for j in e.judged],
                                 **{name: np.round(e.numbers(name), 4) for name in self.measures}} for e in entrants},
            "parameters": [{k: v for k, v in row.items() if v != usual[k]} for row in given],
        }

    def _standing(self, entrant: Entrant, contender: Contender) -> dict[str, Any]:
        from ..sim.statistics import influences, wilson_interval

        held, n, outcomes = entrant.held(), len(entrant.judged), [j.outcome for j in entrant.judged]
        return {
            "name": entrant.name, "controller": contender.controller.model_dump(mode="json"), "estimator": (contender.estimator or self.spec.estimator).type,
            "held": {"count": int(held.sum()), "rate": float(held.mean()), "interval": wilson_interval(int(held.sum()), n)},
            "outcomes": {name: outcomes.count(name) for name in dict.fromkeys(outcomes)},
            "numbers": {name: _spread(entrant.numbers(name)) for name in self.measures},
            self.angle: _bands([j.history for j in entrant.judged]),
            "influences": influences(self.parameters.data[:n].numpy(), {"held": held.astype(float), self.decisive: entrant.numbers(self.decisive)}),
            "causes": self.causes.get(entrant.name),
        }

    def summary(self) -> dict[str, Any]:
        """The table people look at first. Medians, because a lost rocket would dominate every mean.

        ``held_rate`` is the share of the flights in which the angle stayed within ``held_within_deg``, and ``at_least`` the lower end
        of its confidence interval. ``best`` held the most flights, and among equals had the smallest RMS tilt, or attitude error.
        """
        if not self.flights:
            return {}
        report = self.report()
        table = {
            c["name"]: {
                "held_rate": c["held"]["rate"], "at_least": c["held"]["interval"][0],
                **{name: c["numbers"][name].get("p50") for name in self.measures},
                f"{self.angle}_rms_p95_deg": c["numbers"][self.decisive].get("p95"),
            }
            for c in report["contenders"]
        }
        best = max(table, key=lambda name: (table[name]["held_rate"], -(table[name][self.decisive] or math.inf)))
        return {"flights": report["flights"], "best": best, "held_within_deg": self.spec.max_tilt_deg, "contenders": table}

    def snapshot(self, k: int) -> Snapshot:
        """The first flights of contender ``k`` on a common clock."""
        entrant = self.entrants[k]
        flown = [(f, j) for f, j in zip(entrant.shown, entrant.judged) if len(f.time)]
        flights, held = [f for f, _ in flown], np.array([j.outcome == "held" for _, j in flown], dtype=int)
        clock = np.arange(0.0, max(f.time[-1] for f in flights) + _FRAME, _FRAME)
        latest = [np.searchsorted(f.time, clock + 1e-9, side="right").clip(1) - 1 for f in flights]
        channel = lambda name: np.stack([f.data[name][i] for f, i in zip(flights, latest)], axis=1)  # noqa: E731
        geometry = self.vehicle.configurations[0].built.geometry
        return Snapshot(
            time=clock, position=channel("position"), quaternion=channel("quaternion"), gimbal=channel("gimbal"), thrust=channel("thrust"),
            alive=np.stack([clock <= f.time[-1] for f in flights], axis=1), outcome=held, channels={"tilt": channel("tilt")},
            meta={"task": "evaluation", "contender": entrant.name, "vehicle": self.vehicle.spec.name, "length": geometry.length,
                  "gimbal_limit": self.gimbal_limit, "held_rate": float(entrant.held().mean())},
        )


def compare(spec: EvaluationSpec, *, base_dir: str | Path | None = None, progress: "Progress | None" = None,
            should_stop: Callable[[], bool] | None = None) -> Comparison:
    """Fly a whole comparison. ``base_dir`` is the folder that relative file names in ``spec`` start from; for the
    other arguments see :meth:`Comparison.fly`."""
    comparison = Comparison(spec, base_dir=base_dir)
    comparison.fly(progress, should_stop)
    return comparison


def starts(spec: EvaluationSpec, dispersions: DispersionSpec) -> EpisodeParams:
    """Episode parameters of all flights. The starting tilt goes on top of what ``launch_tilt`` disperses."""
    from ..sim.dispersion import sample_dispersions

    ep = sample_dispersions(dispersions, spec.flights, spec.seed)
    u = np.random.default_rng([spec.seed % 2**32, 1]).random((spec.flights, 2))
    size, angle = math.radians(spec.initial_tilt_deg) * np.sqrt(u[:, 0]), 2.0 * np.pi * u[:, 1]      # evenly spread over a disc
    size[0] = 0.0
    return ep.replace(launch_tilt=ep.launch_tilt + torch.as_tensor(np.column_stack([size * np.cos(angle), size * np.sin(angle)])))


# --- statistics -------------------------------------------------------------------------------------------


def paired(first: Entrant, second: Entrant, compared: Mapping[str, Measure]) -> dict[str, Any]:
    """Two contenders, flight by flight, by the ``measures`` that are ``compared``.

    Returns:
        ``first``, ``second``: their names. ``both``, ``only_first``, ``only_second``, ``neither``: how many flights
        they held. ``p_value``: how likely a difference as large as that between ``only_first`` and ``only_second``
        would be if both were equally good (McNemar's exact test).
        ``differences``: for every measure, over the flights that both held, the ``mean`` of first minus second,
        its 95 % confidence ``interval``, and the share of flights ``first_better`` in which the first did better.
    """
    from scipy.stats import binomtest, t    # takes half a second to load

    a, b = first.held(), second.held()
    only_first, only_second, both = int((a & ~b).sum()), int((~a & b).sum()), a & b
    split = only_first + only_second
    out: dict[str, Any] = {
        "first": first.name, "second": second.name, "both": int(both.sum()), "only_first": only_first, "only_second": only_second, "neither": int((~a & ~b).sum()),
        "p_value": float(binomtest(only_first, split).pvalue) if split else 1.0, "differences": {},
    }
    n = int(both.sum())
    if n >= 2:
        for name, measure in compared.items():
            d = (first.numbers(name) - second.numbers(name))[both]
            half = float(t.ppf(0.975, n - 1)) * d.std(ddof=1) / math.sqrt(n)
            out["differences"][name] = {"mean": float(d.mean()), "interval": (float(d.mean() - half), float(d.mean() + half)),
                                        "first_better": float((measure.better * d > 0).mean())}
    return out


def _spread(values: np.ndarray) -> dict[str, float]:
    known = values[np.isfinite(values)]
    if not len(known):
        return {}
    return {"mean": float(known.mean()), **{f"p{p}": float(v) for p, v in zip(PERCENTILES, np.percentile(known, PERCENTILES))}, "max": float(known.max())}


def _bands(histories: Sequence[np.ndarray]) -> dict[str, list[float]]:
    """Percentiles over the flights, for as long as half of them are steered.

    A flight that is over keeps its last tilt. If those that crash dropped out, the others would look ever better.
    """
    flown = [h for h in histories if len(h)]
    if not flown:
        return {}
    until = sorted(map(len, flown))[len(flown) // 2]
    table = np.stack([np.pad(h[:until], (0, until - len(h[:until])), mode="edge") for h in flown])
    bands = np.percentile(table, PERCENTILES, axis=0).astype(float).round(4)
    return {"time": (_FRAME * np.arange(until)).round(4).tolist(), **{f"p{p}": band.tolist() for p, band in zip(PERCENTILES, bands)}}


# --- the job ------------------------------------------------------------------------------------------------


def run_job(run: Run) -> dict[str, Any]:
    """The job "evaluate" of ``jobs.py``."""
    run.progress(0.0, "building the vehicle")
    comparison = Comparison(EvaluationSpec.model_validate(run.config))
    record(run, comparison, run.progress)
    return comparison.summary()


def record(run: Run, comparison: Comparison, progress: "Progress") -> None:
    """Fly a comparison until it is complete or the run is asked to stop, and leave its files in the run."""
    written = 0

    def keep_up() -> None:
        nonlocal written
        if comparison.flights >= 1.1 * written:     # not after each of hundreds of batches, because the file grows
            run.save_json("comparison.json", comparison.report())
            written = comparison.flights

    comparison.fly(progress, run.should_stop, after_batch=keep_up)
    if comparison.flights:
        run.save_json("comparison.json", comparison.report())
        for k in range(len(comparison.entrants)):
            comparison.snapshot(k).save(run.file("rollouts", f"{k}.npz"))
