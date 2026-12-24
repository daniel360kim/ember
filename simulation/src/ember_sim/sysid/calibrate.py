"""Calibration: the parameters with which a simulation reproduces a recorded flight.

    result = calibrate(CalibrationSpec(vehicle="sparrow", log="flight3.csv", parameters=["thrust_scale", "ca_scale"]))
    result.estimates[0].value, result.estimates[0].deviation, result.report()["inseparable"]

The command line and the Studio go through :func:`run_job`, which leaves in the run directory

    artifacts/calibration.json      everything there is to show, see :meth:`Calibration.report`
    artifacts/vehicle.yaml          the vehicle file with everything that has a place in it, see ``vehicle_file``
    artifacts/dispersions.yaml      all calibrated values as ``dispersions`` of a mission, fixed for every flight of the vehicle as it was
    artifacts/flights/<n>.npz       sim.result.Flight: 0 with nominal, 1 with calibrated parameters
    artifacts/flights.json          their headline numbers, as for a mission

and a row of metrics per iteration: ``cost``, the parameters by name, and ``rms_<channel>``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..core.notes import Note
from ..core.param_defs import PARAM_INDEX
from ..runs import Run, json_safe
from ..sim.result import Flight
from ..sim.statistics import summary_row
from ..spec.jobs import CalibrationSpec
from ..spec.mission import DispersionSpec
from ..spec.vehicle import VehicleSpec
from .experiment import Experiment
from .fit import Fit, fit
from .flightlog import read_log
from .quantities import ACCELEROMETER, QUANTITIES
from .unknowns import Unknown
from .vehicle_file import Change, vehicle_changes

_DRAWS = 100                # flights that show what is still possible after the fit
_DAYS = 50                  # flights of the rocket as its file says, with all else as uncertain as it is
_AT_BEST = 0.01             # of the height, by which a simulation is off with all inputs right; see "The same drag in two simulators" in docs/validation.md
_EXPECTED = 8               # iterations, for the progress bar
_SURPRISING = 3.0           # times the usual spread
_CONTRADICTION = 0.3        # of the force on the rocket; thrust and drag of a rocket that is as described are known better than that
_CROOKED = 3.0              # departure from a straight line; at 2, intervals still held the truth in simulated flights of Sparrow
_FAR = 1.96                 # standard deviations that hold 95 percent of a normal distribution
_NEXT_TO = 0.005            # of the height, less than an altimeter knows it
_OF_THE_DAY = ("air", "launch")     # groups of parameters that say something about that launch, not about the rocket


@dataclass(frozen=True)
class Estimate:
    unknown: Unknown
    value: float
    deviation: float            # one standard deviation
    interval: tuple[float, float]       # 95 percent
    learned: float              # share of the variance beforehand that the record has taken away, 0 to 1
    z: float                    # distance from the usual value in units of the usual spread


@dataclass
class Calibration:
    """What came out, with the means to say how good it is."""

    experiment: Experiment
    fit: Fit
    estimates: list[Estimate]           # of the episode parameters
    instruments: list[Estimate]
    inseparable: list[dict[str, Any]]   # see :func:`_inseparable`
    before: np.ndarray                  # (N,) what the instruments would have shown with nominal parameters
    after: np.ndarray                   # with calibrated ones
    possible: np.ndarray                # (S, N) what they may have shown, given all that is still uncertain
    flown: float                        # m, how high the calibrated rocket itself gets
    bend: float                         # how far the simulation departs from a straight line within the uncertainty, as a fraction of the change
    chance: float | None                # see :func:`_chance`
    notes: list[Note] = field(default_factory=list)

    @property
    def values(self) -> dict[str, list[float]]:
        """The calibrated episode parameters, each with all of its components."""
        values: dict[str, list[float]] = {}
        for e in self.estimates:
            p = PARAM_INDEX[e.unknown.parameter]
            values.setdefault(p.name, [p.nominal] * p.size)[e.unknown.component] = float(f"{e.value:.6g}")
        return values

    @property
    def dispersions(self) -> DispersionSpec:
        """The calibrated values in the form in which a mission takes them."""
        return DispersionSpec(parameters={name: {"distribution": "fixed", "low": v if len(v) > 1 else v[0]} for name, v in self.values.items()})

    @property
    def changes(self) -> list[Change]:
        """The calibrated values in the form in which the vehicle file takes them, as far as it has a place for them."""
        return list(vehicle_changes(self.experiment.vehicle, self.values))

    @property
    def vehicle(self) -> VehicleSpec:
        """The vehicle with these changes, renamed so that the two can be told apart in a list."""
        before, suffix = self.experiment.vehicle.spec, f" ({self.experiment.spec.name})"
        return before.with_values({c.path: c.value for c in self.changes} | {"name": before.name.removesuffix(suffix) + suffix})

    def misfit(self, simulated: np.ndarray, *, fitted: bool) -> dict[str, float]:
        """Root mean square of record minus simulation by channel, within the window or after it."""
        chosen, out, first = self.experiment.fitted == fitted, {}, 0
        for s in self.experiment.sampled:
            rows = slice(first, first + len(s.value))
            first = rows.stop
            if chosen[rows].any():
                out[s.name] = float(np.sqrt(np.mean((s.value - simulated[rows])[chosen[rows]] ** 2)))
        return out

    # -- for people ------------------------------------------------------------------------

    def report(self) -> dict[str, Any]:
        """Everything the Studio shows, ready for JSON, in SI units.

        ``parameters``, ``instruments``
            ``name``, ``unit``, ``usual`` value and ``spread``, estimated ``value``, its standard ``deviation`` and 95 percent
            ``interval``; ``learned`` is the share of the prior variance that the record has removed. Parameters also have
            ``parameter`` and ``component`` and whether they are ``of_the_day`` and say nothing about other launches.
        ``given``
            What nobody has asked for and is taken as the vehicle and the weather say, but with a doubt of one ``spread``, which is
            part of the uncertainties above.
        ``vehicle``
            ``[{path, before, value, parameters}]``: what has to stand where in the vehicle file, and what stood there, for a simulation to
            need no correction by these parameters. Those that are named nowhere here have no place in it.
        ``correlations``
            Matrix over the parameters, given the record. Near 1 or -1 two of them can hardly be told apart.
        ``inseparable``
            ``[{names, text}]``: parameters, or groups of them, about which the record says too little.
        ``chance``
            How likely a height as far from the simulated one as the recorded one is, if all parameters have their usual values. If that is
            next to nothing, the flight differs from the vehicle file, even if no single parameter is surely different. Null without a height.
        ``channels``
            For every quantity ``time`` (s since liftoff), ``recorded``, ``before``, ``after``, the band ``low`` to ``high`` that
            holds 90 percent of what is still possible, ``weight`` of each value in the fit (below 1 for outliers,
            0 after the window) and the root mean square ``misfit`` ``{fitted, held_out}``, each ``{before, after}``.
        ``errors``
            What the parameters cannot explain, as far as the record shows it: ``strength`` of every process and how long it lasts
            (``time``, s). ``force`` is a fraction of the force on the rocket, ``vents`` one of the dynamic pressure, the others are in SI units.
        ``apogee``
            As the instrument shows it: ``recorded``, ``before``, ``after``. ``flown`` is how high the calibrated rocket itself gets, which
            differs from the last by the errors of the instrument. If the window ends before the top, also what it foretells for the instrument:
            the median ``expected`` and the band ``low`` to ``high`` that holds 90 percent. Null if the record or the comparison ends before.
        ``notes``
            ``[{key, text}]``, what the user should know.
        ``log``, ``window``, ``horizon``, ``iterations``, ``converged``
        ``bend``
            How far the simulation departs from a straight line within the uncertainty, as a fraction of the change along it.
        """
        e, fit = self.experiment, self.fit
        n = len(self.estimates)
        width = np.sqrt(np.diag(fit.spread))[:n]
        return json_safe({
            "parameters": [_row(v) | {"parameter": v.unknown.parameter, "component": v.unknown.component,
                                      "of_the_day": PARAM_INDEX[v.unknown.parameter].group in _OF_THE_DAY} for v in self.estimates],
            "instruments": [_row(v) for v in self.instruments],
            "given": [{"name": u.name, "unit": u.unit, "usual": u.usual, "spread": u.spread} for u in e.given],
            "vehicle": [asdict(change) for change in self.changes],
            "correlations": fit.spread[:n, :n] / np.outer(width, width),
            "inseparable": self.inseparable, "chance": self.chance,
            "channels": self._channels(),
            "errors": {name: {"strength": strength, "time": time} for name, (strength, time) in fit.errors.settings.items()},
            "apogee": self.apogee(),
            "log": {"name": e.log.name, "liftoff": vars(e.log.liftoff), "states": e.log.states},
            "window": e.window, "horizon": e.horizon, "iterations": fit.iterations, "converged": fit.converged, "bend": self.bend,
            "notes": [asdict(note) for note in self.notes],
        })

    def _channels(self) -> list[dict[str, Any]]:
        e, out, first, weighed = self.experiment, [], 0, np.zeros(len(self.after))
        weighed[e.fitted] = self.fit.outliers
        misfits = {kind: {when: self.misfit(simulated, fitted=kind == "fitted") for when, simulated in (("before", self.before), ("after", self.after))}
                   for kind in ("fitted", "held_out")}
        for s in e.sampled:
            rows = slice(first, first + len(s.value))
            first = rows.stop
            low, high = np.percentile(self.possible[:, rows], [5, 95], axis=0)
            q = QUANTITIES[s.name]
            out.append({
                "name": s.name, "label": q.label, "unit": q.unit, "display_unit": q.display_unit, "display_scale": q.display_scale,
                "time": s.at, "recorded": s.value, "before": self.before[rows], "after": self.after[rows], "low": low, "high": high,
                "weight": weighed[rows],
                "misfit": {kind: {when: rms[s.name] for when, rms in by_time.items()} for kind, by_time in misfits.items() if s.name in by_time["after"]},
            })
        return out

    def apogee(self) -> dict[str, float] | None:
        """Highest value of the channel that shows the height, if the comparison goes on until the rocket is next to there."""
        e, rows = self.experiment, _height(self.experiment)
        if rows is None or e.unseen >= _NEXT_TO * (recorded := float(e.record[rows].max())):
            return None
        out = {"recorded": recorded, "before": float(self.before[rows].max()), "after": float(self.after[rows].max()), "flown": self.flown}
        if not e.fitted[rows][e.record[rows].argmax()]:     # otherwise the record leaves no question of what the instrument has shown
            low, expected, high = np.percentile(self.possible[:, rows].max(axis=1), [5, 50, 95])
            out.update(low=float(low), expected=float(expected), high=float(high))
        return out


def _height(e: Experiment) -> slice | None:
    """The rows of the record that show the height, if any do."""
    names, starts = [s.name for s in e.sampled], np.cumsum([0, *(len(s.value) for s in e.sampled)])
    return next((slice(starts[k], starts[k + 1]) for k, name in enumerate(names) if name in ("altitude", "position.up")), None)


def _row(e: Estimate) -> dict[str, Any]:
    u = e.unknown
    return {"name": u.name, "unit": u.unit, "usual": u.usual, "spread": u.spread, "value": e.value, "deviation": e.deviation, "interval": e.interval, "learned": e.learned}


# --- the work -----------------------------------------------------------------------------


def calibrate(spec: CalibrationSpec, *, base_dir: str | Path | None = None, progress: Callable[[Experiment, Fit], bool] | None = None) -> Calibration:
    """Fit episode parameters to a recorded flight.

    Args:
        base_dir: folder that relative file names start from.
        progress: called after every iteration; a true result ends the fit early.
    """
    file = Path(base_dir or ".", spec.log)
    experiment = Experiment(spec, read_log(file, spec.columns, spec.scales, spec.time_offset), base_dir=base_dir)
    unknowns, inside, end = experiment.unknowns, experiment.fitted, experiment.window[1]
    precision = np.array([spec.prior_strength if u in experiment.episode else 1.0 for u in unknowns])
    low, high = np.array([u.bounds for u in unknowns]).T
    result = fit(
        lambda z: experiment.show(z, experiment.fly(z, until=end))[:, inside], experiment.channels, experiment.processes, experiment.dt, precision,
        low=low, high=high, given=np.array([u in experiment.given for u in unknowns]), iterations=spec.iterations, progress=(lambda f: progress(experiment, f)) if progress is not None else None,
    )
    return _judge(experiment, result, low, high)


def _judge(e: Experiment, result: Fit, low: np.ndarray, high: np.ndarray) -> Calibration:
    """Fly what the fit leaves possible, over the whole record."""
    rng, n = np.random.default_rng(0), len(e.episode)
    draws = np.clip(rng.multivariate_normal(result.mean, result.spread, _DRAWS, method="eigh"), low, high)
    mirrored = np.repeat(result.z[None], n, axis=0)
    mirrored[np.diag_indices(n)] *= -1.0
    days = np.clip(rng.standard_normal((_DAYS, len(low))), low, high)
    days[:, :n] = 0.0
    rows = np.vstack([np.zeros_like(result.z), result.z, np.clip(mirrored, low, high), days, draws])
    flights = e.fly(rows)
    before, after, reflections, usual, possible = np.split(e.show(rows, flights), np.cumsum([1, 1, n, _DAYS]))
    before, after, calibrated = before[0], after[0], flights[1]

    record, inside = e.record[e.fitted], e.fitted
    good = np.isfinite(possible).all(axis=1)
    draws, possible = draws[good], possible[good]
    straight = after[inside] + (draws - result.z) @ result.jacobian.T
    bend = float(np.median(result.size(possible[:, inside] - straight) / np.maximum(result.size(straight - after[inside]), 1e-12))) if len(draws) else math.inf

    # What instruments show also depends on errors that no parameter explains. The window tells something about their course.
    starts, courses = np.cumsum([0, *(len(s.value) for s in e.sampled)]), result.errors.explain((record - possible[:, inside]).T, rng)
    for paths, a, b in zip(e.paths, starts, starts[1:]):
        possible[:, a:b] += sum(path @ courses[name] for name, path in paths.items()).T

    estimates = [_estimate(u, result, k) for k, u in enumerate(e.unknowns)]
    flown = float(calibrated.data["altitude"].max()) if calibrated is not None else math.nan
    out = Calibration(e, result, estimates[:n], estimates[n:n + len(e.instruments)], _inseparable(e, result), before, after, possible, flown, bend, _chance(e, usual), list(e.notes))
    best, mirrored_costs = float(result.costs(result.z, record - after[inside])), result.costs(mirrored, record - reflections[:, inside])
    ambiguous = [u.name for k, u in enumerate(e.episode) if abs(result.z[k]) > 1.0 and mirrored_costs[k] < best + 2.0]
    if ambiguous:
        out.notes.append(Note("opposite", f"the opposite value explains the record as well: {', '.join(ambiguous)}. The quantities in it do not show the direction"))
    out.notes += _remarks(out)
    return out


def _chance(e: Experiment, usual: np.ndarray) -> float | None:
    """How likely a height as far off as the recorded one is, if the rocket is as its file says. ``usual`` is what the instruments show of it on
    days whose wind, mass, lean and instruments differ from what was given by as much as nobody knows.

    A flight can leave no doubt that something is different without telling what, because parameters can take each other's place.
    """
    rows = _height(e)
    if rows is None:
        return None
    tops = usual[np.isfinite(usual).all(axis=1)][:, rows].max(axis=1)
    if len(tops) == 0:
        return None
    middle = float(np.median(tops))
    return math.erfc(abs(float(e.record[rows].max()) - middle) / (math.sqrt(2.0) * math.hypot(tops.std(), _AT_BEST * middle)))


def _estimate(u: Unknown, result: Fit, k: int) -> Estimate:
    z, deviation = float(result.z[k]), float(result.deviation[k])
    ends = float(u.value(z - _FAR * deviation)), float(u.value(z + _FAR * deviation))
    before = 1.0 / result.precision[k] if result.precision[k] > 0 else 1.0
    value = float(u.value(z))
    return Estimate(u, value, abs(value if u.factor else 1.0) * u.spread * deviation, ends, float(np.clip(1.0 - deviation**2 / before, 0.0, 1.0)), z)


def _inseparable(e: Experiment, result: Fit) -> list[dict[str, Any]]:
    """Parameters that the record says little about, alone or in combination with others.

    The information in the record is a matrix. In units of the usual spreads, a direction in which it is
    less than one tells less than was known beforehand. Parameters that share such a direction can
    take each other's place.
    """
    n, white = len(e.episode), result.errors.information(result.jacobian)
    mine, theirs = slice(0, n), slice(n, len(white))
    known = white[theirs, theirs] + np.eye(len(white) - n)
    information = white[mine, mine] - white[mine, theirs] @ np.linalg.solve(known, white[theirs, mine])
    values, directions = np.linalg.eigh(information)
    unknown = directions[:, values < 1.0]
    shared = np.abs(unknown @ unknown.T)
    groups, left = [], [k for k in range(n) if shared[k, k] > 0.1]
    while left:
        group, waiting = [], [left.pop(0)]
        while waiting:
            group.append(k := waiting.pop())
            partners = [j for j in left if shared[k, j] > 0.1]
            left = [j for j in left if j not in partners]
            waiting += partners
        names = [e.episode[k].name for k in sorted(group)]
        if len(names) > 1:
            groups.append({"names": names, "text": f"{', '.join(names)}: the record determines a combination of these, not each one. "
                                                   "The values rest on the assumption that all are near their usual ones"})
        elif shared[group[0], group[0]] > 0.5:
            groups.append({"names": names, "text": f"{names[0]}: the record says next to nothing about it"})
    return groups


def _remarks(c: Calibration) -> list[Note]:
    notes = []
    for e in c.estimates:
        low, high = e.unknown.bounds
        if e.z in (low, high) and low < high:
            notes.append(Note("limit", f"{e.unknown.name} has run into its limit of {e.value:.3g}"))
        elif abs(e.z) > _SURPRISING:
            notes.append(Note("unusual", f"{e.unknown.name} = {e.value:.4g} is {abs(e.z):.1f} times its usual spread away from {e.unknown.usual:g}; "
                                         "look for an error in the vehicle file or in the record"))
    notes += _contradictions(c)
    if not c.fit.converged:
        notes.append(Note("unfinished", "the fit has not converged; allow more iterations"))
    if c.bend > _CROOKED:
        notes.append(Note("crooked", "the simulation depends on the parameters in such a crooked way that the uncertainties are rough estimates only"))
    return notes


def _contradictions(c: Calibration) -> list[Note]:
    """Where record and simulation differ by more than reasonable errors of the simulation. Of the six flights in ``validation.dataset`` with an
    altimeter alone this concerns four: it is a poor witness of a climb. With an accelerometer it concerns none."""
    strength = {name: strength for name, (strength, _) in c.fit.errors.settings.items()}
    force, aside = strength.get("force", 0.0), max(strength.get("force east", 0.0), strength.get("force north", 0.0))
    notes = []
    if force > _CONTRADICTION and any(QUANTITIES[s.name].group == ACCELEROMETER for s in c.experiment.sampled):
        notes.append(Note("contradiction", f"the forces on the rocket differ from the simulated ones by about {force:.0%} at times, which none of these parameters can explain; "
                                           "look for an error in the thrust curve, the masses, the shape or the record"))
    elif force > _CONTRADICTION:
        notes.append(Note("contradiction", f"for the climb that the altimeter shows, the forces on the rocket would have to differ from the simulated ones by about {force:.0%} at times, "
                                           "which none of these parameters can explain. Altimeters misread while a rocket is fast, so this may be the instrument. "
                                           "If not, look for an error in the thrust curve, the masses or the shape"))
    if aside > _CONTRADICTION:
        notes.append(Note("position", "neither wind nor a lean of the guide explains how the position moves; receivers often lose the satellites while a motor burns, "
                                      "so look whether it stands still or jumps in the log"))
    return notes


# --- as a job -----------------------------------------------------------------------------


def run_job(run: Run) -> dict[str, Any]:
    """The job "calibrate" of ``jobs.py``."""
    spec = CalibrationSpec.model_validate(run.config)
    run.progress(0.0, "reading the log and building the vehicle")

    def watch(e: Experiment, f: Fit) -> bool:
        if f.iterations == 1:
            start = e.log.liftoff
            run.message(f"{e.log.name}: liftoff at {start.time:.2f} s ({start.method}); comparing {', '.join(s.name for s in e.sampled)} "
                        f"from {e.window[0]:g} to {e.window[1]:.1f} s after it")
        names = [c.name for c in e.channels]
        ends = np.cumsum([len(c.value) for c in e.channels])
        off = np.split(e.record[e.fitted] - f.simulated, ends[:-1])
        values = {u.name: float(u.value(z)) for u, z in zip(e.episode, f.z)}
        run.log(iteration=f.iterations, cost=f.history[-1], **{f"rms_{name}": float(np.sqrt(np.mean(r**2))) for name, r in zip(names, off)}, **values)
        run.progress(min(0.9, f.iterations / _EXPECTED * 0.8), f"iteration {f.iterations}")
        return run.should_stop()

    result = calibrate(spec, progress=watch)
    run.progress(0.9, "flying the result")
    for note in result.notes:
        run.message(note.text, "warning")
    for group in result.inseparable:
        run.message(group["text"], "warning")
    result.vehicle.to_yaml(run.file("artifacts", "vehicle.yaml"))
    result.dispersions.to_yaml(run.file("artifacts", "dispersions.yaml"))
    _save_flights(run, result.experiment.whole_flights(np.vstack([np.zeros_like(result.fit.z), result.fit.z])))
    run.save_json("calibration.json", result.report())      # last, because the Studio takes it for the sign that all is there
    return _summary(result)


def _save_flights(run: Run, flights: list[Flight]) -> None:
    for k, flight in enumerate(flights):
        flight.save(run.file("artifacts", "flights", f"{k}.npz"))
    content = {"flights": [summary_row(f) for f in flights], "statistics": {}, "saved": list(range(len(flights)))}
    run.save_json("flights.json", content)


def _summary(c: Calibration) -> dict[str, Any]:
    def misfits(fitted: bool) -> dict[str, Any]:
        before = c.misfit(c.before, fitted=fitted)
        return {name: {"before": before[name], "after": rms, "unit": QUANTITIES[name].unit} for name, rms in c.misfit(c.after, fitted=fitted).items()}

    out = {
        "parameters": {e.unknown.name: {"value": e.value, "deviation": e.deviation, "unit": e.unknown.unit} for e in c.estimates},
        "misfit": misfits(True), "converged": c.fit.converged, "dispersions": c.dispersions.model_dump(mode="json")["parameters"],
    }
    if held_out := misfits(False):
        out["held_out"] = held_out
    if (apogee := c.apogee()) is not None:
        out["apogee"] = apogee
    return out
