"""A recorded flight and its simulation, set side by side.

:class:`Experiment` answers one question for many rockets at a time: what would the instruments have
shown? For that it flies them, reads off the quantities that were recorded, and gives the readings the
errors that real instruments have. A barometer trails behind and turns pressure into height with the
wrong air, an accelerometer is one percent off, and the moment of liftoff is only known to some
hundredths of a second. These errors are unknowns, too: they cost no flights, but whoever leaves them
out blames the motor for them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d

from ..core.constants import G0
from ..core.params import EpisodeParams, param_slice
from ..environment.gravity import normal_gravity
from ..sim.result import Flight
from ..spec.control import EstimatorSpec, GuidanceSpec, LqrSpec
from ..spec.environment import EnvironmentSpec, Turbulence
from ..spec.jobs import CalibrationSpec
from ..spec.simulation import SimulationSpec
from .errors import Channel, Process, motion
from .flightlog import FlightLog, Signal, apogee_time, noise_level, standard_altitude, thin
from .quantities import ACCELEROMETER, BAROMETER, COMPUTER, QUANTITIES, RECEIVER
from .replay import NEEDED, FollowRecord
from .unknowns import Unknown, episode_unknowns

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

_FINEST = 100.0             # Hz, samples of the record that are looked at; faster ones are averaged first
_INTERVALS = 120            # of the common clock, over all that can be compared
_SHORTEST = 0.05            # s, of such an interval
_MARGIN = 1.5               # s that a simulated rocket flies on, because its clock may be off

# Errors of instruments: usual value and one standard deviation. Data sheets of accelerometers in altimeters
# allow one to three percent. The lags are what the comparison of accelerometers, barometers and
# receivers in the flights of validation.dataset shows.
_LAG = {BAROMETER: (0.1, 0.25), RECEIVER: (0.3, 0.3), COMPUTER: (0.0, 0.1)}        # s
_SCALE = {ACCELEROMETER: 0.01, COMPUTER: 0.02}
_PER_KELVIN = 0.0035        # error of a barometric height for each kelvin that the air is warmer than assumed
_DOUBTFUL = (BAROMETER, RECEIVER)   # whose errors last, so that a fit has to know where they are large
_AIR_KNOWN_TO = {"standard": 10.0, "offset": 3.0, "profile": 2.0}                  # K


# What sets simulation and sensors off, with its usual strength and how long it lasts (see ``errors``). Thrust and drag are
# known to some percent, so forces are off by several m/s^2 while the motor burns and by hardly anything near the top.
# The pressure at the vents of a barometer was off by 1 to 6 percent of the dynamic pressure, through burn and coast alike, on the
# five flights of docs/validation.md that also have an accelerometer.
_FORCE_ERROR = 0.05
_PROCESSES = {
    "force": Process(_FORCE_ERROR, 1.0), "force east": Process(_FORCE_ERROR, 1.0), "force north": Process(_FORCE_ERROR, 1.0),      # fraction of the force on the rocket
    "vents": Process(0.04, 5.0),                                                                            # fraction of the dynamic pressure
    "receiver east": Process(1.5, 5.0), "receiver north": Process(1.5, 5.0), "receiver up": Process(2.0, 5.0),      # m
    "speed estimate": Process(1.0, 1.0),                                                                    # m/s
    "tilt": Process(0.05, 1.0), "roll": Process(0.5, 1.0),                                                  # rad, rad/s
    "nozzle x": Process(0.005, 0.5), "nozzle y": Process(0.005, 0.5),                                       # rad
}
_LEAST_FORCE = 1.0          # m/s^2, so that something can still be wrong where the forces vanish
# Motors also burn out some tenths of a second earlier or later than their curve says, and light less abruptly.
_TIMING = 2.0               # s; five percent of this is the usual error in the timing of a change of the force
_SPREAD_OUT = 0.3           # s around such a change in which the error shows
_LEAST_FLOW = 25.0          # m, dynamic pressure as a height of air, the same for a barometer at rest


# --- what instruments show ----------------------------------------------------------------


@dataclass(frozen=True)
class _Reading:
    """How to get a recorded quantity from a simulated flight, and what puts the two off."""

    truth: Callable[["Experiment", Flight], np.ndarray]     # (T,) at flight.time
    force: tuple[str, int] | None = None    # the force it suffers from, and how often that is integrated on the way: 0 for an acceleration, 2 for a height
    own: str | None = None                  # error of the sensor
    has_scale: bool = True


def _barometric(e: "Experiment", f: Flight) -> np.ndarray:
    return standard_altitude(f.data["pressure"], f.data["pressure"][0], e.log.altimeter)


def _along_the_rocket(e: "Experiment", f: Flight) -> np.ndarray:
    """Specific force along body z where the accelerometer sits, which is not at the centre of gravity."""
    x, y, z, w = f.data["quaternion"].T
    axis = np.column_stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    ahead = 0.0 if e.accelerometer is None else e.accelerometer - f.data["cg"]
    return (axis * f.data["acceleration"]).sum(axis=1) + axis[:, 2] * e.gravity - ahead * (f.data["omega"][:, :2] ** 2).sum(axis=1)


_READINGS: dict[str, _Reading] = {
    "altitude": _Reading(_barometric, ("force", 2), "vents"),
    "position.up": _Reading(lambda e, f: f.data["altitude"] - f.data["altitude"][0], ("force", 2), "receiver up", False),
    "position.east": _Reading(lambda e, f: f.data["position"][:, 0] - f.data["position"][0, 0], ("force east", 2), "receiver east", False),
    "position.north": _Reading(lambda e, f: f.data["position"][:, 1] - f.data["position"][0, 1], ("force north", 2), "receiver north", False),
    "vertical_speed": _Reading(lambda e, f: f.data["vertical_speed"], ("force", 1), "speed estimate"),
    "speed": _Reading(lambda e, f: f.data["speed"], ("force", 1), "speed estimate"),
    "specific_force.z": _Reading(_along_the_rocket, ("force", 0)),
    "load_factor": _Reading(lambda e, f: f.data["load_factor"], ("force", 0)),
    "acceleration.up": _Reading(lambda e, f: f.data["acceleration"][:, 2], ("force", 0)),
    "tilt": _Reading(lambda e, f: f.data["tilt"], own="tilt", has_scale=False),
    "omega.z": _Reading(lambda e, f: f.data["omega"][:, 2], own="roll", has_scale=False),
    "gimbal_command.x": _Reading(lambda e, f: f.data["gimbal_command"][:, 0], own="nozzle x", has_scale=False),
    "gimbal_command.y": _Reading(lambda e, f: f.data["gimbal_command"][:, 1], own="nozzle y", has_scale=False),
}


# --- the experiment -----------------------------------------------------------------------


@dataclass(frozen=True)
class _Sampled:
    """A recorded quantity as it is compared: averages over the intervals of a clock that starts at liftoff."""

    name: str
    time: np.ndarray            # (M,) s since liftoff, of the samples
    first: np.ndarray           # (n,) sample with which each average begins
    count: np.ndarray           # (n,)
    interval: np.ndarray        # (n,) of the clock
    value: np.ndarray           # (n,)
    noise: float

    @classmethod
    def of(cls, name: str, signal: Signal, liftoff: float, start: float, end: float, dt: float) -> "_Sampled | None":
        s = signal.between(liftoff + start, liftoff + end)
        if len(s.time) < 3:
            return None
        s = thin(s, _FINEST)
        time = s.time - liftoff
        interval = np.floor(time / dt).astype(int)
        first = np.flatnonzero(np.append(True, np.diff(interval) > 0))
        count = np.diff(np.append(first, len(time)))
        steps = np.abs(np.diff(s.value))
        resolution = steps[steps > 0].min(initial=np.inf)       # of the file or the sensor
        noise = max(noise_level(s), 0.3 * resolution if np.isfinite(resolution) else 0.0) / np.sqrt(np.median(count))
        return cls(name, time, first, count, interval[first], np.add.reduceat(s.value, first) / count, noise)

    def average(self, values: np.ndarray) -> np.ndarray:
        """Of values at ``time``, (M,) to (n,)."""
        return np.add.reduceat(values, self.first) / self.count

    @property
    def at(self) -> np.ndarray:
        """(n,) mean time of the samples in each average, s since liftoff."""
        return self.average(self.time)


class Experiment:
    """The flight that was recorded, ready to be repeated with other parameters.

    Attributes:
        unknowns: episode parameters first, then the errors of the instruments.
        window: seconds after liftoff that are fitted.
        horizon: until when the record can be compared with a simulation, s after liftoff.
        dt: interval of the clock on which record and simulation are compared, s.
        sampled: the recorded quantities, and ``record`` (N,) the values of all of them in a row.
        fitted: (N,) whether a value lies in the window. The others serve to judge the result.
        channels: the values in the window as :func:`~ember_sim.sysid.fit.fit` wants them.
        processes: what sets the simulation off besides the unknowns.
        paths: for each quantity, how these get to all its values, beyond the window, too.
        notes: decisions the user should know about.
    """

    def __init__(self, spec: CalibrationSpec, log: FlightLog, *, base_dir: str | Path | None = None):
        self.spec, self.log, self.notes = spec, log, list(log.notes)
        self.episode = episode_unknowns(spec.parameters)
        environment = self._still_air(spec.environment)
        self.vehicle, self.simulator = self._build(environment, base_dir)
        names = self._quantities()
        self.gravity = G0 if environment.gravity == "constant" else float(normal_gravity(environment.site.latitude_deg, environment.site.elevation))
        station = self.vehicle.spec.avionics.station
        self.accelerometer = None if station is None or not log.states else self.vehicle.configurations[0].built.stage_offsets[0] + station

        self.window, self.horizon = self._windows()
        self.dt = max(_SHORTEST, self.horizon / _INTERVALS)
        sampled = [_Sampled.of(name, log.signals[name], log.liftoff.time, self.window[0], self.horizon, self.dt) for name in names]
        self.sampled = [s for s in sampled if s is not None]
        self.record = np.concatenate([s.value for s in self.sampled])
        self.fitted = np.concatenate([self._in_window(s) for s in self.sampled])
        self.instruments = self._instrument_errors(environment)
        self.unknowns = [*self.episode, *self.instruments.values()]
        self.nominal = self.fly(np.zeros((1, len(self.unknowns))))[0]
        if self.nominal is None:
            raise ValueError("the nominal rocket does not leave the pad; check motor and mass of the vehicle")
        self.paths = self._paths()
        inside = [self._in_window(s) for s in self.sampled]
        self.channels = [self._channel(s, m, paths) for s, m, paths in zip(self.sampled, inside, self.paths) if m.any()]
        self.processes = {name: p for name, p in _PROCESSES.items() if any(name in c.paths for c in self.channels)}

    # -- setting up ------------------------------------------------------------------------

    def _still_air(self, environment: EnvironmentSpec) -> EnvironmentSpec:
        if environment.turbulence.model == "none":
            return environment
        self.notes.append("turbulence is switched off: the gusts of the simulation are not those of the day")
        return environment.model_copy(update={"turbulence": Turbulence()})

    def _build(self, environment: EnvironmentSpec, base_dir: str | Path | None):
        from ..dynamics.compiled import CompiledPlant
        from ..sim.flight import FlightSimulator
        from ..sim.vehicle import compile_vehicle, find_vehicle

        spec, folder = find_vehicle(self.spec.vehicle, base_dir)
        vehicle = compile_vehicle(spec, environment, self.spec.launch, base_dir=folder)
        loop = self._steering(vehicle) if vehicle.gimbal is not None else None
        # Finite differences between flights ask for less accuracy than plots, but for the same arithmetic in every row.
        settings = SimulationSpec(stop="time", rtol=1e-4, atol=1e-5, output_rate=100.0 if loop is not None else 50.0)
        return vehicle, FlightSimulator(vehicle, settings, self.spec.launch, loop, rhs=lambda plant: CompiledPlant(plant, background=False))

    def _steering(self, vehicle: "Vehicle"):
        from ..control.factory import build_controller
        from ..sim.assemble import build_loop

        dt, self.follows = 1.0 / vehicle.spec.avionics.control_rate, set(NEEDED) <= self.log.signals.keys()
        if self.follows:
            controller = FollowRecord.from_log(self.log, vehicle, dt=dt)
        else:
            controller = build_controller(LqrSpec(), vehicle, dt=dt)
            self.notes.append("the log lacks attitude, rates or nozzle commands, so an ideal autopilot keeps the simulated rocket upright, and nothing can be said about the gimbal")
        return build_loop(vehicle, estimator=EstimatorSpec(type="truth"), guidance=GuidanceSpec(), controller=controller, dt=dt)

    def _quantities(self) -> list[str]:
        """What is compared: everything the user has named, or else what does not repeat something else."""
        steered = self.vehicle.gimbal is not None and self.follows
        known = [name for name in self.log.signals if name in _READINGS and (steered or not name.startswith("gimbal"))]
        if not self.spec.columns:
            known = [name for name in known if name not in ("vertical_speed", "speed", "omega.z", "tilt")] or known
        elif steered:   # the attitude serves to follow the flight, whether or not it was asked for
            known = [name for name in known if name in self.spec.columns or name.startswith("gimbal") or name.startswith("position") and "latitude" in self.spec.columns]
        if not known:
            raise ValueError(f"nothing in {self.log.name} can be compared with a simulation; it has {', '.join(self.log.signals) or 'no signals'}, "
                             f"but a fit needs one of {', '.join(_READINGS)}")
        return known

    def _windows(self) -> tuple[tuple[float, float], float]:
        """The part that is fitted and how far the record can be used at all, s since liftoff."""
        begin = self.log.liftoff.time
        last = max(float(s.time[-1]) for s in self.log.signals.values()) - begin
        top = apogee_time(self.log.signals) - begin
        descends = any(u.parameter in ("chute_cd_scale", "deploy_delay") for u in self.episode)
        if self.vehicle.gimbal is not None:
            horizon = min(last, max(float((m.motor.burn_time)) for m in self.vehicle.configurations[0].mounts))      # after that nothing steers it
        else:
            horizon = last if descends else min(last, top)
        start, end = max(self.spec.window[0], 0.0), min(self.spec.window[1], horizon)
        if end - start < 0.5:       # half a second of a flight says nothing
            raise ValueError(f"the record can be compared from liftoff to {horizon:.1f} s after it, of which the window {self.spec.window} leaves {max(end - start, 0.0):.2f} s; "
                             "choose another one, or check the time of liftoff")
        return (start, end), horizon

    def _instrument_errors(self, environment: EnvironmentSpec) -> dict[tuple[str, str], Unknown]:
        """By kind of error and instrument."""
        errors: dict[tuple[str, str], Unknown] = {}
        compared = {QUANTITIES[s.name].group: _READINGS[s.name] for s in self.sampled if not s.name.startswith("gimbal")}
        if self.log.liftoff.uncertainty > 0.0 and compared:
            errors["clock", ""] = Unknown("time of liftoff", "s", 0.0, self.log.liftoff.uncertainty)
        own = self.vehicle.spec.avionics.barometer.time_constant if self.log.states else None       # the barometer that the vehicle file describes
        air = _PER_KELVIN * _AIR_KNOWN_TO[environment.atmosphere.model]
        for instrument, reading in compared.items():
            if instrument in _LAG:
                usual, spread = (own, 0.03) if own is not None and instrument == BAROMETER else _LAG[instrument]
                errors["lag", instrument] = Unknown(f"{instrument.lower()} lag", "s", usual, spread)
            scale = air if instrument == BAROMETER else _SCALE.get(instrument)
            if scale is not None and reading.has_scale:
                errors["scale", instrument] = Unknown(f"{instrument.lower()} scale", "x", 1.0, scale, True)
        return errors

    def _in_window(self, s: _Sampled) -> np.ndarray:
        return (s.interval + 1) * self.dt <= self.window[1] + 1e-6

    def _paths(self) -> list[dict[str, np.ndarray]]:
        """Drag makes up for part of a difference in speed. The nominal flight says how much, and how large forces and airflow are."""
        clock = self.dt * (np.arange(max(s.interval.max() for s in self.sampled) + 1) + 0.5)
        force, damping, flow = _circumstances(self.nominal, clock)
        along, across = motion(self.dt, damping), motion(self.dt, 0.5 * damping)        # drag grows with the square of the speed along the path only
        out = []
        for s in self.sampled:
            reading, paths = _READINGS[s.name], {}
            if reading.force is not None:
                process, integrals = reading.force
                paths[process] = ((along if process == "force" else across)[integrals] * force)[s.interval]
            if reading.own is not None:
                paths[reading.own] = np.diag(flow if reading.own == "vents" else np.ones(len(clock)))[s.interval]
            out.append(paths)
        return out

    def _channel(self, s: _Sampled, chosen: np.ndarray, paths: dict[str, np.ndarray]) -> Channel:
        own, instrument = _READINGS[s.name].own, QUANTITIES[s.name].group
        doubt = _PROCESSES[own].strength * paths[own].sum(axis=1)[chosen] if instrument in _DOUBTFUL else 0.0
        timing = _FORCE_ERROR * _TIMING / self.dt if instrument == ACCELEROMETER else 0.0
        return Channel(s.name, s.value[chosen], s.noise, {name: path[chosen] for name, path in paths.items()}, doubt, timing)

    # -- flying ----------------------------------------------------------------------------

    def fly(self, z: np.ndarray, *, until: float | None = None) -> list[Flight | None]:
        """One flight for each row (S, P) of the unknowns, None where the rocket did not leave the pad."""
        rows, back = np.unique(z[:, :len(self.episode)], axis=0, return_inverse=True)
        ep = self.parameters(rows)
        end = (self.horizon if until is None else until) + _MARGIN + self._ignition(ep)
        self.simulator.settings = self.simulator.settings.model_copy(update={"t_max": end})
        flights = self.simulator.fly(ep)
        usable = [None if {"no_liftoff", "failed"} & {e.name for e in f.events} else f for f in flights]
        return [usable[k] for k in back]

    def whole_flights(self, z: np.ndarray) -> list[Flight]:
        """The same rockets down to the ground, or as far as something steers them, as exactly as a mission flies them."""
        before = self.simulator.settings
        try:
            if self.vehicle.gimbal is None:
                self.simulator.settings = SimulationSpec()
            return self.simulator.fly(self.parameters(z))
        finally:
            self.simulator.settings = before

    def parameters(self, z: np.ndarray) -> EpisodeParams:
        """Episode parameters for rows of unknowns; further columns are ignored."""
        data = EpisodeParams.nominal(len(z), dtype=torch.float64).data
        for k, u in enumerate(self.episode):
            data[:, param_slice(u.parameter).start + u.component] = torch.as_tensor(u.value(z[:, k]))
        return EpisodeParams(data)

    def _ignition(self, ep: EpisodeParams) -> float:
        """Longest time from the ignition command until something can move, s."""
        return float(ep.ignition_delay.max()) + 0.5

    def shown(self, flight: Flight, errors: Mapping[tuple[str, str], float]) -> np.ndarray:
        """What the instruments with these errors show of a flight, (N,) in the order of the record."""
        liftoff = flight.event("liftoff")
        start = (liftoff.time if liftoff is not None else 0.0) - errors.get(("clock", ""), 0.0)
        out = []
        for s in self.sampled:
            instrument = QUANTITIES[s.name].group
            lag, scale = (0.0, 1.0) if s.name.startswith("gimbal") else (errors.get(("lag", instrument), 0.0), errors.get(("scale", instrument), 1.0))
            truth = _READINGS[s.name].truth(self, flight)
            out.append(scale * s.average(np.interp(start + s.time - lag, flight.time, truth)))
        return np.concatenate(out)

    def show(self, z: np.ndarray, flights: list[Flight | None] | None = None) -> np.ndarray:
        """(S, N) what the instruments would have shown, over the whole horizon."""
        out = np.full((len(z), len(self.fitted)), np.nan)
        for k, flight in enumerate(self.fly(z) if flights is None else flights):
            if flight is not None:
                out[k] = self.shown(flight, {key: float(u.value(z[k, len(self.episode) + i])) for i, (key, u) in enumerate(self.instruments.items())})
        return out


def _circumstances(flight: Flight, clock: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At times after liftoff: what an error of the force is measured against (m/s^2), the rate at which drag undoes
    a small change of the speed (1/s), and the dynamic pressure as the height of a column of air (m)."""
    data, liftoff, dt = flight.data, flight.event("liftoff"), float(clock[1] - clock[0])
    total, speed = data["load_factor"], data["speed"]
    coasting = data["thrust"] < 0.01 * max(float(data["thrust"].max()), 1e-9)
    drag = np.where(coasting, total, np.abs(data.get("axial_force", np.zeros_like(total))) / data["mass"])       # that of a parachute included
    at = clock + (liftoff.time if liftoff is not None else 0.0)
    of = lambda values: np.interp(at, flight.time, values)  # noqa: E731
    change = maximum_filter1d(np.abs(np.gradient(of(total), dt)), 2 * int(np.ceil(_SPREAD_OUT / dt)) + 1)
    force = np.sqrt(of(total) ** 2 + (_TIMING * change) ** 2 + _LEAST_FORCE**2)
    return force, np.clip(of(2.0 * drag / np.maximum(speed, 1.0)), 0.0, 10.0), np.hypot(of(speed**2 / (2.0 * G0)), _LEAST_FLOW)
