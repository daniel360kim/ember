"""Flight records from any instrument, ready to be compared with a simulation.

    log = read_log("flight000.bin")                       # the flight computer's SD card
    log = read_log("ember_20260314_101500.embr")          # what the ground station heard
    log = read_log("altimeter.csv", {"time": "Time (s)", "altitude": "Alt (ft)"}, {"altitude": 0.3048})
    log.signals["altitude"].time, log.signals["altitude"].value, log.liftoff.time

Every quantity keeps its own clock, because a barometer delivers fifty samples per second, an
accelerometer a thousand and a satellite receiver five. Names and units are in ``quantities``.

Readings are referred to the pad where that is what they mean: heights and positions count from it,
an accelerometer that shows zero at rest gets its 1 g back, and what a gyroscope shows at rest is
taken off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Mapping

import numpy as np

from ..core.constants import G0, P_SL, R_AIR, T_SL
from ..core.notes import Note
from . import ember_records
from .quantities import CLOCK, QUANTITIES, RECEIVER, NoLaunch, UnclearColumns, check_name
from .tables import guess_columns, read_table, scale_from_title

SUFFIXES = (".csv", ".txt", ".tsv", ".dat", ".log", ".bin", ".embr")

_LAPSE = 0.0065                             # K/m, of the standard atmosphere
_EXPONENT = R_AIR * _LAPSE / G0
_FIRMWARE_HEIGHT, _FIRMWARE_EXPONENT = 44330.0, 0.1902949    # bmp388::PressureToAltitude

_REST = 5.0                                 # s before liftoff that show what an instrument reads at rest
_PUSH = 5.0                                 # m/s^2 above the reading at rest that make a launch
_LAST_OF_THE_CLIMB = 3.0                    # s before the top in which a parachute may already open
_COASTING = 5.0                             # m/s^2 that a rocket feels then at most, by its drag. A motor that lifts it pushes twice as hard
_SUDDEN, _PULL = 0.2, 2.0                   # s and m/s^2: so near the top, drag does not change by so much in so little time
_CALM = 0.5                                 # s before that in which it feels no more. A motor that dies so slowly does not change the force suddenly
_EQUATORIAL_RADIUS, _FLATTENING2 = 6378137.0, 6.69438e-3        # m, square of the eccentricity (WGS84)

#: What an altimeter calls altitude: the difference of two heights in the standard atmosphere, or its
#: formula with the pressure of the pad in place of that at sea level, as in the Ember firmware.
Altimeter = Literal["standard", "pad"]


@dataclass(frozen=True)
class Signal:
    """One quantity against its own clock, without gaps."""

    time: np.ndarray            # (N,) s, increasing
    value: np.ndarray           # (N,) SI
    source: str                 # where in the file it comes from

    def between(self, start: float, end: float) -> "Signal":
        inside = (self.time >= start) & (self.time <= end)
        return Signal(self.time[inside], self.value[inside], self.source)

    @property
    def rate(self) -> float:
        """Samples per second, typically."""
        return 1.0 / float(np.median(np.diff(self.time)))


@dataclass(frozen=True)
class Liftoff:
    time: float                 # s, on the clock of the log
    uncertainty: float          # s, one standard deviation
    method: str


@dataclass
class FlightLog:
    name: str
    signals: dict[str, Signal]
    liftoff: Liftoff | None = None      # None until it has been looked for
    altimeter: Altimeter = "standard"
    states: list[tuple[str, float]] = field(default_factory=list)       # phases of the flight as an Ember flight computer saw them
    notes: list[Note] = field(default_factory=list)


# --- reading ------------------------------------------------------------------------------


def read_log(path: str | Path, columns: Mapping[str, str] | None = None, scales: Mapping[str, float] | None = None,
             liftoff: float | None = None) -> FlightLog:
    """Read a flight log and find the liftoff in it.

    Args:
        columns: for tables, quantity to column title; ``time`` is the common clock and ``time.altitude``
            that of the altitude if it has its own. Without it the titles are interpreted. For
            recordings of the Ember rocket it selects quantities, each named by itself.
        scales: quantity to the factor that turns the column into SI units. Where it is missing the
            unit in the title counts.
        liftoff: time of liftoff on the clock of the log, s; None finds it.

    Raises:
        NotALog, UnclearColumns, NoLaunch: these are all ValueErrors, like what else can be wrong with the arguments.
    """
    log = read_signals(path, columns, scales)
    count_from_liftoff(log, liftoff)
    if columns:
        log.signals = {name: signal for name, signal in log.signals.items() if not name.startswith("position") or name in columns or "latitude" in columns}
    return log


def read_signals(path: str | Path, columns: Mapping[str, str] | None = None, scales: Mapping[str, float] | None = None) -> FlightLog:
    """What the instruments have shown, before anybody has looked for a launch in it. The arguments are those of :func:`read_log`."""
    path = Path(path)
    for name in (columns or {}):
        check_name(name)
    if is_recording(path):
        recording = ember_records.read(path.read_bytes())
        kept = {name: v for name, v in recording.signals.items() if not columns or name in columns or name == "pressure" and "altitude" in columns}
        log = FlightLog(path.name, {name: _signal(*v, name, name) for name, v in kept.items()}, None, "pad", recording.states, recording.notes)
    else:
        log = _read_columns(path, dict(columns or {}), dict(scales or {}))
    log.signals = {name: signal for name, signal in log.signals.items() if len(signal.time) >= 3}
    if not log.signals:
        raise UnclearColumns(f"{path.name} holds no usable quantity; name its columns in 'columns'")
    _pressure_to_altitude(log)
    return log


def count_from_liftoff(log: FlightLog, liftoff: float | None = None) -> None:
    """Find the liftoff, unless its time on the clock of the log is given, and refer all readings to the pad."""
    log.liftoff = Liftoff(liftoff, 0.0, "as given") if liftoff is not None else find_liftoff(log.signals)
    _refer_to_pad(log)


def is_recording(path: Path) -> bool:
    """Whether a file comes from the Ember rocket or its ground station, whatever it is called. Everything else is a table."""
    with open(path, "rb") as f:
        return ember_records.recognises(f.read(16))


def _read_columns(path: Path, columns: dict[str, str], scales: dict[str, float]) -> FlightLog:
    table = read_table(path)
    notes: list[Note] = []
    if not columns:
        guess = guess_columns(table)
        columns, scales, notes = guess.columns, {**guess.scales, **scales}, guess.notes
    if "time" not in columns:
        raise UnclearColumns(f"which column of {path.name} is the time? Name it in 'columns'; there are {', '.join(map(repr, table.titles))}")

    def column(name: str) -> np.ndarray:
        title = columns[name]
        return table.column(title) * (scales[name] if name in scales else scale_from_title(name, title) or 1.0)

    names = [name for name in columns if name != "time" and not name.startswith(CLOCK)]
    values = {name: column(name) for name in names}
    if {"latitude", "longitude"} <= values.keys():
        lost = np.hypot(values["latitude"], values["longitude"]) < 0.01     # what receivers write while they do not know where they are
        for name in ("latitude", "longitude"):
            values[name] = np.where(lost, np.nan, values[name])
    signals = {name: _signal(column(CLOCK + name if CLOCK + name in columns else "time"), values[name], columns[name], name) for name in names}
    return FlightLog(path.name, signals, notes=notes)


def _signal(time: np.ndarray, value: np.ndarray, source: str, name: str) -> Signal:
    """Samples in order of time, without gaps and repetitions."""
    known = np.isfinite(time) & np.isfinite(value)
    time, first = np.unique(time[known], return_index=True)
    value = value[known][first]
    fresh = _fresh(value, at_any_time=QUANTITIES[name].group == RECEIVER)
    return Signal(time[fresh], value[fresh], source)


def _fresh(value: np.ndarray, *, at_any_time: bool) -> np.ndarray:
    """Which samples are new measurements.

    A log often runs faster than a sensor and repeats the last sample until there is a new one. The
    copies would shift the signal by half the period of the sensor and count one measurement many
    times. A sensor is polled at regular intervals, and so its value changes at multiples of one. One that
    only seems to rest because its steps are coarse changes at any time. What satellite receivers
    know changes with every fix, but these do not come regularly.
    """
    everything = np.ones(len(value), bool)
    changes = np.append(0, np.flatnonzero(np.diff(value)) + 1)
    intervals = np.diff(changes)
    if len(intervals) < 10:
        return everything
    period = int(np.bincount(intervals).argmax())
    late = intervals % period
    regular = period > 1 and np.mean(np.minimum(late, period - late) <= period // 8) > 0.9
    return np.isin(np.arange(len(value)), changes) if regular or at_any_time else everything


# --- referring to the pad -----------------------------------------------------------------


def standard_altitude(pressure: np.ndarray, pad: np.ndarray | float, altimeter: Altimeter) -> np.ndarray:
    """What an altimeter shows at a pressure (Pa) after it was zeroed at the pressure of the pad, m."""
    if altimeter == "pad":
        return _FIRMWARE_HEIGHT * (1.0 - (pressure / pad) ** _FIRMWARE_EXPONENT)
    return T_SL / _LAPSE * ((pad / P_SL) ** _EXPONENT - (pressure / P_SL) ** _EXPONENT)


def _pressure_to_altitude(log: FlightLog) -> None:
    """Pressure becomes the altitude that an altimeter would make of it. The first samples stand for the pad until it is known better."""
    pressure = log.signals.pop("pressure", None)
    if pressure is not None and "altitude" not in log.signals:
        log.altimeter = "pad"
        pad = float(np.median(pressure.value[:5]))
        log.signals["altitude"] = Signal(pressure.time, standard_altitude(pressure.value, pad, "pad"), pressure.source)


def _refer_to_pad(log: FlightLog) -> None:
    signals = log.signals
    rest = {name: _at_rest(signal, log.liftoff) for name, signal in signals.items()}
    if "latitude" in signals and "longitude" in signals:
        north, east = signals.pop("latitude"), signals.pop("longitude")
        pad = _first(rest["latitude"], north.value[0]), _first(rest["longitude"], east.value[0])
        per_degree = _metres_per_degree(pad[0])
        signals["position.north"] = replace(north, value=(north.value - pad[0]) * per_degree[0])
        signals["position.east"] = replace(east, value=(east.value - pad[1]) * per_degree[1])
    for name in ("altitude", "position.up"):
        if name in signals:
            zero = _first(rest[name], signals[name].value[0] if abs(signals[name].value[0]) > 100.0 else 0.0)
            signals[name] = replace(signals[name], value=signals[name].value - zero)
    for name in ("omega.x", "omega.y", "omega.z"):
        if name in signals:
            signals[name] = replace(signals[name], value=signals[name].value - _first(rest[name], 0.0))
    if "specific_force.z" in signals:
        signals["specific_force.z"] = replace(signals["specific_force.z"], value=signals["specific_force.z"].value + _missing_weight(log, rest["specific_force.z"]))


def _at_rest(signal: Signal, liftoff: Liftoff) -> float | None:
    """The usual reading before liftoff, None if there are too few samples that are certain to be from before."""
    sure = liftoff.time - max(0.05, 2.0 * liftoff.uncertainty)
    before = signal.value[(signal.time > sure - _REST) & (signal.time < sure)]
    return float(np.median(before)) if len(before) >= 3 else None


def _first(value: float | None, otherwise: float) -> float:
    return otherwise if value is None else value


def _missing_weight(log: FlightLog, rest: float | None) -> float:
    """What has to be added to an axial accelerometer for it to show 1 g at rest: nothing much, or 1 g if it leaves gravity out."""
    if rest is not None and min(abs(rest), abs(rest - G0)) < 2.0:
        return G0 - rest
    if rest is not None:
        log.notes.append(Note("rest", f"the accelerometer shows {rest:.1f} m/s^2 at rest, neither 0 nor 1 g; check its unit and direction"))
        return 0.0
    # No sample at rest. Then the change of speed that the altitude shows tells the two kinds apart.
    force, height = log.signals["specific_force.z"], _height(log.signals)
    if height is None:
        return 0.0
    start, end = log.liftoff.time + 1.0, min(apogee_time(log.signals), float(force.time[-1]))
    flying = force.between(start, end)
    if len(flying.time) < 5 or end - start < 1.0:
        return 0.0
    climb = [np.polyfit(near.time, near.value, 1)[0] for t in (start, end) if len((near := height.between(t - 0.5, t + 0.5)).time) >= 3]
    if len(climb) < 2:
        return 0.0
    gained = float(np.trapezoid(flying.value, flying.time)) - (climb[1] - climb[0])      # m/s, by gravity
    return G0 if gained < 0.5 * G0 * (end - start) else 0.0


def _metres_per_degree(latitude: float) -> tuple[float, float]:
    """Along a meridian and along a parallel, on the WGS84 ellipsoid."""
    phi = math.radians(latitude)
    w = 1.0 - _FLATTENING2 * math.sin(phi) ** 2
    return math.radians(_EQUATORIAL_RADIUS * (1.0 - _FLATTENING2) / w**1.5), math.radians(_EQUATORIAL_RADIUS / math.sqrt(w) * math.cos(phi))


# --- events -------------------------------------------------------------------------------


def _height(signals: Mapping[str, Signal]) -> Signal | None:
    return next((signals[name] for name in ("altitude", "position.up") if name in signals), None)


def apogee_time(signals: Mapping[str, Signal]) -> float:
    """When the highest point was recorded, or the end of the record if it holds no height."""
    height = _height(signals)
    if height is None:
        return max(float(s.time[-1]) for s in signals.values())
    return float(height.time[_top(height)])


def _top(height: Signal) -> int:
    """Index of the first maximum that nothing exceeds for the next second and a half.

    The highest value of a record is often something else: the charge that ejects the parachute
    blows into the sensor, and a rocket that falls fast makes its own pressure.
    """
    t, h = height.time, height.value
    records = np.flatnonzero(np.diff(np.maximum.accumulate(np.append(-math.inf, h))) > 0)
    records = records[h[records] - np.median(h[:5]) > max(5.0, 10.0 * noise_level(height))]     # not among the noise on the pad
    if not len(records):
        return int(np.argmax(h))
    pause = np.append(np.diff(t[records]), math.inf)
    patience = np.maximum(1.5, 2.5 * np.gradient(t)[records]) if len(t) > 1 else 1.5
    return int(records[np.argmax(pause > patience)])


def climb_left(signals: Mapping[str, Signal]) -> float:
    """How much higher the rocket coasts after the end of the record, m. Infinite if the record holds no height.

    A record that ends on the way up has a highest point as well, but there the rocket has not come to rest as it does at the apogee.
    """
    height = _height(signals)
    if height is None:
        return math.inf
    begin = min(int(np.searchsorted(height.time, height.time[-1] - 1.0)), len(height.time) - 3)      # of the last second
    t, h = height.time[begin:] - height.time[-1], height.value[begin:]
    speed, _ = np.polyfit(t, h + 0.5 * G0 * t**2, 1)        # upward, at the end
    return max(speed, 0.0) ** 2 / (2.0 * G0)


def opening_time(signals: Mapping[str, Signal]) -> float:
    """When something began to pull at the coasting rocket shortly before its highest point, infinite if nothing did.

    A rocket that coasts feels only its drag, which fades as it slows down. What makes it feel more all of a sudden is the charge that throws
    the parachute out, or the canopy. That may come early, because a delay burns as it likes, or because the barometer trails behind
    and shows the top too late. The burnout of a small motor may also come so shortly before the top. There the force passes through
    zero on its way from thrust to drag, too fast for a rocket that was coasting.
    """
    force, top = _force(signals), apogee_time(signals)
    if force is None:
        return math.inf
    falling = -G0 if force is signals.get("acceleration.up") else 0.0       # what it shows of a rocket that feels nothing
    felt = lambda t: np.abs(np.interp(t, force.time, force.value) - falling)  # noqa: E731
    late = force.between(top - _LAST_OF_THE_CLIMB, top).time
    before = np.max([felt(late - ago) for ago in np.linspace(_SUDDEN, _SUDDEN + _CALM, 6)], axis=0)
    pulled = late[(before < _COASTING) & (felt(late) - felt(late - _SUDDEN) > _PULL + 5.0 * noise_level(force))]
    return float(pulled[0]) - _SUDDEN if len(pulled) else math.inf


def _force(signals: Mapping[str, Signal]) -> Signal | None:
    return next((signals[name] for name in ("specific_force.z", "load_factor", "acceleration.up") if name in signals), None)


def find_liftoff(signals: Mapping[str, Signal]) -> Liftoff:
    """When the rocket left, from the accelerometer if there is one, else from the altitude.

    Raises:
        NoLaunch: neither shows one.
    """
    height = _height(signals)
    climb = _from_height(height) if height is not None else None
    thrust = _force(signals)
    if thrust is not None and (push := _from_acceleration(thrust, climb)) is not None:
        return push
    if climb is None:
        raise NoLaunch("no launch found: the log shows neither a climb nor a push. Set the time of liftoff ('time_offset') by hand, or check the columns and units")
    return climb


def _from_height(height: Signal) -> Liftoff | None:
    """Under constant thrust the square root of the height grows linearly with time, so its start can be extrapolated.

    The first metres are hidden in noise and the sensor and its filters trail behind, hence two tenths
    of a second of doubt at best.
    """
    t, h = height.time, height.value
    top = _top(height)
    ground = float(np.median(h[:5]))
    climb = float(h[top]) - ground
    if climb < max(5.0, 10.0 * noise_level(height)):
        return None
    low = max(0.01 * climb, 1.0, 4.0 * noise_level(height))
    begin = int(np.flatnonzero(h[:top + 1] < ground + low)[-1]) + 1 if (h[:top + 1] < ground + low).any() else 0
    early = slice(begin, max(begin + 3, begin + int(np.searchsorted(h[begin:top + 1], ground + 0.1 * climb))))
    root = np.sqrt(np.maximum(h[early] - ground, 0.0))
    if len(root) < 2 or np.ptp(t[early]) == 0.0:
        return Liftoff(float(t[begin]), 0.5, "first sample in the air")
    slope, offset = np.polyfit(t[early], root, 1)
    latest = float(t[early][0])
    start = min(latest, -offset / slope) if slope > 0.0 else latest
    step = float(np.median(np.diff(t[max(0, begin - 5):begin + 5])))
    return Liftoff(start, max(0.2, 0.5 * step, 0.2 * (latest - start)), "extrapolated from the first metres of altitude")


def _from_acceleration(force: Signal, climb: Liftoff | None) -> Liftoff | None:
    """The first lasting push, not long before the altitude starts to grow."""
    t, a = force.time, force.value
    if climb is not None:       # handling the rocket on the ground makes peaks, too
        near = (t > climb.time - 3.0) & (t < climb.time + 1.5)
        t, a = t[near], a[near]
    rest = float(np.median(a[:5])) if len(a) > 10 else math.inf
    if min(abs(rest), abs(rest - G0)) > 3.0:
        return None         # the push was under way when the record began
    above = a > rest + _PUSH
    window = max(2, int(np.searchsorted(t, t[0] + 0.1)))        # it has to last a tenth of a second
    lasting = np.flatnonzero(np.convolve(above, np.ones(window), "valid") >= 0.9 * window)
    if not len(lasting):
        return None
    risen = int(lasting[0])
    quiet = np.flatnonzero(a[:risen + 1] < rest + max(1.0, 4.0 * noise_level(force)))
    start = int(quiet[-1]) if len(quiet) else 0
    step = float(t[start + 1] - t[start])
    return Liftoff(float(t[start] + 0.5 * step), max(0.03, step), "first push of the accelerometer")


# --- numbers about a signal ---------------------------------------------------------------


def noise_level(signal: Signal) -> float:
    """Standard deviation of the part of a signal that changes from sample to sample.

    Third differences remove any smooth motion, and their median ignores the few samples at which
    something happens. Noise that a filter on board has smoothed out does not show here.
    """
    if len(signal.value) < 10:
        return 0.0
    rough = np.diff(signal.value, 3) / math.sqrt(20.0)      # 1, -3, 3, -1: twenty times the variance of one sample
    return float(1.4826 * np.median(np.abs(rough)))


def thin(signal: Signal, rate: float) -> Signal:
    """Averages over equal intervals, at most ``rate`` per second. Blocks without a sample are left out."""
    if signal.rate <= 1.5 * rate:
        return signal
    block = np.floor((signal.time - signal.time[0]) * rate).astype(int)
    starts = np.flatnonzero(np.append(True, np.diff(block) > 0))
    count = np.diff(np.append(starts, len(block)))
    return Signal(np.add.reduceat(signal.time, starts) / count, np.add.reduceat(signal.value, starts) / count, signal.source)
