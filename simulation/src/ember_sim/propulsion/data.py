"""The one description of a motor that every loader produces and the motor bank consumes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

from ..core.constants import G0, P_SL
from ..spec.vehicle import ThrustCurve
from .naming import common_name, impulse_class, manufacturer_name
from .nozzle import ideal_exit_area

#: Specific impulse, s, below which a motor is taken to be a black-powder end burner. In the
#: ThrustCurve.org data shipped with OpenRocket, motors labelled black powder reach 86 s and
#: the weakest composites (Quest C12, D16) start at 96 s; nearly all others exceed 115 s.
BLACK_POWDER_ISP = 90.0

#: Fraction of peak thrust from which the jet is taken to fill the nozzle exit. The separation
#: model in ``nozzle.Nozzle`` fills 0.4, 0.7 and 0.9 of it at 0.1, 0.2 and 0.3 of peak thrust.
_FULL_FLOW = 0.3
#: Duration, s, given to a curve's jump to or from non-zero thrust at its ends.
_STEP_TIME = 1e-3
#: Largest duration, s, given to a jump between two samples at the same instant.
_JUMP_TIME = 1e-4
#: Mass properties are sampled at least this many times over the burn.
_SAMPLES = 100


@dataclass(frozen=True, eq=False, repr=False)
class MotorData:
    """A motor sampled in time. SI units; positions are along its axis from the nozzle end.

    Between samples thrust varies linearly and ``prop_mass`` is the smooth curve whose slope
    is ``-mass_flow``. Thrust is zero at the first and last sample.
    """

    designation: str
    manufacturer: str
    time: np.ndarray            # (N,) s from ignition, strictly increasing from 0
    thrust: np.ndarray          # (N,) N at sea-level pressure
    mass_flow: np.ndarray       # (N,) kg/s of exhaust
    prop_mass: np.ndarray       # (N,) kg still in the motor
    prop_cg: np.ndarray         # (N,) m
    prop_inertia: np.ndarray    # (N, 2) kg m^2 about the propellant CG: transverse, axial
    case_mass: float            # kg, everything that is not exhausted
    case_cg: float              # m
    case_inertia: np.ndarray    # (2,) kg m^2 about the case CG: transverse, axial
    diameter: float             # m, case outer diameter
    length: float               # m
    exit_diameter: float        # m, nozzle exit; estimated where the source does not give it
    chamber_pressure: np.ndarray | None = None  # (N,) Pa, only for simulated motors
    delays: str = ""            # ejection delays as the file lists them
    source: str = ""            # where the data came from
    comment: str = ""           # notes found in the file

    def __post_init__(self) -> None:
        n = len(self.time)
        for name, shape in (("time", (n,)), ("thrust", (n,)), ("mass_flow", (n,)), ("prop_mass", (n,)), ("prop_cg", (n,)),
                            ("prop_inertia", (n, 2)), ("case_inertia", (2,))):
            value = np.asarray(getattr(self, name), float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{self.name}: {name} must be finite with shape {shape}, got {value.shape}")
            object.__setattr__(self, name, value)
        if n < 2 or self.time[0] != 0 or np.any(np.diff(self.time) <= 0):
            raise ValueError(f"{self.name}: times must start at 0 and increase strictly")
        if self.thrust.min() < 0 or self.thrust[0] != 0 or self.thrust[-1] != 0 or self.thrust.max() == 0:
            raise ValueError(f"{self.name}: thrust must be positive during the burn and zero at both ends")
        if self.prop_mass.min() < 0 or np.any(np.diff(self.prop_mass) > 0):
            raise ValueError(f"{self.name}: propellant mass must never increase or become negative")

    def __repr__(self) -> str:
        return f"<MotorData {self.name}: {self.impulse_class}, {self.total_impulse:.1f} N s in {self.burn_time:.2f} s>"

    @property
    def name(self) -> str:
        return f"{self.manufacturer} {self.designation}".strip()

    @property
    def common_name(self) -> str:
        """Impulse class and average thrust as fliers say it: 'M1670' for '6251M1670-BS-P'."""
        return common_name(self.designation)

    @property
    def burn_time(self) -> float:
        """Time at which thrust ends for good, s (longer than the certified time, which stops at 5% of peak)."""
        return float(self.time[-1])

    @property
    def total_impulse(self) -> float:
        """N s at sea level."""
        return float(trapezoid(self.thrust, self.time))

    @property
    def average_thrust(self) -> float:
        """N, over the certified burn time: the number in a motor's name."""
        return average_thrust(self.time, self.thrust)

    @property
    def max_thrust(self) -> float:
        return float(self.thrust.max())

    @property
    def impulse_class(self) -> str:
        return impulse_class(self.total_impulse)

    @property
    def propellant_mass(self) -> float:
        return float(self.prop_mass[0])

    @property
    def total_mass(self) -> float:
        """Loaded mass, kg."""
        return self.case_mass + self.propellant_mass

    @property
    def specific_impulse(self) -> float:
        """Seconds, at sea level."""
        return self.total_impulse / (self.propellant_mass * G0)


def average_thrust(time: np.ndarray, thrust: np.ndarray) -> float:
    """Mean thrust while it exceeds 5 percent of its peak, the definition of NFPA 1125."""
    limit = 0.05 * thrust.max()
    above = np.flatnonzero(thrust > limit)
    first, last = above[0], above[-1]
    start = np.interp(limit, thrust[first - 1 : first + 1], time[first - 1 : first + 1])
    stop = np.interp(-limit, -thrust[last : last + 2], time[last : last + 2])
    t = np.concatenate([[start], time[first : last + 1], [stop]])
    return float(trapezoid(np.interp(t, time, thrust), t) / (stop - start))


def nozzle_fill(thrust: np.ndarray) -> np.ndarray:
    """0 to 1: how fully the exhaust fills the nozzle exit. Ramps with thrust, so it never steps."""
    return np.minimum(thrust / (_FULL_FLOW * thrust.max()), 1.0)


@dataclass(frozen=True)
class GrainEnvelope:
    """The cylinder that propellant fills, for its CG and inertia as it burns away.

    ``core`` burns from the port outward at constant length, so its CG stays put. ``end``
    burns forward from the nozzle, so the grain shortens and its CG moves toward the nose.
    """

    burn: Literal["core", "end"]
    diameter: float             # m
    port_diameter: float        # m, at ignition
    length: float               # m, at ignition
    centre: float               # m from the motor's aft end, at ignition

    def __post_init__(self) -> None:
        if self.port_diameter >= self.diameter:
            raise ValueError("the grain's core diameter must be smaller than its outer diameter")

    def mass_properties(self, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """CG (N,) and inertia (N, 2) for the remaining ``mass`` (N,), full at the first sample."""
        fraction = mass / mass[0]
        outer2, port2 = (0.5 * self.diameter) ** 2, (0.5 * self.port_diameter) ** 2
        if self.burn == "end":
            length, inner2 = self.length * fraction, port2
            cg = self.centre + 0.5 * (self.length - length)
        else:
            length, inner2 = self.length, outer2 - (outer2 - port2) * fraction
            cg = np.full_like(mass, self.centre)
        axial = 0.5 * mass * (outer2 + inner2)
        return cg, np.stack([0.5 * axial + mass * length**2 / 12.0, axial], axis=1)


def tube_inertia(mass: float, length: float, outer_diameter: float, inner_diameter: float) -> np.ndarray:
    """(transverse, axial) inertia of a hollow cylinder about its centre, kg m^2."""
    axial = 0.125 * mass * (outer_diameter**2 + inner_diameter**2)
    return np.array([0.5 * axial + mass * length**2 / 12.0, axial])


def estimate_envelope(propellant_mass: float, total_impulse: float, diameter: float, length: float) -> GrainEnvelope:
    """Plausible grain for a motor file, which gives only the case size and propellant mass.

    Low specific impulse marks a black-powder end burner. The grain takes 0.85 of the case
    diameter, like the default of ``ThrustCurve``, and the length that its mass then requires,
    centred in the case. Composite grains get a port of 0.4 of their diameter; the flight-tested
    motors in RocketPy's examples have 0.33 to 0.45. The densities (1750 kg/m^3 composite, 1700
    pressed black powder) are typical values from memory, not data of the motor in question.
    """
    burn = "end" if total_impulse < BLACK_POWDER_ISP * G0 * propellant_mass else "core"
    grain = 0.85 * diameter
    port, density = (0.0, 1700.0) if burn == "end" else (0.4 * grain, 1750.0)
    needed = propellant_mass / (density * 0.25 * math.pi * (grain**2 - port**2))
    return GrainEnvelope(burn, grain, port, min(needed, length), 0.5 * length)


def estimate_exit_diameter(thrust: float, burn: str, diameter: float) -> float:
    """Nozzle exit diameter, m, when nobody measured it.

    Sized for ideal expansion of the average ``thrust`` at sea level, but no wider than 0.6 of
    the case. The assumed chamber pressures (3.5 MPa composite, 1 MPa black powder) and
    ``gamma = 1.2`` are typical values from memory. Both limits agree within 5 percent for the
    Cesaroni M1670 and L1395 and the AeroTech K828; an Estes F15 comes out at 6 mm where 0.6 of
    its case would be 17 mm.
    """
    chamber_pressure = 1.0e6 if burn == "end" else 3.5e6
    ideal = math.sqrt(4.0 / math.pi * ideal_exit_area(thrust, chamber_pressure, P_SL, 1.2))
    return min(ideal, 0.6 * diameter)


def clean_curve(time, thrust) -> tuple[np.ndarray, np.ndarray]:
    """Turn a measured curve into one that starts at (0, 0), ends at zero and never steps.

    Accepts what real files contain: a missing origin, two values at one instant, samples out
    of order, and curves that begin or stop at non-zero thrust.
    """
    t, f = np.asarray(time, float), np.asarray(thrust, float)
    if t.shape != f.shape or t.ndim != 1 or len(t) < 2:
        raise ValueError("a thrust curve needs at least two (time, thrust) points")
    if not (np.isfinite(t).all() and np.isfinite(f).all()):
        raise ValueError("thrust-curve values must be finite")
    if t.min() < 0:
        raise ValueError("thrust-curve times must not be negative; shift the curve so that ignition is at 0")
    if f.min() < 0:
        raise ValueError("thrust must not be negative; zero the load cell and clip the noise around it")
    if f.max() == 0 or t.max() == 0:
        raise ValueError("the thrust curve has no impulse")
    order = np.argsort(t, kind="stable")
    t, f = t[order], f[order]
    repeated = np.concatenate([[False], (np.diff(t) == 0) & (np.diff(f) == 0)])
    t, f = t[~repeated], f[~repeated]
    if f[-1] > 0:
        t, f = np.append(t, t[-1] + _STEP_TIME), np.append(f, 0.0)
    if f[0] > 0 and t[0] == 0:
        t[0] = min(_STEP_TIME, 0.5 * t[t > 0][0])
    if t[0] > 0:
        t, f = np.append(0.0, t), np.append(0.0, f)
    for i in np.flatnonzero(np.diff(t) <= 0) + 1:
        later = t[t > t[i - 1]]
        t[i] = min(t[i - 1] + _JUMP_TIME, 0.5 * (t[i - 1] + later[0])) if len(later) else t[i - 1] + _JUMP_TIME
    last = np.flatnonzero(f)[-1] + 1  # later samples carry no thrust
    return t[: last + 1], f[: last + 1]


def subdivide(time: np.ndarray, pieces: int = _SAMPLES) -> np.ndarray:
    """Keep every sample and split long intervals so none exceeds ``1 / pieces`` of the burn."""
    step = (time[-1] - time[0]) / pieces
    counts = np.maximum(np.ceil(np.diff(time) / step - 1e-9), 1).astype(int)
    parts = [np.linspace(a, b, n, endpoint=False) for a, b, n in zip(time[:-1], time[1:], counts)]
    return np.concatenate([*parts, time[-1:]])


def consume(time: np.ndarray, flow: np.ndarray, mass: float) -> tuple[np.ndarray, np.ndarray]:
    """Scale ``flow`` so that it uses up ``mass`` exactly. Returns it and what is left, kg."""
    used = cumulative_trapezoid(flow, time, initial=0.0)
    return flow * (mass / used[-1]), mass * (1.0 - used / used[-1])


def motor_from_curve(designation: str, manufacturer: str, time, thrust, *, propellant_mass: float, total_mass: float,
                     diameter: float, length: float, envelope: GrainEnvelope | None = None, exit_diameter: float | None = None,
                     case_cg: float | None = None, case_inertia: tuple[float, float] | None = None, **about) -> MotorData:
    """Motor from a thrust curve measured at sea level.

    Exhaust speed is taken as constant, so mass flow follows the *vacuum* thrust: sea-level
    thrust plus the ambient pressure force on the exit area while the nozzle flows full.

    Args:
        time, thrust: raw samples, cleaned here (:func:`clean_curve`).
        envelope, exit_diameter: estimated from the other arguments when None.
        case_cg, case_inertia: of the empty motor; a uniform tube when None.
        about: descriptive fields of :class:`MotorData` (``delays``, ``source``, ``comment``).
    """
    if not 0 < propellant_mass <= total_mass:
        raise ValueError(f"propellant mass {propellant_mass:g} kg must be positive and at most the loaded mass {total_mass:g} kg")
    if diameter <= 0 or length <= 0:
        raise ValueError("motor diameter and length must be positive")
    knots, values = clean_curve(time, thrust)
    t = subdivide(knots)
    f = np.interp(t, knots, values)
    envelope = envelope or estimate_envelope(propellant_mass, trapezoid(f, t), diameter, length)
    exit_diameter = exit_diameter or estimate_exit_diameter(average_thrust(t, f), envelope.burn, diameter)
    vacuum_thrust = f + P_SL * 0.25 * math.pi * exit_diameter**2 * nozzle_fill(f)
    flow, mass = consume(t, vacuum_thrust, propellant_mass)
    cg, inertia = envelope.mass_properties(mass)
    case_mass = total_mass - propellant_mass
    return MotorData(
        designation=designation, manufacturer=manufacturer_name(manufacturer), time=t, thrust=f, mass_flow=flow, prop_mass=mass,
        prop_cg=cg, prop_inertia=inertia, case_mass=case_mass, case_cg=0.5 * length if case_cg is None else case_cg,
        case_inertia=tube_inertia(case_mass, length, diameter, envelope.diameter) if case_inertia is None else np.array(case_inertia, float),
        diameter=diameter, length=length, exit_diameter=exit_diameter, **about,
    )


def curve_of(motor: MotorData) -> ThrustCurve:
    """The motor as a thrust curve for a vehicle file, from which :func:`motor_from_spec` makes the same motor again.

    A grain is told by its moments of inertia. Of one that is no cylinder comes the cylinder with the same ones at ignition and
    when half of it has burnt.
    """
    time, thrust = _corners(motor.time, motor.thrust)
    half = int(np.argmin(np.abs(motor.prop_mass - 0.5 * motor.prop_mass[0])))
    left = motor.prop_mass[half] / motor.prop_mass[0]
    first, later = 2.0 * motor.prop_inertia[[0, half], 1] / motor.prop_mass[[0, half]]      # sum of the squares of both radii
    burns_forward = motor.prop_cg[half] > motor.prop_cg[0] + 1e-6
    ring = first if burns_forward else (later - first) / (1.0 - left)                       # their difference at ignition
    outer, port = (2.0 * math.sqrt(max(0.5 * (first + sign * ring), 0.0)) for sign in (1.0, -1.0))
    length = math.sqrt(12.0 * (motor.prop_inertia[0, 0] - 0.5 * motor.prop_inertia[0, 1]) / motor.prop_mass[0])
    centre = float(motor.prop_cg[0])
    digits = lambda value: float(f"{value:.9g}")  # noqa: E731  nanometres
    return ThrustCurve(
        name=motor.designation, manufacturer=motor.manufacturer, time=time.tolist(), thrust=thrust.tolist(), propellant_mass=motor.propellant_mass,
        total_mass=motor.total_mass, diameter=motor.diameter, length=motor.length, burn="end" if burns_forward else "core",
        propellant_diameter=digits(min(outer, motor.diameter)), core_diameter=digits(port),
        propellant_length=digits(min(length, 2.0 * centre, 2.0 * (motor.length - centre))), propellant_offset=digits(centre),
        exit_diameter=digits(motor.exit_diameter), case_cg=digits(motor.case_cg), case_inertia=tuple(motor.case_inertia.tolist()),
    )


def _corners(time: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """So many of the samples that straight lines between them pass all others within 1e-5 of the largest value (Douglas and Peucker, 1973).

    Next to its neighbours alone a sample tells nothing: a curve that was recorded finely enough is straight everywhere.
    """
    kept, spans = {0, len(time) - 1}, [(0, len(time) - 1)]
    while spans:
        first, last = spans.pop()
        between = slice(first, last + 1)
        off = np.abs(np.interp(time[between], time[[first, last]], value[[first, last]]) - value[between])
        farthest = first + int(off.argmax())
        if off.max() > 1e-5 * np.abs(value).max():
            kept.add(farthest)
            spans += [(first, farthest), (farthest, last)]
    chosen = sorted(kept)
    return time[chosen], value[chosen]


def motor_from_spec(spec: ThrustCurve, exit_diameter: float | None = None, **about) -> MotorData:
    """Motor from a ``ThrustCurve`` specification, with the defaults its fields document."""
    grain_length = spec.propellant_length or spec.length
    grain_diameter = spec.propellant_diameter or 0.85 * spec.diameter
    centre = spec.propellant_offset if spec.propellant_offset is not None else 0.5 * spec.length
    if grain_diameter > spec.diameter:
        raise ValueError(f"motor {spec.name!r}: propellant_diameter is larger than the case diameter")
    if centre - 0.5 * grain_length < -1e-9 or centre + 0.5 * grain_length > spec.length + 1e-9:
        raise ValueError(f"motor {spec.name!r}: the grain sticks out of the case; check propellant_length and propellant_offset")
    return motor_from_curve(
        spec.name, spec.manufacturer, spec.time, spec.thrust, propellant_mass=spec.propellant_mass, total_mass=spec.total_mass,
        diameter=spec.diameter, length=spec.length, exit_diameter=exit_diameter or spec.exit_diameter,
        case_cg=spec.case_cg, case_inertia=spec.case_inertia,
        envelope=GrainEnvelope(spec.burn, grain_diameter, spec.core_diameter, grain_length, centre),
        **{"source": "thrust curve in the vehicle file", **about},
    )
