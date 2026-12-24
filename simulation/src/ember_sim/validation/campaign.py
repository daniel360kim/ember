"""How close do Ember, OpenRocket and RocketPy come to rockets that really flew?

    export EMBER_OPENROCKET_JAR=/path/to/OpenRocket.jar
    python -m ember_sim.validation.campaign                 # everything; renews docs/validation.md
    python -m ember_sim.validation.campaign astra lince     # these flights only, printed

Every case of ``dataset`` is flown in four ways and compared with its record:

==============  ==========================================  ==============
way             drag and lift                               all the rest
==============  ==========================================  ==============
``ember``       Ember's prediction from the shape           Ember
``openrocket``  OpenRocket's prediction from the same one   OpenRocket
``ember_team``  the drag curve of the team, Ember's lift    Ember
``rocketpy``    the drag curve of the team, RocketPy's lift RocketPy
==============  ==========================================  ==============

They get the same masses, thrust curve, rail, wind and, as far as OpenRocket can take it, air. More
flights take the differences apart: "borrowed" ones, in which Ember has OpenRocket's drag coefficients,
"bare" ones, without what the nozzle exit adds to thrust in thin air and saves in base drag, and some
with smoother and rougher surfaces than assumed (``SURFACES``).

Where a rocket carried an accelerometer, integrating it back from the apogee gives speed, height
and drag in flight without any model of the motor (:func:`from_accelerometer`). ``TUNNEL`` holds
shapes that were measured in wind tunnels and free flight, for all three aerodynamic models, and ``STEEP``
the force at right angles to some of them when the air comes in at 5 to 26 degrees.

Nothing in Ember is adjusted to these flights. docs/validation.md has the results and says which
measures were fixed beforehand.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable, ClassVar, Iterable, Iterator, Literal, Sequence

import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid

from ..aero import AeroDatabase, AeroPoint, build_aero, drag_breakdown, static_coefficients
from ..control.base import Controller
from ..core.constants import G0, R_AIR, T_SL
from ..core.params import EpisodeParams
from ..dynamics.compiled import CompiledPlant
from ..environment import build_environment, profile_table
from ..geometry.build import build_geometry
from ..io.ork_write import save_ork
from ..propulsion import MotorData, resolve_motor
from ..sim.assemble import build_loop
from ..sim.flight import FlightSimulator
from ..sim.result import Flight
from ..sim.vehicle import compile_vehicle
from ..spec.control import EstimatorSpec, GuidanceSpec
from ..spec.simulation import PhysicsOptions, SimulationSpec
from ..spec.vehicle import AeroOptions, VehicleSpec
from . import rocketpy_oracle
from .dataset import BrakeSchedule, FlightCase, load_case, load_dataset
from .openrocket import OpenRocket, OpenRocketError, OpenRocketNotFound, find_openrocket

DOCS = Path(__file__).resolve().parents[3] / "docs"

WAYS = {"ember": "Ember", "openrocket": "OpenRocket", "ember_team": "Ember, team's drag", "rocketpy": "RocketPy, team's drag"}
RIVALS = (("ember", "openrocket"), ("ember_team", "rocketpy"))

Group = Literal["clean", "doubtful", "tuned"]


def group(case: FlightCase) -> Group:
    """Conclusions rest on the clean flights.

    "Tuned" ones have inputs that were measured in the flight or adjusted after it. For "doubtful"
    ones neither the instrument that gave the apogee nor the weather is known.
    """
    if case.about.tuned:
        return "tuned"
    return "clean" if case.measured.altimeter == "barometric" else "doubtful"


# --- a climb, recorded or simulated ---------------------------------------------------------------


@dataclass(frozen=True)
class Climb:
    """The way up. Time counts from the first motion, height from where the rocket stood."""

    time: np.ndarray                            # (N,) s
    height: np.ndarray                          # (N,) m
    top: tuple[float, float]                    # s and m, apogee
    acceleration: np.ndarray | None = None      # (N,) m/s^2, vertical; gaps are NaN
    drift: tuple[float, float] | None = None    # m, the apogee is so far east and north of the pad


_MOVED = 0.01               # m of height that count as the first motion


def simulated(time: np.ndarray, position: np.ndarray, acceleration: np.ndarray) -> Climb:
    """From a simulator, whose clock starts at the ignition. ``position`` (N, 3) is east, north, up."""
    height = position[:, 2] - position[0, 2]
    top, off = int(np.argmax(height)), int(np.argmax(height > _MOVED))
    start = float(np.interp(_MOVED, height[off - 1:off + 1], time[off - 1:off + 1]))
    up = slice(off, top + 1)
    east, north = position[top, :2].tolist()
    return Climb(time[up] - start, height[up], (float(time[top]) - start, float(height[top])), acceleration[up], (east, north))


def climb_of(flight: Flight) -> Climb:
    """Of a flight in Ember's format, in which RocketPy's come too."""
    return simulated(flight.time, flight.data["position"], flight.data["acceleration"][:, 2])


def recorded(case: FlightCase) -> Climb | None:
    """By the altimeter, whose heights are right only while the rocket is slow; None if there is no more than an apogee."""
    r, m = case.record, case.measured
    if r is None:
        return None
    up = (r.time >= 0.0) & (r.time <= m.apogee_time) & np.isfinite(r.altitude)
    return Climb(r.time[up], r.altitude[up], (m.apogee_time, case.apogee), None if r.acceleration is None else r.acceleration[up], m.drift)


# --- what the accelerometer felt ------------------------------------------------------------------


@dataclass(frozen=True)
class Felt:
    """A climb worked out from an accelerometer. It ends at the apogee, where the speed is known to be zero."""

    time: np.ndarray        # (N,) s since liftoff
    push: np.ndarray        # (N,) m/s^2, specific force along the rocket: minus drag over mass once the motor is out
    upright: np.ndarray     # (N,) cosine of the tilt
    speed: np.ndarray       # (N,) m/s, vertical
    height: np.ndarray      # (N,) m

    @property
    def closes(self) -> bool:
        """Whether it finds the rocket at rest on its pad at liftoff, within 10 m/s."""
        return bool(abs(self.speed[0]) < 10.0)


def from_accelerometer(case: FlightCase, flight: Flight) -> Felt | None:
    """Integrate the accelerometer back from the apogee. None if it was not logged until then.

    Neither the thrust nor the vents of the altimeter matter for this. ``flight``, any simulation of
    the case, only tells how far the rocket leans, which changes the speed by some 2 percent.
    """
    r, top = case.record, case.measured.apogee_time
    if r is None or r.acceleration is None:
        return None
    known = (r.time >= 0.0) & (r.time <= top) & np.isfinite(r.acceleration)
    t = r.time[known]
    if t[-1] < top - 1.0:
        return None
    upright = np.cos(np.interp(t + flight.event("liftoff").time, flight.time, flight.data["tilt"]))
    push = r.acceleration[known] + G0
    speed = -_until_end(t, push * upright - G0)
    return Felt(t, push, upright, speed, case.apogee - _until_end(t, speed))


def _until_end(time: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Integral of ``rate`` from every instant to the last one."""
    gained = cumulative_trapezoid(rate, time, initial=0.0)
    return gained[-1] - gained


_TAIL_OFF = 1.5             # s after the end of the thrust curve; some motors burn longer than it says
_SLOW = 0.3                 # Mach number below which drag is too small for the accelerometer


Coast = tuple[np.ndarray, np.ndarray, np.ndarray]   # Mach number, drag coefficient and dynamic pressure (Pa), each (N,)


def coasting(case: FlightCase, felt: Felt) -> Coast:
    """What drag the rocket had from burnout until it was slow.

    Drag is mass times specific force. The mass is better known than anything about the motor.
    """
    mount, built = case.vehicle.stages[0].motors[0], build_geometry(case.vehicle.stages)
    motor = resolve_motor(mount.motor)
    air = profile_table(build_environment(case.environment), np.linspace(0.0, 1.2 * case.apogee, 300))
    density, sound = (np.interp(felt.height, air["height"], air[k]) for k in ("density", "sound_speed"))
    speed = felt.speed / np.maximum(felt.upright, 0.1)
    pressure = np.maximum(0.5 * density * speed**2, 1.0)
    cd = -felt.push * (built.airframe.mass + motor.case_mass) / (pressure * built.geometry.ref_area)
    begin = int(np.searchsorted(felt.time, motor.burn_time + _TAIL_OFF))
    coast = slice(begin, begin + int(np.argmax(speed[begin:] < _SLOW * sound[begin:])))
    return (speed / sound)[coast], cd[coast], pressure[coast]


def drag_factor(coast: Coast, cd: np.ndarray) -> float:
    """Drag felt in the coast over the drag that the coefficients ``cd`` at ``POLAR`` give at the same speeds."""
    mach, felt, pressure = coast
    return float((felt * pressure).sum() / (np.interp(mach, POLAR, cd) * pressure).sum())


def drag_rise(coast: Coast, cd: np.ndarray) -> float:
    """The ``drag_factor`` of the fast half of the coast over that of the slow half: above 1 if drag rises more with speed than ``cd``."""
    fast = coast[0] > 0.5 * (coast[0].min() + coast[0].max())
    return drag_factor(tuple(c[fast] for c in coast), cd) / drag_factor(tuple(c[~fast] for c in coast), cd)


# --- measures -------------------------------------------------------------------------------------

#: What is compared, and the unit of the difference. Percentages are of the recorded value.
MEASURES = {
    "apogee": "%",          # height gained
    "apogee_time": "s",
    "height": "%",          # root mean square difference from liftoff to the recorded apogee, of that apogee
    "speed": "%",           # largest vertical speed, by the accelerometer
    "acceleration": "%",    # largest mean vertical acceleration over half a second
    "drift": "m",           # horizontal distance between the two apogees
}


def differences(case: FlightCase, flown: Climb, felt: Felt | None = None) -> dict[str, float]:
    """A simulated climb minus the recorded one in every measure, NaN where nothing was recorded.

    Heights during the climb are those of the accelerometer if it closes at liftoff, else of the
    altimeter.
    """
    out = dict.fromkeys(MEASURES, math.nan)
    out["apogee"] = _percent(flown.top[1], case.apogee)
    seen = recorded(case)
    if seen is None:
        return out
    out["apogee_time"] = flown.top[0] - seen.top[0]
    time, height = seen.time, seen.height
    if felt is not None and felt.closes:
        time, height = felt.time, felt.height
        out["speed"] = _percent(top_speed(flown), float(felt.speed.max()))
    # A rocket at its apogee hardly moves, so a simulated one waits there for the recorded one.
    ours = np.interp(time, np.append(0.0, flown.time), np.append(0.0, flown.height))
    out["height"] = 100.0 * float(np.sqrt(np.mean((ours - height) ** 2))) / case.apogee
    if seen.acceleration is not None:
        out["acceleration"] = _percent(hardest_push(flown), hardest_push(seen))
    if seen.drift is not None and flown.drift is not None:
        out["drift"] = math.dist(flown.drift, seen.drift)
    return out


def _percent(value: Any, reference: Any) -> Any:
    """Of numbers or arrays."""
    return 100.0 * (value / reference - 1.0)


def top_speed(climb: Climb) -> float:
    """m/s, vertical, over a tenth of a second."""
    return _steepest(climb.time, climb.height, 0.1)


def hardest_push(climb: Climb) -> float:
    """Largest mean vertical acceleration over half a second, m/s^2."""
    known = np.isfinite(climb.acceleration)
    return _steepest(climb.time[known], cumulative_trapezoid(climb.acceleration[known], climb.time[known], initial=0.0), 0.5)


def _steepest(time: np.ndarray, value: np.ndarray, span: float) -> float:
    start = np.arange(time[0], time[-1] - span, 0.05)
    return float(np.max(np.interp(start + span, time, value) - np.interp(start, time, value)) / span)


# --- Ember and RocketPy ---------------------------------------------------------------------------


class _Brakes(Controller):
    """Opens the airbrakes as they were open in the flight."""

    def __init__(self, schedule: BrakeSchedule):
        super().__init__()
        self.register_buffer("time", torch.tensor(schedule.time, dtype=torch.float64))
        self.register_buffer("deployment", torch.tensor(schedule.deployment, dtype=torch.float64))

    def forward(self, nav, ref, memory):
        after = torch.searchsorted(self.time, nav.time.contiguous()).clamp(1, len(self.time) - 1)
        t0, t1, d0, d1 = self.time[after - 1], self.time[after], self.deployment[after - 1], self.deployment[after]
        share = ((nav.time - t0) / (t1 - t0)).clamp(0.0, 1.0)
        return torch.cat([torch.zeros_like(nav.omega[:, :2]), torch.lerp(d0, d1, share)], dim=-1), memory


#: What holds with a drag curve of somebody else: the motor-off curve for the whole flight, and no pressure thrust if "bare".
_GIVEN = PhysicsOptions(power_on_base_drag=False)
_BARE = PhysicsOptions(power_on_base_drag=False, altitude_thrust=False)


def fly_ember(case: FlightCase, ep: EpisodeParams | None = None, *, drag: AeroDatabase | None = None, physics: PhysicsOptions | None = None) -> list[Flight]:
    """To apogee, one flight for every row of ``ep``. ``drag`` replaces Ember's own prediction at zero incidence."""
    vehicle = compile_vehicle(case.vehicle, case.environment, case.launch, database=drag, physics=physics)
    loop = None
    if case.about.airbrakes is not None:
        loop = build_loop(vehicle, estimator=EstimatorSpec(type="truth"), guidance=GuidanceSpec(), controller=_Brakes(case.about.airbrakes))
    # Waiting for the native code makes the result the same in every run.
    sim = FlightSimulator(vehicle, SimulationSpec(stop="apogee"), case.launch, loop, rhs=partial(CompiledPlant, background=False))
    return sim.fly(ep if ep is not None else EpisodeParams.nominal(1, dtype=torch.float64))


def fly_rocketpy(case: FlightCase, *, bare: bool = False) -> Flight:
    """To apogee, with the motor-off curve of the team for the whole flight, as in ``ember_team``."""
    off = replace(case.drag, points=[p for p in case.drag.points if not p.power_on])
    return rocketpy_oracle.fly_case(replace(case, drag=off), altitude_thrust=not bare, stop="apogee")


# --- OpenRocket -----------------------------------------------------------------------------------

#: Mach numbers at which drag coefficients are compared.
POLAR = np.arange(0.05, 1.5, 0.05)
# The descent is not needed, and no case takes a minute to its apogee.
_CONDITIONS = {"seed": 0, "max_time": 70.0}


def ask_openrocket(cases: Sequence[FlightCase], openrocket: OpenRocket, *, bare: bool = False) -> list[tuple[Climb, np.ndarray]]:
    """The climb of every case, and its drag coefficients at ``POLAR`` with the motor off. One Java process does them all."""
    with tempfile.TemporaryDirectory(prefix="ember-campaign-") as folder:
        requests = []
        for i, case in enumerate(cases):
            design = Path(folder, f"{i}.ork")
            write_design(case, design, bare=bare)
            requests += [{"command": "simulate", "file": str(design), "simulation": 0, "conditions": _CONDITIONS},
                         {"command": "aero", "file": str(design), "mach": POLAR.tolist(), "alpha": [0.0], "altitude": halfway(case)}]
        answers = openrocket.run(requests)
    out = []
    for case, flight, sweep in zip(cases, answers[::2], answers[1::2]):
        if flight["load_warnings"]:
            raise OpenRocketError(f"{case.name}: {'; '.join(flight['load_warnings'])}")
        h = {k: np.array(v, float) for k, v in flight["branches"][0]["history"].items()}
        climb = simulated(h["time"], np.column_stack([h["position_x"], h["position_y"], h["altitude"]]), h["acceleration_z"])
        out.append((climb, np.array([p["cd"] for p in sweep["points"]])))
    return out


def write_design(case: FlightCase, path: Path, *, bare: bool = False) -> list[str]:
    """The case as an OpenRocket design that brings its motor along. Returns what gets lost, a sentence each.

    If ``bare``, OpenRocket is not told the size of the nozzle and leaves out what depends on it.
    """
    spec = case.vehicle.model_copy(deep=True)
    mount = spec.stages[0].motors[0]
    motor = resolve_motor(mount.motor)
    mount.nozzle_exit_diameter = None if bare else motor.exit_diameter
    lost = save_ork(spec, path, environment=case.environment, launch=case.launch)
    _embed(motor, path)
    return [sentence for sentence in lost if "takes the thrust curve" not in sentence]


def _embed(motor: MotorData, path: Path) -> None:
    """Put the thrust curve into the design, where OpenRocket looks for a motor that its own database lacks.

    It goes by a checksum of the curve, counted in milliseconds, tenths of a gram, millimetres and
    millinewtons, so the curve is rounded to these.
    """
    time, first = np.unique(np.round(motor.time, 3), return_index=True)
    thrust, left = np.round(motor.thrust[first], 3), motor.prop_mass[first]
    mass = np.round(motor.case_mass + left, 4)
    moment = motor.case_mass * motor.case_cg + left * motor.prop_cg[first]
    from_front = np.round(motor.length - np.divide(moment, mass, out=np.full(len(mass), motor.case_cg), where=mass > 0.0), 3)

    checksum = hashlib.md5()
    for kind, scale, values in ((0, 1e3, time), (2, 1e4, mass), (4, 1e3, from_front), (5, 1e3, thrust)):
        checksum.update(np.array([kind, len(values), *np.round(values * scale)], ">i4").tobytes())
    key = checksum.hexdigest()

    database = ET.Element("engine-database")
    engine = ET.SubElement(ET.SubElement(database, "engine-list"), "engine", {
        "mfg": motor.manufacturer, "code": motor.designation, "dia": f"{motor.diameter * 1e3:g}", "len": f"{motor.length * 1e3:g}",
        "initWt": f"{motor.total_mass * 1e3:.4f}", "propWt": f"{motor.propellant_mass * 1e3:.4f}", "Type": "unknown", "delays": "P",
        "auto-calc-mass": "0", "auto-calc-cg": "0"})
    data = ET.SubElement(engine, "data")
    for t, f, m, cg in zip(time, thrust, mass, from_front):
        ET.SubElement(data, "eng-data", t=f"{t:.3f}", f=f"{f:.3f}", m=f"{m * 1e3:.1f}", cg=f"{cg * 1e3:.0f}")

    with zipfile.ZipFile(path) as z:
        design = ET.fromstring(z.read("rocket.ork"))
    for mounted in design.iter("motor"):
        ET.SubElement(mounted, "digest").text = key
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("rocket.ork", ET.tostring(design, encoding="utf-8", xml_declaration=True))
        z.writestr(f"thrustcurves/{key}.rse", ET.tostring(database, encoding="utf-8", xml_declaration=True))


# --- drag curves and surfaces ---------------------------------------------------------------------


def halfway(case: FlightCase) -> float:
    """Height above sea level, m, whose air sets the Reynolds number when drag coefficients are compared."""
    return case.environment.site.elevation + 0.5 * case.apogee


def ember_polar(case: FlightCase) -> np.ndarray:
    """Ember's drag coefficients at ``POLAR`` with the motor off."""
    model = build_aero(build_geometry(case.vehicle.stages).geometry, case.vehicle.aero)
    return static_coefficients(model, POLAR, 0.0, altitude=halfway(case))["ca"]


def team_polar(case: FlightCase) -> np.ndarray:
    return np.interp(POLAR, *np.array([(p.mach, p.ca) for p in case.drag.points if not p.power_on]).T)


def drag_samples(case: FlightCase, cd: np.ndarray) -> AeroDatabase:
    """Coefficients at ``POLAR`` as samples for Ember, close together because it draws straight lines between its corrections."""
    g, mach = build_geometry(case.vehicle.stages).geometry, np.arange(0.02, POLAR[-1], 0.01)
    unknown = dict.fromkeys(("cn", "cm", "cl"), math.nan)
    return AeroDatabase(g.ref_area, g.ref_diameter, [
        AeroPoint(m, 0.0, c, **unknown, altitude=halfway(case), source="borrowed") for m, c in zip(mach.tolist(), np.interp(mach, POLAR, cd).tolist())])


#: Finish of body and fins, section of the fins and their thickness, m. Nobody wrote these down;
#: ``dataset`` assumes regular paint and rounded fins of 4 mm. The two here enclose what teams build.
SURFACES = {"smooth": ("polished", "airfoil", 0.003), "rough": ("unfinished", "square", 0.005)}


def with_surface(case: FlightCase, surface: str) -> FlightCase:
    finish, section, thickness = SURFACES[surface]
    vehicle = case.vehicle.model_copy(deep=True)
    for stage in vehicle.stages:
        for part in (*stage.body, *(p for p in stage.parts if p.type == "fin_set")):
            part.finish = finish
            if part.type == "fin_set":
                part.section, part.thickness = section, thickness
    return replace(case, vehicle=vehicle)


# --- how well the inputs are known ----------------------------------------------------------------

_IN_SERIES = ("Cesaroni", "AeroTech")
_RAIL = math.radians(1.0)


def doubts(case: FlightCase) -> list[tuple[str, dict[str, Any]]]:
    """One standard deviation of what a team knows before the launch, first upward and then downward.

    These are judgements: 3 percent of impulse for motors made in series and 5 for those a team builds
    itself, 2 percent of mass, 1 degree of the rail about each axis, and 1.5 m/s of wind in each
    direction, or 3 without a record of the weather.
    """
    impulse = 0.03 if resolve_motor(case.vehicle.stages[0].motors[0].motor).manufacturer in _IN_SERIES else 0.05
    wind = 1.5 if case.environment.atmosphere.model == "profile" else 3.0
    out: list[tuple[str, dict[str, Any]]] = []
    for s in (1.0, -1.0):
        out += [
            ("impulse", {"thrust_scale": 1.0 + s * impulse}),
            ("mass", {"dry_mass_scale": 1.0 + s * 0.02, "propellant_mass_scale": 1.0 + s * 0.02}),
            ("wind", {"wind_offset": [s * wind, 0.0, 0.0]}), ("wind", {"wind_offset": [0.0, s * wind, 0.0]}),
            ("rail", {"launch_tilt": [s * _RAIL, 0.0]}), ("rail", {"launch_tilt": [0.0, s * _RAIL]}),
        ]
    return out


def effects(case: FlightCase) -> dict[str, dict[str, float]]:
    """By input and measure, how far one standard deviation moves the simulated flight.

    The larger one of the changes in the two directions counts, because more wind and less wind can
    both cost height. Components, and the inputs in "all", are added in squares. For the drift this
    is the root mean square distance.
    """
    changes, nominal = doubts(case), EpisodeParams.nominal(1, dtype=torch.float64)
    ep = EpisodeParams(torch.cat([nominal.data, *(nominal.replace(**change).data for _, change in changes)]))
    first, *others = map(climb_of, fly_ember(case, ep))
    moved = np.array([[_percent(c.top[1], first.top[1]), c.top[0] - first.top[0], _percent(top_speed(c), top_speed(first)),
                       _percent(hardest_push(c), hardest_push(first)), math.dist(c.drift, first.drift)] for c in others])
    up, down = np.abs(moved).reshape(2, len(changes) // 2, -1)
    squares: dict[str, np.ndarray] = {}
    for (name, _), larger in zip(changes, np.maximum(up, down)):
        squares[name] = squares.get(name, 0.0) + larger**2
    squares["all"] = sum(squares.values())
    return {name: dict(zip(("apogee", "apogee_time", "speed", "acceleration", "drift"), np.sqrt(s).tolist())) for name, s in squares.items()}


# --- statistics -----------------------------------------------------------------------------------


def averages(errors: Iterable[float]) -> dict[str, float]:
    """Mean with its standard error, mean size and root mean square of what is finite."""
    e = np.array([x for x in errors if math.isfinite(x)])
    if len(e) < 2:
        return dict.fromkeys(("mean", "standard_error", "size", "rms"), math.nan) | {"count": len(e)}
    return {"mean": float(e.mean()), "standard_error": float(e.std(ddof=1) / math.sqrt(len(e))), "size": float(np.abs(e).mean()),
            "rms": float(np.sqrt(np.mean(e**2))), "count": len(e)}


def rivalry(ours: Sequence[float], theirs: Sequence[float]) -> dict[str, float]:
    """Is the first of two simulators closer to the records? Compared flight by flight, because both share the errors of the inputs.

    Returns:
        ``gap``: mean size of our error minus that of theirs, with its 95 percent interval from ``low``
        to ``high`` by resampling the flights. Only an interval that leaves out zero shows a difference.
        ``wins``: flights in which we are closer, of ``count``.
    """
    size = np.abs(np.array(ours, float)) - np.abs(np.array(theirs, float))
    size = size[np.isfinite(size)]
    draws = np.random.default_rng(0).integers(0, len(size), (20000, len(size)))
    low, high = np.percentile(size[draws].mean(axis=1), (2.5, 97.5))
    return {"gap": float(size.mean()), "low": float(low), "high": float(high), "wins": int((size < 0).sum()), "count": len(size)}


# --- shapes that were measured ----------------------------------------------------------------------

_INCH = 0.0254


@dataclass(frozen=True)
class Shape:
    """A shape with measured coefficients. Several of one name share a row of their table."""

    name: str
    stage: dict[str, Any]           # of a VehicleSpec
    reynolds: float                 # on the diameter

    @property
    def spec(self) -> VehicleSpec:
        return VehicleSpec.model_validate({"name": self.name, "stages": [self.stage]})


@dataclass(frozen=True)
class Tunnel(Shape):
    """Coefficients at small angles of attack, one entry per Mach number, empty where a quantity was not measured."""

    mach: tuple[float, ...]
    slope: tuple[float, ...] = ()   # of the normal force, per radian
    centre: tuple[float, ...] = ()  # of pressure, calibres from the tip
    drag: tuple[float, ...] = ()    # axial force coefficient
    base: bool = True               # whether ``drag`` includes the base
    incidence: float = 4.0          # deg, up to which slope and centre were fitted
    tripped: bool = False           # whether the boundary layer was made turbulent behind the tip
    roll: ClassVar[float] = 0.0

    @property
    def angles(self) -> np.ndarray:
        return np.radians(np.linspace(0.0, self.incidence, 5))


@dataclass(frozen=True)
class Steep(Shape):
    """The normal force, and in part where it acts, at larger angles of attack and one Mach number."""

    mach: float
    alpha: tuple[float, ...]        # deg
    force: tuple[float, ...]        # coefficient
    centre: tuple[float, ...] = ()  # of pressure, calibres from the tip
    roll: float = 0.0               # deg, from a fin to the plane of the angle of attack

    @property
    def angles(self) -> np.ndarray:
        return np.radians(self.alpha)


def _shape(diameter: float, tube: float, nose: float | Sequence[tuple[float, float]], *, shape: str = "ogive", param: float | None = None,
           tail: tuple[float, float] | None = None, **fins: Any) -> dict[str, Any]:
    """A polished rocket, lengths in units of ``diameter`` in m.

    ``nose`` is a length, or points (distance from the tip, diameter) of cones and tubes in a row, of which the first has the
    ``shape``; ``tail`` is length and aft diameter of a cone. ``fins`` are fields of the fin set.
    """
    d, skin = diameter, {"finish": "polished"}
    points = [(nose, 1.0)] if isinstance(nose, (int, float)) else list(nose)
    body = [{"type": "nose_cone", "name": "nose", "shape": shape, "shape_param": param, "length": points[0][0] * d, "diameter": points[0][1] * d, **skin}]
    for i, ((x0, a), (x1, b)) in enumerate(zip(points, points[1:]), start=2):
        piece = {"type": "body_tube", "diameter": b * d} if a == b else {"type": "transition", "fore_diameter": a * d, "aft_diameter": b * d}
        body.append({**piece, "name": f"nose {i}", "length": (x1 - x0) * d, **skin})
    body.append({"type": "body_tube", "name": "tube", "length": tube * d, "diameter": d, **skin})
    if tail:
        body.append({"type": "transition", "name": "tail", "length": tail[0] * d, "fore_diameter": d, "aft_diameter": tail[1] * d, **skin})
    placement = {"anchor": "aft", "offset": fins.pop("ahead", 0.0) * d}
    sizes = {k: v * d if isinstance(v, float) else v for k, v in fins.items()}
    return {"body": body, "parts": [{"type": "fin_set", "name": "fins", "parent": "tube", "placement": placement, **sizes, **skin}] if fins else []}


def _arcas(length: float, fins: bool = True) -> dict[str, Any]:
    """The Arcas Robin tunnel models, ``length`` inches long without the boattail. Eight cones make the nose."""
    radii = ((2.375, 0.414), (3.375, 0.554), (4.375, 0.688), (5.375, 0.804), (6.375, 0.908), (7.375, 0.988), (8.375, 1.062), (9.375, 1.125))
    nose = [(x / 2.25, 2.0 * r / 2.25) for x, r in radii]
    four = {"count": 4, "root_chord": 3.38 / 2.25, "tip_chord": 2.165 / 2.25, "span": 2.103 / 2.25, "sweep": 1.215 / 2.25, "thickness": 0.13 / 2.25,
            "section": "double_wedge", "ahead": (0.27 - 1.81) / 2.25}
    return _shape(2.25 * _INCH, (length - 9.375) / 2.25, nose, shape="conical", tail=(1.81 / 2.25, 1.47 / 2.25), **four if fins else {})


def _cranfield(span: float) -> dict[str, Any]:
    """The rocket of College of Aeronautics Note 29 with four fins of this span in inches, which reach half a diameter past its base. Its nose
    is only drawn there; this one gives the same side view."""
    d = 2.35
    fins = {"count": 4, "root_chord": 3.25 / d, "tip_chord": (3.25 - span) / d, "span": span / d, "sweep": span / d, "thickness": 0.048 / d,
            "section": "square", "ahead": -1.17 / d}
    return _shape(d * _INCH, 12.81 / d, 7.0 / d, **fins if span else {})


def _aedc(tube: float, nose: float, root: float = 0.0, tip: float = 0.0, span: float = 0.0, sweep: float = 0.0, **shape: Any) -> dict[str, Any]:
    """Bodies of AEDC-TR-75-125, with four sharp fins if they have a ``root``."""
    fins = {"count": 4, "root_chord": root, "tip_chord": tip, "span": span, "sweep": sweep, "thickness": 0.04, "section": "double_wedge"}
    return _shape(0.1, tube, nose, **shape, **fins if root else {})


def _stoney(length: float) -> dict[str, Any]:
    """Bodies with a parabolic nose and three thin swept fins, ``length`` in calibres. The section of the fins is not known here."""
    return _shape(1.5 * _INCH, length - 7.13, 7.13, shape="parabolic", param=1.0, count=3, root_chord=1.85 / 1.5, tip_chord=1.85 / 1.5, span=1.75 / 1.5,
                  sweep=1.75 / 1.5, thickness=0.05 / 1.5, section="rounded")


_B3 = {"tube": 8.0, "nose": 2.0, "param": 0.657}        # its nose is an arc of 17 radii
_MISSILES, _OGIVES = "AEDC missiles, 3 sets of fins", "Ogives on tubes, 5 bodies"

#: The numbers were not read from the reports but from the reference files of the HPR Sim project
#: (github.com/nrdptel/fusionspace-eridanus, MIT or Apache-2.0); tests/aero uses the same.
TUNNEL = (
    # Tunnels at low speed, the ballistic range of DREV from Mach 1.08.
    Tunnel("Basic Finner",
           _shape(0.03, 10.0 - 2.8356, 2.8356, shape="conical", count=4, root_chord=1.0, tip_chord=1.0, span=1.0, sweep=0.0, thickness=0.08, section="square"),
           7e5, (0.05, 0.5, 0.78, 0.92, 1.077, 1.293, 1.832, 2.375, 2.718, 3.147),
           slope=(13.9, 15.0, 16.1, 18.1, 18.47, 18.27, 11.78, 10.52, 9.01, 8.69),
           centre=(8.09, 8.14, 8.31, 8.36, 8.35, 8.29, 7.87, 7.30, 7.19, 6.93), incidence=1.0),
    # NASA TN D-4013 and D-4014. Up to Mach 1.2 slope and centre are fitted to the same points; the curves of the report, drawn through those
    # within 2 deg, put the centre up to 0.7 calibres further forward.
    Tunnel("Arcas Robin", _arcas(39.14), 5.6e5, (0.6, 0.8, 0.9, 0.95, 1.0, 1.2, 1.5, 1.8, 2.3, 2.96),
           slope=(11.05, 9.92, 10.22, 11.88, 15.79, 15.42, 13.43, 11.99, 9.89, 8.77),
           centre=(14.03, 13.56, 13.63, 14.07, 14.83, 14.89, 14.23, 13.83, 13.14, 12.19),
           drag=(0.299, 0.330, 0.420, 0.568, 0.686, 0.594, 0.493, 0.426, 0.333, 0.264), base=False, tripped=True),
    Tunnel("Arcas Robin, long", _arcas(51.69), 5.6e5, (0.6, 0.8, 0.9, 1.2, 1.8, 2.3, 2.96),
           slope=(11.17, 10.64, 11.80, 15.15, 11.83, 10.04, 8.84), centre=(18.40, 18.09, 18.19, 19.28, 18.40, 17.12, 15.74), tripped=True),
    # AEDC-TR-75-125.
    Tunnel(_MISSILES, _aedc(**_B3, root=1.249, tip=0.624, span=0.469, sweep=0.624), 1.1e6, (0.59,), slope=(6.30,), centre=(6.56,)),
    Tunnel(_MISSILES, _aedc(7.0, 2.5, 1.0, 0.5, 0.75, 0.5), 7.2e5, (0.8, 0.85, 0.92, 0.94, 0.96, 0.98, 1.05, 1.1, 1.2, 1.3),
           slope=(9.75, 9.85, 9.21, 10.32, 10.88, 11.00, 11.24, 11.23, 11.10, 10.03), centre=(7.35, 7.39, 7.38, 7.50, 7.55, 7.52, 7.52, 7.43, 7.31, 7.15)),
    Tunnel(_MISSILES, _aedc(7.0, 2.5, 0.75, 0.75, 0.75, 0.0), 7.2e5, (0.8, 0.85, 0.92, 0.94, 0.96, 0.98, 1.05, 1.1, 1.2, 1.3),
           slope=(8.75, 8.87, 8.85, 9.51, 9.75, 9.96, 10.59, 10.40, 10.48, 9.63), centre=(7.17, 7.21, 7.30, 7.38, 7.47, 7.49, 7.41, 7.34, 7.22, 7.04)),
    # K. D. Harris and G. G. Appleby, College of Aeronautics Note 29, 1955.
    *(Tunnel("Cranfield rocket, 3 sets of fins", _cranfield(span), 1.6e5, (0.118,), slope=(slope,), centre=(centre,))
      for span, slope, centre in ((1.7, 8.37, 6.37), (1.2, 6.60, 5.83), (0.83, 4.87, 5.03))),
    # Flown without a sting by R. G. Hart, and by W. E. Stoney from a helium gun (NACA RM L53I01).
    Tunnel("Hart's flight model",
           _shape(5.0 * _INCH, 37.56 / 5.0, 17.5 / 5.0, count=4, root_chord=8.38 / 5.0, tip_chord=1.38 / 5.0, span=1.4, sweep=1.4, thickness=0.091 / 5.0,
                  section="rounded", ahead=0.24 / 5.0),
           2.4e6, (0.8, 0.9, 1.0, 1.1, 1.2), drag=(0.333, 0.346, 0.473, 0.487, 0.453)),
    *(Tunnel("Stoney's flight models, 3 lengths", _stoney(length), 8.8e5, (0.8, 0.9, 1.0, 1.1, 1.2), drag=drag)
      for length, drag in ((8.91, (0.250, 0.249, 0.338, 0.350, 0.337)), (10.63, (0.273, 0.270, 0.336, 0.368, 0.356)), (12.13, (0.283, 0.277, 0.345, 0.373, 0.361)))),
    # R. I. Henderson, Southampton, 1976. The nose is taken from the Army-Navy spinner.
    Tunnel("Body held by magnets, 22 mm", _shape(0.022, 5.0, 2.0), 8.3e4, (0.17,), drag=(0.26,)),
    # J. S. and J. A. Barrowman, NARAM-8, 1966.
    Tunnel("Aerobee 350",
           _shape(22.0 * _INCH, 340.45 / 22.0, 5.0, count=4, root_chord=50.0 / 22.0, tip_chord=25.0 / 22.0, span=34.2 / 22.0, sweep=34.2 / 22.0,
                  thickness=0.036, section="airfoil"),
           1e7, (0.6,), centre=(394.0 / 22.0,), incidence=1.0),
    # NASA TM-2001-210652, AEDC-TR-75-125 (two), one more tunnel, and Note 29.
    Tunnel(_OGIVES, _shape(0.1, 9.0, 3.0), 6.7e5, (0.6, 0.9), slope=(2.46, 2.59), centre=(2.88, 3.05)),
    Tunnel(_OGIVES, _aedc(7.0, 2.5), 7.2e5, (0.8, 0.92), slope=(2.57, 2.65), centre=(2.78, 2.89)),
    Tunnel(_OGIVES, _aedc(**_B3), 1.1e6, (0.59,), slope=(2.50,), centre=(2.60,)),
    Tunnel(_OGIVES, _shape(0.1, 7.4, 3.0), 1.0e6, (0.7, 0.9), slope=(2.31, 2.48), centre=(2.42, 2.70)),
    Tunnel(_OGIVES, _cranfield(0.0), 1.6e5, (0.118,), slope=(2.01,), centre=(1.46,)),
)

#: From the same reference files, with the 44 mm rocket of J. J. Hagerty's student paper of 1975, an Estes Omega with a Cineroc camera as its nose. Some
#: went into the model of a body across the wind (``aero.body``): the turbulent bodies but for the Arcas Robin into its level, and the first two of all into
#: where a laminar wake begins.
STEEP = (
    Steep("Body B3, laminar", _aedc(**_B3), 1.0e5, 0.59, (9.4, 11.4, 13.4, 15.4, 17.5, 19.5), (0.386, 0.623, 0.884, 1.148, 1.499, 1.760)),
    Steep("Body B3, laminar", _aedc(**_B3), 1.33e5, 0.59, (9.4, 11.4, 13.4, 15.4, 17.5, 19.5), (0.473, 0.614, 0.827, 1.041, 1.393, 1.773)),
    Steep("Ogive of TM X-3128, laminar", _shape(0.1, 7.0, 5.0), 2.2e5, 0.6, (10.0, 12.1, 14.1, 16.1, 20.1, 24.0, 26.2),
          (0.641, 0.708, 0.925, 1.446, 2.289, 2.991, 3.552)),
    Steep("Cranfield body", _cranfield(0.0), 1.6e5, 0.118, (10.0, 15.0, 17.6), (0.427, 0.642, 0.791)),
    Steep("Three bodies, turbulent", _aedc(**_B3), 1.4e6, 0.59, (9.4, 11.4, 13.4, 15.4, 17.5, 19.5), (0.485, 0.623, 0.796, 0.976, 1.177, 1.389)),
    Steep("Three bodies, turbulent", _shape(0.1, 7.0, 5.0), 6.5e5, 0.6, (12.1, 14.1, 16.1, 20.1, 24.0, 26.2), (0.720, 0.894, 1.061, 1.574, 2.077, 2.371)),
    Steep("Three bodies, turbulent", _shape(0.1, 7.7, 3.0), 3.0e6, 0.3, (10.0, 12.0, 15.0, 17.5, 20.0, 24.0), (0.560, 0.715, 0.957, 1.194, 1.436, 2.000)),
    Steep("Arcas Robin without fins, 2 lengths", _arcas(39.14, False), 5.6e5, 0.6, (10.0, 15.0, 20.0), (0.66, 1.31, 2.18), (5.71, 6.88, 7.82)),
    Steep("Arcas Robin without fins, 2 lengths", _arcas(51.69, False), 5.6e5, 0.6, (10.0, 15.0, 20.0), (0.78, 1.60, 3.17), (7.43, 8.99, 11.16)),
    Steep("Cranfield rocket", _cranfield(1.7), 1.6e5, 0.118, (10.0, 15.0, 17.4), (1.670, 2.559, 2.966), (6.51, 6.51, 6.52)),
    Steep("Cranfield rocket", _cranfield(1.7), 1.6e5, 0.118, (10.0, 15.0, 17.3), (1.577, 2.428, 2.862), (6.58, 6.49, 6.44), roll=45.0),
    Steep("Hobby rocket, 44 mm", _shape(1.625 * _INCH, 18.0 / 1.625, [(4.0 / 1.625, 1.75 / 1.625), (9.0 / 1.625, 1.75 / 1.625), (10.0 / 1.625, 1.0)], count=4,
                                        root_chord=3.0 / 1.625, tip_chord=2.0 / 1.625, span=2.25 / 1.625, sweep=0.5 / 1.625, thickness=0.125 / 1.625,
                                        section="rounded", ahead=5.0 / 1.625), 5.0e4, 0.05, (5.4, 9.4, 15.4, 23.4), (1.60, 2.96, 5.14, 8.30), roll=45.0),
    Steep("Arcas Robin, 2 lengths", _arcas(39.14), 5.6e5, 0.6, (10.0, 15.0, 20.0), (2.81, 3.75, 5.00), (14.29, 13.56, 13.07)),
    Steep("Arcas Robin, 2 lengths", _arcas(39.14), 5.6e5, 0.6, (10.0, 15.0, 20.0), (2.50, 4.09, 5.57), (14.10, 13.87, 13.37), roll=45.0),
    Steep("Arcas Robin, 2 lengths", _arcas(51.69), 5.6e5, 0.6, (10.0, 15.0, 20.0), (2.89, 4.09, 5.76), (18.41, 17.29, 16.35)),
    Steep("Arcas Robin, 2 lengths", _arcas(51.69), 5.6e5, 0.6, (10.0, 15.0, 20.0), (2.72, 4.41, 6.44), (17.92, 17.60, 16.98), roll=45.0),
)

Coefficients = dict[str, np.ndarray]    # "slope", "centre" and "drag", each (M,), of a Tunnel; "force" and "centre", each (A,), of a Steep
Predictions = dict[str, Coefficients]   # by "ember", "openrocket" and "rocketpy"


def tunnel_predictions(tests: Sequence[Tunnel], openrocket: OpenRocket) -> list[Predictions]:
    """What the three programs say about every test. RocketPy has no drag of its own."""
    out = []
    for t, sweep in zip(tests, _openrocket_sweeps(tests, openrocket)):
        drag = {"drag": sweep["cd"][:, 0] - (0.0 if t.base else sweep["cd_base"][:, 0])}
        out.append({"ember": _ember_coefficients(t), "openrocket": _fitted(t.angles, sweep["cn"], sweep["cm_nose"]) | drag, "rocketpy": _rocketpy_coefficients(t)})
    return out


def steep_predictions(tests: Sequence[Steep], openrocket: OpenRocket) -> list[Predictions]:
    """Likewise at larger angles. In RocketPy's flights the force grows in proportion to the angle and acts at one place."""
    out = []
    for t, sweep in zip(tests, _openrocket_sweeps(tests, openrocket)):
        linear, (cn,), (about_tip,) = _rocketpy_coefficients(t), sweep["cn"], sweep["cm_nose"]
        out.append({"ember": _ember_at_an_angle(t), "openrocket": {"force": cn, "centre": about_tip / cn},
                    "rocketpy": {"force": linear["slope"] * t.angles, "centre": np.repeat(linear["centre"], len(t.angles))}})
    return out


def _openrocket_sweeps(tests: Sequence[Tunnel | Steep], openrocket: OpenRocket) -> list[dict[str, np.ndarray]]:
    """OpenRocket's own coefficients of every shape by Mach number and angle of attack (M, A)."""
    with tempfile.TemporaryDirectory(prefix="ember-campaign-") as folder:
        requests = []
        for i, t in enumerate(tests):
            save_ork(t.spec, design := Path(folder, f"{i}.ork"))
            d = build_geometry(t.spec.stages).geometry.ref_diameter
            sweep = {"command": "aero", "file": str(design), "alpha": t.angles.tolist(), "theta": math.radians(t.roll), "temperature": T_SL}
            # One request for every Mach number, with the pressure that gives the Reynolds number of the test.
            requests += [sweep | {"mach": [m], "pressure": t.reynolds * _VISCOSITY / (m * _SOUND * d) * R_AIR * T_SL} for m in np.atleast_1d(t.mach).tolist()]
        answers = iter(openrocket.run(requests))
    out = []
    for t in tests:
        sweeps = [next(answers)["points"] for _ in np.atleast_1d(t.mach)]
        out.append({k: np.array([[p[k] for p in s] for s in sweeps]) for k in ("cn", "cm_nose", "cd", "cd_base")})
    return out


_SOUND, _VISCOSITY = 340.29, 1.789e-5       # m/s and Pa s, of air at the temperature T_SL


def _fitted(alpha: np.ndarray, cn: np.ndarray, about_tip: np.ndarray) -> Coefficients:
    """Slope of the normal force and place of its centre from coefficients (M, A), by straight lines through zero."""
    return {"slope": cn @ alpha / (alpha @ alpha), "centre": about_tip @ alpha / (cn @ alpha)}


def _ember_coefficients(t: Tunnel) -> Coefficients:
    g = build_geometry(t.spec.stages).geometry
    model, mach = build_aero(g, AeroOptions(laminar_fraction=0.0 if t.tripped else None)), np.array(t.mach)
    c = static_coefficients(model, mach[:, None], t.angles, reynolds=t.reynolds)
    drag = c["ca"][:, 0] - (0.0 if t.base else drag_breakdown(model, mach)["base"]["base"])
    return _fitted(t.angles, c["cn"], c["cn"] * g.length / g.ref_diameter - c["cm"]) | {"drag": drag}


def _ember_at_an_angle(t: Steep) -> Coefficients:
    g = build_geometry(t.spec.stages).geometry
    c = static_coefficients(build_aero(g), t.mach, t.angles, phi=math.radians(t.roll), reynolds=t.reynolds)
    return {"force": c["cn"], "centre": (g.length - c["z_cp"]) / g.ref_diameter}


def _rocketpy_coefficients(t: Tunnel | Steep) -> Coefficients:
    """RocketPy has one ogive only, the tangent one, which takes the place of the nose of B3."""
    import rocketpy

    nose, *rest = t.stage["body"]
    stages = VehicleSpec.model_validate({"name": t.name, "stages": [t.stage | {"body": [nose | {"shape_param": None}, *rest]}]}).stages
    built = build_geometry(stages)
    g = built.geometry
    rocket = rocketpy.Rocket(radius=0.5 * g.ref_diameter, mass=1.0, inertia=(1.0, 1.0, 1.0), power_off_drag=0.0, power_on_drag=0.0,
                             center_of_mass_without_motor=0.0, coordinate_system_orientation="tail_to_nose")
    rocketpy_oracle._add_surfaces(rocket, stages[0], built)      # as for its flights
    slope, station = (np.array([float(f(m)) for m in np.atleast_1d(t.mach)]) for f in (rocket.total_lift_coeff_der, rocket.cp_position))
    return {"slope": slope, "centre": (g.length - station) / g.ref_diameter}


# --- everything -----------------------------------------------------------------------------------


@dataclass
class Evaluation:
    """One recorded flight and all that was simulated for it."""

    case: FlightCase
    climbs: dict[str, Climb]                    # of the ``WAYS`` and "borrowed", also with " bare" or one of the ``SURFACES`` behind the name
    polars: dict[str, np.ndarray]               # drag coefficients at ``POLAR`` of "team", "ember" and "openrocket", those two also with the ``SURFACES``
    felt: Felt | None
    effects: dict[str, dict[str, float]]        # see ``effects``
    errors: dict[str, dict[str, float]] = field(init=False)     # by way and measure, see ``differences``

    def __post_init__(self) -> None:
        self.errors = {way: differences(self.case, climb, self.felt) for way, climb in self.climbs.items()}

    def error(self, way: str, measure: str) -> float:
        return self.errors.get(way, {}).get(measure, math.nan)


def evaluate(cases: Sequence[FlightCase], openrocket: OpenRocket, say: Callable[[str], None] = lambda text: None) -> list[Evaluation]:
    """Fly all cases in all ways. ``say`` hears what is being done."""
    given = {"": list(cases), **{f" {name}": [with_surface(c, name) for c in cases] for name in SURFACES}}
    say(f"OpenRocket flies them all {len(given) + 1} times")
    asked = {suffix: ask_openrocket(some, openrocket) for suffix, some in given.items()} | {" bare": ask_openrocket(cases, openrocket, bare=True)}
    out = []
    for i, case in enumerate(cases):
        say(f"Ember and RocketPy fly {case.name}")
        polars = {"team": team_polar(case)}
        for suffix, some in given.items():
            polars |= {f"ember{suffix}": ember_polar(some[i]), f"openrocket{suffix}": asked[suffix][i][1]}
        borrowed = drag_samples(case, polars["openrocket"])
        flights = {f"ember{suffix}": fly_ember(some[i])[0] for suffix, some in given.items()} | {
            "ember_team": fly_ember(case, drag=case.drag, physics=_GIVEN)[0], "ember_team bare": fly_ember(case, drag=case.drag, physics=_BARE)[0],
            "rocketpy": fly_rocketpy(case), "rocketpy bare": fly_rocketpy(case, bare=True),
            "borrowed": fly_ember(case, drag=borrowed)[0], "borrowed bare": fly_ember(case, drag=borrowed, physics=_BARE)[0],
        }
        climbs = {way: climb_of(flight) for way, flight in flights.items()}
        if case.about.airbrakes is None:        # which OpenRocket does not have
            climbs |= {f"openrocket{suffix}": answers[i][0] for suffix, answers in asked.items()}
        out.append(Evaluation(case, climbs, polars, from_accelerometer(case, flights["ember"]), effects(case)))
    return out


# --- tables ---------------------------------------------------------------------------------------

_COLOURS = {"ember": "#257de0", "openrocket": "#f47230", "rocketpy": "#00b894"}


def _program(way: str) -> str:
    """Its name without what is said about the drag."""
    return WAYS[way].split(",")[0]


def _table(titles: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """Markdown, the first column to the left and the others to the right."""
    lines = [titles, ["---", *["---:"] * (len(titles) - 1)], *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _signed(value: float, digits: int = 1) -> str:
    return f"{round(value, digits) + 0.0:+.{digits}f}" if math.isfinite(value) else ""      # the sum turns -0.0 into 0.0


def _sorted(evaluations: Sequence[Evaluation]) -> list[Evaluation]:
    order: list[Group] = ["clean", "doubtful", "tuned"]
    return sorted(evaluations, key=lambda e: (order.index(group(e.case)), e.case.name.lower()))


def _by_group(evaluations: Sequence[Evaluation], measure: str, unit: str, before: Callable[[Evaluation], str]) -> str:
    """The errors of every flight in one measure, with averages below the groups that have several flights.

    ``before`` gives the recorded value.
    """
    rows = []
    for kind in ("clean", "doubtful", "tuned"):
        members = [e for e in _sorted(evaluations) if group(e.case) == kind and any(math.isfinite(e.error(w, measure)) for w in WAYS)]
        rows += [[e.case.name, kind, before(e), f"{e.effects['all'][measure]:.1f}", *(_signed(e.error(w, measure)) for w in WAYS)] for e in members]
        if len(members) > 2:
            found = [averages(e.error(w, measure) for e in members) for w in WAYS]
            rows.append([f"**{kind}: mean, standard error**", "", "", "", *(f"**{_signed(a['mean'])}** ± {a['standard_error']:.1f}" for a in found)])
            rows.append([f"**{kind}: mean size**", "", "", "", *(f"**{a['size']:.1f}**" for a in found)])
    return _table(["Flight", "Group", f"Recorded ({'m' if unit == '%' else unit})", f"Input doubt ({unit})", *(f"{name} ({unit})" for name in WAYS.values())], rows)


def apogee_table(evaluations: Sequence[Evaluation]) -> str:
    return _by_group(evaluations, "apogee", "%", lambda e: f"{e.case.apogee:.0f}")


def time_table(evaluations: Sequence[Evaluation]) -> str:
    return _by_group(evaluations, "apogee_time", "s", lambda e: f"{e.case.measured.apogee_time:.1f}")


def height_table(evaluations: Sequence[Evaluation]) -> str:
    source = lambda e: "accelerometer" if e.felt is not None and e.felt.closes else "altimeter"  # noqa: E731
    rows = [[e.case.name, group(e.case), source(e), *(_signed(e.error(w, "height")).lstrip("+") for w in WAYS)]
            for e in _sorted(evaluations) if recorded(e.case) is not None]
    return _table(["Flight", "Group", "Recorded by", *(f"{name} (%)" for name in WAYS.values())], rows)


def speed_table(evaluations: Sequence[Evaluation]) -> str:
    """Largest speed and hardest push. Both ways with the drag of the team are as good as equal, so one stands for them."""
    ways, rows = ("ember", "openrocket", "rocketpy"), []
    for e in _sorted(evaluations):
        seen = recorded(e.case)
        if seen is not None and seen.acceleration is not None:
            exact = e.felt is not None and e.felt.closes
            rows.append([e.case.name, f"{e.felt.speed.max():.0f}" if exact else "", *(_signed(e.error(w, "speed")) for w in ways),
                         f"{hardest_push(seen):.0f}", *(_signed(e.error(w, "acceleration")) for w in ways)])
    names = [f"{WAYS[w]} (%)" for w in ways]
    return _table(["Flight", "Largest speed (m/s)", *names, "Hardest push (m/s²)", *names], rows)


def rival_table(evaluations: Sequence[Evaluation]) -> str:
    clean = [e for e in evaluations if group(e.case) == "clean"]
    (own, team), rows = RIVALS, []
    for title, members, measure, (ours, theirs), digits in (
        ("Apogee (%)", clean, "apogee", own, 1), ("Time of apogee (s)", clean, "apogee_time", own, 2), ("Height during the climb (%)", clean, "height", own, 1),
        ("Apogee (%), all flights", evaluations, "apogee", own, 1), ("Apogee (%), drag of the team", clean, "apogee", team, 2),
    ):
        pairs = np.array([(e.error(ours, measure), e.error(theirs, measure)) for e in members])
        pairs = pairs[np.isfinite(pairs).all(axis=1)]
        r, sizes = rivalry(*pairs.T), np.abs(pairs).mean(axis=0)
        rows.append([title, f"{_program(ours)} {sizes[0]:.{digits}f}, {_program(theirs)} {sizes[1]:.{digits}f}", f"{r['wins']} of {r['count']}",
                     f"{_signed(r['gap'], digits)} ({_signed(r['low'], digits)} to {_signed(r['high'], digits)})", "yes" if r["high"] < 0.0 or r["low"] > 0.0 else "no"])
    return _table(["Measure", "Mean size of the error", "Ember closer", "Difference and its 95 % interval", "Shown?"], rows)


def surface_table(evaluations: Sequence[Evaluation]) -> str:
    """Apogees of the clean flights if all rockets had been smoother or rougher than assumed."""
    rows, clean = [], [e for e in evaluations if group(e.case) == "clean"]
    for title, suffix in (("polished, thin airfoil fins", " smooth"), ("as assumed", ""), ("raw, thick square fins", " rough")):
        rivals = [np.array([e.error(f"{way}{suffix}", "apogee") for e in clean]) for way in RIVALS[0]]
        found = [averages(errors) for errors in rivals]
        rows.append([title, *(f"{_signed(a['mean'])} ± {a['standard_error']:.1f}" for a in found), *(f"{a['size']:.1f}" for a in found),
                     f"{rivalry(*rivals)['wins']} of {len(clean)}"])
    names = [_program(way) for way in RIVALS[0]]
    return _table(["Surface", *(f"{n}, mean error (%)" for n in names), *(f"{n}, mean size (%)" for n in names), "Ember closer"], rows)


def coasts(evaluations: Sequence[Evaluation]) -> list[tuple[Evaluation, Coast]]:
    """Of the flights whose accelerometer ran until apogee. Airbrakes would count as drag of the rocket, so a flight with them is left out."""
    return [(e, coasting(e.case, e.felt)) for e in _sorted(evaluations) if e.felt is not None and e.case.about.airbrakes is None]


def drag_table(evaluations: Sequence[Evaluation]) -> str:
    """Drag felt over drag predicted, by the curves of ``Evaluation.polars``."""
    columns = {"Ember": ("ember",), "OpenRocket": ("openrocket",), "Team's curve": ("team",), "Ember, smooth / rough": ("ember smooth", "ember rough"),
               "OpenRocket, smooth / rough": ("openrocket smooth", "openrocket rough")}
    rises = {"Ember, fast over slow": "ember", "OpenRocket, fast over slow": "openrocket"}
    rows, flown = [], coasts(evaluations)
    for e, coast in flown:
        rows.append([e.case.name, f"{coast[0].min():.2f} to {coast[0].max():.2f}",
                     *(" / ".join(f"{drag_factor(coast, e.polars[c]):.2f}" for c in curves) for curves in columns.values()),
                     *(f"{drag_rise(coast, e.polars[c]):.2f}" for c in rises.values())])

    def mean(measure: Callable[[Coast, np.ndarray], float], curve: str) -> str:
        return "**{mean:.2f}** ± {standard_error:.2f}".format(**averages(measure(coast, e.polars[curve]) for e, coast in flown))

    rows.append(["**mean, standard error**", "", *(" / ".join(mean(drag_factor, c) for c in curves) for curves in columns.values()),
                 *(mean(drag_rise, c) for c in rises.values())])
    return _table(["Flight", "Mach number", *columns, *rises], rows)


def mechanics_table(evaluations: Sequence[Evaluation]) -> str:
    """How much higher Ember flies than the others, with their drag and with its own."""
    def gap(e: Evaluation, a: str, b: str) -> str:
        return _signed(_percent(e.climbs[a].top[1], e.climbs[b].top[1])) if a in e.climbs and b in e.climbs else ""

    pairs = {("ember_team", "rocketpy"): "RocketPy, team's drag (%)", ("ember_team bare", "rocketpy bare"): "the same, no nozzle effects (%)",
             ("borrowed", "openrocket"): "OpenRocket, its drag (%)", ("borrowed bare", "openrocket bare"): "the same, no nozzle effects (%)",
             ("ember", "openrocket"): "OpenRocket, each its own drag (%)"}
    return _table(["Flight", *pairs.values()], [[e.case.name, *(gap(e, *pair) for pair in pairs)] for e in _sorted(evaluations)])


def drift_table(evaluations: Sequence[Evaluation]) -> str:
    place = lambda p: f"{p[0]:.0f}, {p[1]:.0f}"  # noqa: E731
    rows = [[e.case.name, place(e.case.measured.drift), f"{e.effects['all']['drift']:.0f}",
             *(f"{place(e.climbs[w].drift)} ({e.error(w, 'drift'):.0f})" for w in WAYS)] for e in _sorted(evaluations) if e.case.measured.drift is not None]
    return _table(["Flight", "Recorded: east, north (m)", "Input doubt (m)", *(f"{name}: east, north (miss)" for name in WAYS.values())], rows)


def doubt_table(evaluations: Sequence[Evaluation]) -> str:
    inputs = ("impulse", "mass", "wind", "rail", "all")
    rows = [[e.case.name, *(f"{e.effects[k]['apogee']:.1f}" for k in inputs)] for e in _sorted(evaluations)]
    return _table(["Flight", *inputs], rows)


def _by_name(tests: Sequence[Shape], predictions: Sequence[Predictions]) -> Iterator[tuple[list[Any], list[Predictions]]]:
    """The tests that share a name, with what was predicted for them."""
    for name in dict.fromkeys(t.name for t in tests):
        some = [i for i, t in enumerate(tests) if t.name == name]
        yield [tests[i] for i in some], [predictions[i] for i in some]


def _span(values: np.ndarray) -> str:
    return " to ".join(f"{v:g}" for v in dict.fromkeys((values.min(), values.max())))


def tunnel_table(tests: Sequence[Tunnel], predictions: Sequence[Predictions]) -> str:
    """Root mean square errors, below Mach 1 and from there on."""
    rows = []
    for same, by in _by_name(tests, predictions):
        mach = np.concatenate([t.mach for t in same])
        for quantity, title in (("slope", "slope (%)"), ("centre", "centre of pressure (cal)"), ("drag", "axial force (%)" if same[0].base else "axial force without base (%)")):
            measured = np.concatenate([getattr(t, quantity) for t in same])
            for some in (mach < 1.0, mach >= 1.0):
                if len(measured) and some.any():
                    errors = [_off([p[who].get(quantity) for p in by], measured, quantity) for who in _COLOURS]
                    rows.append([same[0].name, title, _span(mach[some]), str(some.sum()), *("" if e is None else f"{_rms(e[some]):.{_digits(quantity)}f}" for e in errors)])
    return _table(["Shape", "Quantity", "Mach number", "Points", *map(_program, _COLOURS)], rows)


def steep_table(tests: Sequence[Steep], predictions: Sequence[Predictions]) -> str:
    """Root mean square errors of force and centre of pressure at larger angles of attack, and the mean errors in brackets."""
    rows = []
    for same, by in _by_name(tests, predictions):
        cells = []
        for quantity in ("force", "centre"):
            measured, digits = np.concatenate([getattr(t, quantity) for t in same]), _digits(quantity)
            for who in _COLOURS if len(measured) else ():
                error = _off([p[who][quantity] for p in by], measured, quantity)
                cells.append(f"{_rms(error):.{digits}f} ({_signed(error.mean(), digits)})")
        alpha = np.concatenate([t.alpha for t in same])
        rows.append([same[0].name, _span(np.array([t.mach for t in same])), _span(np.array([t.reynolds for t in same]) / 1e5), _span(alpha), str(len(alpha)),
                     *cells, *[""] * (2 * len(_COLOURS) - len(cells))])
    return _table(["Shape", "Mach number", "Reynolds number, 10⁵", "Angle (°)", "Points", *(f"Force: {_program(who)} (%)" for who in _COLOURS),
                   *(f"Centre: {_program(who)} (cal)" for who in _COLOURS)], rows)


def _off(predicted: Sequence[np.ndarray | None], measured: np.ndarray, quantity: str) -> np.ndarray | None:
    """Errors in calibres for the centre of pressure, in percent for the rest."""
    if any(p is None for p in predicted):
        return None
    return np.concatenate(predicted) - measured if quantity == "centre" else _percent(np.concatenate(predicted), measured)


def _rms(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(error**2)))


def _digits(quantity: str) -> int:
    return 2 if quantity == "centre" else 0


# --- figures --------------------------------------------------------------------------------------

_INK, _QUIET, _LINES = "#191919", "#666666", "#dddddd"
_STYLE = {
    "font.size": 9, "text.color": _INK, "axes.labelcolor": _QUIET, "xtick.color": _QUIET, "ytick.color": _QUIET, "axes.edgecolor": _LINES, "axes.titlesize": 9,
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": _LINES, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.8,
    "lines.markeredgecolor": "white", "figure.labelsize": 9,
}


def _panels(rows: int, columns: int, size: tuple[float, float], **shared: Any) -> tuple[Any, np.ndarray]:
    from matplotlib.figure import Figure

    figure = Figure(figsize=size, layout="constrained")
    return figure, figure.subplots(rows, columns, squeeze=False, **shared)


def apogee_figure(evaluations: Sequence[Evaluation]) -> Any:
    """Errors of every flight beside what one standard deviation of the inputs explains."""
    shown = _sorted(evaluations)[::-1]
    figure, (panels,) = _panels(1, 2, (8.0, 4.6), sharex=True, sharey=True)
    at, doubt = np.arange(len(shown)), np.array([e.effects["all"]["apogee"] for e in shown])
    for axes, rivals, title in zip(panels, RIVALS, ("Drag predicted from the shape", "Drag curve of the team")):
        axes.barh(at, 2.0 * doubt, left=-doubt, height=0.7, color="#ebebeb", label="doubt of the inputs, 1 sigma")
        axes.axvline(0.0, color=_QUIET, linewidth=1.0)
        for way, beside in zip(rivals, (0.16, -0.16)):
            axes.plot([e.error(way, "apogee") for e in shown], at + beside, "o", color=_COLOURS[way.removesuffix("_team")], markersize=6.5, label=_program(way))
        axes.set(title=title, xlabel="Error of the apogee (%)", xlim=(-16.0, 16.0))
        axes.grid(axis="y", visible=False)
        axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3, handletextpad=0.3, columnspacing=1.0)
    panels[0].set_yticks(at, [f"{e.case.name}, {group(e.case)}" for e in shown])
    return figure


def climb_figure(evaluations: Sequence[Evaluation]) -> Any:
    """Simulated minus recorded height against time, and how far the altimeter is off."""
    shown = [e for e in _sorted(evaluations) if recorded(e.case) is not None]
    rows = math.ceil((len(shown) + 1) / 5)          # one more for the legend
    figure, panels = _panels(rows, 5, (9.0, 1.73 * rows), sharey=True)
    for axes, e in zip(panels.flat, shown):
        seen, exact = recorded(e.case), e.felt is not None and e.felt.closes
        time, height = (e.felt.time, e.felt.height) if exact else (seen.time, seen.height)
        axes.axhline(0.0, color=_INK, linewidth=1.0)
        if exact:
            axes.plot(seen.time, 100.0 * (seen.height - np.interp(seen.time, time, height)) / e.case.apogee, color="#9c9c9c", linewidth=1.2, label="altimeter")
        for way in ("openrocket", "ember"):
            if way in e.climbs:
                c = e.climbs[way]
                axes.plot(time, 100.0 * (np.interp(time, c.time, c.height) - height) / e.case.apogee, color=_COLOURS[way], label=WAYS[way])
        axes.set(title=e.case.name + ("" if exact else " (altimeter)"), ylim=(-16.0, 16.0))
    handles = {label: handle for axes in panels.flat for handle, label in zip(*axes.get_legend_handles_labels())}
    for axes in panels.flat[len(shown):]:
        axes.set_axis_off()
    panels.flat[-1].legend(handles.values(), handles.keys(), loc="center right")
    figure.supylabel("Simulated minus recorded height, % of the apogee", color=_QUIET)
    figure.supxlabel("Time since liftoff (s)", color=_QUIET)
    return figure


def drag_figure(evaluations: Sequence[Evaluation]) -> Any:
    """Drag coefficients felt in the coast, averaged over steps of 0.02 in Mach number, over the predictions."""
    flown, near = coasts(evaluations), (POLAR > 0.25) & (POLAR < 0.96)
    figure, (panels,) = _panels(1, len(flown), (9.0, 2.9), sharex=True, sharey=True)
    for axes, (e, (mach, cd, _)) in zip(panels, flown):
        step = np.floor(mach / 0.02)
        axes.fill_between(POLAR[near], e.polars["ember smooth"][near], e.polars["ember rough"][near], color=_COLOURS["ember"], alpha=0.12, linewidth=0,
                          label="Ember, smooth to rough surface")
        for way in ("ember", "openrocket"):
            axes.plot(POLAR[near], e.polars[way][near], color=_COLOURS[way], label=WAYS[way])
        axes.plot(*np.array([(mach[step == s].mean(), cd[step == s].mean()) for s in np.unique(step)]).T, color=_INK, label="in flight")
        axes.set(title=e.case.name, ylim=(0.0, 0.95), xlim=(0.25, 0.97))
    panels[0].set_ylabel("Drag coefficient")
    panels[len(panels) // 2].set_xlabel("Mach number")
    figure.legend(*panels[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    return figure


def tunnel_figure(tests: Sequence[Tunnel], predictions: Sequence[Predictions]) -> Any:
    """The two finned shapes with the most points."""
    figure, panels = _panels(2, 2, (8.0, 5.2), sharex=True)
    for column, t, by in zip(panels.T, tests[:2], predictions):
        for axes, quantity, title in zip(column, ("slope", "centre"), ("slope of the normal force (1/rad)", "centre of pressure (calibres from the tip)")):
            for who in ("rocketpy", "openrocket", "ember"):
                axes.plot(t.mach, by[who][quantity], color=_COLOURS[who], label=_program(who))
            axes.plot(t.mach, getattr(t, quantity), "o", color=_INK, markersize=5, label="measured")
            axes.set_title(f"{t.name}, {title}")
        column[-1].set_xlabel("Mach number")
    figure.legend(*panels[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    return figure


# --- report ---------------------------------------------------------------------------------------

_TABLES = {"apogee": apogee_table, "rivals": rival_table, "surfaces": surface_table, "time": time_table, "height": height_table, "speed": speed_table, "drag": drag_table,
           "mechanics": mechanics_table, "drift": drift_table, "doubts": doubt_table}
_SLOT = re.compile(r"(<!-- campaign: (\w+) -->\n).*?(\n<!-- end -->)", re.DOTALL)


def report(evaluations: Sequence[Evaluation], tunnel: Sequence[Predictions], steep: Sequence[Predictions]) -> tuple[dict[str, str], dict[str, Any]]:
    """The tables and figures of docs/validation.md by name."""
    from matplotlib import rc_context

    tables = {name: table(evaluations) for name, table in _TABLES.items()} | {"tunnel": tunnel_table(TUNNEL, tunnel), "steep": steep_table(STEEP, steep)}
    with rc_context(_STYLE):
        figures = {"apogee": apogee_figure(evaluations), "climb": climb_figure(evaluations), "drag": drag_figure(evaluations), "tunnel": tunnel_figure(TUNNEL, tunnel)}
    return tables, figures


def read_page(docs: Path) -> str:
    """``validation.md``, if it has a place for every table."""
    page = docs / "validation.md"
    if not page.is_file():
        raise ValueError(f"{page} is missing; it comes with the source code of Ember. Name some flights to have their numbers printed instead")
    text = page.read_text(encoding="utf-8")
    slots, tables = {name for _, name, _ in _SLOT.findall(text)}, {*_TABLES, "tunnel", "steep"}
    if slots != tables:
        raise ValueError(f"{page} has places for {', '.join(sorted(slots)) or 'no tables'}, but the campaign makes {', '.join(sorted(tables))}")
    return text


def write_report(docs: Path, tables: dict[str, str], figures: dict[str, Any]) -> None:
    """Replace the tables between the marks in ``validation.md``, and the figures."""
    text = _SLOT.sub(lambda m: m[1] + tables[m[2]] + m[3], read_page(docs))
    (docs / "validation.md").write_text(text, encoding="utf-8")
    (docs / "figures").mkdir(exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(docs / "figures" / f"{name}.png", dpi=110, facecolor="white")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m ember_sim.validation.campaign", description="Fly the recorded flights with Ember, OpenRocket and RocketPy.")
    parser.add_argument("flights", nargs="*", metavar="FLIGHT",
                        help="fly only these, for example 'astra lince', and print their numbers instead of renewing docs/validation.md")
    args = parser.parse_args(argv)
    try:
        cases, openrocket = [load_case(key) for key in args.flights] or load_dataset(), find_openrocket()
        # Better to stumble now than after all flights.
        if find_spec("rocketpy") is None:
            raise ValueError("this comparison needs the rocketpy package: pip install rocketpy")
        if not args.flights:
            read_page(DOCS)
    except (KeyError, ValueError, OpenRocketNotFound) as e:
        raise SystemExit(str(e.args[0])) from None
    evaluations = evaluate(cases, openrocket, say=lambda text: print(text, flush=True))
    if args.flights:
        tables = [table(evaluations) for table in (apogee_table, time_table, height_table, speed_table, mechanics_table)]
        print("", *(t for t in tables if t.count("\n") > 1), sep="\n\n")       # without those that have nothing to say
        return
    print("Wind tunnels")
    write_report(DOCS, *report(evaluations, tunnel_predictions(TUNNEL, openrocket), steep_predictions(STEEP, openrocket)))
    print(f"Renewed {DOCS / 'validation.md'}. Its text quotes some of these numbers; read it again where a table has changed.")


if __name__ == "__main__":
    main()
