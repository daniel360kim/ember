"""RocketPy as an oracle: the same rocket, air and rail flown by another simulator.

    flight = fly_case(load_case("andromeda"))
    flight.summary["apogee"], flight.data["altitude"]

RocketPy (MIT, ``pip install rocketpy``) has its own equations of motion, integrator, lift model,
rail and parachutes. It takes a drag curve as input: the team's, or Ember's own prediction, so
that a difference between two flights can be traced to the drag or to the rest.

What it cannot represent is refused: several stages or motors, thrust vectoring, a pad without a
rail. Some things it does in its own way, which matters when reading a comparison:

  * Drag depends on the Mach number alone, not on incidence or altitude.
  * Body tubes have no lift and no pitch damping, not even the lift that fins induce on them. This
    makes static margins smaller, for example 0.0 instead of 1.8 calibres for Valkyrie at liftoff.
  * A parachute is fully open at once, after its delay. There is no turbulence.
  * The roll damping of fins is too large by the ratio of fin area to body cross-section (version
    1.14.0). The roll rate of canted fins is therefore no reference.

Results are in Ember's conventions (docs/architecture.md) and in the form of Ember's simulator.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from ..aero import AeroDatabase, build_aero, static_coefficients
from ..core.constants import G0, P_SL, R_AIR
from ..environment import build_environment, profile_table
from ..geometry.build import BuiltGeometry, build_geometry
from ..geometry.fins import planform
from ..propulsion import MotorData, resolve_motor
from ..sim.result import Flight, FlightEvent
from ..sim.statistics import headline_numbers
from ..sim.vehicle import compass_direction
from ..spec.environment import EnvironmentSpec, LaunchSpec
from ..spec.vehicle import Airbrakes, Stage, VehicleSpec
from .dataset import BrakeSchedule, FlightCase

#: The nose cones that RocketPy knows, by family and shape parameter. The first of a family is what a blank parameter means.
_NOSES = {"conical": {0.0: "conical"}, "elliptical": {0.0: "elliptical"}, "ogive": {1.0: "ogive"}, "parabolic": {1.0: "parabolic"},
          "haack": {0.0: "vonkarman", 1 / 3: "lvhaack"}}
_TOP = 30000.0          # m above the site, end of the air table handed over


def fly_case(case: FlightCase, *, own_drag: bool = False, altitude_thrust: bool = True, stop: Literal["apogee", "landing"] = "landing") -> Flight:
    """Fly a recorded flight with RocketPy, with the team's drag curve or, for ``own_drag``, with Ember's."""
    return fly(case.vehicle, case.environment, case.launch, None if own_drag else case.drag, brakes=case.about.airbrakes, altitude_thrust=altitude_thrust, stop=stop)


def fly(
    vehicle: VehicleSpec,
    environment: EnvironmentSpec,
    launch: LaunchSpec,
    drag: AeroDatabase | None = None,
    *,
    brakes: BrakeSchedule | None = None,
    altitude_thrust: bool = True,
    stop: Literal["apogee", "landing"] = "landing",
    rate: float = 50.0,
    base_dir: Path | None = None,
) -> Flight:
    """Fly a single-stage rocket from a rail.

    Args:
        drag: samples of the drag coefficient at zero incidence, against Mach number. None takes the
            prediction of Ember's engineering model.
        brakes: how far the airbrakes of the vehicle are open, against time.
        altitude_thrust: add the pressure thrust that the motor gains above sea level.
        rate: samples per second in the result.
        base_dir: folder that relative file references in the vehicle start from.
    """
    try:
        import rocketpy
    except ImportError:
        raise ImportError("flying with RocketPy needs the rocketpy package: pip install rocketpy") from None

    if len(vehicle.stages) > 1 or launch.mode != "rail":
        raise ValueError("RocketPy is used here for single-stage rockets launched from a rail")
    stage, built = vehicle.stages[0], build_geometry(vehicle.stages, base_dir=base_dir)
    if len(stage.motors) != 1 or stage.motors[0].positions != [(0.0, 0.0)] or stage.motors[0].gimbal is not None:
        raise ValueError("RocketPy flies one fixed motor on the centreline; this vehicle has something else")
    mount = stage.motors[0]
    motor = resolve_motor(mount.motor, base_dir)
    motor = replace(motor, exit_diameter=mount.nozzle_exit_diameter or motor.exit_diameter)

    height = np.append(np.arange(-100.0, 5000.0, 50.0), np.arange(5000.0, _TOP, 250.0))
    air = profile_table(build_environment(environment), height)
    drag_curves = _given_drag(drag, built) if drag is not None else _own_drag(built, motor, environment.site.elevation)
    rocket = _rocket(rocketpy, vehicle, built, motor, mount.station, drag_curves, altitude_thrust)
    if brakes is not None:
        _add_brakes(rocket, vehicle.airbrakes, brakes)
    flight = rocketpy.Flight(
        rocket, _environment(rocketpy, environment, air), rail_length=launch.rail_length + _ahead_of_nozzle(rocket),
        inclination=launch.elevation_deg, heading=launch.azimuth_deg, terminate_on_apogee=stop == "apogee",
    )
    # RocketPy starts with its reference point on the ground, Ember with the aft end there.
    start = compass_direction(launch.elevation_deg, launch.azimuth_deg) * float(rocket.center_of_mass(0.0)) + [0.0, 0.0, launch.height]
    return _result(flight, start - [0.0, 0.0, environment.site.elevation], air, motor.burn_time, rate)


# --- input --------------------------------------------------------------------------------


def _environment(rocketpy: Any, spec: EnvironmentSpec, air: dict[str, np.ndarray]) -> Any:
    out = rocketpy.Environment(latitude=spec.site.latitude_deg, longitude=spec.site.longitude_deg, elevation=spec.site.elevation,
                               gravity=G0 if spec.gravity == "constant" else None, max_expected_height=spec.site.elevation + _TOP)
    if not spec.earth_rotation:
        out.earth_rotation_vector = [0.0, 0.0, 0.0]
    virtual_temperature = air["pressure"] / (R_AIR * air["density"])    # gives moist air its density and speed of sound
    curves = {"pressure": air["pressure"], "temperature": virtual_temperature, "wind_u": air["wind_east"], "wind_v": air["wind_north"]}
    out.set_atmospheric_model(type="custom_atmosphere", **{k: np.column_stack([air["altitude"], v]) for k, v in curves.items()})
    return out


def _own_drag(built: BuiltGeometry, motor: MotorData, altitude: float) -> tuple[np.ndarray, np.ndarray]:
    """Ember's prediction as (Mach number, coefficient), with the motor off and on. ``altitude`` sets the Reynolds number."""
    mach, model = np.linspace(0.02, 3.0, 150), build_aero(built.geometry)
    exhaust = 0.25 * math.pi * motor.exit_diameter**2
    off, on = (static_coefficients(model, mach, 0.0, altitude=altitude, exhaust_area=area)["ca"] for area in (0.0, exhaust))
    return np.column_stack([mach, off]), np.column_stack([mach, on])


def _given_drag(drag: AeroDatabase, built: BuiltGeometry) -> tuple[np.ndarray, np.ndarray]:
    """The same from samples, which may not tell whether the motor was on."""
    scale = drag.ref_area / built.geometry.ref_area
    off, on = (np.array(sorted((p.mach, p.ca * scale) for p in drag.points if p.power_on == powered and p.alpha == 0.0)) for powered in (False, True))
    return off, on if len(on) else off


def _linear(curve: np.ndarray) -> Callable[[float], float]:
    """A function for RocketPy, which would put a spline through a list of points."""
    return lambda mach: float(np.interp(mach, curve[:, 0], curve[:, 1]))


def _rocket(rocketpy: Any, vehicle: VehicleSpec, built: BuiltGeometry, motor: MotorData, station: float, drag: tuple[np.ndarray, np.ndarray], altitude_thrust: bool) -> Any:
    """Positions are stations from the aft end, as in Ember."""
    m, stage = built.airframe, vehicle.stages[0]
    out = rocketpy.Rocket(
        radius=0.5 * built.geometry.ref_diameter, mass=m.mass, inertia=tuple(m.inertia[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))),
        power_off_drag=_linear(drag[0]), power_on_drag=_linear(drag[1]), center_of_mass_without_motor=float(m.cg[2]), coordinate_system_orientation="tail_to_nose",
    )
    out.add_motor(_motor(rocketpy, motor, altitude_thrust), position=station)
    add_surfaces(out, stage, built)
    opening = sorted((i for i in built.recovery if i.trigger.event != "never"), key=lambda i: (i.trigger.event == "altitude", -i.trigger.altitude))
    for item, area in zip(opening, np.cumsum([i.cd_area for i in opening])):    # an open parachute takes the place of the one before it
        on = item.trigger
        trigger = {"apogee": "apogee", "altitude": on.altitude, "time": ("time", on.time), "burnout": ("time", motor.burn_time)}[on.event]
        out.add_parachute(item.name, cd_s=area, trigger=trigger, sampling_rate=100, lag=on.delay)
    return out


def _motor(rocketpy: Any, motor: MotorData, altitude_thrust: bool) -> Any:
    """The propellant becomes a full cylinder with the mass, CG and inertia it has at ignition."""
    mass = motor.propellant_mass
    transverse, axial = motor.prop_inertia[0] / mass
    return rocketpy.GenericMotor(
        thrust_source=np.column_stack([motor.time, motor.thrust]).tolist(), burn_time=motor.burn_time, propellant_initial_mass=mass,
        chamber_radius=math.sqrt(2.0 * axial), chamber_height=math.sqrt(12.0 * transverse - 6.0 * axial), chamber_position=float(motor.prop_cg[0]),
        dry_mass=motor.case_mass, center_of_dry_mass_position=motor.case_cg, dry_inertia=(motor.case_inertia[0], motor.case_inertia[0], motor.case_inertia[1]),
        nozzle_radius=0.5 * motor.exit_diameter, nozzle_position=0.0, coordinate_system_orientation="nozzle_to_combustion_chamber",
        reference_pressure=P_SL if altitude_thrust else None,
    )


def add_surfaces(rocket: Any, stage: Stage, built: BuiltGeometry) -> None:
    """Give a ``rocketpy.Rocket`` the nose, the transitions, the fins and the rail buttons of a stage."""
    for c in stage.body:
        aft, fore = built.stations[c.name]
        if c.type == "nose_cone":
            rocket.add_nose(length=c.length, kind=_nose_kind(c.shape, c.shape_param), position=fore, base_radius=0.5 * c.diameter)
        elif c.type == "transition":
            rocket.add_tail(top_radius=0.5 * c.fore_diameter, bottom_radius=0.5 * c.aft_diameter, length=c.length, position=fore)
    for f in built.geometry.fins:
        where = {"n": f.count, "position": f.z_root_le, "radius": f.body_radius, "cant_angle": math.degrees(f.cant)}
        shape = next(p.shape for p in stage.parts if p.name == f.name)
        if shape == "trapezoidal":
            rocket.add_trapezoidal_fins(root_chord=f.root_chord, tip_chord=f.tip_chord, span=f.span, sweep_length=f.sweep, **where)
        elif shape == "elliptical":
            rocket.add_elliptical_fins(root_chord=f.root_chord, span=f.span, **where)
        else:
            foot = planform(f, built.geometry.radius)[len(f.outline):][:1]      # of the trailing edge, where the body narrows
            corners = np.vstack([f.outline, foot, f.outline[:1]])               # closed, or RocketPy leaves out the last triangle
            rocket.add_free_form_fins(shape_points=[tuple(p) for p in corners], **where)
    for p in stage.parts:
        if p.type == "rail_buttons":
            aft, fore = built.stations[p.name]
            rocket.set_rail_buttons(fore - 0.5 * p.diameter, aft + 0.5 * p.diameter)


def _nose_kind(shape: str, param: float | None) -> str:
    members = _NOSES.get(shape, {})
    if param is None or shape in ("conical", "elliptical"):     # those two have no parameter
        param = next(iter(members), 0.0)
    kind = next((kind for value, kind in members.items() if abs(param - value) < 2e-3), None)
    if kind is None:
        raise ValueError(f"RocketPy has no nose cone of shape {shape!r} with parameter {param:g}")
    return kind


def _ahead_of_nozzle(rocket: Any) -> float:
    """Distance of the upper rail button from the nozzle, by which RocketPy shortens the rail."""
    if not len(rocket.rail_buttons):
        return 0.0
    lower, buttons = rocket.rail_buttons[0].position.z, rocket.rail_buttons[0].component
    return abs(lower + buttons.buttons_distance - rocket.nozzle_position)


def _add_brakes(rocket: Any, brakes: Airbrakes | None, schedule: BrakeSchedule) -> None:
    if brakes is None:
        raise ValueError("there is a schedule for airbrakes, but the vehicle has none")

    def follow(time, sampling_rate, state, history, observed, interactive):
        interactive.deployment_level = float(np.interp(time, schedule.time, schedule.deployment))

    rocket.add_air_brakes(lambda deployment, mach: brakes.cd * deployment, follow, sampling_rate=50, reference_area=brakes.area)


# --- output -------------------------------------------------------------------------------


def _result(flight: Any, shift: np.ndarray, air: dict[str, np.ndarray], burnout: float, rate: float) -> Flight:
    """``shift`` takes RocketPy's positions to the pad frame."""
    solution = np.array(flight.solution)
    _, last = np.unique(solution[::-1, 0], return_index=True)
    solution = solution[::-1][last]             # one row per instant, the latest where a phase begins
    t, path = solution[:, 0], CubicHermiteSpline(solution[:, 0], solution[:, 1:4] + shift, solution[:, 4:7])
    marks = [("rail_exit", flight.out_of_rail_time, ""), ("burnout", burnout, ""), ("apogee", flight.apogee_time, ""),
             *(("deploy", when + chute.lag, chute.name) for when, chute in flight.parachute_events), ("landing", t[-1], "")]
    marks = sorted((m for m in marks if m[1] <= t[-1] and (m[0] != "landing" or t[-1] > flight.apogee_time)), key=lambda m: m[1])

    time = np.union1d(np.arange(0.0, t[-1], 1.0 / rate), [when for _, when, _ in marks])
    rest = np.column_stack([np.interp(time, t, column) for column in solution[:, 4:].T])
    velocity, scalar_first, omega = rest[:, :3], rest[:, 3:7], rest[:, 7:]
    quaternion = np.roll(scalar_first / np.linalg.norm(scalar_first, axis=1, keepdims=True), -1, axis=1)
    position = path(time)
    here = {k: np.interp(position[:, 2], air["height"], air[k]) for k in ("wind_east", "wind_north", "sound_speed", "density")}
    wind = np.column_stack([here["wind_east"], here["wind_north"], np.zeros(len(time))])
    airspeed = np.linalg.norm(velocity - wind, axis=1)
    data = {
        "position": position, "altitude": position[:, 2], "velocity": velocity, "speed": np.linalg.norm(velocity, axis=1), "vertical_speed": velocity[:, 2],
        "acceleration": np.column_stack([component(time) for component in (flight.ax, flight.ay, flight.az)]), "quaternion": quaternion,
        "tilt": np.arccos(np.clip(1.0 - 2.0 * (quaternion[:, 0] ** 2 + quaternion[:, 1] ** 2), -1.0, 1.0)), "omega": omega,
        "mach": airspeed / here["sound_speed"], "dynamic_pressure": 0.5 * here["density"] * airspeed**2, "wind": wind,
    }
    events = [FlightEvent(name, float(when), float(np.interp(when, time, data["altitude"])), float(np.interp(when, time, data["speed"])), detail)
              for name, when, detail in marks]
    return Flight(time, data, events, headline_numbers(time, data, events))
