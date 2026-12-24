"""Calisto flown by RocketPy (MIT, developed independently) and by Ember.

Both get the same air, rail, thrust curve, masses, drag curve, normal-force slope, centre of
pressure and damping, so what is compared is the flight mechanics: equations of motion, variable mass, rail,
gravity and Coriolis, response to the wind, events and the descent under two parachutes.
"""

import math

import numpy as np
import pytest
import torch

from ember_sim.aero import AeroDatabase, AeroPoint, build_aero
from ember_sim.core.params import EpisodeParams
from ember_sim.core.types import AirState
from ember_sim.geometry import build_geometry
from ember_sim.io.v1_yaml import load_vehicle
from ember_sim.sim.flight import FlightSimulator
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import EnvironmentSpec, LaunchSpec, PhysicsOptions, SimulationSpec, Site, Wind

SITE, WIND, RAIL, ELEVATION = dict(latitude=32.99, longitude=-106.97, elevation=1400.0), 5.0, 4.0, 85.0
MACH, CD = (0.0, 0.3, 0.6, 0.8, 0.9, 1.0, 1.1, 1.3), (0.45, 0.42, 0.41, 0.43, 0.48, 0.62, 0.66, 0.60)
TAIL = -1.373       # RocketPy counts stations from the CG without motor


def drag(mach):
    return float(np.interp(mach, MACH, CD))


def rocketpy_flight(curve):
    """With the numbers of RocketPy's own test fixtures, which configs/vehicles/calisto.yaml is made from."""
    rocketpy = pytest.importorskip("rocketpy")
    air = rocketpy.Environment(**SITE)
    air.set_atmospheric_model(type="custom_atmosphere", wind_u=WIND, wind_v=0.0)
    motor = rocketpy.SolidMotor(
        thrust_source=[list(p) for p in zip(curve.time, curve.thrust)], burn_time=curve.time[-1], dry_mass=1.815, dry_inertia=(0.125, 0.125, 0.002),
        center_of_dry_mass_position=0.317, nozzle_radius=0.033, throat_radius=0.011, grain_number=5, grain_density=1815, grain_separation=0.005,
        grain_outer_radius=0.033, grain_initial_height=0.12, grain_initial_inner_radius=0.015, grains_center_of_mass_position=0.397, interpolation_method="linear")
    rocket = rocketpy.Rocket(radius=0.0635, mass=14.426, inertia=(6.321, 6.321, 0.034), power_off_drag=drag, power_on_drag=drag, center_of_mass_without_motor=0)
    rocket.add_motor(motor, position=TAIL)
    rocket.add_nose(length=0.55829, kind="vonkarman", position=1.160)
    rocket.add_tail(top_radius=0.0635, bottom_radius=0.0435, length=0.060, position=-1.313)
    rocket.add_trapezoidal_fins(4, span=0.100, root_chord=0.120, tip_chord=0.040, position=-1.168)
    # The drogue stays open next to the main one in Ember, while in RocketPy the main one replaces it.
    rocket.add_parachute("main", cd_s=11.0, trigger=800.0, sampling_rate=1000, lag=1.5)
    rocket.add_parachute("drogue", cd_s=1.0, trigger="apogee", sampling_rate=1000, lag=1.5)
    # Without rail buttons it leaves the rail all at once. With them RocketPy lets it tip about the lower one, which Ember does not model.
    return rocket, rocketpy.Flight(rocket=rocket, environment=air, rail_length=RAIL, inclination=ELEVATION, heading=0.0, rtol=1e-8, atol=1e-8)


def damping(rocket, aero) -> tuple[float, float]:
    """Moment against a turn off the rail at 5 degrees of incidence, over the rate of the turn (N m s): RocketPy's and Ember's. Ember has
    more, because its body adds to it, and the lift that fins induce on the body. No table of coefficients can change that."""
    speed, sound, density, rate = 30.0, 335.0, 1.07, 0.05
    cg, dry = float(rocket.center_of_mass(0)), float(rocket.center_of_dry_mass_position)
    arms = sum(float(s.clalpha(speed / sound)) * (rocket.surfaces_cp_to_cdm[s].z + dry - cg) ** 2 for s, _ in rocket.aerodynamic_surfaces)
    one, zero = torch.ones(2, 1, dtype=torch.float64), torch.zeros(2, 3, dtype=torch.float64)
    air = AirState(density * one, 86e3 * one, 279.0 * one, sound * one, 1.75e-5 * one, zero, zero)
    tilted, turning, centre = zero.clone(), zero.clone(), zero.clone()
    tilted[:, 0], tilted[:, 2] = speed * math.sin(math.radians(5.0)), speed * math.cos(math.radians(5.0))
    turning[:, 1], centre[:, 2] = torch.tensor([rate, -rate]), cg - TAIL
    moment = aero.loads(air, tilted, turning, centre, EpisodeParams.nominal(2, dtype=torch.float64), exhaust_area=0.0 * one).moment_b[:, 1]
    return 0.5 * density * speed * math.pi * rocket.radius**2 * arms, float(moment[1] - moment[0]) / (2.0 * rate)


def ember_flight(spec, rocket):
    geometry = build_geometry(spec.stages).geometry
    database = AeroDatabase.for_geometry(geometry)
    here = {"altitude": SITE["elevation"], "source": "table"}        # with the Reynolds number of the launch, where the incidence is large
    database.points = [AeroPoint(mach=m, alpha=0.0, ca=drag(m), cn=math.nan, cm=math.nan, **here) for m in np.unique([*np.linspace(0, 1.3, 27), *MACH])]
    for m in np.linspace(0.0, 0.95, 20):
        slope, cp = float(rocket.total_lift_coeff_der(m)), float(rocket.cp_position(m)) - TAIL
        database.points += [AeroPoint(mach=m, alpha=a, ca=math.nan, cn=slope * a, cm=slope * a * cp / geometry.ref_diameter, **here)
                            for a in np.radians([0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0])]
    site = Site(latitude_deg=SITE["latitude"], longitude_deg=SITE["longitude"], elevation=SITE["elevation"])
    air = EnvironmentSpec(site=site, wind=Wind(model="constant", speed=WIND, from_deg=270))
    launch = LaunchSpec(mode="rail", rail_length=RAIL, elevation_deg=ELEVATION, azimuth_deg=0.0)
    vehicle = compile_vehicle(spec, air, launch, physics=PhysicsOptions(altitude_thrust=False, power_on_base_drag=False), database=database)
    theirs, own = damping(rocket, build_aero(geometry, spec.aero))
    ep = EpisodeParams.nominal(1, dtype=torch.float64).replace(damping_scale=torch.full((1, 1), theirs / own, dtype=torch.float64))
    return FlightSimulator(vehicle, SimulationSpec(rtol=1e-4, atol=1e-5), launch).fly(ep)[0]


@pytest.mark.slow
def test_calisto_flies_as_in_rocketpy(root):
    spec = load_vehicle(root / "configs" / "vehicles" / "calisto.yaml")
    stage = spec.stages[0]
    stage.parts = [p for p in stage.parts if p.type != "rail_buttons"]     # their drag is off the axis
    spec.aero.laminar_fraction = 0.0        # or thin air makes the nose laminar, and the drag curve is no longer the same
    rocket, theirs = rocketpy_flight(stage.motors[0].motor)
    ours = ember_flight(spec, rocket)

    d, ground, dry, up = ours.data, SITE["elevation"], ours.data["cg"][-1], math.sin(math.radians(ELEVATION))
    north0 = dry * math.cos(math.radians(ELEVATION))        # RocketPy starts with the dry centre of mass at the origin
    out, top = (int(np.searchsorted(ours.time, ours.event(e).time)) for e in ("burnout", "apogee"))
    opened = [e.time for e in ours.events if e.name == "deploy"]
    pairs = {       # ours, theirs, allowed relative difference
        "mass": (d["mass"][0], rocket.total_mass(0), 1e-6),
        "centre of gravity": (d["cg"][0], rocket.center_of_mass(0) - TAIL, 1e-4),
        "rail exit speed": (ours.summary["rail_exit_speed"], theirs.out_of_rail_velocity, 2e-3),
        "speed at burnout": (d["speed"][out], theirs.speed(ours.time[out]), 1e-3),
        "height at burnout": (d["altitude"][out] - dry * up, theirs.z(ours.time[out]) - ground, 1e-3),
        "max speed": (ours.summary["max_speed"], theirs.max_speed, 1e-3),
        "max acceleration": (ours.summary["max_acceleration"], theirs.max_acceleration_power_on, 1e-3),
        "apogee": (ours.summary["apogee"] - dry * up, theirs.apogee - ground, 3e-3),
        "time of apogee": (ours.summary["apogee_time"], theirs.apogee_time, 3e-3),
        "east at apogee": (d["position"][top, 0], theirs.x(theirs.apogee_time), 0.015),
        "north at apogee": (d["position"][top, 1] - north0, theirs.y(theirs.apogee_time), 0.015),
        "drogue opens": (opened[0], theirs.parachute_events[0][0] + 1.5, 3e-3),
        "main opens": (opened[1], theirs.parachute_events[1][0] + 1.5, 0.01),
        "descent rate": (-ours.data["vertical_speed"][-1], abs(theirs.impact_velocity), 2e-3),
        "flight time": (ours.summary["flight_time"], theirs.t_final, 0.01),
        "east at landing": (ours.summary["landing_east"], theirs.x_impact, 0.015),
        "north at landing": (ours.summary["landing_north"] - north0, theirs.y_impact, 0.015),
    }
    off = {name: f"{a:.4f} instead of {b:.4f}, {100 * (a / b - 1):+.2f} %" for name, (a, b, allowed) in pairs.items() if abs(a / b - 1) > allowed}
    assert not off, off

    # Weathercocking off the rail: the first half periods of the oscillation about the axis across the wind.
    t = np.linspace(0.6, 3.2, 3000)
    zeros = []
    for rate in (np.interp(t, ours.time, d["omega"][:, 1]), np.array([theirs.w2(x) for x in t])):
        i = np.flatnonzero(np.diff(np.sign(rate)))
        zeros.append(t[i] - rate[i] * (t[1] - t[0]) / (rate[i + 1] - rate[i]))
    assert len(zeros[0]) >= 6
    np.testing.assert_allclose(zeros[0][:6], zeros[1][:6], rtol=0.01)
