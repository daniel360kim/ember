"""Whole flights against closed-form solutions, conservation laws and the promises of the simulator."""

import itertools
import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch
from flight_vehicles import G, chute, fly, motor, nominal, simulator, stage, vehicle

import ember_sim.sim.flight as flight_module
from ember_sim.control.base import Controller, Orders
from ember_sim.control.guidance import HoldLaunchAttitude
from ember_sim.control.guidance_base import HoldVertical
from ember_sim.core.constants import G0
from ember_sim.core.math3d import quat_error, quat_exp, quat_mul, quat_rotate
from ember_sim.dynamics.interfaces import NEVER
from ember_sim.dynamics.plant import Plant
from ember_sim.estimation.base import TruthEstimator
from ember_sim.estimation.mahony import MahonyEstimator
from ember_sim.geometry import build_geometry
from ember_sim.sensors.avionics import AvionicsSensors
from ember_sim.sensors.base import IdealSensors
from ember_sim.sim.adaptive import RK4, IntegrationError, integrate
from ember_sim.sim.flight import FlightStopped
from ember_sim.sim.loop import ActuatorChain, ClosedLoop
from ember_sim.sim.result import CHANNELS
from ember_sim.spec import AeroOptions, LaunchSpec, PhysicsOptions
from ember_sim.spec.vehicle import Avionics, Gimbal, Ignition, ReactionWheel


def names(flight):
    return [e.name for e in flight.events if e.name not in ("max_speed", "max_q")]


# --- closed-form flights ----------------------------------------------------------------------------


def rocket_equation(flight, exhaust_speed=1000.0):
    """Speed at burnout from the masses at liftoff and burnout, less gravity."""
    lift, out = flight.event("liftoff"), flight.event("burnout")
    before, after = (flight.data["mass"][np.searchsorted(flight.time, e.time)] for e in (lift, out))
    return lift.speed + exhaust_speed * math.log(before / after) - G * (out.time - lift.time)


def test_vertical_flight_in_vacuum():
    f = fly(vehicle(stage(motors=[motor()])))
    assert names(f) == ["ignition", "liftoff", "burnout", "apogee", "landing"]
    v, start, out = rocket_equation(f), f.data["altitude"][0], f.event("burnout")
    assert out.speed == pytest.approx(v, rel=1e-7)
    top = f.event("apogee")
    np.testing.assert_allclose([top.time - out.time, top.altitude - out.altitude], [v / G, v**2 / (2 * G)], rtol=1e-6)
    assert (f.summary["apogee"], f.summary["apogee_time"]) == (top.altitude, top.time)
    # It stands again on its tail; the centre of gravity has moved up, because the propellant is gone.
    down = f.event("landing")
    assert down.altitude == pytest.approx(start + f.data["cg"][-1] - f.data["cg"][0], abs=1e-6)
    assert down.speed == pytest.approx(math.sqrt(2 * G * (top.altitude - down.altitude)), rel=1e-7)


def test_mechanical_energy_is_conserved_after_burnout():
    """Tumbling included: thrust off the axis sets the rocket spinning."""
    sim = simulator(vehicle(stage(motors=[motor()])), physics=PhysicsOptions(aerodynamics=False), rtol=1e-8, atol=1e-10)
    f = sim.fly(nominal(thrust_offset=[1e-3, 0.0]))[0]
    d, coast = f.data, f.time >= f.event("burnout").time
    energy = 0.5 * d["mass"] * d["speed"] ** 2 + d["mass"] * G * d["altitude"] + 0.5 * (d["inertia"] * d["omega"] ** 2).sum(-1)
    assert np.abs(d["omega"][coast, 1]).min() > 1.0
    np.testing.assert_allclose(energy[coast], energy[coast][0], rtol=1e-6)


def test_error_follows_the_tolerance():
    for tol, allowed in ((1e-3, 1e-3), (1e-5, 1e-5), (1e-7, 1e-7)):     # m, of 88
        f = fly(vehicle(stage(motors=[motor()])), rtol=tol, atol=tol, stop="apogee")
        assert names(f)[-1] == "apogee" and math.isnan(f.summary["flight_time"])
        assert f.event("apogee").altitude - f.event("burnout").altitude == pytest.approx(rocket_equation(f) ** 2 / (2 * G), abs=allowed)


def test_fixed_steps():
    """Classic RK4 is an option: fourth order, one step length, and the same events."""
    spring = lambda t, x, c: torch.stack([x[:, 1], -x[:, 0]], dim=-1)  # noqa: E731
    errors = []
    for h in (0.1, 0.05):
        s = integrate(spring, 0.0, torch.tensor([[1.0, 0.0]], dtype=torch.float64), t_end=4.0, dt0=h, dt_max=h, method=RK4)
        assert int(s.steps[0]) == round(4 / h)
        errors.append(abs(float(s.x[0, 0]) - math.cos(4.0)))
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.1)
    spec, launch = vehicle(stage(motors=[motor(burn=0.4)])), LaunchSpec(mode="rail", elevation_deg=80)
    exact, fixed = (fly(spec, launch=launch, **kw) for kw in ({}, dict(integrator="rk4", dt=0.02)))
    assert names(fixed) == names(exact)
    np.testing.assert_allclose([e.time for e in fixed.events], [e.time for e in exact.events], atol=1e-7)


def test_coast_with_drag():
    """Quadratic drag in uniform air: time and height gained from burnout to apogee are known."""
    cd, rho = 0.6, 1.2
    f = fly(vehicle(stage(motors=[motor(burn=1.0)]), aero=AeroOptions(cd_override=cd)), rho=rho, stop="apogee",
            physics=PhysicsOptions(altitude_thrust=False, power_on_base_drag=False))
    out, top, m = f.event("burnout"), f.event("apogee"), f.data["mass"][-1]
    limit = math.sqrt(2 * m * G / (rho * cd * math.pi * 0.03**2))
    np.testing.assert_allclose(top.time - out.time, limit / G * math.atan(out.speed / limit), rtol=2e-5)
    np.testing.assert_allclose(top.altitude - out.altitude, limit**2 / (2 * G) * math.log(1 + (out.speed / limit) ** 2), rtol=2e-5)


def test_descent_under_a_parachute():
    """Dropped from rest; once the canopy is open, the speed follows the closed form with the added mass of the air."""
    rho, m = 1.2, 0.8
    drop = LaunchSpec(mode="free", height=100.0)
    sim = simulator(vehicle(stage(mass=m, parts=[chute()])), rho=rho, launch=drop, physics=PhysicsOptions(aerodynamics=False), output_rate=200)
    f = sim.fly(nominal())[0]
    assert names(f) == ["deploy", "landing"], "the top of its path is where it starts"
    mass, area = f.data["mass"][0], 0.8 * math.pi / 4
    limit = math.sqrt(2 * mass * G / (rho * area))
    assert f.summary["landing_speed"] == pytest.approx(limit, rel=1e-6)
    # From 2 G D c = 8 m of falling: t = sqrt(2 n D / g), standard gravity as in the module.
    open_at = math.sqrt(2 * 8.0 / G0)
    air = 1.068 * rho * 2 / 3 * math.pi * (1 / math.pi) ** 3
    late = (f.time > open_at) & (f.time < open_at + 1.0)
    t, v = f.time[late], f.data["speed"][late]
    decay = 2 * G / limit * mass / (mass + air)     # of (v - limit) / (v + limit)
    ratio = (v - limit) / (v + limit)
    np.testing.assert_allclose(ratio, ratio[0] * np.exp(-decay * (t - t[0])), atol=1e-4)


def test_start_in_mid_air():
    """Thrown toward the east, leaning. In vacuum the attitude stays, and the path is a parabola."""
    f = fly(vehicle(stage(parts=[chute()])), launch=LaunchSpec(mode="free", height=20.0, velocity=(3.0, 0.0, 15.0), elevation_deg=70, azimuth_deg=90))
    assert names(f) == ["apogee", "deploy", "landing"]
    d, lean = f.data, math.radians(20)
    np.testing.assert_allclose(d["position"][0], [d["cg"][0] * math.sin(lean), 0.0, 20.0 + d["cg"][0] * math.cos(lean)], atol=1e-12)
    np.testing.assert_allclose(d["tilt"], lean, atol=1e-6)
    up = f.event("apogee")
    np.testing.assert_allclose([up.time, up.altitude - d["altitude"][0]], [15.0 / G, 15.0**2 / (2 * G)], rtol=1e-9)
    assert f.summary["landing_east"] - d["position"][0, 0] == pytest.approx(3.0 * f.summary["flight_time"], rel=1e-9)
    assert d["altitude"][-1] == pytest.approx(d["cg"][0] * math.cos(lean), abs=1e-6), "the tail touches down first"


# --- what happens when ------------------------------------------------------------------------------


def test_channels_mean_what_they_say():
    rail = LaunchSpec(mode="rail", rail_length=1.0)
    f = fly(vehicle(stage(motors=[motor(burn=0.5)], parts=[chute()])), rho=1.2, physics=PhysicsOptions(), launch=rail, output_rate=25)
    assert set(CHANNELS) - set(f.data) == {"gimbal", "gimbal_command", "mount_rotation", "mount_tilt", "attitude_error", "nav_attitude_error", "nav_tilt_error", "nav_altitude", "nav_vertical_speed",
                                           "computer_state"}
    for name, values in f.data.items():
        parts = len(CHANNELS[name].components)
        assert values.shape == ((len(f.time), parts) if parts else (len(f.time),)) and np.isfinite(values).all(), name
    d, i = f.data, int(np.searchsorted(f.time, 0.45))       # off the rail, burning
    assert d["load_factor"][0] == pytest.approx(G), "an accelerometer on the pad reads one g"
    np.testing.assert_allclose(d["load_factor"], np.linalg.norm(d["acceleration"] + [0, 0, G], axis=1), atol=1e-9)
    assert d["mach"][i] == pytest.approx(d["speed"][i] / 340.3, rel=2e-3)
    np.testing.assert_allclose(d["dynamic_pressure"][i], 0.6 * d["speed"][i] ** 2, rtol=4e-3)
    assert d["mass"][i] * d["load_factor"][i] == pytest.approx(d["thrust"][i] - d["axial_force"][i], rel=2e-3), "drag points aft"
    np.testing.assert_allclose(d["stability"], (d["cg"] - d["cp"]) / 0.06, atol=1e-12)
    assert d["stability"][i] < 0, "without fins the centre of pressure lies ahead of the centre of gravity"


def test_samples_are_uniform_with_one_more_at_every_event():
    f = fly(vehicle(stage(motors=[motor(burn=0.5)], parts=[chute(delay=0.2)])), output_rate=20.0)
    uniform = 0.05 * np.arange(math.floor(20 * f.time[-1]) + 1)
    assert (np.diff(f.time) > 0).all() and np.abs(uniform[:, None] - f.time).min(1).max() < 1e-12
    for e in f.events:
        i = int(np.argmin(np.abs(f.time - e.time)))
        assert f.time[i] == e.time and f.data["altitude"][i] == pytest.approx(e.altitude) and f.data["speed"][i] == pytest.approx(e.speed), e.name
    assert len(uniform) < len(f.time) <= len(uniform) + len(f.events) + 2, "and at the two corners of the thrust curve"


def test_rail_exit():
    """Constant net force along a leaning rail, all but the first millisecond."""
    f = fly(vehicle(stage(motors=[motor(thrust=60.0)])), launch=LaunchSpec(mode="rail", rail_length=2.0, elevation_deg=80, azimuth_deg=90))
    assert names(f)[:3] == ["ignition", "liftoff", "rail_exit"]
    gone, start = f.event("rail_exit"), f.event("liftoff")
    i, m0 = int(np.searchsorted(f.time, gone.time)), f.data["mass"][0]
    travel = np.linalg.norm(f.data["position"][i] - f.data["position"][0]) - (f.data["cg"][i] - f.data["cg"][0])
    assert travel == pytest.approx(2.0, abs=1e-6), "the tail has moved by the length of the rail"
    dt = gone.time - start.time
    assert gone.speed == pytest.approx(1000 * math.log(m0 / f.data["mass"][i]) - G * math.sin(math.radians(80)) * dt, rel=2e-3)
    np.testing.assert_allclose(f.data["tilt"][:i], math.radians(10), atol=1e-9)
    assert f.data["position"][i, 0] > f.data["position"][0, 0] and abs(f.data["position"][i, 1]) < 1e-9, "azimuth 90 is east"


@pytest.mark.parametrize("launch", [LaunchSpec(mode="pad"), LaunchSpec(mode="rail")])
def test_a_rocket_too_heavy_for_its_motor_is_reported(launch):
    f = fly(vehicle(stage(mass=5.0, motors=[motor()], parts=[chute()])), launch=launch)
    assert names(f) == ["ignition", "burnout", "no_liftoff"]
    assert f.event("no_liftoff").detail == "thrust stayed below weight" and f.time[-1] == pytest.approx(2.0, abs=0.01)
    assert np.ptp(f.data["altitude"]) == 0.0 and math.isnan(f.summary["landing_speed"])


def test_a_vehicle_without_a_lit_motor_stays_where_it_is():
    f = fly(vehicle(stage(motors=[motor(ignition=Ignition(event="never"))])))
    assert names(f) == ["no_liftoff"] and f.event("no_liftoff").detail == "no motor is lit" and len(f.time) == 1
    f = fly(vehicle(stage(motors=[motor(ignition=Ignition(event="command"))])))
    assert any("'motor'" in w or "'main'" in w for w in f.warnings) and any("command" in w for w in f.warnings)


def test_a_rocket_that_stops_on_the_rail():
    f = fly(vehicle(stage(motors=[motor(burn=0.05)])), launch=LaunchSpec(mode="rail", rail_length=3.0))
    assert names(f) == ["ignition", "liftoff", "burnout", "no_liftoff"] and "slides back" in f.event("no_liftoff").detail
    assert f.time[-1] < 1.0


def test_liftoff_waits_until_thrust_exceeds_weight():
    """Thrust that rises over a second. On the pad nothing moves, off it everything does."""
    slow = motor(burn=3.0)
    slow.motor = slow.motor.model_copy(update={"time": [0.0, 1.0, 3.0], "thrust": [0.0, 30.0, 30.0]})
    for tol in (1e-3, 1e-7):
        f = fly(vehicle(stage(motors=[slow])), rtol=tol, atol=tol)
        lift = f.event("liftoff").time
        i = int(np.searchsorted(f.time, lift))
        assert 30.0 * lift == pytest.approx(f.data["mass"][i] * G, rel=1e-4)
        assert np.ptp(f.data["altitude"][:i]) == 0.0 and names(f)[-2:] == ["apogee", "landing"]
        assert f.summary["apogee"] > 40


# --- triggers -----------------------------------------------------------------------------------------


def hop(*parts, **kw):
    """Half a second of thrust in vacuum: burnout at 0.5 s and 3 m, apogee after 1.7 s at about 9 m."""
    return fly(vehicle(stage(motors=[motor(burn=0.5)], parts=parts)), **kw)


def test_recovery_triggers():
    f = hop(chute("time", name="timer", time=0.3, delay=0.1), chute("burnout", name="charge", delay=0.2), chute("apogee", name="top"),
            chute("altitude", name="low", altitude=5.0, delay=0.05), chute("altitude", name="high", altitude=500.0), chute("never", name="spare"))
    at, opened = {e.name: e.time for e in f.events}, {e.detail: e for e in f.events if e.name == "deploy"}
    assert opened.keys() == {"timer", "charge", "top", "low", "high"}
    expected = {"timer": at["liftoff"] + 0.4, "charge": at["burnout"] + 0.2, "top": at["apogee"], "high": at["apogee"]}    # it never gets to 500 m
    for name, time in expected.items():
        assert opened[name].time == pytest.approx(time, abs=2e-9), name
    v = math.sqrt(2 * G * (f.event("apogee").altitude - 5.0))
    assert opened["low"].altitude == pytest.approx(5.0 - v * 0.05 - G * 0.05**2 / 2, abs=1e-6)
    late = simulator(vehicle(stage(motors=[motor(burn=0.5)], parts=[chute()]))).fly(nominal(deploy_delay=0.3))[0]
    assert late.event("deploy").time == pytest.approx(late.event("apogee").time + 0.3, abs=2e-9)


def test_the_canopy_fills_by_the_speed_at_which_it_opens():
    """The force half way through tells how long the canopy takes, and so which speed the simulator gave it."""
    f = fly(vehicle(stage(motors=[motor(burn=0.5)], parts=[chute(delay=0.6)])), rho=1.2, physics=PhysicsOptions(aerodynamics=False), output_rate=100)
    start = f.event("deploy")
    assert start.speed == pytest.approx(0.6 * G, rel=1e-6)
    fill = 2 * 8.0 / (start.speed + math.sqrt(start.speed**2 + 2 * G0 * 8.0))
    i = int(np.searchsorted(f.time, start.time + 0.5 * fill))
    open_by, v, m = (f.time[i] - start.time) / fill, f.data["speed"][i], f.data["mass"][i]
    air = 1.068 * 1.2 * 2 / 3 * math.pi * (1 / math.pi) ** 3 * open_by**3
    pull = 0.6 * v**2 * 0.8 * math.pi / 4 * open_by**2
    assert f.data["acceleration"][i, 2] == pytest.approx((pull - m * G) / (m + air), rel=1e-6)


def test_mounts_that_follow_each_other():
    """A cluster: the second motor lights 0.3 s after the first has burnt out, a third on the way down."""
    f = fly(vehicle(stage(motors=[
        motor(burn=0.5, name="core"), motor(burn=0.4, name="late", ignition=Ignition(event="burnout", after="core", delay=0.3)),
        motor(burn=0.2, name="brake", ignition=Ignition(event="altitude", altitude=6.0, delay=0.1)),
        motor(name="top", burn=0.1, ignition=Ignition(event="apogee", delay=0.05))])))
    lit = {e.detail: e.time for e in f.events if e.name == "ignition"}
    out = {e.detail: e.time for e in f.events if e.name == "burnout"}
    assert lit["core"] == 0.0 and lit["late"] == pytest.approx(out["core"] + 0.3, abs=1e-9) and out["late"] - lit["late"] == pytest.approx(0.401, abs=1e-9)
    assert lit["top"] == pytest.approx(f.event("apogee").time + 0.05, abs=2e-9)
    below = next(e for e in f.events if e.name == "ignition" and e.detail == "brake")
    assert below.time > f.event("apogee").time and below.altitude < 6.0
    assert f.data["thrust"].max() == pytest.approx(30.0, rel=1e-6)


def test_a_motor_that_turns_the_fall_around():
    f = fly(vehicle(stage(motors=[motor(burn=0.4, name="first"), motor(burn=0.8, name="second", ignition=Ignition(event="apogee", delay=0.2))])))
    assert names(f) == ["ignition", "liftoff", "burnout", "apogee", "ignition", "burnout", "apogee", "landing"]
    tops = [e.altitude for e in f.events if e.name == "apogee"]
    assert tops[1] > tops[0] and f.summary["apogee"] == tops[1]


def test_triggers_that_cannot_work_are_explained():
    with pytest.raises(ValueError, match="'chute' waits for a burnout, but it is not clear of which motor"):
        simulator(vehicle(stage(parts=[chute("burnout")])))
    with pytest.raises(ValueError, match="'b' waits for the burnout of 'c', but the other motor mounts are called 'a'"):
        simulator(vehicle(stage(motors=[motor(name="a"), motor(name="b", ignition=Ignition(event="burnout", after="c"))])))
    with pytest.raises(ValueError, match="'a', 'b' wait for each other's burnout"):
        simulator(vehicle(stage(motors=[motor(name=name, ignition=Ignition(event="burnout", after=other)) for name, other in ("ab", "ba")])))


# --- stages --------------------------------------------------------------------------------------------


def two_stages(**booster):
    upper = stage("upper", length=0.5, mass=0.4, motors=[motor(burn=0.4, name="main", ignition=Ignition(event="burnout", delay=0.5))], parts=[chute()])
    lower = stage("booster", length=0.4, mass=0.5, nose=False, motors=[motor(thrust=50.0, burn=0.8, name="main")], **booster)
    return vehicle(upper, lower)


def test_a_two_stage_flight():
    f = fly(two_stages(separation=Ignition(event="burnout", delay=0.2)), physics=PhysicsOptions(aerodynamics=False), rtol=1e-6)
    events = [(e.name, e.detail) for e in f.events if e.name not in ("max_speed", "max_q")]
    assert events == [("ignition", "booster/main"), ("liftoff", ""), ("burnout", "booster/main"), ("separation", "booster"), ("ignition", "main"),
                      ("burnout", "main"), ("apogee", ""), ("deploy", "chute"), ("landing", "")]
    at = {e: f.events[i].time for i, e in enumerate(events)}
    assert at["separation", "booster"] == pytest.approx(at["burnout", "booster/main"] + 0.2)
    assert at["ignition", "main"] == pytest.approx(at["burnout", "booster/main"] + 0.5)
    assert any("'booster' is not followed" in w for w in f.warnings) and f.summary["burnout_time"] == at["burnout", "main"]


def test_separation_conserves_momentum():
    """A stack that tumbles through vacuum. What is known: its ballistic path from burnout on, and the mass properties of
    the booster built on its own. Together with the booster, the upper stage must carry the momentum of the stack."""
    spec = two_stages(separation=Ignition(event="burnout", delay=0.3))
    f = simulator(spec, physics=PhysicsOptions(aerodynamics=False), rtol=1e-9, atol=1e-10, stop="apogee").fly(nominal(thrust_offset=[2e-3, -1e-3]))[0]
    burnt, j = (int(np.searchsorted(f.time, f.event(k).time)) for k in ("burnout", "separation"))
    d, i, coast = f.data, j - 1, f.time[j] - f.time[burnt]
    axis = quat_rotate(torch.tensor(d["quaternion"][j:j + 1]), torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64))[0].numpy()
    turn = quat_rotate(torch.tensor(d["quaternion"][j:j + 1]), torch.tensor(d["omega"][j:j + 1]))[0].numpy()
    fall = np.array([0.0, 0.0, -G])
    stack_v = d["velocity"][burnt] + fall * coast
    stack_r = d["position"][burnt] + d["velocity"][burnt] * coast + fall * coast**2 / 2
    assert np.linalg.norm(turn) > 1.0

    booster, case = build_geometry([spec.stages[1]]).airframe, spec.stages[1].motors[0].motor
    m = booster.mass + case.total_mass - case.propellant_mass
    cg = (booster.mass * booster.cg[2] + (m - booster.mass) * case.length / 2) / m
    assert d["mass"][i] == pytest.approx(d["mass"][j] + m, rel=1e-12)
    np.testing.assert_allclose(d["position"][j], stack_r + (0.4 + d["cg"][j] - d["cg"][i]) * axis, atol=1e-8)
    dropped_v = stack_v + np.cross(turn, (cg - d["cg"][i]) * axis)
    np.testing.assert_allclose(d["mass"][j] * d["velocity"][j] + m * dropped_v, d["mass"][i] * stack_v, atol=1e-7)
    assert np.linalg.norm(d["velocity"][j] - stack_v) > 0.1, "the upper stage is flung off"


# --- batches --------------------------------------------------------------------------------------------


def test_a_batch_flies_like_its_members_alone():
    """Rockets that lift off late or not at all, tumble, and separate before or after they pass the top."""
    spec = two_stages(separation=Ignition(event="burnout", delay=1.5))
    sim = simulator(spec, rho=1.2, wind=(3.0, 0.0, 0.0), physics=PhysicsOptions(aerodynamics=False), rtol=1e-4, atol=1e-5, t_max=4.0)
    column = lambda *values: torch.tensor(values, dtype=torch.float64).reshape(4, -1)  # noqa: E731
    ep = nominal(4, thrust_scale=column(1.0, 0.2, 0.5, 1.05), thrust_offset=column(0, 0, 0, 0, 0, 0, 5e-4, 0), ignition_delay=column(0, 0, 0.123, 0.05))
    together = sim.fly(ep)
    assert [f.event("no_liftoff") is not None for f in together] == [False, True, False, False]
    order = [[n for n in names(f) if n in ("apogee", "separation")] for f in together]
    assert order[0][0] == "separation" and order[2][0] == "apogee"
    for i, mine in enumerate(together):
        alone = sim.fly(ep.index([i]))[0]
        assert [(e.name, e.detail) for e in mine.events] == [(e.name, e.detail) for e in alone.events] and mine.warnings == alone.warnings
        np.testing.assert_allclose([e.time for e in mine.events], [e.time for e in alone.events], atol=1e-8)
        assert mine.data.keys() == alone.data.keys() and mine.parameters == alone.parameters
        for name in alone.data:
            np.testing.assert_allclose(mine.data[name], alone.data[name], rtol=1e-7, atol=1e-7, err_msg=name)
    assert together[1].parameters == {"thrust_scale": 0.2}


def test_a_rocket_that_cannot_be_integrated_does_not_stop_the_others():
    sim = simulator(vehicle(stage(motors=[motor(burn=0.5)])))
    ep = nominal(3, thrust_scale=torch.tensor([[1.0], [math.nan], [1.1]]))
    good, bad, better = sim.fly(ep)
    assert names(bad) == ["failed"] and "the integration failed" in bad.warnings[-1] and len(bad.time) == 0
    assert names(good)[-1] == names(better)[-1] == "landing" and better.summary["apogee"] > good.summary["apogee"]
    with pytest.raises(IntegrationError, match="not finite"):
        sim.fly(ep.index([1]))


def test_progress_and_stopping():
    seen = []
    sim = simulator(vehicle(stage(motors=[motor(burn=0.4)], parts=[chute()])), rho=1.2, physics=PhysicsOptions(aerodynamics=False), rtol=1e-4)
    f = sim.fly(nominal(), progress=lambda fraction, text: seen.append(fraction))[0]
    assert names(f)[-1] == "landing" and seen and seen == sorted(seen) and 0.0 <= seen[0] and seen[-1] <= 1.0
    with pytest.raises(FlightStopped):
        sim.fly(nominal(), should_stop=lambda: True)


def test_a_flight_can_be_stopped_between_two_samples(monkeypatch):
    """With tiny steps the next one may be minutes away."""
    monkeypatch.setattr(flight_module, "_LOOK_EVERY", 0.0)
    sim, looks = simulator(vehicle(stage(motors=[motor()])), dt_max=1e-6, t_max=1e-4), itertools.count()
    with pytest.raises(FlightStopped):
        sim.fly(nominal(), should_stop=lambda: next(looks) == 50)


def test_the_end_of_patience():
    f = fly(vehicle(stage(motors=[motor()])), t_max=4.0)
    assert names(f)[-1] == "timeout" and f.time[-1] == 4.0 and "simulation.t_max" in f.warnings[-1]
    f = fly(vehicle(stage(motors=[motor()])), t_max=4.0, stop="time")
    assert names(f)[-1] == "burnout" and f.time[-1] == 4.0 and not f.warnings
    f = fly(vehicle(stage(motors=[motor()])), stop="burnout")
    assert names(f)[-1] == "burnout" and f.time[-1] == f.event("burnout").time


def test_single_precision():
    single = simulator(vehicle(stage(motors=[motor(burn=0.5)], parts=[chute()])), rho=1.2, physics=PhysicsOptions(aerodynamics=False), rtol=1e-4, atol=1e-5)
    double = single.fly(nominal())[0]
    single.vehicle.to(dtype=torch.float32)
    f = single.fly(nominal().to(torch.float32))[0]
    assert names(f) == names(double) and f.summary["apogee"] == pytest.approx(double.summary["apogee"], rel=1e-3)


# --- under control ----------------------------------------------------------------------------------------


class Pd(Controller):
    """dx torques about -y and dy about +x, so a body-frame error (ex, ey) needs u = (-ey, +ex)."""

    def __init__(self, channels=2):
        super().__init__()
        self.channels, self.ticks = channels, []

    def forward(self, nav, ref, memory):
        self.ticks.append(nav.time[:, 0].tolist())
        torque = 0.4 * quat_error(nav.quat, ref.quat)[:, :2] - 0.03 * nav.omega[:, :2]
        roll = -0.02 * nav.omega[:, 2:3].expand(-1, self.channels - 2)
        return torch.cat([-torque[:, 1:], torque[:, :1], roll], dim=-1), memory


def steered(burn=1.0, *, channels=2, **spec):
    """The controller of a test vehicle with a gimbal, and a function that makes its simulator."""
    gimbal, controller = Gimbal(pivot=0.05, limit_deg=8, time_constant=0.02), Pd(channels)
    v = vehicle(stage(motors=[motor(burn=burn, gimbal=gimbal)], parts=[chute(delay=0.5)]), **spec)
    loop = ClosedLoop(sensors=IdealSensors(), estimator=TruthEstimator(), guidance=HoldVertical(),
                      chain=ActuatorChain(gimbal, channels=channels, dt=0.01, compute_delay=0.004), controller=controller)
    return controller, lambda **kw: simulator(v, loop=loop, rho=1.2, physics=PhysicsOptions(aerodynamics=False), rtol=1e-5, atol=1e-6, **kw)


def test_the_flight_computer_steers_until_burnout(monkeypatch):
    controller, make = steered()
    evaluations, integrate = [], flight_module.integrate

    def spy(*args, **kw):
        solution = integrate(*args, **kw)
        evaluations.append(solution.evaluations)
        return solution

    monkeypatch.setattr(flight_module, "integrate", spy)
    calls, evaluate = [], Plant.evaluate
    monkeypatch.setattr(Plant, "evaluate", lambda *args: (calls.append(1), evaluate(*args))[1])
    f = make(stop="apogee").fly(nominal(launch_tilt=[0.1, -0.05]))[0]
    d, out = f.data, f.event("burnout").time
    np.testing.assert_allclose(np.array(controller.ticks)[:, 0], 0.01 * np.arange(101), atol=1e-12)
    assert out == pytest.approx(1.001) and d["tilt"][0] == pytest.approx(math.hypot(0.1, 0.05), rel=0.01)
    burnt = int(np.searchsorted(f.time, out))
    assert d["tilt"][burnt] < 0.02
    np.testing.assert_allclose(d["attitude_error"][:burnt], d["tilt"][:burnt], atol=0.02)      # the reference is as old as the last tick
    assert np.abs(d["nav_altitude"][:burnt] - d["altitude"][:burnt]).max() < 0.01 * d["speed"].max() + 1e-9
    assert np.isnan(d["attitude_error"][burnt:]).all() and np.isnan(d["gimbal_command"][burnt:]).all() and np.isfinite(d["gimbal"]).all()
    # Besides the integrator: the launch attitude, the search for liftoff (3), one look at the start of every leg, the channels.
    assert len(calls) == sum(evaluations) + 1 + 3 + len(evaluations) + 1, "the sensors read what the integrator has just worked out"
    assert len(evaluations) == 3 and evaluations[2] < 700, "servos at rest let the integrator take long steps on the way down"


def test_nothing_goes_wrong_at_liftoff():
    """Thrust hardly balances weight there. Leaning pads, bent nozzles and gimbals at work must not look like a touchdown."""
    _, make = steered()
    rng = np.random.default_rng(0)
    draw = lambda size, columns: torch.as_tensor(rng.uniform(-size, size, (40, columns)))  # noqa: E731
    ep = nominal(40, launch_tilt=draw(0.1, 2), thrust_misalign=draw(0.02, 2), gimbal_bias=draw(0.05, 2), ignition_delay=draw(0.02, 1) + 0.02)
    for f in make(t_max=0.3, stop="time").fly(ep):
        assert names(f) == ["ignition", "liftoff"] and f.data["altitude"][-1] > f.data["altitude"][0] + 0.3


def test_a_compiled_right_hand_side_can_be_dropped_in():
    _, make = steered(burn=0.3)
    calls = Counter()

    def function(plant):
        def rhs(*args):
            calls["function"] += 1
            return plant(*args)
        return rhs

    class Everything:
        """Has the methods of ``dynamics.compiled.CompiledPlant``."""

        def __init__(self, plant):
            self.plant = plant

        def __call__(self, *args):
            calls["derivative"] += 1
            return self.plant(*args)

        def evaluate(self, *args):
            calls["output"] += 1
            return self.plant.evaluate(*args)

        def run(self, function, inputs, u, ctx, **structure):
            calls["step"] += 1
            return function(lambda t, x: self.plant(t, x, u, ctx), *inputs, **structure)

    plain, *others = (make(stop="burnout", **kw).fly(nominal(launch_tilt=[0.05, 0.0]))[0] for kw in ({}, {"rhs": function}, {"rhs": Everything}))
    for other in others:
        np.testing.assert_allclose(other.data["position"], plain.data["position"], atol=1e-12)
    ticks, restarts = 31, 10
    assert calls["function"] > 200 and calls["step"] > 31 and calls["output"] < ticks + restarts and calls["derivative"] < ticks + restarts


def test_an_estimator_may_watch_without_steering():
    gimbal = Gimbal(pivot=0.05, limit_deg=8)
    loop = ClosedLoop(sensors=IdealSensors(), estimator=TruthEstimator(), guidance=HoldVertical(), chain=ActuatorChain(gimbal))
    f = simulator(vehicle(stage(motors=[motor(burn=0.3, gimbal=gimbal)])), loop=loop, stop="apogee").fly(nominal(launch_tilt=[0.0, 0.03]))[0]
    burning = f.time < f.event("burnout").time
    np.testing.assert_allclose(f.data["nav_attitude_error"][burning], 0.0, atol=1e-6)
    np.testing.assert_allclose(f.data["attitude_error"][burning], 0.03, rtol=0.01)
    assert (f.data["gimbal"] == 0.0).all()


def test_a_filter_that_has_lost_the_heading_points_the_nose_no_worse():
    """No guidance asks for a roll angle, so an estimate that is turned about the long axis by 0.2 rad leaves the error of the attitude at the
    tilt, and has none of its own in it. Only the whole error of the filter knows."""
    class LostHeading(TruthEstimator):
        def forward(self, t, meas, x, memory):
            nav, memory = super().forward(t, meas, x, memory)
            twist = quat_exp(x.new_tensor([[0.0, 0.0, 0.2]]).expand(len(x), 3))
            return replace(nav, quat=quat_mul(nav.quat, twist)), memory

    gimbal = Gimbal(pivot=0.05, limit_deg=8)
    for guidance in (HoldVertical(), HoldLaunchAttitude()):
        loop = ClosedLoop(sensors=IdealSensors(), estimator=LostHeading(), guidance=guidance, chain=ActuatorChain(gimbal))
        f = simulator(vehicle(stage(motors=[motor(burn=0.3, gimbal=gimbal)])), loop=loop, stop="burnout").fly(nominal(launch_tilt=[0.0, 0.03]))[0]
        d, burning = f.data, f.time < f.event("burnout").time
        expected = d["tilt"][burning] if isinstance(guidance, HoldVertical) else 0.0
        np.testing.assert_allclose(d["attitude_error"][burning], expected, atol=1e-5)
        np.testing.assert_allclose(d["nav_tilt_error"][burning], 0.0, atol=1e-5)
        np.testing.assert_allclose(d["nav_attitude_error"][burning], 0.2, atol=1e-5)


def test_any_flight_of_a_batch_can_be_flown_again_alone():
    """With all its sensor noise, which belongs to its number and not to its place in the batch."""
    gimbal, avionics = Gimbal(pivot=0.05, limit_deg=8), Avionics()
    v = vehicle(stage(motors=[motor(burn=0.4, gimbal=gimbal)]))
    loop = ClosedLoop(sensors=AvionicsSensors(avionics, dt=0.01), estimator=MahonyEstimator(dt=0.01), guidance=HoldVertical(),
                      chain=ActuatorChain(gimbal), controller=Pd())
    sim, ep = simulator(v, loop=loop, rtol=1e-5, atol=1e-6, stop="burnout"), nominal(3, launch_tilt=0.03)
    batch = sim.fly(ep, seed=4, numbers=[16, 17, 18])
    alone = sim.fly(ep.index([1]), seed=4, numbers=[17])[0]
    for name in ("time", "position", "gimbal_command", "nav_attitude_error"):
        ours, theirs = (f.time if name == "time" else f.data[name] for f in (alone, batch[1]))
        np.testing.assert_allclose(ours, theirs, atol=1e-10, err_msg=name)
    assert np.abs(batch[0].data["gimbal_command"][5] - batch[1].data["gimbal_command"][5]).max() > 1e-6, "every flight has noise of its own"
    with pytest.raises(ValueError, match="2 flight numbers for 3 flights"):
        sim.fly(ep, numbers=[1, 2])


def test_a_wheel_is_driven_until_the_parachute_opens():
    controller, make = steered(burn=0.2, channels=3, reaction_wheel=ReactionWheel())
    f = make().fly(nominal())[0]
    assert np.array(controller.ticks).max() == pytest.approx(f.event("deploy").time, abs=0.01)


def test_a_separation_ends_the_control_loop():
    gimbal = Gimbal(pivot=0.05, limit_deg=8)
    upper = stage("upper", mass=0.4, motors=[motor(burn=0.3, name="top", ignition=Ignition(event="burnout", after="main", delay=0.4))], parts=[chute()])
    drops = Ignition(event="burnout", delay=0.1)
    spec = vehicle(upper, stage("booster", length=0.3, nose=False, motors=[motor(thrust=50.0, burn=0.5, gimbal=gimbal)], separation=drops))
    controller = Pd()
    loop = ClosedLoop(sensors=IdealSensors(), estimator=TruthEstimator(), guidance=HoldVertical(), chain=ActuatorChain(gimbal), controller=controller)
    f = simulator(spec, loop=loop, rtol=1e-5, atol=1e-6, stop="apogee").fly(nominal())[0]
    assert np.array(controller.ticks).max() <= f.event("separation").time and any("stops steering when 'booster' drops off" in w for w in f.warnings)
    with pytest.raises(ValueError, match="3 command channels but the vehicle 2"):
        simulator(spec, loop=ClosedLoop(sensors=IdealSensors(), estimator=TruthEstimator(), guidance=HoldVertical(), chain=ActuatorChain(gimbal, channels=3)))


# --- orders of the flight computer ---------------------------------------------------------------------------


class Officer(Controller):
    """Steers nothing. At the first tick at which ``when(nav)`` holds, it gives its orders for ``lead`` seconds later."""

    memory_size, states = 1, ("waits", "has spoken")

    def __init__(self, when, lead, *, recovery=False, ignition=False):
        super().__init__()
        self.when, self.lead, self.gives, self.ticks = when, lead, (recovery, ignition), []

    def initial_memory(self, batch, *, device=None, dtype=None):
        return torch.full((batch, 1), NEVER, device=device, dtype=dtype)

    def forward(self, nav, ref, memory):
        self.ticks.append(nav.time[:, 0].tolist())
        now = self.when(nav) & (memory >= NEVER)
        return nav.omega.new_zeros(len(nav.time), 2), torch.where(now, nav.time + self.lead, memory)

    def orders(self, memory):
        return Orders(*(memory if gives else None for gives in self.gives))

    def timeline(self, memory, row=0):
        given = memory[row].item()
        return [("waits", 0.0)] + ([("has spoken", given)] if given < NEVER else [])


def under_orders(spec, officer, **kw):
    """Ticks are 50 ms apart, which saves time and makes no difference to orders between them."""
    loop = ClosedLoop(sensors=IdealSensors(), estimator=TruthEstimator(), guidance=HoldVertical(), chain=ActuatorChain(None, dt=0.05), controller=officer)
    return simulator(spec, loop=loop, **kw)


def happened(flight):
    """Events of the rocket, without those of its flight computer."""
    return [e for e in flight.events if e.name not in ("flight_computer", "release")]


AT_HALF = lambda nav: nav.time > 0.495  # noqa: E731
THROWN = LaunchSpec(mode="free", height=12.0, velocity=(0.0, 0.0, 5.0))


@pytest.mark.parametrize("launch, lead", [(THROWN, 0.0033), (THROWN, -0.0042), (LaunchSpec(mode="pad"), 0.0033), (LaunchSpec(mode="rail"), 0.0033)])
def test_a_motor_lights_at_the_instant_of_the_order(launch, lead):
    """As if a clock had been set to that instant, on the pad as well. The mount's own delay counts from the order, and so
    does that of the igniter."""
    ep, instant = nominal(ignition_delay=0.02), 0.5 + lead
    ordered, timed = (stage(motors=[motor(burn=0.4, ignition=Ignition(event=event, delay=delay))]) for event, delay in (("command", 0.1), ("time", instant + 0.1)))
    officer = Officer(AT_HALF, lead, ignition=True)
    f, g = under_orders(vehicle(ordered), officer, launch=launch).fly(ep)[0], simulator(vehicle(timed), launch=launch).fly(ep)[0]
    assert f.event("ignition").time == pytest.approx(instant + 0.12, abs=1e-12) and f.warnings == g.warnings
    assert [(e.name, e.detail) for e in happened(f)] == [(e.name, e.detail) for e in g.events]
    np.testing.assert_allclose([e.time for e in happened(f)], [e.time for e in g.events], atol=1e-8)
    assert f.summary["landing_speed"] == pytest.approx(g.summary["landing_speed"], rel=1e-7)
    assert 0.0 < f.event("burnout").time - max(officer.ticks)[0] <= 0.05, "it steers until this motor is spent, too"


def test_a_canopy_opens_at_the_instant_of_the_order_even_if_that_has_passed():
    """The firmware runs ten times between two ticks, so its order may be older than the simulator's knowledge of it. At
    15 m/s a canopy that only started to open at the tick would be 0.2 m/s off after 0.3 s."""
    spec, timed = (vehicle(stage(parts=[trigger])) for trigger in (chute(delay=0.7), chute("time", time=0.4908)))
    drop = dict(rho=1.2, launch=LaunchSpec(mode="free", height=16.0, velocity=(0.0, 0.0, -10.0)), physics=PhysicsOptions(aerodynamics=False), output_rate=100)
    sim = under_orders(spec, officer := Officer(AT_HALF, -0.0092, recovery=True), **drop)
    f, exact = sim.fly(nominal())[0], simulator(timed, **drop).fly(nominal())[0]
    assert names(f) == ["flight_computer", "flight_computer", "release", "deploy", "landing"], "it does not wait for the delay after the apogee"
    assert f.event("release").time == f.event("deploy").time == exact.event("deploy").time == pytest.approx(0.4908)
    assert f.event("landing").time == pytest.approx(exact.event("landing").time, abs=1e-4)
    at = lambda flight, t: flight.data["velocity"][np.searchsorted(flight.time, t - 1e-9), 2]  # noqa: E731
    np.testing.assert_allclose([at(f, t) for t in (0.6, 0.8, 1.0)], [at(exact, t) for t in (0.6, 0.8, 1.0)], atol=1e-3)
    late = sim.fly(nominal(deploy_delay=0.25))[0]
    assert late.event("deploy").time == pytest.approx(0.4908 + 0.25, abs=1e-9), "the delay of the mechanism counts from the order"

    ticks = np.unique(np.round(np.concatenate(officer.ticks), 6))
    np.testing.assert_allclose(ticks, 0.05 * np.arange(len(ticks)), atol=1e-9)
    assert ticks[-1] > max(f.time[-1], late.time[-1]) - 0.0501, "it goes on down to the ground"


def test_who_never_orders_the_parachute_comes_down_without_it():
    never = lambda nav: nav.time < -1.0  # noqa: E731
    spec = vehicle(stage(motors=[motor(burn=0.5)], parts=[chute(name="main"), chute("altitude", name="backup", altitude=3.0)]))
    f = under_orders(spec, Officer(never, 0.0, recovery=True)).fly(nominal())[0]
    assert [e.detail for e in f.events if e.name == "deploy"] == ["backup"], "only what opens at the apogee is left to the flight computer"
    f = under_orders(vehicle(stage(motors=[motor(ignition=Ignition(event="command"))])), Officer(never, 0.0, ignition=True), t_max=0.3).fly(nominal())[0]
    assert names(f) == ["flight_computer", "timeout"], "a rocket that waits for the order stays on its pad"


def test_every_rocket_of_a_batch_has_orders_of_its_own():
    spec = vehicle(stage(motors=[motor(burn=0.5), motor(name="brake", burn=0.2, ignition=Ignition(event="command", delay=0.05))], parts=[chute()]))
    falls = lambda nav: (nav.velocity[:, 2:] < 0.0) & (nav.altitude < 6.0)  # noqa: E731
    sim = under_orders(spec, Officer(falls, 0.002, recovery=True, ignition=True), rho=1.2, physics=PhysicsOptions(aerodynamics=False), rtol=1e-4, atol=1e-5)
    ep = nominal(3, thrust_scale=torch.tensor([[1.0], [0.8], [1.1]]), deploy_delay=torch.tensor([[0.0], [0.1], [0.3]]))
    together = sim.fly(ep)
    lit = [next(e.time for e in f.events if e.detail == "brake") for f in together]
    assert max(lit) - min(lit) > 0.2
    for i, mine in enumerate(together):
        alone = sim.fly(ep.index([i]))[0]
        assert [(e.name, e.detail) for e in mine.events] == [(e.name, e.detail) for e in alone.events]
        np.testing.assert_allclose([e.time for e in mine.events], [e.time for e in alone.events], atol=1e-8)
        np.testing.assert_allclose(mine.data["position"], alone.data["position"], atol=1e-6)


def test_a_flight_shows_what_its_flight_computer_goes_through():
    f = under_orders(vehicle(stage(parts=[chute()])), Officer(AT_HALF, 0.0, recovery=True), launch=THROWN).fly(nominal())[0]
    said = [e for e in f.events if e.name == "flight_computer"]
    assert [(e.detail, e.time) for e in said] == [("waits", 0.0), ("has spoken", pytest.approx(0.5))]
    assert said[1].altitude == pytest.approx(f.data["altitude"][np.searchsorted(f.time, 0.5)], abs=1e-6) and said[1].speed == pytest.approx(5.0 - 0.5 * G)
    np.testing.assert_array_equal(f.data["computer_state"], (f.time >= 0.5 - 1e-12).astype(float))
    assert "computer_state" not in fly(vehicle(stage(motors=[motor(burn=0.5)]))).data


def test_a_flight_computer_goes_on_in_the_uppermost_stage(monkeypatch):
    """That is where it sits. When the booster drops off it has nothing to steer any more, but it still feels what the
    rocket does, at the same place of the airframe, and opens the parachute."""
    felt, sense = [], IdealSensors.forward
    monkeypatch.setattr(IdealSensors, "forward", lambda self, t, out, *args: (felt.append((float(t[0]), float(out.mass.cg[0, 2]))), sense(self, t, out, *args))[1])
    late = lambda nav: nav.time > 1.795  # noqa: E731
    f = under_orders(two_stages(separation=Ignition(event="burnout", delay=0.2)), Officer(late, 0.0, recovery=True), rtol=1e-5, atol=1e-6).fly(nominal())[0]
    drops, i = f.event("separation").time, int(np.searchsorted(f.time, 1.8))
    assert drops < 1.8 < f.event("apogee").time and f.event("deploy").time == pytest.approx(1.8, abs=1e-9)
    assert any("stops steering" in w for w in f.warnings) and f.data["computer_state"][-1] == 1.0
    centre = dict(felt)[max(t for t, _ in felt if t < 1.81)]
    assert centre == pytest.approx(f.data["cg"][i] + 0.4, abs=1e-6), "the station of the sensors counts from the tail of the booster, 0.4 m further down"


def test_whoever_lights_a_motor_that_does_not_wait_for_it_is_told():
    sim = under_orders(vehicle(stage(motors=[motor(burn=0.5)])), Officer(AT_HALF, 0.0, ignition=True))
    assert any("no motor waits for its command" in w for w in sim.warnings)
