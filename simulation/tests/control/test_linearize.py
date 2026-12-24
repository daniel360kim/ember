"""The nominal climb and the linear models along it, against the nonlinear plant."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from control.flying import DT, F64, atlas, atlas_spec, nominal

from ember_sim.control.linearize import (
    ATTITUDE, AXIAL, DRIFT, RATE, SERVO, ServoObserver, burn_model, delay_taps, displaced, linearize, state_names, steered_window, vertical_flight,
)
from ember_sim.core.integrate import rk4_step
from ember_sim.core.math3d import quat_conj, quat_log, quat_mul
from ember_sim.core.state import S
from ember_sim.sim.adaptive import Event, integrate
from ember_sim.sim.loop import ActuatorChain
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import EnvironmentSpec, LaunchSpec
from ember_sim.spec.vehicle import Ignition, Structure


@pytest.fixture(scope="module")
def ideal():
    """Still air over an Earth that does not turn, where nothing disturbs the symmetry of the climb."""
    return compile_vehicle(atlas_spec(), EnvironmentSpec(earth_rotation=False), LaunchSpec(mode="pad"))


@pytest.fixture(scope="module")
def calm():
    return atlas()


@pytest.fixture(scope="module")
def windy():
    return atlas(6.0)


@pytest.fixture(scope="module")
def model(calm):
    return linearize(calm.plant, vertical_flight(calm, [0.4, 1.2, 2.2, 3.2]))


# --- nominal flight ------------------------------------------------------------------------


def test_nominal_climb_is_the_flight_of_a_rocket_that_happens_to_stay_upright(ideal):
    """Nothing tips the unstable Atlas over, so the adaptive integrator can fly it from the pad without control."""
    plant = ideal.plant
    ctx = plant.context(nominal(1), ignite=True)
    x0, u = plant.launch_state(ctx), torch.zeros(1, 2, dtype=F64)
    lift = Event("lift", lambda t, x, c: torch.where(c.on_rail > 0.5, x[:, 2:3] - x0[:, 2:3] - 1e-6, 1.0), +1)
    with torch.no_grad():
        flown = integrate(lambda t, x, c: plant(t, x, u, c), 0.0, x0, ctx, t_end=2.4, rtol=1e-5, dt_max=0.05, layout=plant.layout, events=[lift],
                          on_event=lambda t, x, c, fired: (x, c.replace(on_rail=torch.where(fired["lift"], 0.0, c.on_rail))), sample_dt=0.3).samples
    climb = vertical_flight(ideal, flown.t[:, 0].numpy()).state
    np.testing.assert_allclose(climb[:, 9], flown.x[:, 0, 9], atol=0.01)     # of 25 m/s
    np.testing.assert_allclose(climb[:, 2], flown.x[:, 0, 2], atol=0.01)     # of 28 m


def test_trim_holds_the_nose_up_in_wind(windy):
    f = vertical_flight(windy, np.linspace(0.3, 3.3, 7))
    out = windy.plant.evaluate(f.time, f.state, f.command, f.ctx)
    assert out.aero.moment_b[:, :2].norm(dim=-1).min() > 0.005, "the wind should push"
    assert out.omega_dot[:, :2].abs().max() < 2e-3
    assert 1.0 < math.degrees(f.command.abs().max()) < 5.0
    assert 3.0 < f.state[-1, 7] < 10.0, "the rocket drifts with the west wind"


def test_a_linkage_that_is_off_is_trimmed_as_well(windy):
    """The servos make up for what the vehicle file says about the linkage, so that the nozzle is where it always is."""
    off, times = atlas(6.0, spec=atlas_spec(zero_deg=(0.5, -0.3), travel=(1.8, 0.4))), np.linspace(0.3, 3.3, 7)
    f, plain = (vertical_flight(v, times) for v in (off, windy))
    np.testing.assert_allclose(off.plant.servo.nozzle(f.command, f.ctx.ep), plain.command, atol=1e-5)
    assert (f.command - plain.command).abs().max() > math.radians(0.5)
    np.testing.assert_allclose(linearize(off.plant, f).authority(), linearize(windy.plant, plain).authority() * [0.4, 1.8], rtol=1e-5)


def test_a_nozzle_at_its_stop_still_obeys():
    """This wind takes more than the nozzle has to hold the nose up. A model with a stuck nozzle would be no basis for a controller."""
    short = atlas(12.0, spec=atlas_spec(limit_deg=1.5))
    f = vertical_flight(short, [0.3, 3.3])
    assert math.degrees(f.command[1].abs().max()) == pytest.approx(1.5)
    m = linearize(short.plant, f)
    x, y = m.index(SERVO[2:])
    np.testing.assert_allclose([m.b[1, x, 0], m.b[1, y, 1]], m.b[0, x, 0], rtol=1e-6)


def test_steered_window_leaves_out_ignition_and_burnout(calm):
    start, end = steered_window(calm)
    motor = calm.configurations[0].mounts[0].motor
    inside = (motor.time > start) & (motor.time < end)
    assert np.trapezoid(motor.thrust[inside], motor.time[inside]) == pytest.approx(0.98 * motor.total_impulse, rel=5e-3)


# --- linear model ----------------------------------------------------------------------------


@pytest.mark.parametrize("vehicle", ["second order servo", "first order servo", "bending"])
def test_jacobians_against_finite_differences(vehicle):
    spec = atlas_spec(**({"model": "first_order"} if vehicle == "first order servo" else {}))
    if vehicle == "bending":
        spec.structure = Structure(flexible=True, frequency_hz=20.0)
    v = atlas(6.0, spec=spec)
    f = vertical_flight(v, [0.6, 2.5])
    # Away from the symmetric nominal flight, so that all couplings show.
    away = torch.zeros(2, f.state.shape[1] - 1, dtype=F64)
    away[:, [3, 4, 5, 9, 10, 11, 12, 13]] = torch.tensor([0.05, -0.03, 0.4, 0.2, 0.1, 0.5, 0.01, -0.02], dtype=F64)
    f = replace(f, state=displaced(f.state, away))
    m, h = linearize(v.plant, f), 1e-6

    n, w = away.shape[1], f.state[:, S.OMEGA]
    for j, name in enumerate(state_names(v.plant) + ("dx", "dy")):
        step, push = torch.zeros(2, n, dtype=F64), torch.zeros_like(f.command)
        (step if j < n else push)[:, j if j < n else j - n] = h
        up, down = (v.plant(f.time, displaced(f.state, s * step), f.command + s * push, f.ctx) for s in (1, -1))
        slope = (up - down) / (2 * h)
        # The attitude error turns with the difference in body rate, seen from axes that turn themselves.
        turn = (step[:, 9:12] - torch.linalg.cross(w, step[:, 3:6])) / h
        expected = torch.cat([slope[:, :3], turn, slope[:, 7:]], dim=-1).numpy()
        found = m.a[:, :, j] if j < n else m.b[:, :, j - n]
        np.testing.assert_allclose(found, expected, atol=1e-5 * max(1.0, np.abs(expected).max()), err_msg=name)


def test_linear_model_predicts_small_motions_of_the_plant(ideal):
    """Half a second from a small tilt while the nozzle moves. The rocket is unstable, so errors grow. Most
    of what is left comes from the curvature of the aerodynamics, so a tenth of the motion has far less of it."""
    plant, steps, size = ideal.plant, 50, torch.tensor([[1.0], [0.1]], dtype=F64)
    ticks = 1.8 + DT * np.arange(steps + 1)
    f = vertical_flight(ideal, ticks)
    command = 0.004 * np.stack([np.sin(9 * ticks), np.cos(7 * ticks)], axis=1)
    push = torch.zeros(1, 16, dtype=F64)
    push[0, [3, 4, 9, 10]] = torch.tensor([0.005, -0.003, 0.01, 0.02], dtype=F64)

    ctx = plant.context(nominal(2), ignite=True)
    ctx = ctx.replace(on_rail=torch.zeros_like(ctx.on_rail))
    x = displaced(f.state[[0, 0]], size * push)
    linear, z = linearize(plant, f).at(ticks[:-1] + DT / 2).discrete(DT), push[0].numpy()
    with torch.no_grad():
        for k in range(steps):
            u = f.command[k] + size * torch.as_tensor(command[k])
            x = rk4_step(lambda t, s: plant(t, s, u, ctx), f.time[[k, k]], x, DT)
            z = linear.a[k] @ z + linear.b[k] @ command[k]
    last = f.state[[-1, -1]]
    turn = quat_log(quat_mul(quat_conj(last[:, S.QUAT]), x[:, S.QUAT]))
    real = (torch.cat([x[:, S.POS] - last[:, S.POS], turn, x[:, 7:] - last[:, 7:]], dim=-1) / size).numpy()
    for names in (ATTITUDE, RATE, ("velocity_x", "velocity_y"), SERVO):
        i = linear.index(names)
        off = np.abs(real[:, i] - z[i]).max(axis=1) / np.abs(z[i]).max()
        assert off[1] < 0.01 and off[1] < max(0.4 * off[0], 1e-3), names


def test_the_atlas_tips_over_by_itself_and_its_authority_follows_the_thrust(windy):
    m = burn_model(windy, 12)
    tipping, authority = m.keep(ATTITUDE + RATE).a[:, 2, 0], m.authority()
    assert np.all(np.diff(tipping) > 0) and tipping[-1] > 40.0      # 1/s^2, grows with the dynamic pressure
    f = vertical_flight(windy, m.time)
    out = windy.plant.evaluate(f.time, f.state, f.command, f.ctx)
    by_hand = out.thrust.force_b[:, 2] * (out.mass.cg[:, 2] - windy.gimbal.pivot) / out.mass.inertia[:, 0, 0]
    # Swinging the motor out also moves the centre of mass, which adds a percent or two.
    np.testing.assert_allclose(authority[:, 0], by_hand, rtol=0.03)
    np.testing.assert_allclose(authority[:, 1], authority[:, 0], rtol=1e-3)


def test_interpolation_between_instants(model):
    mid = model.at([1.7, 9.0])
    np.testing.assert_allclose(mid.a[0], 0.5 * (model.a[1] + model.a[2]))
    np.testing.assert_allclose(mid.b[1], model.b[-1])


def test_delay_weights():
    np.testing.assert_allclose(delay_taps(0.0, 0.01), [1.0])
    np.testing.assert_allclose(delay_taps(0.02, 0.01), [0.0, 0.0, 1.0])
    np.testing.assert_allclose(delay_taps(0.012, 0.01), [0.0, 0.8, 0.2])


@pytest.mark.parametrize("delay", [0.0, 0.004, 0.01, 0.023])
def test_delay_states_reproduce_the_actuator_chain(model, delay):
    """The same commands into the chain of the closed loop and into the model that keeps them as states."""
    chain = ActuatorChain(None, dt=DT, compute_delay=delay)
    plain = model.without(AXIAL + DRIFT).discrete(DT)
    delayed = plain.with_delay(delay)
    x, z, memory = np.zeros(8), np.zeros(len(delayed.states)), chain.initial_memory(1, dtype=F64)
    for c in np.random.default_rng(1).normal(0, 0.02, (12, 2)):
        u, memory = chain(torch.as_tensor(c)[None], nominal(1), memory)
        x = plain.a[1] @ x + plain.b[1] @ u[0].numpy()
        z = delayed.a[1] @ z + delayed.b[1] @ c
    assert np.abs(x).max() > 0.01
    np.testing.assert_allclose(z[:8], x, atol=1e-12)


def test_integral_states_add_up_the_tilt(model):
    m = model.without(AXIAL + DRIFT).discrete(DT).with_integral()
    z, total = np.zeros(len(m.states)), 0.0
    z[0] = 0.01
    for _ in range(5):
        total, z = total + DT * z[0], m.a[0] @ z
    assert total > 5e-4 and z[m.states.index("integral_x")] == pytest.approx(total)


# --- servo observer ----------------------------------------------------------------------------


@pytest.mark.parametrize("servo", [dict(rate_limit_deg_s=100.0), dict(rate_limit_deg_s=40.0), dict(model="first_order", rate_limit_deg_s=60.0),
                                   dict(rate_limit_deg_s=None)])
def test_observer_tracks_the_servo_through_its_limits(servo):
    v = atlas(spec=atlas_spec(backlash_deg=0.0, **servo))
    motor, ep, late, h = v.plant.servo, nominal(1), v.spec.avionics.compute_delay, DT / 10
    chain = ActuatorChain(v.gimbal, dt=DT, compute_delay=late)
    observer = ServoObserver(burn_model(v, 2), v.gimbal, dt=DT, delay=v.gimbal.command_delay + late)
    memory, line = torch.zeros(1, observer.memory_size, dtype=F64), chain.initial_memory(1, dtype=F64)
    angle, swing, seen, real = torch.zeros(1, 2, dtype=F64), torch.zeros(1, 2, dtype=F64), [], []
    for jump in np.random.default_rng(2).uniform(-0.12, 0.12, (8, 1, 2)):   # beyond the stop at 5 degrees at times
        for _ in range(15):
            u, line = chain(torch.as_tensor(jump), ep, line)
            memory = observer(torch.as_tensor(jump), memory)
            for _ in range(10):
                faster = motor.rates(angle, swing, u, ep)
                middle = motor.rates(angle + 0.5 * h * faster[0], swing + 0.5 * h * faster[1], u, ep)
                angle, swing = angle + h * middle[0], swing + h * middle[1]
            seen.append(memory[0, :2].numpy())
            real.append(angle[0].numpy())
    seen, real = np.degrees(seen), np.degrees(real)
    assert np.abs(real).max() > 3.0
    assert np.abs(seen - real).max() < 0.1


# --- what cannot be designed for ---------------------------------------------------------------


def test_vehicles_that_cannot_be_steered_are_refused():
    fixed = atlas_spec()
    fixed.stages[0].motors[0].gimbal = None
    with pytest.raises(ValueError, match="no thrust vectoring"):
        burn_model(atlas(spec=fixed), 3)
    late = atlas_spec()
    late.stages[0].motors[0].ignition = Ignition(event="apogee")
    with pytest.raises(ValueError, match="lit by 'apogee'"):
        burn_model(atlas(spec=late), 3)
    with pytest.raises(ValueError, match="pivots above the centre of mass"):
        burn_model(atlas(spec=atlas_spec(pivot=0.6, moving_mass=0.0)), 3)


def test_design_does_not_depend_on_the_precision_of_the_vehicle(calm):
    single = atlas().to(torch.float32)
    a, b = (burn_model(v, 3).without(AXIAL + DRIFT) for v in (single, calm))
    assert single.plant.mass.air_mass.dtype == torch.float32, "the vehicle itself must stay as it was"
    np.testing.assert_allclose(a.a, b.a, atol=1e-3)
