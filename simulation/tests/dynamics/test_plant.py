"""The equations of motion against conservation laws and closed-form solutions."""

import math

import numpy as np
import pytest
import torch
from support.open_system import Motion, OpenSystem, cross
from support.reference_models import CylinderMotor, UniformEnvironment, rod_airframe

from ember_sim.core.integrate import rk4_step
from ember_sim.core.math3d import matvec, quat_exp, quat_rotate, quat_to_matrix
from ember_sim.core.params import EpisodeParams, param_slice
from ember_sim.core.state import S
from ember_sim.dynamics.actuators import GimbalServo
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import LaunchGuide, Plant
from ember_sim.geometry.model import MassItem
from ember_sim.propulsion import MotorBank, MotorLibrary
from ember_sim.sim.adaptive import integrate
from ember_sim.spec.vehicle import Gimbal, MotorMount

F64 = torch.float64


def make(env=None, motor=None, airframe=None, gimbal=None, mount=None, **kw):
    env, motor = env or UniformEnvironment(), motor or CylinderMotor(thrust=0.0)
    servo = GimbalServo(gimbal) if gimbal else None
    mm = MassModel(airframe or rod_airframe(), motor, pivot=gimbal.pivot if gimbal else None, mount=mount)
    return Plant(env, motor, mm, servo=servo, **kw)


def fly(plant, x, u, ctx, t_end, dt, record=None):
    t = torch.zeros(x.shape[0], 1, dtype=x.dtype)
    u_fn = u if callable(u) else (lambda t: u)
    for _ in range(round(t_end / dt)):
        if record:
            record(t, x)
        uu = u_fn(t)
        x = rk4_step(lambda tt, xx: plant(tt, xx, uu, ctx), t, x, dt)
        t = t + dt
    if record:
        record(t, x)
    return t, x


def start(plant, batch=1, **blocks):
    x = plant.layout.zeros(batch, dtype=F64)
    for name, v in blocks.items():
        x[:, getattr(S, name)] = torch.as_tensor(v, dtype=F64)
    return x


def angular_momentum_w(plant, t, x, u, ctx):
    """Total angular momentum about the CG in the world frame, swinging motor included."""
    out = plant.evaluate(t, x, u, ctx)
    d, dd = plant.servo.rates(x[:, S.GIMBAL], x[:, S.GIMBAL_RATE], u, ctx.ep)
    nozzle = x[:, S.GIMBAL] * ctx.ep.gimbal_gain + ctx.ep.gimbal_bias
    ms, ge = plant.mass(out.propulsion, nozzle, ctx.ep)
    h = plant._swing(ge, ms.cg, ms.mass, nozzle, d * ctx.ep.gimbal_gain, dd * ctx.ep.gimbal_gain)[0]
    return quat_rotate(x[:, S.QUAT], matvec(ms.inertia, x[:, S.OMEGA]) + h)


def test_free_fall_is_exact():
    plant = make(UniformEnvironment(g=9.81))
    x = start(plant, VEL=[1.0, 2.0, 30.0])
    _, x = fly(plant, x, torch.zeros(1, 2, dtype=F64), plant.context(EpisodeParams.nominal(1, dtype=F64)), 2.0, 0.1)
    np.testing.assert_allclose(x[0, S.POS], [2.0, 4.0, 60.0 - 0.5 * 9.81 * 4], atol=1e-10)


def test_torque_free_tumble_conserves_momentum_and_energy():
    plant = make()
    x = start(plant, OMEGA=[1.0, -2.0, 15.0], QUAT=quat_exp(torch.tensor([0.3, -0.2, 0.5], dtype=F64)))
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64))
    u, t0 = torch.zeros(1, 2, dtype=F64), torch.zeros(1, 1, dtype=F64)

    def invariants(x):
        inertia = plant.evaluate(t0, x, u, ctx).mass.inertia
        h = matvec(inertia, x[:, S.OMEGA])
        return quat_rotate(x[:, S.QUAT], h), (h * x[:, S.OMEGA]).sum()

    h0, e0 = invariants(x)
    err = []
    for dt in (0.01, 0.005):
        h1, e1 = invariants(fly(plant, x, u, ctx, 1.0, dt)[1])
        err.append(float((h1 - h0).norm() / h0.norm() + (e1 - e0).abs() / e0))
    assert err[1] < 1e-5
    assert err[0] / err[1] > 12, "RK4 error should fall about 16x when the step is halved"


@pytest.mark.parametrize("limits", [dict(rate_limit_deg_s=None), dict(rate_limit_deg_s=300.0)])
def test_swinging_motor_conserves_momentum_exactly(limits):
    """No external torque: whatever the gimbal does, the airframe must react equally."""
    gim = Gimbal(pivot=0.25, limit_deg=15, time_constant=0.02, damping_ratio=0.8, **limits)
    motor = CylinderMotor(thrust=0.0, prop_mass=0.4, case_mass=0.2, gimbaled=True)
    mount = MassItem("mount", 0.1, np.array([0, 0, 0.2]), np.diag([1e-4, 1e-4, 5e-5]))
    plant = make(motor=motor, gimbal=gim, mount=mount)
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64).replace(gimbal_gain=[0.95, 1.05]))
    x = start(plant, OMEGA=[0.8, -0.5, 2.0])
    cmd = lambda t: torch.tensor([[0.2 * math.sin(20 * float(t)), 0.15 * math.cos(13 * float(t))]], dtype=F64)  # noqa: E731
    t0 = torch.zeros(1, 1, dtype=F64)
    h0 = angular_momentum_w(plant, t0, x, cmd(t0), ctx)
    w0 = x[:, S.OMEGA].clone()
    t, x1 = fly(plant, x, cmd, ctx, 0.4, 0.001)
    h1 = angular_momentum_w(plant, t, x1, cmd(t), ctx)
    torch.testing.assert_close(h1, h0, rtol=1e-6, atol=1e-8)
    assert (x1[:, S.OMEGA] - w0).abs().max() > 0.05, "the gimbal should visibly disturb the airframe"
    torch.testing.assert_close(x1[:, S.VEL], torch.zeros(1, 3, dtype=F64), atol=1e-12, rtol=0)


def test_rocket_equation():
    motor = CylinderMotor(thrust=30.0, ve=1800.0, prop_mass=0.6)
    plant = make(motor=motor)
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True)
    burn = float(motor.burn_time[0])
    _, x = fly(plant, start(plant), torch.zeros(1, 2, dtype=F64), ctx, burn, burn / 200)
    m0, m1 = 1.0 + 0.1 + 0.6, 1.0 + 0.1
    # The last RK4 stage lands exactly on burnout and misses a sixth of the last step.
    assert float(x[0, 9]) == pytest.approx(1800.0 * math.log(m0 / m1), rel=1e-3)


def test_jet_damping_matches_quadrature():
    """Transverse spin of a coasting-in-vacuum, burning rocket: I w' = -(I' + mdot (L^2 + R^2/4)) w."""
    motor = CylinderMotor(thrust=1e-9, ve=1e-9 / 0.2, prop_mass=0.6, prop_len=0.4, exit_radius=0.03)
    plant = make(motor=motor)
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True)
    u, w0 = torch.zeros(1, 2, dtype=F64), 0.7
    t_end = 0.9 * float(motor.burn_time[0])
    ts = np.linspace(0, t_end, 201)
    rate = []
    for t in ts:
        ms = plant.evaluate(torch.tensor([[t]], dtype=F64), start(plant), u, ctx).mass
        arm = float(ms.cg[0, 2])
        rate.append(-(float(ms.inertia_rate[0, 0, 0]) + 0.2 * (arm**2 + 0.03**2 / 4)) / float(ms.inertia[0, 0, 0]))
    expected = w0 * math.exp(np.trapezoid(rate, ts))
    _, x = fly(plant, start(plant, OMEGA=[w0, 0, 0]), u, ctx, t_end, t_end / 100)
    assert float(x[0, S.OMEGA][0]) == pytest.approx(expected, rel=1e-6)
    assert expected < 0.8 * w0, "this geometry should damp strongly"


def lopsided_cluster():
    """An M1670 on a gimbal between two canted K300s off the axis, in an airframe without any symmetry."""
    library = MotorLibrary()
    gimbal = Gimbal(pivot=0.35, limit_deg=15, time_constant=0.03, damping_ratio=0.8, rate_limit_deg_s=None)
    core, outer = library.find("M1670"), library.find("K300")
    motors = MotorBank([(MotorMount(motor="M1670", station=0.02, gimbal=gimbal), core),
                        (MotorMount(motor="K300", station=-0.05, positions=[(0.12, 0.03), (-0.05, -0.14)], cant_deg=8.0), outer)], [0.0, 0.0])
    airframe = rod_airframe(mass=12.0, length=2.4, cg_z=1.3)
    airframe.cg = np.array([0.01, -0.02, 1.3])
    airframe.inertia = airframe.inertia + np.array([[0, 0.05, 0.1], [0.05, 0, -0.07], [0.1, -0.07, 0]])
    ring = MassItem("ring", 0.8, np.array([0, 0, 0.4]), np.diag([2e-3, 2e-3, 1e-3]))
    return make(UniformEnvironment(g=9.81), motors, airframe, gimbal, ring)


@pytest.mark.filterwarnings("ignore:.torch.jit.script. is deprecated:FutureWarning")    # torch's own, in jvp
@pytest.mark.parametrize("angle, slew, force_error, moment_error", [
    ((0.0, 0.0), (0.0, 0.0), 1e-12, 1e-3),
    ((0.10, -0.07), (0.0, 0.0), 1e-12, 1e-3),
    ((0.10, -0.07), (1.7, -1.4), 5e-4, 2e-2),       # 100 deg/s: here the exhaust drags on the nozzle, which the plant leaves out
])
def test_momentum_balance_of_the_burning_rocket(angle, slew, force_error, moment_error):
    """The plant against the balance for airframe, motors, propellant and gas written down body by body, for an arbitrary motion."""
    plant, ep, t = lopsided_cluster(), EpisodeParams.nominal(1, dtype=F64), torch.tensor(1.23, dtype=F64)
    x, u = start(plant, GIMBAL=angle, GIMBAL_RATE=slew), torch.tensor([[0.17, 0.09]], dtype=F64)
    turning, pushed = (v[0] for v in plant.servo.rates(x[:, S.GIMBAL], x[:, S.GIMBAL_RATE], u, ep))
    gimbal = torch.tensor(angle, dtype=F64)
    system = OpenSystem(plant, lambda s: gimbal + turning * (s - t) + pushed * (s - t) ** 2 / 2)
    quat = quat_exp(torch.tensor([[0.1, -0.2, 0.3]], dtype=F64))
    motion = Motion(t, torch.tensor([1.0, 2.0, 0.0], dtype=F64), quat_to_matrix(quat)[0], torch.tensor([3.0, -2.0, 25.0], dtype=F64), torch.tensor([0.8, -1.1, 2.0], dtype=F64))
    centre = lambda t, origin, rot, *_: origin + rot @ system.centre(t)  # noqa: E731
    velocity = lambda *state: system.momentum(*state)[:3] / system.mass(state[0])  # noqa: E731
    now = (motion.t, motion.origin, motion.rot, motion.velocity, motion.omega)
    x = start(plant, POS=centre(*now), QUAT=quat, VEL=velocity(*now), OMEGA=motion.omega, GIMBAL=angle, GIMBAL_RATE=slew)
    out = plant.evaluate(t.reshape(1, 1), x, u, plant.context(ep, ignite=True))

    push, weight = motion.rot @ out.thrust.force_b[0], system.mass(t) * out.air.gravity_w[0]
    accel = system.accelerations(motion, push + weight, cross(x[0, S.POS], push + weight) + motion.rot @ out.thrust.moment_b[0])
    torch.testing.assert_close(out.xdot[0, S.POS], system.follow(centre, motion, accel), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(out.aux["v_air_b"][0], motion.rot.T @ motion.velocity + cross(motion.omega, system.centre(t)), rtol=1e-12, atol=1e-12)
    missing = system.mass(t) * (out.accel_w[0] - system.follow(velocity, motion, accel))
    assert missing.norm() < force_error * push.norm()
    inertia = out.mass.inertia[0]
    assert (inertia @ (out.omega_dot[0] - accel[1])).norm() < moment_error * (inertia @ accel[1]).norm()


def test_inertia_rate_is_the_derivative_of_inertia():
    motor = CylinderMotor(thrust=30.0, prop_mass=0.6, aft=(0.02, -0.01, 0.05), count=2)
    plant = make(motor=motor)
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True)
    u, h = torch.zeros(1, 2, dtype=F64), 1e-5
    at = lambda t: plant.evaluate(torch.tensor([[t]], dtype=F64), start(plant), u, ctx).mass  # noqa: E731
    a, b, mid = at(5.0 - h), at(5.0 + h), at(5.0)
    torch.testing.assert_close((b.inertia - a.inertia) / (2 * h), mid.inertia_rate, rtol=1e-6, atol=1e-9)
    torch.testing.assert_close((b.cg - a.cg) / (2 * h), mid.cg_rate, rtol=1e-6, atol=1e-9)


def test_gimbal_sign_convention():
    """+dx pushes the tail toward +x, so the nose pitches about -y; +dy pitches about +x."""
    motor = CylinderMotor(thrust=30.0, gimbaled=True)
    plant = make(motor=motor, gimbal=Gimbal(pivot=0.1, limit_deg=10))
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True)
    u, t = torch.zeros(1, 2, dtype=F64), torch.full((1, 1), 0.1, dtype=F64)
    out = plant.evaluate(t, start(plant, GIMBAL=[0.05, 0.0]), u, ctx)
    assert out.thrust.force_b[0, 0] > 0 and out.thrust.moment_b[0, 1] < 0
    out = plant.evaluate(t, start(plant, GIMBAL=[0.0, 0.05]), u, ctx)
    assert out.thrust.force_b[0, 1] > 0 and out.thrust.moment_b[0, 0] > 0


def test_pad_holds_until_thrust_exceeds_weight():
    guide = LaunchGuide((0, 0, 1.0), 0.0)
    u, t = torch.zeros(1, 2, dtype=F64), torch.full((1, 1), 0.1, dtype=F64)
    for thrust, lifts in ((5.0, False), (40.0, True)):
        plant = make(UniformEnvironment(g=9.81, wind=(5.0, 0, 0)), CylinderMotor(thrust=thrust), guide=guide)
        ctx = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True)
        out = plant.evaluate(t, plant.launch_state(ctx), u, ctx)
        assert (float(out.accel_w[0, 2]) > 0) == lifts
        assert float(out.omega_dot.abs().max()) == 0.0
        if not lifts:
            np.testing.assert_allclose(out.specific_force_b[0], [0, 0, 9.81], atol=1e-12)


@pytest.mark.parametrize("dtype", [F64, torch.float32])
def test_a_rocket_stands_still_on_its_pad(dtype):
    """Whatever its tilt and height, and while the gimbal swings the motor and with it the CG."""
    guide = LaunchGuide((0, 0, 1.0), 0.0, origin_w=(0.0, 0.0, 3.0))
    motor = CylinderMotor(thrust=30.0, gimbaled=True)
    plant = make(UniformEnvironment(g=9.81), motor, gimbal=Gimbal(pivot=0.0, limit_deg=10), guide=guide).to(dtype)     # swinging lowers the CG
    tilt = 0.02 * torch.randn(64, 2, dtype=dtype, generator=torch.Generator().manual_seed(0))
    ctx = plant.context(EpisodeParams.nominal(64, dtype=dtype).replace(launch_tilt=tilt))
    x0 = plant.launch_state(ctx)
    check = lambda t: 0.17 * torch.stack([torch.sin(25 * t), torch.cos(31 * t)], dim=-1)[:, 0]  # noqa: E731
    _, x = fly(plant, x0, check, ctx, 1.0, 0.01)
    lowered = 0.5 / 1.6 * 0.15 * (1 - math.cos(0.17 * math.sqrt(2)))
    assert float((x - x0)[:, S.POS].abs().max()) < 1.5 * lowered, "the CG may follow the motor down, the airframe may not"
    assert float(x[:, S.VEL].abs().max()) < 1e-3


def test_the_airframe_slides_at_the_speed_in_the_state_while_the_cg_drifts_through_it():
    f15 = MotorLibrary().find("F15")
    plant = make(UniformEnvironment(g=9.81), MotorBank([(MotorMount(motor="F15"), f15)], [0.0]), guide=LaunchGuide((0, 0, 1.0), 5.0))
    ctx, u = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True), torch.zeros(1, 2, dtype=F64)
    height, centre, speed = [], [], []

    def record(t, x):
        height.append(float(x[0, 2]))
        centre.append(float(plant.evaluate(t, x, u, ctx).mass.cg[0, 2]))
        speed.append(float(x[0, 9]))

    fly(plant, plant.launch_state(ctx), u, ctx, 0.6, 0.005, record)
    lifted = int(np.argmax(np.array(speed) > 0))
    assert 30 < lifted < 60 and np.ptp(height[:lifted]) == 0.0, "nothing moves until the thrust passes the weight"
    tail = np.array(height) - centre
    assert centre[-1] - centre[lifted] > 4e-3
    assert tail[-1] - tail[lifted] == pytest.approx(np.trapezoid(speed[lifted:], dx=0.005), abs=5e-4)


def test_a_rocket_that_slides_back_stops_at_the_foot_of_its_rail():
    """Burnout after 0.2 s, less than a metre up a 2 m rail."""
    motor = CylinderMotor(thrust=30.0, prop_mass=30.0 / 1500 * 0.2)
    plant = make(UniformEnvironment(g=9.81), motor, guide=LaunchGuide((0, 0, 1.0), 2.0))
    ctx, u = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True), torch.zeros(1, 2, dtype=F64)
    x0, heights = plant.launch_state(ctx), []
    _, x = fly(plant, x0, u, ctx, 1.2, 0.01, record=lambda t, x: heights.append(float(x[0, 2] - x0[0, 2])))
    adaptive = integrate(lambda t, x, c: plant(t, x, u, c), 0.0, x0, ctx, t_end=1.2, rtol=1e-6, layout=plant.layout, dt_max=0.1, stops=lambda t, c: c.t_ignite + motor.burn_time).x
    assert max(heights) > 0.5
    for end in (x, adaptive):
        assert -0.1 < float(end[0, 2] - x0[0, 2]) < 1e-3 and abs(float(end[0, 9])) < 1e-6


def test_rail_constrains_motion_along_its_own_tilted_direction():
    el = math.radians(80)
    guide = LaunchGuide((math.cos(el), 0.0, math.sin(el)), 2.0, origin_w=(1.0, 2.0, 0.5))
    plant = make(UniformEnvironment(g=9.81), CylinderMotor(thrust=60.0), guide=guide)
    ep = EpisodeParams.nominal(2, dtype=F64).replace(launch_tilt=torch.tensor([[0.0, 0.0], [0.03, -0.02]], dtype=F64))
    ctx = plant.context(ep, ignite=True)
    x0 = plant.launch_state(ctx)
    cg = plant.evaluate(torch.zeros(2, 1, dtype=F64), x0, torch.zeros(2, 2, dtype=F64), ctx).mass.cg
    np.testing.assert_allclose(guide.travel(x0[:, S.POS], cg, ep), 0.0, atol=1e-12)
    d = guide.direction(ep)
    np.testing.assert_allclose(quat_rotate(x0[:, S.QUAT], torch.tensor([[0, 0, 1.0]] * 2, dtype=F64)), d, atol=1e-12)
    assert float((d[0] - d[1]).norm()) == pytest.approx(math.hypot(0.03 * math.sin(el), 0.02), rel=0.05)
    _, x1 = fly(plant, x0, torch.zeros(2, 2, dtype=F64), ctx, 0.2, 0.01)
    move = x1[:, S.POS] - x0[:, S.POS]
    np.testing.assert_allclose(move / move.norm(dim=-1, keepdim=True), d, atol=1e-9)
    torch.testing.assert_close(x1[:, S.QUAT], x0[:, S.QUAT])


def test_a_look_without_gradients_does_not_cut_them_off_later():
    """Set-up code runs under ``no_grad`` with the very parameters that are differentiated afterwards."""
    plant = make(UniformEnvironment(g=9.81), CylinderMotor(thrust=30.0), guide=LaunchGuide((0, 0, 1.0), 0.0))
    data = EpisodeParams.nominal(1, dtype=F64).data.requires_grad_(True)
    ctx = plant.context(EpisodeParams(data), ignite=True)
    with torch.no_grad():
        x = plant.launch_state(ctx)
    plant.evaluate(torch.zeros(1, 1, dtype=F64), x, torch.zeros(1, 2, dtype=F64), ctx).mass.mass.sum().backward()
    assert data.grad[0, param_slice("dry_mass_scale")].item() == pytest.approx(1.0)


def test_everything_is_differentiable_and_batched():
    motor = CylinderMotor(thrust=30.0, gimbaled=True)
    plant = make(UniformEnvironment(g=9.81), motor, gimbal=Gimbal(pivot=0.1))
    data = EpisodeParams.nominal(4, dtype=F64).data.requires_grad_(True)
    ctx = plant.context(EpisodeParams(data), ignite=True)
    x = start(plant, 4, OMEGA=[0.1, 0.2, 0.3], GIMBAL=[0.01, -0.02]).requires_grad_(True)
    u = torch.full((4, 2), 0.03, dtype=F64, requires_grad=True)
    _, x1 = fly(plant, x, u, ctx, 0.2, 0.01)
    x1.square().sum().backward()
    for g in (x.grad, u.grad, data.grad):
        assert torch.isfinite(g).all() and g.abs().sum() > 0
