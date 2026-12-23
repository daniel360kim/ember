"""The equations of motion against conservation laws and closed-form solutions."""

import math

import numpy as np
import pytest
import torch
from support.reference_models import CylinderMotor, UniformEnvironment, rod_airframe

from ember_sim.core.integrate import rk4_step
from ember_sim.core.math3d import matvec, quat_exp, quat_rotate
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.dynamics.actuators import GimbalServo
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import LaunchGuide, Plant
from ember_sim.geometry.model import MassItem
from ember_sim.spec.vehicle import Gimbal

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
    # The last RK4 stage lands exactly on burnout, hence the loose-looking 1e-3. The CG
    # drift term 2 mdot c_dot is included, so allow for it as well.
    assert float(x[0, 9]) == pytest.approx(1800.0 * math.log(m0 / m1), rel=2e-3)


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
