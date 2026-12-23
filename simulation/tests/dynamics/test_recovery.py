"""Parachute descent against scalar equations solved by scipy and the linear theory of a swinging body."""

import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from support.reference_models import CylinderMotor, UniformEnvironment, rod_airframe

from ember_sim.core.math3d import quat_exp, quat_to_matrix
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import Plant
from ember_sim.dynamics.recovery import ADDED_MASS, RecoveryModule
from ember_sim.geometry.model import MassItem, RecoveryItem
from ember_sim.sim.adaptive import integrate
from ember_sim.spec.vehicle import RecoveryTrigger

F64 = torch.float64
G, RHO = 9.80665, 1.225


def chute(diameter=0.6, cd=0.8, z=1.05, kind="parachute", fill=8.0, name="main"):
    return RecoveryItem(name, kind, cd * math.pi * diameter**2 / 4, diameter, fill, z, 0.02, RecoveryTrigger())


def make(*items, wind=(0.0, 0.0, 0.0), rho=RHO):
    motor = CylinderMotor(thrust=0.0)
    plant = Plant(UniformEnvironment(g=G, rho=rho, wind=wind), motor, MassModel(rod_airframe(), motor), modules=(RecoveryModule(items),))
    return plant, plant.modules_[0]


def descend(plant, x0, t_end, *, opened_at=0.0, fill_time=1.0, ep=None, **kw):
    """Free descent with every device opened at one time; the kinks of the filling law are stops."""
    ep = ep or EpisodeParams.nominal(len(x0), dtype=F64)
    ctx = plant.context(ep)
    ctx = ctx.replace(t_deploy=torch.full_like(ctx.t_deploy, opened_at), fill_time=torch.full_like(ctx.fill_time, fill_time))
    u = torch.zeros(len(x0), 2, dtype=F64)
    return integrate(lambda t, x, c: plant(t, x, u, c), 0.0, x0, ctx, t_end=t_end, layout=plant.layout, dt_max=0.2,
                     stops=lambda t, c: torch.cat([c.t_deploy, c.t_deploy + c.fill_time], -1), **kw)


def state(plant, **blocks):
    x = plant.layout.zeros(1, dtype=F64)
    for name, v in blocks.items():
        x[:, getattr(S, name)] = torch.as_tensor(v, dtype=F64)
    return x


def test_opening_shock_and_descent_match_the_scalar_equation():
    """1.6 kg falling at 25 m/s opens a chute: (m + m_air) v' = m g - rho CdA(t) v^2 / 2, solved by scipy."""
    item = chute(diameter=0.9)
    plant, module = make(item)
    mass, v0, t_open = 1.6, 25.0, 0.2
    fill = float(module.fill_time(torch.tensor([[v0]], dtype=F64)))
    inflated_radius = item.diameter / math.pi
    air_full = ADDED_MASS * RHO * 2 / 3 * math.pi * inflated_radius**3

    def grown(t):
        return np.clip((t - t_open) / fill, 0.0, 1.0)

    def drag(t, v):
        return RHO * item.cd_area * grown(t) ** 2 * v * np.abs(v) / 2

    def rhs(t, y):
        return [y[1], (mass * G - drag(t, y[1])) / (mass + air_full * grown(t) ** 3)]

    pieces, y = [], [0.0, v0]
    for a, b in ((0.0, t_open), (t_open, t_open + fill), (t_open + fill, 4.0)):
        pieces.append(solve_ivp(rhs, (a, b), y, method="DOP853", rtol=1e-12, atol=1e-13, dense_output=True))
        y = pieces[-1].y[:, -1]

    load = lambda t, x, c: plant.evaluate(t, x, torch.zeros(1, 2, dtype=F64), c).aux["chute_load"]  # noqa: E731
    s = descend(plant, state(plant, VEL=[0, 0, -v0]), 4.0, opened_at=t_open, fill_time=fill, rtol=1e-8, atol=1e-10, sample_dt=0.02, observe=load)
    t = s.samples.t[:, 0].numpy()
    exact = np.where(t < t_open, pieces[0].sol(t)[1], np.where(t < t_open + fill, pieces[1].sol(t)[1], pieces[2].sol(t)[1]))
    np.testing.assert_allclose(-s.samples.x[:, 0, 9], exact, rtol=1e-7)
    # The line carries the canopy drag plus the reaction of the air it drags along.
    expected_load = np.abs(drag(t, exact) + air_full * grown(t) ** 3 * (mass * G - drag(t, exact)) / (mass + air_full * grown(t) ** 3))
    np.testing.assert_allclose(s.samples.observed[:, 0, 0], expected_load, rtol=1e-6, atol=1e-6)
    assert 3.0 < expected_load.max() / (mass * G) < 10.0, "a firm opening, well above the weight"
    np.testing.assert_allclose(-s.x[0, 9], module.descent_rate(torch.tensor([[mass]]), torch.tensor([[RHO]]))[0, 0], rtol=1e-4)
    assert float(s.x[0, S.OMEGA].abs().max()) < 1e-12, "a rocket hanging straight must not start to turn"


def test_descent_rate_with_several_devices_and_drag_scale():
    plant, module = make(chute(0.6), chute(0.2, cd=1.5, name="drogue"))
    ep = EpisodeParams.nominal(2, dtype=F64).replace(chute_cd_scale=torch.tensor([[1.0], [1.21]], dtype=F64))
    x0 = state(plant, VEL=[0, 0, -8.0]).expand(2, -1)
    s = descend(plant, x0, 10.0, opened_at=-5.0, ep=ep)
    area = 0.8 * math.pi * 0.09 + 1.5 * math.pi * 0.01
    steady = math.sqrt(2 * 1.6 * G / (RHO * area))
    np.testing.assert_allclose(-s.x[:, 9], [steady, steady / 1.1], rtol=1e-6)
    np.testing.assert_allclose(module.descent_rate(torch.tensor([[1.6]], dtype=F64), torch.tensor([[RHO]], dtype=F64)), [[steady]], rtol=1e-12)


def test_descent_drifts_with_the_wind():
    plant, _ = make(chute(0.6), wind=(4.0, -3.0, 0.0))
    s = descend(plant, state(plant, VEL=[0, 0, -7.0]), 8.0, opened_at=-5.0, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(s.x[0, S.VEL][:2], [4.0, -3.0], atol=5e-3)


def test_fill_time_limits():
    _, module = make(chute(0.5, fill=8.0), chute(0.3, fill=4.0))
    distance = np.array([4.0, 1.2])
    speed = torch.tensor([[0.0], [5.0], [300.0]], dtype=F64)
    t = module.fill_time(speed).numpy()
    np.testing.assert_allclose(speed.numpy() * t + G * t**2 / 2, np.broadcast_to(distance, (3, 2)), rtol=1e-12)
    np.testing.assert_allclose(t[0], np.sqrt(2 * distance / G))     # opened at apogee: it has to fall first
    np.testing.assert_allclose(t[2], distance / 300.0, rtol=5e-4)   # Knacke's n D / v when fast


def test_force_opposes_the_velocity_of_the_attachment_point():
    """Loads recomputed in world axes from the definition, for an arbitrary attitude and motion."""
    item = chute(kind="streamer", z=0.9)                            # a streamer carries no added mass
    plant, module = make(item, wind=(3.0, 1.0, -0.5))
    x = state(plant, QUAT=quat_exp(torch.tensor([0.7, -0.4, 1.1], dtype=F64)), VEL=[5.0, -2.0, -11.0], OMEGA=[2.0, -3.0, 4.0])
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64)).replace(t_deploy=torch.zeros(1, 1, dtype=F64), fill_time=torch.full((1, 1), 2.0, dtype=F64))
    t, u = torch.full((1, 1), 0.8, dtype=F64), torch.zeros(1, 2, dtype=F64)
    out = plant.evaluate(t, x, u, ctx)
    rot, cg = quat_to_matrix(x[:, S.QUAT])[0].numpy(), out.mass.cg[0].numpy()
    arm = rot @ (np.array([0, 0, 0.9]) - cg)
    v = x[0, S.VEL].numpy() + np.cross(rot @ x[0, S.OMEGA].numpy(), arm) - [3.0, 1.0, -0.5]
    force = -0.5 * RHO * item.cd_area * 0.4**2 * np.linalg.norm(v) * v
    np.testing.assert_allclose(out.accel_w[0], force / 1.6 - [0, 0, G], rtol=1e-12)
    inertia, w = out.mass.inertia[0].numpy(), x[0, S.OMEGA].numpy()
    np.testing.assert_allclose(inertia @ out.omega_dot[0].numpy() + np.cross(w, inertia @ w), rot.T @ np.cross(arm, force), atol=1e-12)


def test_swing_under_the_canopy_matches_linear_theory():
    """Small sway of a hanging rocket: lateral speed u, tilt a, tilt rate w, chute at height l above the CG.

    In steady descent the canopy resists the sideways velocity ``u + l w`` of the attachment
    point with ``c = m g / v`` and its weight-carrying force ``m g`` rights the tilt.
    """
    plant, module = make(chute(0.7, z=1.0))
    ms = plant.evaluate(torch.zeros(1, 1, dtype=F64), state(plant), torch.zeros(1, 2, dtype=F64), plant.context(EpisodeParams.nominal(1, dtype=F64))).mass
    m, inertia, lever = float(ms.mass), float(ms.inertia[0, 1, 1]), 1.0 - float(ms.cg[0, 2])
    v = float(module.descent_rate(ms.mass, torch.tensor([[RHO]], dtype=F64)))
    air = ADDED_MASS * RHO * float(module.air_volume)
    c = m * G / v * m / (m + air)
    a = np.array([[-c / m, 0, -c * lever / m], [0, 0, 1], [-lever * c / inertia, -m * G * lever / inertia, -(lever**2) * c / inertia]])
    tilt = 1e-3
    x0 = state(plant, VEL=[0, 0, -v], QUAT=quat_exp(torch.tensor([0.0, tilt, 0.0], dtype=F64)))
    s = descend(plant, x0, 2.0, opened_at=-5.0, rtol=1e-8, atol=1e-11, sample_dt=0.1)
    linear = np.array([expm(a * t) @ [0, tilt, 0] for t in s.samples.t[:, 0].numpy()])
    np.testing.assert_allclose(s.samples.x[:, 0, S.OMEGA.start + 1], linear[:, 2], atol=1e-4 * np.abs(linear[:, 2]).max())
    np.testing.assert_allclose(s.samples.x[:, 0, S.VEL.start], linear[:, 0], atol=1e-4 * np.abs(linear[:, 0]).max())
    oscillation = np.linalg.eigvals(a)
    oscillation = oscillation[oscillation.imag > 0][0]
    assert 0.02 < -oscillation.real / abs(oscillation) < 0.5, "the canopy alone should damp the swing lightly but clearly"


def test_abrupt_opening_is_resolved_by_shorter_steps():
    """A large chute that fills within 0.03 s at 20 and at 80 m/s: the result must not depend on the tolerance."""
    plant, _ = make(chute(2.0))
    x0 = torch.cat([state(plant, VEL=[0, 0, -v]) for v in (20.0, 80.0)])
    loose, tight = (descend(plant, x0, 1.5, opened_at=0.1, fill_time=0.03, rtol=tol, atol=tol) for tol in (1e-5, 1e-8))
    np.testing.assert_allclose(loose.x[:, S.POS], tight.x[:, S.POS], atol=2e-4)
    np.testing.assert_allclose(loose.x[:, S.VEL], tight.x[:, S.VEL], atol=2e-4)
    assert float(tight.x[:, 9].min()) > -4.0


def test_without_devices_nothing_changes():
    plant, module = make()
    ctx = plant.context(EpisodeParams.nominal(2, dtype=F64))
    assert module.devices == 0 and ctx.t_deploy.shape == (2, 0)
    out = plant.evaluate(torch.zeros(2, 1, dtype=F64), plant.layout.zeros(2, dtype=F64), torch.zeros(2, 2, dtype=F64), ctx)
    np.testing.assert_allclose(out.accel_w, [[0, 0, -G]] * 2)
    assert module.fill_time(torch.ones(2, 1, dtype=F64)).shape == (2, 0)
    assert torch.isinf(module.descent_rate(torch.ones(2, 1), torch.ones(2, 1))).all()


def test_gradients_are_finite_at_rest_and_before_opening():
    plant, _ = make(chute())
    ep = EpisodeParams.nominal(2, dtype=F64)
    ctx = plant.context(ep).replace(t_deploy=torch.tensor([[0.0], [1e9]], dtype=F64))
    x = plant.layout.zeros(2, dtype=F64).requires_grad_(True)
    plant(torch.zeros(2, 1, dtype=F64) + 0.5, x, torch.zeros(2, 2, dtype=F64), ctx).sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.slow
def test_wind_blown_descent_matches_rocketpy():
    """A minute under canopy with sideways speed, wind, Coriolis and added mass; RocketPy is an independent 3-DOF model."""
    rocketpy = pytest.importorskip("rocketpy")
    mass, item, v0 = 2.0, chute(1.5, z=0.0), (12.0, 3.0, 4.0)
    env = rocketpy.Environment(gravity=G, latitude=0.0, longitude=0.0, elevation=0.0)
    env.set_atmospheric_model(type="custom_atmosphere", pressure=101325.0, temperature=288.15, wind_u=5.0, wind_v=-2.0)
    rocket = rocketpy.Rocket(radius=0.05, mass=mass, inertia=(0.2, 0.2, 0.005), power_off_drag=0.0, power_on_drag=0.0,
                             center_of_mass_without_motor=0, coordinate_system_orientation="tail_to_nose")
    rocket.add_motor(rocketpy.EmptyMotor(), position=0)
    inflated = item.diameter / math.pi
    rocket.add_parachute("main", cd_s=item.cd_area, trigger="apogee", sampling_rate=1000, lag=0.0, radius=inflated, height=inflated, porosity=0.0)
    # Stopped in the air: RocketPy's impact search divides by zero when the descent is exactly steady.
    flight = rocketpy.Flight(rocket=rocket, environment=env, rail_length=1.0, inclination=90, heading=0, rtol=1e-9, atol=1e-9, max_time=60.0,
                             initial_solution=[0.0, 0.0, 0.0, 500.0, *v0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    motor = CylinderMotor(thrust=0.0, prop_mass=1e-9, case_mass=1e-9)
    air = UniformEnvironment(g=G, rho=float(env.density(100.0)), wind=(5.0, -2.0, 0.0), earth_rate=[float(w) for w in env.earth_rotation_vector])
    body = MassItem("body", mass, np.zeros(3), np.diag([0.2, 0.2, 0.005]))
    plant = Plant(air, motor, MassModel(body, motor), modules=(RecoveryModule([item]),))
    # RocketPy opens the canopy at once, at its first 1 kHz sample after apogee.
    s = descend(plant, state(plant, POS=[0.0, 0.0, 500.0], VEL=v0), 60.0, opened_at=float(flight.parachute_events[0][0]), fill_time=1e-9, rtol=1e-8, atol=1e-10)
    time, *position_and_velocity = flight.solution[-1][:7]
    assert time == 60.0
    np.testing.assert_allclose(torch.cat([s.x[0, S.POS], s.x[0, S.VEL]]), position_and_velocity, atol=1e-4)
