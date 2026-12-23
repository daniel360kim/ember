"""Reaction wheel against momentum conservation and closed-form responses, in the full plant."""

import math

import numpy as np
import pytest
import torch
from support.reference_models import CylinderMotor, UniformEnvironment, rod_airframe

from ember_sim.core.math3d import matvec, quat_exp, quat_rotate
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import Plant
from ember_sim.dynamics.wheel import ReactionWheelModule
from ember_sim.sim.adaptive import integrate
from ember_sim.spec.vehicle import ReactionWheel

F64 = torch.float64
SPEC = ReactionWheel(max_torque=0.02, max_momentum=0.01, time_constant=0.02)


@pytest.fixture
def plant():
    motor = CylinderMotor(thrust=0.0)
    p = Plant(UniformEnvironment(), motor, MassModel(rod_airframe(), motor), modules=(ReactionWheelModule(SPEC),))
    return p


def fly(plant, command, t_end, *, omega=(0.0, 0.0, 0.0), wheel=(0.0, 0.0), **kw):
    """Free floating rocket with the wheel driven by ``command(t)``; also returns inertia and context."""
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64))
    x0 = plant.layout.zeros(1, dtype=F64)
    x0[:, S.QUAT] = quat_exp(torch.tensor([[0.4, 0.2, -0.6]], dtype=F64))
    x0[:, S.OMEGA], x0[:, plant.layout["wheel"]] = torch.tensor(omega, dtype=F64), torch.tensor(wheel, dtype=F64)
    control = lambda t: torch.cat([torch.zeros(1, 2, dtype=F64), command(t)], -1)  # noqa: E731
    s = integrate(lambda t, x, c: plant(t, x, control(t), c), 0.0, x0, ctx, t_end=t_end, layout=plant.layout, **{"rtol": 1e-9, "atol": 1e-11, "dt_max": 0.02, **kw})
    inertia = plant.evaluate(torch.zeros(1, 1, dtype=F64), x0, control(torch.zeros(1, 1, dtype=F64)), ctx).mass.inertia
    return s, x0, inertia


def total_momentum_w(plant, x, inertia):
    stored = torch.cat([torch.zeros(1, 2, dtype=F64), x[:, plant.layout["wheel"]][:, :1]], -1)
    return quat_rotate(x[:, S.QUAT], matvec(inertia, x[:, S.OMEGA]) + stored)


def test_total_angular_momentum_is_conserved_while_tumbling(plant):
    s, x0, inertia = fly(plant, lambda t: 0.015 * torch.sin(9.0 * t), 1.0, omega=(0.8, -0.5, 3.0), wheel=(0.004, 0.0), rtol=1e-6)
    before, after = total_momentum_w(plant, x0, inertia), total_momentum_w(plant, s.x, inertia)
    torch.testing.assert_close(after, before, rtol=1e-7, atol=1e-9)
    assert float((s.x[0, S.OMEGA] - x0[0, S.OMEGA]).abs().max()) > 0.5, "the wheel should visibly change the motion"
    torch.testing.assert_close(s.x[:, S.VEL], torch.zeros(1, 3, dtype=F64), rtol=0, atol=1e-14)


def test_positive_command_rolls_the_rocket_about_plus_z_with_a_first_order_lag(plant):
    torque, tau, t = 0.005, SPEC.time_constant, 0.1
    s, _, inertia = fly(plant, lambda _: torch.full((1, 1), torque, dtype=F64), t)
    impulse = torque * (t - tau * (1 - math.exp(-t / tau)))
    np.testing.assert_allclose(s.x[0, S.OMEGA], [0, 0, impulse / float(inertia[0, 2, 2])], rtol=1e-8, atol=1e-14)
    np.testing.assert_allclose(s.x[0, plant.layout["wheel"]], [-impulse, torque * (1 - math.exp(-t / tau))], rtol=1e-8)


def test_torque_and_momentum_saturate_both_ways(plant):
    """Ten times too much torque asked for, first one way and then the other."""
    s, _, inertia = fly(plant, lambda t: torch.where(t < 1.0, 0.2, -0.2), 2.5, sample_dt=0.01, rtol=1e-6, atol=1e-9, dt_max=0.1, stops=lambda t, c: torch.ones_like(t))
    stored, torque = s.samples.x[:, 0, plant.layout["wheel"]].unbind(-1)
    spin = s.samples.x[:, 0, S.OMEGA.start + 2]
    assert float(torque.abs().max()) <= SPEC.max_torque * (1 + 1e-5) and float(stored.abs().max()) <= SPEC.max_momentum * (1 + 1e-5)
    # Full of momentum, the wheel gives no more torque: the rocket keeps the spin it was given.
    full = SPEC.max_momentum / float(inertia[0, 2, 2])
    np.testing.assert_allclose([spin[100], spin[250]], [full, -full], rtol=1e-3)
    np.testing.assert_allclose([stored[100], stored[250]], [-SPEC.max_momentum, SPEC.max_momentum], rtol=1e-3)


def test_stored_momentum_makes_the_rocket_precess(plant):
    """Without spin, transverse rates turn at H / I_t about the axis (gyrostat with a wheel along z)."""
    stored, t = 0.01, 1.0
    s, _, inertia = fly(plant, lambda t: torch.zeros_like(t), t, omega=(0.3, 0.0, 0.0), wheel=(stored, 0.0))
    angle = stored / float(inertia[0, 0, 0]) * t
    np.testing.assert_allclose(s.x[0, S.OMEGA], [0.3 * math.cos(angle), 0.3 * math.sin(angle), 0.0], atol=1e-9)
