"""Actuator chain and the shared control tick."""

import math

import numpy as np
import pytest
import torch
from support.reference_models import CylinderMotor, UniformEnvironment, rod_airframe

from ember_sim.control.base import Controller
from ember_sim.control.guidance_base import HoldVertical
from ember_sim.core.integrate import rk4_step
from ember_sim.core.math3d import quat_error, quat_exp, tilt_angle
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.dynamics.actuators import GimbalServo
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import Plant
from ember_sim.estimation.base import TruthEstimator
from ember_sim.sensors.base import IdealSensors
from ember_sim.sim.loop import ActuatorChain, ClosedLoop
from ember_sim.spec.vehicle import Gimbal

F64 = torch.float64


def run_chain(chain, commands, **ep):
    e = EpisodeParams.nominal(1, dtype=F64).replace(**ep)
    mem = chain.initial_memory(1, dtype=F64)
    out = []
    for c in commands:
        u, mem = chain(torch.tensor([[c, 0.0]], dtype=F64), e, mem)
        out.append(float(u[0, 0]))
    return np.array(out)


def test_fractional_delay():
    ramp = 0.001 * np.arange(12)
    chain = ActuatorChain(Gimbal(pivot=0, limit_deg=5, command_delay=0.013), dt=0.01, compute_delay=0.004)
    out = run_chain(chain, ramp, control_delay=0.006)      # 0.023 s = 2.3 ticks
    np.testing.assert_allclose(out[4:], ramp[4:] - 0.0023, atol=1e-12)


def test_limits_quantisation_and_deadband():
    d = math.radians
    chain = ActuatorChain(Gimbal(pivot=0, limit_deg=5, resolution_deg=0.5, deadband_deg=0.6), dt=0.01)
    out = np.degrees(run_chain(chain, [d(0.3), d(1.2), d(1.6), d(9.0)]))
    np.testing.assert_allclose(out, [0.0, 1.0, 1.0, 5.0], atol=1e-9)


def test_backlash_is_a_play_operator():
    chain = ActuatorChain(Gimbal(pivot=0, limit_deg=10, backlash_deg=1.0), dt=0.01)
    d = math.radians
    out = np.degrees(run_chain(chain, [d(v) for v in (0.4, 2.0, 1.5, 1.2, 0.0)]))
    np.testing.assert_allclose(out, [0.0, 1.5, 1.5, 1.5, 0.5], atol=1e-9)


def test_chain_passes_gradients_through_its_discontinuities():
    chain = ActuatorChain(Gimbal(pivot=0, resolution_deg=0.5, deadband_deg=0.3, backlash_deg=0.0), dt=0.01)
    c = torch.tensor([[0.02, -0.01]], dtype=F64, requires_grad=True)
    u, _ = chain(c, EpisodeParams.nominal(1, dtype=F64), chain.initial_memory(1, dtype=F64))
    u.sum().backward()
    np.testing.assert_allclose(c.grad, 1.0)


class Pd(Controller):
    """dx torques about -y and dy about +x, so a body-frame error (ex, ey) needs u = (-ey, +ex)."""

    def forward(self, nav, ref, memory):
        err = 2 * quat_error(nav.quat, ref.quat)[:, :2]
        torque = 0.9 * err - 0.25 * nav.omega[:, :2]
        return torch.stack([-torque[:, 1], torque[:, 0]], dim=-1), memory


@pytest.mark.parametrize("roll", [0.0, 2.0])
def test_pd_recovers_from_a_tilt_at_any_roll_angle(roll):
    gim = Gimbal(pivot=0.05, limit_deg=8, time_constant=0.02)
    motor = CylinderMotor(thrust=25.0, prop_mass=0.3, gimbaled=True)
    plant = Plant(UniformEnvironment(g=9.81), motor, MassModel(rod_airframe(), motor, pivot=0.05), servo=GimbalServo(gim))
    loop = ClosedLoop(sensors=IdealSensors(), estimator=TruthEstimator(), guidance=HoldVertical(),
                      chain=ActuatorChain(gim, dt=0.01, compute_delay=0.004), controller=Pd())
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True)
    x = plant.layout.zeros(1, dtype=F64)
    from ember_sim.core.math3d import quat_mul
    x[:, S.QUAT] = quat_mul(quat_exp(torch.tensor([[0.10, -0.15, 0.0]], dtype=F64)), quat_exp(torch.tensor([[0, 0, roll]], dtype=F64)))
    t = torch.zeros(1, 1, dtype=F64)
    u = torch.zeros(1, 2, dtype=F64)
    out = plant.evaluate(t, x, u, ctx)
    mem = loop.initial_memory(t, out, x, ctx)
    start = float(tilt_angle(x[:, S.QUAT]))
    for _ in range(250):
        u, _, _, mem = loop.tick(t, plant.evaluate(t, x, u, ctx), x, ctx, mem)
        x = rk4_step(lambda tt, xx: plant(tt, xx, u, ctx), t, x, 0.01)
        t = t + 0.01
    assert start > 0.17
    assert float(tilt_angle(x[:, S.QUAT])) < 0.02
