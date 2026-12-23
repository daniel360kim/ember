"""Control fins and airbrakes: sign conventions through a flat-plate stand-in, servo response, limits."""

import math

import numpy as np
import pytest
import torch
from support.reference_models import CylinderMotor, UniformEnvironment, rod_airframe

from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.core.types import Loads
from ember_sim.dynamics.actuators import GimbalServo
from ember_sim.dynamics.flex import FlexModule, first_bending_mode
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import Plant
from ember_sim.dynamics.recovery import RecoveryModule
from ember_sim.dynamics.surfaces import AirbrakeModule, ControlFinModule
from ember_sim.dynamics.wheel import ReactionWheelModule
from ember_sim.geometry.model import FinGeometry, RecoveryItem
from ember_sim.sim.adaptive import integrate
from ember_sim.spec.vehicle import Airbrakes, FinControl, Gimbal, ReactionWheel, RecoveryTrigger

F64 = torch.float64
CG = 0.6


def fin_set(count=4, rotation=0.0, z=0.15, axes="all", **control):
    outline = np.array([[0.0, 0.0], [0.03, 0.05], [0.08, 0.05], [0.1, 0.0]])
    return FinGeometry("fins", count, z, 0.1, 0.05, 0.05, 0.03, outline, 0.003, "square", 0.04, rotation=rotation, control=FinControl(axes=axes, **control))


class FlatPlates:
    """Each fin is a plate pushed along its normal by the air it meets (Newtonian, small angles).

    The plate starts radial and edge-on to the axial flow; a positive deflection turns its
    leading edge toward increasing roll angle. Built only from that sentence.
    """

    ref_area, ref_length = 0.005, 0.08

    def __init__(self, *fins):
        self.plates = [(f, f.rotation + 2 * math.pi * i / f.count) for f in fins for i in range(f.count)]

    def loads(self, air, v_air_b, omega_b, cg_b, ep, *, exhaust_area, fin_deflection=None, airbrake=None):
        force, moment = torch.zeros_like(v_air_b), torch.zeros_like(v_air_b)
        for (f, theta), delta in zip(self.plates, fin_deflection.unbind(-1)):
            tangent = torch.tensor([-math.sin(theta), math.cos(theta), 0.0], dtype=F64)
            nose = torch.tensor([0.0, 0.0, 1.0], dtype=F64)
            chord = delta.cos().unsqueeze(-1) * nose + delta.sin().unsqueeze(-1) * tangent    # toward the leading edge
            normal = delta.cos().unsqueeze(-1) * tangent - delta.sin().unsqueeze(-1) * nose
            assert float((chord * normal).sum(-1).abs().max()) < 1e-15
            flow = -v_air_b                                                                    # air velocity seen from the fin
            push = 0.004 * air.density * (flow * normal).sum(-1, keepdim=True) * flow.norm(dim=-1, keepdim=True) * normal
            arm = torch.tensor([0.065 * math.cos(theta), 0.065 * math.sin(theta), f.z_root_le - 0.05], dtype=F64) - cg_b
            force, moment = force + push, moment + torch.linalg.cross(arm, push)
        return Loads(force, moment)


def make(*fins):
    motor = CylinderMotor(thrust=0.0)
    plant = Plant(UniformEnvironment(rho=1.2), motor, MassModel(rod_airframe(cg_z=CG), motor), aero=FlatPlates(*fins), modules=(ControlFinModule(fins),))
    return plant, plant.modules_[0]


@pytest.mark.parametrize("fins", [
    [fin_set(3)], [fin_set(4, rotation=math.pi / 4)], [fin_set(5, rotation=0.3)], [fin_set(4, z=0.95)], [fin_set(3), fin_set(4, z=0.95, rotation=0.2)],
], ids=["three", "x-tail", "five", "canards", "tail and canards"])
def test_each_command_turns_the_rocket_about_its_own_axis_only(fins):
    """Roll, pitch and yaw commands must accelerate the rocket about +z, +x and +y.

    The axes separate to first order. The deflections are small because the drag of the
    deflected plates, second order, does tip a rocket with three fins.
    """
    plant, module = make(*fins)
    ctx, x = plant.context(EpisodeParams.nominal(1, dtype=F64)), plant.layout.zeros(1, dtype=F64)
    x[:, S.VEL] = torch.tensor([0.0, 0.0, 40.0], dtype=F64)
    cg = float(plant.evaluate(torch.zeros(1, 1, dtype=F64), x, torch.zeros(1, plant.controls.dim, dtype=F64), ctx).mass.cg[0, 2])
    for command, axis in (([1e-3, 0, 0], 2), ([0, 1e-3, 0], 0), ([0, 0, 1e-3], 1)):
        x[:, plant.layout["fins"]] = torch.tensor([command], dtype=F64) @ module.mixer(cg).T
        turn = plant.evaluate(torch.zeros(1, 1, dtype=F64), x, torch.zeros(1, plant.controls.dim, dtype=F64), ctx).omega_dot[0]
        assert turn[axis] > 0.01
        assert float(turn[[i for i in range(3) if i != axis]].abs().max()) < 1e-3 * float(turn[axis])


def test_positive_deflection_of_every_fin_rolls_about_plus_z():
    plant, _ = make(fin_set(4))
    ctx, x = plant.context(EpisodeParams.nominal(1, dtype=F64)), plant.layout.zeros(1, dtype=F64)
    x[:, 9], x[:, plant.layout["fins"]] = 40.0, 0.05
    out = plant.evaluate(torch.zeros(1, 1, dtype=F64), x, torch.zeros(1, 6, dtype=F64), ctx)
    assert float(out.omega_dot[0, 2]) > 0 and float(out.omega_dot[0, :2].abs().max()) < 1e-12
    # A single deflected fin at body +x is pushed toward +y.
    x[:, plant.layout["fins"]] = torch.tensor([0.05, 0, 0, 0], dtype=F64)
    out = plant.evaluate(torch.zeros(1, 1, dtype=F64), x, torch.zeros(1, 6, dtype=F64), ctx)
    assert float(out.aero.force_b[0, 1]) > 0 and abs(float(out.aero.force_b[0, 0])) < 1e-12


def test_mixer_gives_the_least_deflection_and_respects_the_axes_setting():
    b = np.stack([np.ones(5), np.cos(0.3 + 2 * np.pi * np.arange(5) / 5), np.sin(0.3 + 2 * np.pi * np.arange(5) / 5)])
    least = np.linalg.pinv(b) * [5, 2.5, 2.5]           # least-squares solution, scaled to unit peak deflection
    np.testing.assert_allclose(ControlFinModule([fin_set(5, rotation=0.3)]).mixer(CG), least, atol=1e-15)
    roll_only = ControlFinModule([fin_set(3, axes="roll"), fin_set(3, axes="pitch_yaw")]).mixer(CG)
    np.testing.assert_array_equal(roll_only[:3], [[1, 0, 0]] * 3)
    np.testing.assert_array_equal(roll_only[3:, 0], [0, 0, 0])


def test_servo_lag_slew_and_travel_limits():
    fins = fin_set(3, limit_deg=10.0, time_constant=0.05, rate_limit_deg_s=100.0)
    plant, _ = make(fins)
    ctx, block = plant.context(EpisodeParams.nominal(1, dtype=F64)), plant.layout["fins"]
    u = torch.cat([torch.zeros(1, 2), torch.deg2rad(torch.tensor([[2.0, -8.0, 90.0]]))], -1).to(F64)
    x0 = plant.layout.zeros(1, dtype=F64)
    s = integrate(lambda t, x, c: plant(t, x, u, c), 0.0, x0, ctx, t_end=1.0, layout=plant.layout, dt_max=0.02, sample_dt=0.01)
    t, deg = s.samples.t[:, 0].numpy(), np.degrees(s.samples.x[:, 0, block].numpy())
    # Within 5 degrees of the target the rate stays below the limit: plain first-order lag.
    np.testing.assert_allclose(deg[:, 0], 2.0 * (1 - np.exp(-t / 0.05)), atol=1e-5)
    # From -8 degrees the servo slews at 100 deg/s until 5 degrees are left, then lags.
    np.testing.assert_allclose(deg[:, 1], np.where(t < 0.03, -100 * t, -8 + 5 * np.exp(-(t - 0.03) / 0.05)), atol=5e-4)
    assert deg[:, 2].max() <= 10.0 + 1e-9 and deg[-1, 2] == pytest.approx(10.0, abs=1e-6)


def test_airbrakes_follow_their_command_between_flush_and_full():
    motor = CylinderMotor(thrust=0.0)
    plant = Plant(UniformEnvironment(), motor, MassModel(rod_airframe(), motor), modules=(AirbrakeModule(Airbrakes(area=0.002, station=0.5, time_constant=0.1)),))
    ctx = plant.context(EpisodeParams.nominal(3, dtype=F64))
    x0 = plant.layout.zeros(3, dtype=F64)
    x0[2, plant.layout["airbrake"]] = 0.5
    u = torch.tensor([[0, 0, 0.4], [0, 0, 7.0], [0, 0, -7.0]], dtype=F64)
    s = integrate(lambda t, x, c: plant(t, x, u, c), 0.0, x0, ctx, t_end=0.2, layout=plant.layout)
    decay = math.exp(-2.0)
    np.testing.assert_allclose(s.x[:, plant.layout["airbrake"]].flatten(), [0.4 * (1 - decay), 1 - decay, 0.5 * decay], rtol=1e-6)


def test_fin_sets_without_a_servo_are_rejected():
    fixed = fin_set()
    fixed.control = None
    with pytest.raises(ValueError, match="'control' entry"):
        ControlFinModule([fin_set(), fixed])


# --- every plug-in at once -----------------------------------------------------------------------------


def all_modules():
    servo = GimbalServo(Gimbal(pivot=0.1))
    chutes = [RecoveryItem(name, "parachute", 0.3, 0.7, 8.0, 0.9, 0.02, RecoveryTrigger()) for name in ("drogue", "main")]
    mode = first_bending_mode([0, 1.0], [60.0], [0.9])
    return servo, {
        "recovery": RecoveryModule(chutes),
        "fins": ControlFinModule([fin_set(4)]),
        "airbrake": AirbrakeModule(Airbrakes(area=0.001, station=0.5)),
        "wheel": ReactionWheelModule(ReactionWheel()),
        "flex": FlexModule({0.0: mode}, damping_ratio=0.02, gimbal_station=0.1, imu_station=0.7, lift=[(0.9, 0.01), (0.1, 0.03)], servo=servo),
    }


def plant_with(servo, modules):
    motor = CylinderMotor(thrust=30.0, gimbaled=True)
    plant = Plant(UniformEnvironment(g=9.81, rho=1.2), motor, MassModel(rod_airframe(), motor, pivot=0.1), servo=servo, modules=tuple(modules))
    return plant


def test_modules_keep_to_their_own_blocks():
    """In a plant with all of them, every module must read and write what it would on its own."""
    servo, modules = all_modules()
    rng, t = torch.Generator().manual_seed(0), torch.full((3, 1), 0.3, dtype=F64)
    together = plant_with(servo, modules.values())
    x = 0.01 * torch.randn(3, together.layout.dim, dtype=F64, generator=rng) + together.layout.zeros(3, dtype=F64)
    u = 0.01 * torch.randn(3, together.controls.dim, dtype=F64, generator=rng)
    ep = EpisodeParams.nominal(3, dtype=F64)
    xdot = together(t, x, u, together.context(ep, ignite=True).replace(t_deploy=torch.zeros(3, 2, dtype=F64)))
    for name in ("fins", "airbrake", "wheel", "flex"):
        alone = plant_with(servo, [modules[name]])
        command = u[:, together.controls[name]] if name in together.controls else u[:, :0]
        own = alone(t, torch.cat([x[:, :S.BASE], x[:, together.layout[name]]], -1), torch.cat([u[:, :2], command], -1), alone.context(ep, ignite=True))
        torch.testing.assert_close(xdot[:, together.layout[name]], own[:, S.BASE:], rtol=1e-12, atol=1e-12)


def test_modules_work_in_single_precision_with_finite_gradients_at_rest():
    servo, modules = all_modules()
    plant = plant_with(servo, modules.values()).to(torch.float32)
    data = EpisodeParams.nominal(2, dtype=torch.float32).data.requires_grad_(True)
    ctx = plant.context(EpisodeParams(data), ignite=True).replace(t_deploy=torch.tensor([[0.0, 1e9]] * 2))
    x, u = plant.layout.zeros(2, dtype=torch.float32).requires_grad_(True), torch.zeros(2, plant.controls.dim, requires_grad=True)
    out = plant.evaluate(torch.full((2, 1), 0.3), x, u, ctx)
    assert out.xdot.dtype == torch.float32 and all(a.dtype == torch.float32 for a in out.aux.values())
    out.xdot.sum().backward()
    for g in (x.grad, u.grad, data.grad):
        assert torch.isfinite(g).all()
    assert u.grad.abs().sum() > 0
