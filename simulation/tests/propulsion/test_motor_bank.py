"""The torch motor bank: exact integrals, consistent rates, episode parameters, geometry."""

import math

import numpy as np
import pytest
import torch
from support.reference_models import UniformEnvironment, rod_airframe

from ember_sim.core.constants import P_SL
from ember_sim.core.integrate import rk4_step
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.dynamics.interfaces import NEVER
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import Plant
from ember_sim.propulsion import MotorBank, MotorLibrary
from ember_sim.spec.vehicle import Gimbal, MotorMount

F64 = torch.float64
LIBRARY = MotorLibrary()
F15, M1670, K300 = (LIBRARY.find(name) for name in ("F15", "M1670", "K300"))


def bank_of(*motors, **mount):
    return MotorBank([(MotorMount(motor=m.name, **mount), m) for m in motors], [0.0] * len(motors))


def sample(bank, t, *, pressure=P_SL, t_ignite=0.0, **params):
    """State at times ``t`` (any 1-D sequence), one batch row per time."""
    t = torch.as_tensor(np.asarray(t, float).reshape(-1, 1), dtype=F64)
    lit = torch.as_tensor(t_ignite, dtype=F64).expand(len(t), bank.count)
    return bank.sample(t, lit, torch.full_like(t, pressure), EpisodeParams.nominal(len(t), dtype=F64).replace(**params))


def integral(y, t):
    return np.trapezoid(np.asarray(y), t, axis=0)


@pytest.mark.parametrize("motor", [F15, M1670, K300], ids=lambda m: m.common_name)
def test_impulse_and_burnout_mass_are_exact(motor):
    bank = bank_of(motor)
    s = sample(bank, motor.time)
    np.testing.assert_allclose(s.thrust[:, 0], motor.thrust, atol=1e-9 * motor.max_thrust)
    assert integral(s.thrust[:, 0], motor.time) == pytest.approx(motor.total_impulse, rel=1e-12)
    # Mass flow is linear between samples, so trapezoids integrate it exactly.
    assert integral(s.mdot[:, 0], motor.time) == pytest.approx(motor.propellant_mass, rel=1e-12)
    before, after = sample(bank, [-1.0, 0.0]), sample(bank, [motor.burn_time, 1e3])
    assert torch.all(before.prop_mass == motor.propellant_mass) and torch.all(after.prop_mass == 0)
    for s in (before, after):
        for rate in (s.thrust, s.mdot, s.burning, s.prop_cg_rate[[0]], s.prop_inertia_rate[[0]]):
            assert float(rate.abs().max()) == 0.0
    assert torch.all(after.prop_inertia == 0)


@pytest.mark.parametrize("motor", [F15, M1670], ids=lambda m: m.common_name)
def test_rates_are_the_derivatives_of_the_values(motor):
    bank, h = bank_of(motor), 1e-6
    t = np.random.default_rng(0).uniform(2 * h, 1.1 * motor.burn_time, 400)
    t = t[np.abs(t[:, None] - motor.time).min(1) > 2 * h]  # rates have kinks at the samples
    scales = dict(burn_time_scale=1.1, propellant_mass_scale=0.97, ignition_delay=0.0)
    lo, mid, hi = (sample(bank, 1.1 * t + d, **scales) for d in (-h, 0.0, h))
    slope = lambda name: (getattr(hi, name) - getattr(lo, name)) / (2 * h)  # noqa: E731
    for value, rate in (("prop_mass", -mid.mdot), ("prop_cg_z", mid.prop_cg_rate), ("prop_inertia", mid.prop_inertia_rate)):
        scale = float(rate.abs().max())
        torch.testing.assert_close(slope(value), rate, rtol=0, atol=max(2e-6 * scale, 1e-9))


def test_everything_is_continuous_so_adaptive_steps_do_not_stall():
    bank = bank_of(F15)
    t = np.linspace(-0.1, F15.burn_time + 0.1, 200001)
    s = sample(bank, t)
    for value, full in ((s.thrust, F15.max_thrust), (s.burning, 1.0), (s.mdot, float(s.mdot.max())), (s.prop_cg_z, 0.1)):
        # The steepest real feature is the 0.1 ms ramp of the v1 thrust steps, 6 samples wide.
        assert float(value.diff(dim=0).abs().max()) < 0.2 * full
    strong = s.thrust[:, 0] > 0.35 * F15.max_thrust
    assert torch.all(s.burning[strong] == 1.0) and 0.0 <= float(s.burning.min())


def test_episode_parameters():
    t = np.linspace(0, 1.4 * M1670.burn_time, 40001)
    bank = bank_of(M1670)
    nominal = sample(bank, t)
    impulse = M1670.total_impulse
    slow = sample(bank, t, burn_time_scale=1.25)
    assert integral(slow.thrust, t)[0] == pytest.approx(impulse, rel=1e-6)
    assert integral(slow.mdot, t)[0] == pytest.approx(M1670.propellant_mass, rel=1e-6)
    assert t[np.flatnonzero(slow.thrust[:, 0])[-1]] == pytest.approx(1.25 * M1670.burn_time, abs=1e-3)
    strong = sample(bank, t, thrust_scale=1.05)
    torch.testing.assert_close(strong.thrust, 1.05 * nominal.thrust)
    torch.testing.assert_close(strong.prop_mass, nominal.prop_mass)
    heavy = sample(bank, t, propellant_mass_scale=1.02)
    for name in ("prop_mass", "mdot", "prop_inertia", "prop_inertia_rate"):
        torch.testing.assert_close(getattr(heavy, name), 1.02 * getattr(nominal, name))
    torch.testing.assert_close(heavy.prop_cg_z, nominal.prop_cg_z)
    late = sample(bank, t + 0.3, ignition_delay=0.3)
    torch.testing.assert_close(late.thrust, nominal.thrust, atol=1e-7, rtol=1e-9)


def test_ambient_pressure_correction():
    bank = bank_of(M1670, nozzle_exit_diameter=0.05)
    t = [-1.0, 1.0, 2.0, M1670.burn_time + 1.0]
    ground, space = sample(bank, t), sample(bank, t, pressure=0.0)
    gain = P_SL * math.pi * 0.025**2
    np.testing.assert_allclose((space.thrust - ground.thrust)[:, 0], [0, gain, gain, 0], atol=1e-9)
    deep = sample(bank, np.linspace(0, M1670.burn_time, 500), pressure=100 * P_SL)
    assert float(deep.thrust.min()) == 0.0 and torch.isfinite(deep.thrust).all()
    torch.testing.assert_close(space.mdot, ground.mdot)


def test_cluster_geometry_and_numbering():
    outer = MotorMount(name="outer", motor="F15", station=-0.01, positions=[(0.05, 0.0), (0.0, -0.05)], cant_deg=10.0, nozzle_exit_diameter=0.012)
    core = MotorMount(name="core", motor="M1670", station=0.02, cant_deg=10.0, gimbal=Gimbal(pivot=0.1))
    bank = MotorBank([(core, M1670), (outer, F15)], [0.0, 1.5])
    assert bank.count == 3 and bank.mount_index == (0, 1, 1)
    np.testing.assert_allclose(bank.aft_b, [[0, 0, 0.02], [0.05, 0, 1.49], [0, -0.05, 1.49]])
    s, c = math.sin(math.radians(10)), math.cos(math.radians(10))
    # Nozzles splay outward, so the thrust lines lean in and pass closer to the CG.
    np.testing.assert_allclose(bank.axis_b, [[0, 0, 1], [-s, 0, c], [0, s, c]], atol=1e-15)
    assert bank.gimbaled.tolist() == [1.0, 0.0, 0.0]
    np.testing.assert_allclose(bank.exit_radius, [0.5 * M1670.exit_diameter, 0.006, 0.006])
    np.testing.assert_allclose(bank.case_mass, [M1670.case_mass, F15.case_mass, F15.case_mass])
    np.testing.assert_allclose(bank.burn_time, [M1670.burn_time, F15.burn_time, F15.burn_time])
    with pytest.raises(ValueError, match="one offset per mount"):
        MotorBank([(core, M1670)], [0.0, 1.0])


def test_motors_keep_their_own_clocks():
    bank = bank_of(F15, M1670, K300)
    s = sample(bank, [2.0], t_ignite=[0.5, NEVER, 1.0])
    for k, (motor, age) in enumerate(((F15, 1.5), (M1670, None), (K300, 1.0))):
        alone = sample(bank_of(motor), [age if age is not None else -1.0])
        for name in ("thrust", "mdot", "prop_mass", "prop_cg_z", "prop_cg_rate", "prop_inertia", "prop_inertia_rate", "burning"):
            torch.testing.assert_close(getattr(s, name)[:, k], getattr(alone, name)[:, 0], msg=lambda m: f"{motor.name} {name}: {m}")


def test_gradients_are_finite_and_right():
    bank = bank_of(F15, M1670)
    t = torch.tensor([[-0.5], [0.0], [1.0], [3.4], [9.0]], dtype=F64, requires_grad=True)
    data = EpisodeParams.nominal(5, dtype=F64).data.requires_grad_(True)
    lit = torch.zeros(5, 2, dtype=F64, requires_grad=True)
    pressure = torch.full((5, 1), 9e4, dtype=F64, requires_grad=True)
    s = bank.sample(t, lit, pressure, EpisodeParams(data))
    sum(v.square().sum() for v in vars(s).values()).backward()
    for g in (t.grad, data.grad, lit.grad, pressure.grad):
        assert torch.isfinite(g).all() and g.abs().sum() > 0

    def thrust(p):
        t = torch.full((1, 1), 1.0123, dtype=F64)  # away from the kinks at the samples
        return bank.sample(t, torch.zeros(1, 2, dtype=F64), torch.full((1, 1), 9e4, dtype=F64), EpisodeParams(p)).thrust

    assert torch.autograd.gradcheck(thrust, EpisodeParams.nominal(1, dtype=F64).data.requires_grad_(True))


def test_single_precision_and_no_motors():
    bank = bank_of(M1670).to(torch.float32)
    t = torch.linspace(0, 4, 50).reshape(-1, 1)
    s = bank.sample(t, torch.zeros(50, 1), torch.full((50, 1), 9e4), EpisodeParams.nominal(50, dtype=torch.float32))
    exact = sample(bank_of(M1670), t.double().numpy(), pressure=9e4)
    assert s.thrust.dtype == torch.float32
    torch.testing.assert_close(s.thrust.double(), exact.thrust, rtol=1e-4, atol=0.1)
    torch.testing.assert_close(s.prop_mass.double(), exact.prop_mass, rtol=1e-5, atol=1e-5)
    glider = MotorBank([], [])
    assert glider.count == 0 and sample(glider, [0.0, 1.0]).prop_inertia.shape == (2, 0, 2)


# --- in the equations of motion ----------------------------------------------------------


def test_vehicle_mass_rates_match_finite_differences():
    """Through the real mass model: CG and inertia of airframe plus burning, off-axis motors."""
    mounts = [(MotorMount(motor="F15", positions=[(0.03, 0.01), (-0.03, 0.02)], cant_deg=5.0), F15), (MotorMount(motor="K300", station=0.3), K300)]
    bank = MotorBank(mounts, [0.0, 0.0])
    model = MassModel(rod_airframe(mass=3.0, length=1.5), bank)
    ep, h = EpisodeParams.nominal(1, dtype=F64), 1e-6
    at = lambda t: model(sample(bank, [t]), torch.zeros(1, 2, dtype=F64), ep)[0]  # noqa: E731
    for t in (0.3512, 1.2347, 3.0123):
        lo, mid, hi = at(t - h), at(t), at(t + h)
        torch.testing.assert_close((hi.cg - lo.cg) / (2 * h), mid.cg_rate, rtol=1e-5, atol=1e-8)
        torch.testing.assert_close((hi.inertia - lo.inertia) / (2 * h), mid.inertia_rate, rtol=1e-5, atol=1e-7)


def test_rocket_equation_in_vacuum():
    """Constant vacuum exhaust speed c makes the burn worth c ln(m0 / m1), whatever the thrust curve."""
    bank = bank_of(M1670)
    plant = Plant(UniformEnvironment(), bank, MassModel(rod_airframe(mass=5.0), bank))
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True)
    x, u, dt = plant.layout.zeros(1, dtype=F64), torch.zeros(1, 2, dtype=F64), M1670.burn_time / 300
    for k in range(300):
        x = rk4_step(lambda t, y: plant(t, y, u, ctx), torch.full((1, 1), k * dt, dtype=F64), x, dt)
    s = sample(bank, [1.0], pressure=0.0)
    speed = float(s.thrust / s.mdot)
    loaded, spent = 5.0 + M1670.total_mass, 5.0 + M1670.case_mass
    assert float(x[0, S.VEL][2]) == pytest.approx(speed * math.log(loaded / spent), rel=2e-3)
