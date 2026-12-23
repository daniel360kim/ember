"""Bending mode: beam frequencies against exact frequency equations, modal response against closed form."""

import math

import numpy as np
import pytest
import torch
from scipy.optimize import brentq
from support.reference_models import CylinderMotor, UniformEnvironment, rod_airframe

from ember_sim.core.math3d import quat_exp, quat_rotate
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.dynamics.actuators import GimbalServo
from ember_sim.dynamics.flex import FlexModule, build_flex, first_bending_mode
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import Plant
from ember_sim.geometry.build import build_geometry
from ember_sim.geometry.model import MassItem
from ember_sim.sim.adaptive import integrate
from ember_sim.spec.vehicle import BodyTube, CadModel, Gimbal, MassPart, MeasuredMass, NoseCone, Placement, Stage, Structure

F64 = torch.float64
LENGTH, EI, MU = 1.2, 55.0, 0.8     # m, N m^2, kg/m


def frequency(beta_l):
    return beta_l**2 / (2 * math.pi) * math.sqrt(EI / (MU * LENGTH**4))


def test_uniform_beam_has_the_exact_mode():
    mode = first_bending_mode([0, LENGTH], [EI], [MU])
    assert mode.frequency == pytest.approx(frequency(4.730040744862704), rel=1e-6)
    assert mode.modal_mass == pytest.approx(MU * LENGTH / 4, rel=1e-6)      # for a tip displacement of 1
    b, z = 4.730040744862704, np.linspace(0, 1, 50)
    sigma = (math.cosh(b) - math.cos(b)) / (math.sinh(b) - math.sin(b))
    exact = 0.5 * (np.cosh(b * z) + np.cos(b * z) - sigma * (np.sinh(b * z) + np.sin(b * z)))
    slope = 0.5 * b / LENGTH * (np.sinh(b * z) - np.sin(b * z) - sigma * (np.cosh(b * z) + np.cos(b * z)))
    got = np.array([mode.at(s) for s in z * LENGTH])
    np.testing.assert_allclose(got[:, 0], exact, atol=1e-6)
    np.testing.assert_allclose(got[:, 1], slope, atol=2e-5)
    # Straight beyond the ends, for a nozzle that hangs out of the back.
    np.testing.assert_allclose(mode.at(-0.02), (exact[0] - 0.02 * slope[0], slope[0]), rtol=1e-6)


@pytest.mark.parametrize("ratio", [0.05, 0.5, 5.0])
def test_beam_with_a_heavy_motor_at_the_tail(ratio):
    """Exact frequency equation of a free beam with a point mass on one end (shear there = mass times acceleration)."""

    def determinant(b):
        c, s, ch, sh, m = math.cos(b), math.sin(b), math.cosh(b), math.sinh(b), ratio * b
        return (ch - c + 2 * m * sh) * (ch - c) - (sh - s) * (s + sh + 2 * m * ch)

    beta = brentq(determinant, 3.93, 4.7300)
    mode = first_bending_mode([0, LENGTH], [EI], [MU], [(0.0, ratio * MU * LENGTH)])
    assert mode.frequency == pytest.approx(frequency(beta), rel=1e-6)


def test_sections_and_point_masses_do_not_depend_on_the_mesh():
    """A stepped beam with masses between nodes: converged, and orthogonal to rigid motion as a free mode must be."""
    edges, ei, mu, points = [0, 0.3, 0.75, LENGTH], [120.0, 40.0, 90.0], [1.0, 0.5, 0.7], [(0.071, 0.1), (0.8123, 0.25)]
    coarse, fine = (first_bending_mode(edges, ei, mu, points, elements=n) for n in (24, 192))
    assert coarse.frequency == pytest.approx(fine.frequency, rel=1e-5)
    np.testing.assert_allclose([coarse.at(z) for z in (0.0, 0.4, 1.1)], [fine.at(z) for z in (0.0, 0.4, 1.1)], rtol=1e-4)
    z = (np.arange(6000) + 0.5) * LENGTH / 6000
    phi, density = np.array([fine.at(s)[0] for s in z]), np.array(mu)[np.searchsorted(edges, z) - 1]
    lumps = np.array([(s, m, fine.at(s)[0]) for s, m in points])
    total = lambda w: (density * phi * w(z)).sum() * LENGTH / 6000 + (lumps[:, 1] * lumps[:, 2] * w(lumps[:, 0])).sum()  # noqa: E731
    assert abs(total(np.ones_like)) < 1e-6 and abs(total(lambda s: s)) < 1e-6


def test_impossible_beams_are_rejected():
    with pytest.raises(ValueError, match="ascending section edges"):
        first_bending_mode([0, 1.0], [EI, EI], [MU, MU])
    with pytest.raises(ValueError, match="positive stiffness and mass"):
        first_bending_mode([0, 0.5, 1.0], [EI, EI], [MU, 0.0])


# --- in the plant -----------------------------------------------------------------------------------


MODE = first_bending_mode([0, LENGTH], [EI], [MU], [(0.05, 0.1)])
OMEGA = 2 * math.pi * MODE.frequency


def make(rho=0.0, thrust=0.0, lift=(), modes=None, **kw):
    # The huge exhaust speed keeps the propellant, and with it the mode, constant.
    motor = CylinderMotor(thrust=thrust, ve=1e12)
    module = FlexModule(modes or {0.0: MODE}, **{"damping_ratio": 0.02, "gimbal_station": 0.05, "imu_station": 1.0, "lift": lift, **kw})
    plant = Plant(UniformEnvironment(rho=rho), motor, MassModel(rod_airframe(length=LENGTH), motor), modules=(module,))
    return plant


def run(plant, t_end, ep=None, **blocks):
    ctx = plant.context(ep or EpisodeParams.nominal(1, dtype=F64), ignite=True)
    x0 = plant.layout.zeros(1, dtype=F64)
    for name, v in blocks.items():
        x0[:, plant.layout[name] if name in plant.layout else getattr(S, name)] = torch.tensor(v, dtype=F64)
    u = torch.zeros(1, 2, dtype=F64)
    return integrate(lambda t, x, c: plant(t, x, u, c), 0.0, x0, ctx, t_end=t_end, layout=plant.layout, rtol=1e-8, atol=1e-12, sample_dt=t_end / 40)


def test_lateral_thrust_rings_the_mode_like_a_damped_oscillator():
    side = torch.tensor([[0.04, -0.02]], dtype=F64)
    plant = make(thrust=15.0)
    s = run(plant, 0.08, EpisodeParams.nominal(1, dtype=F64).replace(thrust_misalign=side))
    zeta, wd, t = 0.02, OMEGA * math.sqrt(1 - 0.02**2), s.samples.t[:, 0].numpy()
    force = 15.0 * side[0].numpy() / math.sqrt(1 + 0.04**2 + 0.02**2)
    settled = MODE.at(0.05)[0] * force / (MODE.modal_mass * OMEGA**2)
    step = 1 - np.exp(-zeta * OMEGA * t) * (np.cos(wd * t) + zeta / math.sqrt(1 - zeta**2) * np.sin(wd * t))
    q = s.samples.x[:, 0, plant.layout["flex"]].numpy()
    np.testing.assert_allclose(q[:, :2], step[:, None] * settled, atol=1e-6 * np.abs(settled).max())
    assert settled[0] > 0, "pushing the tail toward +x must bend it toward +x"


def test_gyro_and_gimbal_see_the_local_slope_of_the_bent_airframe():
    plant = make()
    x = plant.layout.zeros(1, dtype=F64)
    x[:, plant.layout["flex"]] = torch.tensor([2e-4, -1e-4, 0.03, 0.05], dtype=F64)
    aux = plant.evaluate(torch.zeros(1, 1, dtype=F64), x, torch.zeros(1, 2, dtype=F64), plant.context(EpisodeParams.nominal(1, dtype=F64))).aux
    axis = torch.tensor([[0.0, 0.0, 1.0]], dtype=F64)
    for key, station in (("flex_angle_imu", 1.0), ("flex_angle_gimbal", 0.05)):
        slope = MODE.at(station)[1]
        leaning = quat_rotate(quat_exp(aux[key]), axis)[0]       # where the local airframe axis points
        np.testing.assert_allclose(leaning[:2], [slope * 2e-4, slope * -1e-4], rtol=1e-6)
    np.testing.assert_allclose(aux["flex_rate_imu"][0], MODE.at(1.0)[1] * np.array([-0.05, 0.03, 0.0]), rtol=1e-12)
    q_accel = -(OMEGA**2) * np.array([2e-4, -1e-4]) - 2 * 0.02 * OMEGA * np.array([0.03, 0.05])
    np.testing.assert_allclose(aux["flex_accel_imu"][0], [*(MODE.at(1.0)[0] * q_accel), 0.0], rtol=1e-9)


def test_lift_drives_and_damps_the_mode_from_each_station():
    """Modal force summed station by station in the test, for an arbitrary state."""
    lift = [(1.1, 0.010), (0.1, 0.035)]
    plant = make(rho=1.2, lift=lift)
    x = plant.layout.zeros(1, dtype=F64)
    x[:, S.VEL], x[:, S.OMEGA] = torch.tensor([2.0, -1.5, 40.0], dtype=F64), torch.tensor([0.7, -1.1, 3.0], dtype=F64)
    x[:, plant.layout["flex"]] = torch.tensor([1e-4, 2e-4, 0.3, -0.2], dtype=F64)
    out = plant.evaluate(torch.zeros(1, 1, dtype=F64), x, torch.zeros(1, 2, dtype=F64), plant.context(EpisodeParams.nominal(1, dtype=F64)))
    v, w, q, q_rate = x[0, S.VEL].numpy(), x[0, S.OMEGA].numpy(), np.array([1e-4, 2e-4]), np.array([0.3, -0.2])
    modal_force = np.zeros(2)
    for z, slope in lift:
        phi = MODE.at(z)[0]
        local = (v + np.cross(w, [0, 0, z] - out.mass.cg[0].numpy()))[:2] + phi * q_rate
        modal_force -= phi * 0.5 * 1.2 * np.linalg.norm(v) * slope * local
    expected = modal_force / MODE.modal_mass - 2 * 0.02 * OMEGA * q_rate - OMEGA**2 * q
    np.testing.assert_allclose(out.xdot[0, plant.layout["flex"]], [*q_rate, *expected], rtol=1e-9)


def test_swinging_the_motor_reacts_on_the_mode():
    """Generalized force from the kinetic energy of the motor, written as two point masses in the test."""
    pivot, below, half, m = 0.25, 0.12, 0.05, 0.3           # motor centre behind the pivot, half length, mass
    motor = MassItem("motor", m, np.array([0.0, 0.0, pivot - below]), np.diag([m * half**2] * 2 + [1e-5]))
    servo = GimbalServo(Gimbal(pivot=pivot, time_constant=0.02, damping_ratio=0.8, limit_deg=10, rate_limit_deg_s=None))
    module = FlexModule({0.0: MODE}, damping_ratio=0.0, gimbal_station=pivot, imu_station=1.0, servo=servo, swinging={0.0: motor})
    still = CylinderMotor(thrust=0.0)
    plant = Plant(UniformEnvironment(), still, MassModel(rod_airframe(length=LENGTH), still), modules=(module,))

    phi, slope = MODE.at(pivot)

    def kinetic_energy(q_rate, gimbal_rate):
        """The motor turns with the local airframe slope plus the gimbal and hangs behind the pivot."""
        turn = slope * q_rate + gimbal_rate
        return sum(0.5 * (m / 2) * (phi * q_rate - (below + s) * turn) ** 2 for s in (-half, half))

    coupling = kinetic_energy(1, 1) - kinetic_energy(1, 0) - kinetic_energy(0, 1)     # d2T / dq' d(gimbal')
    command = torch.tensor([[0.05, -0.03]], dtype=F64)
    accel = command[0].numpy() / 0.02**2                                             # servo at rest, unsaturated
    out = plant(torch.zeros(1, 1, dtype=F64), plant.layout.zeros(1, dtype=F64), command, plant.context(EpisodeParams.nominal(1, dtype=F64)))
    np.testing.assert_allclose(out[0, plant.layout["flex"]][2:], -coupling * accel / MODE.modal_mass, rtol=1e-9)
    assert float(out[0, plant.layout["flex"].start + 2]) > 0, "throwing the motor toward -x pushes the tail toward +x"


def test_frequency_follows_the_propellant():
    """The table is interpolated between the modes given, here a full and an empty motor."""
    full = first_bending_mode([0, LENGTH], [EI], [MU], [(0.05, 0.6)])
    plant = make(modes={0.0: MODE, 0.5: full})
    assert full.frequency < 0.95 * MODE.frequency
    x = plant.layout.zeros(1, dtype=F64)
    x[:, plant.layout["flex"].start] = 1.0
    u, t = torch.zeros(1, 2, dtype=F64), torch.zeros(1, 1, dtype=F64)
    stiffness = -plant(t, x, u, plant.context(EpisodeParams.nominal(1, dtype=F64)))[0, plant.layout["flex"].start + 2]
    assert float(stiffness) == pytest.approx((2 * math.pi * full.frequency) ** 2, rel=1e-12), "the motor of this plant is full"


def test_a_soft_airframe_does_not_disturb_the_rigid_motion():
    s = run(make(), 0.02, flex=[1e-3, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(s.x[0, :S.BASE], [0, 0, 0, 0, 0, 0, 1] + [0] * 10, atol=1e-15)


# --- from a vehicle -----------------------------------------------------------------------------------


def stage(**kw):
    tube = dict(diameter=0.08, wall_thickness=0.0015, material="fiberglass")
    return Stage(body=[BodyTube(length=0.5, **tube), BodyTube(length=0.7, **tube)], **kw)


def built_flex(st, motor, **structure):
    return build_flex(Structure(flexible=True, **structure), [st], build_geometry([st]), motor, gimbal_station=0.1, imu_station=0.9)


def spectrum(module):
    """Propellant mass (kg) and frequency (Hz) of the module's table."""
    return module.modal.axis.x.numpy(), module.modal.y[:, 0].numpy() / (2 * math.pi)


def test_builder_reproduces_a_bare_tube():
    motor = CylinderMotor(thrust=0.0, prop_mass=1e-9, case_mass=1e-9)
    _, f = spectrum(built_flex(stage(), motor))
    outer, inner = 0.04, 0.0385
    ei, mu = 18e9 * math.pi / 4 * (outer**4 - inner**4), 1850 * math.pi * (outer**2 - inner**2)
    np.testing.assert_allclose(f, 4.730040744862704**2 / (2 * math.pi) * math.sqrt(ei / (mu * 1.2**4)), rtol=1e-5)


def test_builder_follows_parts_burn_and_measurements():
    motor = CylinderMotor(thrust=20.0, prop_mass=0.3, case_mass=0.1)
    ballast = MassPart(mass=0.4, length=0.1, diameter=0.06, placement=Placement(anchor="fore", offset=-0.05))
    nose = NoseCone(length=0.2, diameter=0.08, material="pla")
    st = stage()
    st = Stage(body=[nose, *st.body], parts=[ballast])
    left, f = spectrum(built_flex(st, motor))
    np.testing.assert_allclose(left, np.linspace(0.0, 0.3, 5), atol=1e-12)
    assert np.all(np.diff(f) < 0), "a heavier motor lowers the frequency"
    assert f[0] < 0.8 * spectrum(built_flex(stage(), motor))[1][0], "the ballast and nose lower it further"
    # Twice the mass in a measured airframe at the same stiffness: slower by about sqrt(2) with an empty motor.
    airframe = build_geometry([st]).airframe
    heavy = Stage(body=st.body, parts=st.parts, measured=MeasuredMass(mass=2 * airframe.mass, cg=tuple(airframe.cg)))
    light_motor = CylinderMotor(thrust=0.0, prop_mass=1e-9, case_mass=1e-9)
    assert spectrum(built_flex(heavy, light_motor))[1][0] == pytest.approx(spectrum(built_flex(st, light_motor))[1][0] / math.sqrt(2), rel=1e-6)
    # A measured frequency belongs to the loaded rocket; the change during the burn stays.
    measured = spectrum(built_flex(st, motor, frequency_hz=42.0))[1]
    np.testing.assert_allclose(measured, f * 42.0 / f[-1], rtol=1e-12)


def test_cad_airframe_needs_a_measured_frequency():
    simple = build_geometry([stage()])
    cad = [Stage(cad=CadModel(file="rocket.step"))]
    motor = CylinderMotor(thrust=0.0)
    kw = dict(gimbal_station=0.1, imu_station=0.9)
    with pytest.raises(ValueError, match="structure.frequency_hz"):
        build_flex(Structure(flexible=True), cad, simple, motor, **kw)
    assert spectrum(build_flex(Structure(flexible=True, frequency_hz=30.0), cad, simple, motor, **kw))[1][-1] == pytest.approx(30.0)
