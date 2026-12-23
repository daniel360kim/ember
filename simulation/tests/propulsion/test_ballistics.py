"""Nozzle flow and chamber pressure against closed forms, tables and RocketPy."""

import math

import numpy as np
import pytest

from ember_sim.core.constants import P_SL
from ember_sim.propulsion import simulate_grain_motor
from ember_sim.propulsion.nozzle import (
    GAS_CONSTANT, Nozzle, characteristic_velocity, ideal_exit_area, mach_at_pressure, pressure_ratio, supersonic_mach, throat_area_fraction,
    throat_length_efficiency,
)
from ember_sim.spec.vehicle import Grain, GrainMotor, NozzleSpec, PropellantSpec

APCP = PropellantSpec()
GAS_ENERGY = GAS_CONSTANT / APCP.molar_mass * APCP.combustion_temperature  # R T
C_STAR = characteristic_velocity(APCP.combustion_temperature, APCP.molar_mass, APCP.gamma)
THROAT = math.pi * 0.011**2


def motor(*grains, propellant=APCP, nozzle=None, **kw):
    nozzle = nozzle or NozzleSpec(throat_diameter=0.022, exit_diameter=0.055)
    case = dict(case_mass=2.0, case_diameter=0.075, case_length=0.7)
    return GrainMotor(grains=list(grains), propellant=propellant, nozzle=nozzle, **{**case, **kw})


def bates(count=5, ends=0, length=0.12):
    return Grain(outer_diameter=0.066, core_diameter=0.03, length=length, count=count, inhibited_ends=ends)


# --- nozzle ------------------------------------------------------------------------------


@pytest.mark.parametrize("mach, p_ratio, area", [(1.5, 0.2724, 1.176), (2.0, 0.1278, 1.688), (3.0, 0.02722, 4.235), (4.0, 0.006586, 10.72)])
def test_isentropic_relations_match_naca_1135(mach, p_ratio, area):
    """Table II of NACA Report 1135, gamma = 1.4."""
    assert pressure_ratio(mach, 1.4) == pytest.approx(p_ratio, rel=4e-4)
    assert 1 / throat_area_fraction(mach, 1.4) == pytest.approx(area, rel=4e-4)
    assert supersonic_mach(area, 1.4) == pytest.approx(mach, rel=4e-4)
    assert mach_at_pressure(p_ratio, 1.4) == pytest.approx(mach, rel=4e-4)


def test_full_flowing_nozzle_has_the_textbook_thrust_coefficient():
    g, eps, p_c = 1.2, 8.0, 7e6
    p_e = p_c * pressure_ratio(supersonic_mach(eps, g), g)
    velocity_term = math.sqrt(2 * g**2 / (g - 1) * (2 / (g + 1)) ** ((g + 1) / (g - 1)) * (1 - (p_e / p_c) ** ((g - 1) / g)))
    ideal = velocity_term + (p_e - P_SL) / p_c * eps
    assert Nozzle(1e-4, eps * 1e-4, g, 1500.0).thrust(p_c, P_SL) == pytest.approx(ideal * p_c * 1e-4, rel=1e-10)
    lossy = Nozzle(1e-4, eps * 1e-4, g, 1500.0, divergence=math.radians(15), efficiency=0.9)
    cone = 0.5 * (1 + math.cos(math.radians(15)))
    assert lossy.thrust(p_c, P_SL) == pytest.approx(0.9 * (cone * velocity_term + (p_e - P_SL) / p_c * eps) * p_c * 1e-4, rel=1e-10)
    assert ideal_exit_area(1000.0, p_c, P_SL, g) == pytest.approx(1000 / (g * mach_at_pressure(P_SL / p_c, g) ** 2 * P_SL))


def test_thrust_and_flow_stay_continuous_and_positive_down_to_ambient_pressure():
    n = Nozzle(THROAT, 9 * THROAT, 1.21, C_STAR)
    p = np.geomspace(P_SL, 8e6, 40001)
    thrust, flow = n.thrust(p, P_SL), n.mass_flow(p, P_SL)
    assert thrust[0] == flow[0] == 0.0
    assert thrust[1:].min() > 0 and np.all(np.diff(flow) > 0)
    # No steps where the throat chokes, the jet detaches, or the nozzle fills.
    assert np.abs(np.diff(thrust)).max() < 5e-4 * thrust[-1]
    choked = p > 2 * P_SL
    np.testing.assert_allclose(flow[choked], p[choked] * THROAT / C_STAR, rtol=1e-12)


def test_throat_length_costs_thrust():
    assert throat_length_efficiency(0.95, 0.0, 0.01) == 0.95
    assert throat_length_efficiency(0.95, 0.003, 0.01) == pytest.approx(0.95 - 0.0333 * 0.3)
    assert throat_length_efficiency(0.95, 0.006, 0.01) == 0.905


# --- chamber -----------------------------------------------------------------------------


def quasi_steady(p, burning_area, prop=APCP, throat=THROAT):
    """Equilibrium pressure, with the small share of gas that fills the volume it vacates."""
    c_star = characteristic_velocity(prop.combustion_temperature, prop.molar_mass, prop.gamma)
    stored = p * prop.molar_mass / (GAS_CONSTANT * prop.combustion_temperature)  # gas density
    return ((prop.density - stored) * prop.burn_rate_coeff * c_star * burning_area / throat) ** (1 / (1 - prop.burn_rate_exponent))


def test_end_burner_holds_the_closed_form_pressure():
    prop = PropellantSpec(density=1700, burn_rate_coeff=1e-4, burn_rate_exponent=0.4, combustion_temperature=2000, molar_mass=0.034, gamma=1.2)
    spec = motor(Grain(geometry="endburner", outer_diameter=0.023, length=0.085), propellant=prop, case_mass=0.04, case_diameter=0.029,
                 case_length=0.114, nozzle=NozzleSpec(throat_diameter=0.0045, exit_diameter=0.008))
    m, r = simulate_grain_motor(spec)
    steady = (m.time > 0.1) & (r.burning_area > 0)
    area, throat = math.pi * 0.0115**2, math.pi * 0.00225**2
    np.testing.assert_allclose(r.pressure[steady], quasi_steady(r.pressure[steady], area, prop, throat), rtol=1e-4)
    rate = 1e-4 * r.pressure[steady].mean() ** 0.4
    assert m.time[r.burning_area == 0].min() == pytest.approx(0.085 / rate, rel=2e-3)
    np.testing.assert_allclose(m.thrust[steady], m.thrust[steady][0], rtol=1e-4)
    assert (m.prop_cg[0], m.prop_cg[-1]) == pytest.approx((0.057, 0.057 + 0.0425), abs=1e-5)


def test_bates_pressure_follows_the_closed_form_burning_area():
    m, r = simulate_grain_motor(motor(bates()))
    x = r.burned_depth
    area = 5 * 2 * math.pi * (0.033**2 - (0.015 + x) ** 2 + (0.015 + x) * (0.12 - 2 * x))
    steady = (m.time > 0.05) & (r.burning_area > 0)
    np.testing.assert_allclose(r.burning_area[steady], area[steady], rtol=1e-5)
    np.testing.assert_allclose(r.kn[steady], area[steady] / THROAT, rtol=1e-5)
    np.testing.assert_allclose(r.pressure[steady], quasi_steady(r.pressure[steady], area[steady]), rtol=2e-3)
    assert r.burning_area[steady].max() / r.burning_area[steady].min() < 1.12, "these proportions burn nearly neutrally"


def test_mass_leaving_the_nozzle_is_the_propellant_that_was_loaded():
    """The pressure history alone, before any normalisation, must account for the propellant."""
    star = Grain(geometry="star", outer_diameter=0.066, core_diameter=0.02, length=0.6, params={"points": 5, "point_diameter": 0.045})
    nozzle = Nozzle(THROAT, 6.25 * THROAT, APCP.gamma, C_STAR)
    for grain in (bates(), star):
        m, r = simulate_grain_motor(motor(grain))
        assert np.trapezoid(nozzle.mass_flow(r.pressure, P_SL), m.time) == pytest.approx(m.propellant_mass, rel=3e-3)
        assert np.trapezoid(m.mass_flow, m.time) == pytest.approx(m.propellant_mass, rel=1e-12)
        assert m.prop_mass[-1] == 0.0 and np.all(m.prop_inertia[-1] == 0.0)


def test_tail_off_empties_the_chamber_exponentially():
    """Choked outflow of gas at constant temperature: p falls by e every V c* / (R T A_t)."""
    m, r = simulate_grain_motor(motor(bates()))
    tail = (r.burning_area == 0) & (r.pressure > 3 * P_SL)
    decay = -np.polyfit(m.time[tail], np.log(r.pressure[tail]), 1)[0]
    cone = math.pi / 24 * (0.066 - 0.022) * (0.066**2 + 0.066 * 0.022 + 0.022**2)
    volume = math.pi * 0.033**2 * 0.6 + cone
    assert 1 / decay == pytest.approx(volume * C_STAR / (GAS_ENERGY * THROAT), rel=5e-3)


def test_inhibiting_the_ends_makes_the_burn_progressive():
    free, half, closed = (simulate_grain_motor(motor(bates(ends=n)))[1] for n in (0, 1, 2))
    assert free.max_pressure < half.max_pressure < closed.max_pressure
    burning = closed.burning_area > 0
    assert np.all(np.diff(closed.burning_area[burning]) > 0)


def test_grains_of_different_shape_share_one_chamber():
    finocyl = Grain(geometry="finocyl", outer_diameter=0.066, core_diameter=0.02, length=0.2, params={"fins": 4, "fin_width": 0.004, "fin_length": 0.012})
    m, r = simulate_grain_motor(motor(bates(3), finocyl))
    fins_only = simulate_grain_motor(motor(finocyl, nozzle=NozzleSpec(throat_diameter=0.012, exit_diameter=0.03)))[0]
    bates_only = simulate_grain_motor(motor(bates(3), nozzle=NozzleSpec(throat_diameter=0.016, exit_diameter=0.04)))[0]
    assert m.propellant_mass == pytest.approx(fins_only.propellant_mass + bates_only.propellant_mass)
    # The stack fills 0.56 of the 0.70 m case; the last shape to burn out is the finocyl at the aft end.
    centres, masses = np.array([0.57, 0.45, 0.33, 0.17]), np.array([bates_only.propellant_mass / 3] * 3 + [fins_only.propellant_mass])
    assert m.prop_cg[0] == pytest.approx(centres @ masses / masses.sum(), rel=1e-6)
    assert m.prop_cg[-1] == pytest.approx(0.17, abs=1e-3)


def test_bates_mass_properties_match_rocketpy():
    """RocketPy regresses the same grains from the thrust curve; only its exhaust speed is constant."""
    rocketpy = pytest.importorskip("rocketpy")
    m, _ = simulate_grain_motor(motor(bates()))
    other = rocketpy.SolidMotor(
        thrust_source=np.column_stack([m.time, m.thrust]).tolist(), burn_time=m.burn_time, dry_mass=2.0, dry_inertia=(0, 0, 0),
        nozzle_radius=0.0275, throat_radius=0.011, grain_number=5, grain_density=1750, grain_outer_radius=0.033,
        grain_initial_inner_radius=0.015, grain_initial_height=0.12, grain_separation=0.0, grains_center_of_mass_position=0.35,
        center_of_dry_mass_position=0.35, nozzle_position=0.0, coordinate_system_orientation="nozzle_to_combustion_chamber",
    )
    t = np.linspace(0, 0.98 * m.burn_time, 60)
    their_mass, their_transverse, their_axial, their_cg = (np.array([float(f(s)) for s in t]) for f in (
        other.propellant_mass, other.propellant_I_11, other.propellant_I_33, other.center_of_propellant_mass))
    ours = lambda history: np.interp(t, m.time, history)  # noqa: E731
    assert m.propellant_mass == pytest.approx(other.propellant_initial_mass, rel=1e-6)
    np.testing.assert_allclose(ours(m.prop_mass), their_mass, atol=3e-3 * m.propellant_mass)
    np.testing.assert_allclose(ours(m.prop_cg), their_cg, rtol=1e-9)
    # Inertia depends on what is left, not on when it burned: compare at equal mass.
    at_mass = lambda history: np.interp(-their_mass, -m.prop_mass, history)  # noqa: E731
    np.testing.assert_allclose(at_mass(m.prop_inertia[:, 0]), their_transverse, rtol=2e-3)
    np.testing.assert_allclose(at_mass(m.prop_inertia[:, 1]), their_axial, rtol=2e-3)


@pytest.mark.parametrize("spec, message", [
    (dict(grains=[bates(6)]), "the grains are 0.72 m long but the case only 0.7 m"),
    (dict(grains=[bates()], case_diameter=0.06), "a grain is wider than the case"),
    (dict(grains=[bates()], nozzle=NozzleSpec(throat_diameter=0.07, exit_diameter=0.08)), "as wide as the grain"),
    (dict(grains=[bates()], nozzle=NozzleSpec(throat_diameter=0.02, exit_diameter=0.01)), "exit is smaller than its throat"),
    (dict(grains=[bates(1)], nozzle=NozzleSpec(throat_diameter=0.06, exit_diameter=0.07)), "never builds up pressure"),
    (dict(grains=[bates()], propellant=PropellantSpec(burn_rate_coeff=5e-3)), "exceeds 100 MPa"),
    (dict(grains=[Grain(geometry="endburner", outer_diameter=0.066, length=0.1, count=2)]), "one longer grain"),
])
def test_impossible_motors_are_explained(spec, message):
    grains = spec.pop("grains")
    with pytest.raises(ValueError, match=message):
        simulate_grain_motor(motor(*grains, **spec))
