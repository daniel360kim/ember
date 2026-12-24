"""Turning a thrust curve into mass flow, mass, CG and inertia."""

import math

import numpy as np
import pytest

from ember_sim.core.constants import P_SL
from ember_sim.propulsion import MotorLibrary
from ember_sim.propulsion.data import GrainEnvelope, clean_curve, curve_of, motor_from_curve, motor_from_spec, nozzle_fill
from ember_sim.propulsion.naming import common_name, impulse_class, manufacturer_name
from ember_sim.spec.vehicle import ThrustCurve

CURVE = [0.0, 0.1, 0.4, 2.0, 2.2], [0.0, 60.0, 40.0, 30.0, 0.0]
IMPULSE = 0.5 * 0.1 * 60 + 0.5 * 0.3 * 100 + 0.5 * 1.6 * 70 + 0.5 * 0.2 * 30  # trapezoids
SIZE = dict(propellant_mass=0.04, total_mass=0.09, diameter=0.029, length=0.12)


def make(burn="core", exit_diameter=0.012, port=0.008, **kw):
    return motor_from_curve("G38", "Test", *CURVE, envelope=GrainEnvelope(burn, 0.024, port, 0.09, 0.07), exit_diameter=exit_diameter, **SIZE, **kw)


def test_impulse_and_consumed_mass_are_exact():
    m = make()
    assert m.total_impulse == pytest.approx(IMPULSE, rel=1e-14)
    np.testing.assert_allclose(np.interp(CURVE[0], m.time, m.thrust), CURVE[1], atol=1e-12)
    assert m.prop_mass[0] == 0.04 and m.prop_mass[-1] == 0.0
    assert np.trapezoid(m.mass_flow, m.time) == pytest.approx(0.04, rel=1e-14)
    assert m.total_mass == pytest.approx(0.09)


def test_mass_flow_follows_vacuum_thrust():
    """Constant exhaust speed: (sea-level thrust + ambient pressure on the exit) / mdot is one number."""
    m = make(exit_diameter=0.02)
    vacuum = m.thrust + P_SL * math.pi * 0.01**2 * nozzle_fill(m.thrust)
    speed = vacuum[1:-1] / m.mass_flow[1:-1]
    np.testing.assert_allclose(speed, speed[0], rtol=1e-12)
    assert speed[0] > IMPULSE / 0.04, "vacuum exhaust speed must exceed the sea-level value"


def test_core_burner_is_a_hollow_cylinder_with_a_growing_port():
    m = make("core")
    left = m.prop_mass / 0.04
    port2 = 0.012**2 - (0.012**2 - 0.004**2) * left  # what volume conservation demands
    axial = 0.5 * m.prop_mass * (0.012**2 + port2)
    np.testing.assert_allclose(m.prop_inertia[:, 1], axial, rtol=1e-12)
    np.testing.assert_allclose(m.prop_inertia[:, 0], 0.5 * axial + m.prop_mass * 0.09**2 / 12, rtol=1e-12)
    np.testing.assert_allclose(m.prop_cg, 0.07)


def test_end_burner_shortens_toward_the_nose():
    m = make("end", port=0.0)
    length = 0.09 * m.prop_mass / 0.04
    np.testing.assert_allclose(m.prop_cg + 0.5 * length, 0.07 + 0.045, rtol=1e-12)  # forward face stays
    np.testing.assert_allclose(m.prop_inertia[:, 0], m.prop_mass * (3 * 0.012**2 + length**2) / 12, atol=1e-18)
    assert m.prop_cg[0] == pytest.approx(0.07) and m.prop_cg[-1] == pytest.approx(0.115)


def test_thrust_curve_spec_uses_its_documented_defaults():
    spec = ThrustCurve(name="x", time=CURVE[0], thrust=CURVE[1], **SIZE)
    m = motor_from_spec(spec)
    axial = 0.5 * 0.04 * (0.5 * 0.85 * 0.029) ** 2  # solid grain, 0.85 of the case diameter
    np.testing.assert_allclose(m.prop_inertia[0], [0.5 * axial + 0.04 * 0.12**2 / 12, axial], rtol=1e-12)
    assert m.prop_cg[0] == pytest.approx(0.06)


def on_a_test_stand():
    """A curve as a load cell records it a thousand times per second: up in a millisecond, then a slow swell without any corner."""
    time = np.arange(0.0, 3.0005, 0.001)
    thrust = 20.0 + 15.0 * np.sin(np.pi * time / 3.0) - 20.0 * (time / 3.0) ** 6
    return motor_from_curve("bench", "own", time, thrust, propellant_mass=0.05, total_mass=0.1, diameter=0.029, length=0.12)


@pytest.mark.parametrize("motor", ["Estes F15", "Cesaroni M1670-BS", "own", "test stand"])
def test_a_motor_can_be_written_into_a_vehicle_file(motor):
    """As a thrust curve from which the same motor comes back, grain and nozzle included, without the samples in between."""
    own = {"own": lambda: make(port=0.008, case_cg=0.05, case_inertia=(1e-5, 2e-6)), "test stand": on_a_test_stand}
    known = own[motor]() if motor in own else MotorLibrary.default().find(motor)
    curve = curve_of(known)
    again = motor_from_spec(ThrustCurve.model_validate(curve.model_dump(mode="json")))
    assert len(curve.time) < len(known.time)
    # The flow has a corner of its own where the jet begins to fill the nozzle, and that may lie between two of the samples left.
    for name, close in (("thrust", 2e-5), ("mass_flow", 5e-4), ("prop_mass", 1e-4), ("prop_cg", 1e-4), ("prop_inertia", 1e-4)):
        before, after = getattr(known, name), getattr(again, name)
        at = [np.column_stack([np.interp(known.time, m.time, column) for column in np.atleast_2d(value.T)]) for m, value in ((known, before), (again, after))]
        np.testing.assert_allclose(at[1], at[0], atol=close * np.abs(before).max(), err_msg=name)
    assert (again.case_cg, again.case_mass, again.exit_diameter) == pytest.approx((known.case_cg, known.case_mass, known.exit_diameter))
    np.testing.assert_allclose(again.case_inertia, known.case_inertia)


@pytest.mark.parametrize("propellant, impulse, burns_from_the_end", [
    (0.0108, 8.82, True),    # Estes C6, black powder (ThrustCurve.org)
    (0.0211, 16.84, True),   # Estes D12, black powder
    (0.0178, 33.56, False),  # Estes E30, composite
    (3.101, 6026.0, False),  # Cesaroni M1670, composite
])
def test_files_without_a_grain_are_classified_by_specific_impulse(propellant, impulse, burns_from_the_end):
    m = motor_from_curve("x", "", [0, 0.01, 1.0, 1.01], [0, impulse, impulse, 0], propellant_mass=propellant,
                         total_mass=2 * propellant, diameter=0.05, length=0.5)
    assert (m.prop_cg[-1] > m.prop_cg[0] + 1e-3) == burns_from_the_end


def test_estimated_nozzle_suits_the_motor():
    """The schema's 0.6 of the case fits high-power reloads but would swamp a small motor's thrust."""
    big = motor_from_curve("M1670", "", [0, 0.01, 3.9, 3.91], [0, 1545, 1545, 0], propellant_mass=3.1, total_mass=5.2, diameter=0.075, length=0.757)
    assert big.exit_diameter == pytest.approx(0.6 * 0.075, rel=0.05)
    small = motor_from_curve("F15", "", [0, 0.01, 3.4, 3.41], [0, 14.4, 14.4, 0], propellant_mass=0.06, total_mass=0.103, diameter=0.029, length=0.114)
    pressure_thrust = P_SL * 0.25 * math.pi * small.exit_diameter**2
    assert 0.1 < pressure_thrust / 14.4 < 0.25


@pytest.mark.parametrize("time, thrust, t_expected, f_expected", [
    ([0.05, 1.0], [10, 0], [0, 0.05, 1.0], [0, 10, 0]),                                # origin missing
    ([0, 0, 1], [0, 10, 0], [0, 1e-4, 1], [0, 10, 0]),                                 # step at ignition
    ([0, 1], [10, 0], [0, 1e-3, 1], [0, 10, 0]),                                       # starts at full thrust
    ([0, 1, 2], [0, 10, 5], [0, 1, 2, 2.001], [0, 10, 5, 0]),                          # stops at half thrust
    ([0, 2, 1, 3], [0, 8, 10, 0], [0, 1, 2, 3], [0, 10, 8, 0]),                        # out of order
    ([0, 1, 1, 1, 2], [0, 10, 10, 6, 0], [0, 1, 1.0001, 2], [0, 10, 6, 0]),            # repeated and stepped
    ([0, 1, 2, 2], [0, 10, 6, 0], [0, 1, 2, 2.0001], [0, 10, 6, 0]),                   # step at burnout
    ([0, 1, 1, 1.00001, 2], [0, 10, 6, 5, 0], [0, 1, 1.000005, 1.00001, 2], [0, 10, 6, 5, 0]),  # step with a close neighbour
    ([0, 1, 2, 3, 4], [0, 10, 0, 0, 0], [0, 1, 2], [0, 10, 0]),                        # idle samples at the end
])
def test_clean_curve_repairs_what_real_files_contain(time, thrust, t_expected, f_expected):
    t, f = clean_curve(time, thrust)
    np.testing.assert_allclose(t, t_expected)
    np.testing.assert_allclose(f, f_expected)


def test_fast_recordings_keep_their_time_axis():
    time = np.arange(0, 1.00001, 2e-5)  # a load cell read at 50 kHz
    thrust = 100 * np.sin(np.pi * time / time[-1]).clip(0)
    thrust[-1] = 0
    t, f = clean_curve(time, thrust)
    np.testing.assert_array_equal(t, time)
    np.testing.assert_array_equal(f, thrust)


@pytest.mark.parametrize("time, thrust, message", [
    ([0], [1], "at least two"),
    ([0, 1], [0, 0], "no impulse"),
    ([0, 0], [5, 8], "no impulse"),
    ([-1, 1], [0, 5], "ignition is at 0"),
    ([0, 1, 2], [0, 5, -1], "must not be negative"),
    ([0, 1, 2], [0, float("nan"), 0], "finite"),
])
def test_unusable_curves_are_refused(time, thrust, message):
    with pytest.raises(ValueError, match=message):
        clean_curve(time, thrust)


def test_inconsistent_motors_are_refused():
    with pytest.raises(ValueError, match="at most the loaded mass"):
        motor_from_curve("x", "", *CURVE, propellant_mass=0.1, total_mass=0.09, diameter=0.029, length=0.1)
    with pytest.raises(ValueError, match="sticks out of the case"):
        motor_from_spec(ThrustCurve(time=CURVE[0], thrust=CURVE[1], propellant_length=0.1, propellant_offset=0.03, **SIZE))
    with pytest.raises(ValueError, match="core diameter must be smaller"):
        motor_from_spec(ThrustCurve(time=CURVE[0], thrust=CURVE[1], core_diameter=0.026, **SIZE))


def test_average_thrust_counts_only_the_certified_burn_time():
    """A long tail below 5 percent of peak changes the burn time but not the number in the name."""
    plain = motor_from_curve("x", "", [0, 0.1, 1.9, 2.0], [0, 100, 100, 0], **SIZE)
    tail = motor_from_curve("x", "", [0, 0.1, 1.9, 2.0, 5.0], [0, 100, 100, 4, 0], **SIZE)
    assert plain.average_thrust == pytest.approx((180 + 0.5 * 0.19 * 105) / 1.99, rel=1e-6)  # between the 5 N crossings
    assert tail.average_thrust == pytest.approx(plain.average_thrust, rel=2e-3)
    assert tail.burn_time == 5.0


def test_impulse_classes():
    limits = {0.3125: "1/8A", 0.625: "1/4A", 1.25: "1/2A", 2.5: "A", 5: "B", 10: "C", 20: "D", 40: "E", 80: "F", 160: "G", 320: "H", 640: "I",
              1280: "J", 2560: "K", 5120: "L", 10240: "M", 20480: "N", 40960: "O"}
    for limit, letter in limits.items():
        assert impulse_class(limit) == letter
        assert impulse_class(limit + 0.02) != letter


@pytest.mark.parametrize("designation, short", [
    ("F15", "F15"), ("F15-4", "F15"), ("M1670-BS", "M1670"), ("6251M1670-BS-P", "M1670"), ("1281-K360-WH-13A", "K360"), ("K1000T-P", "K1000"),
    ("HP-L1000W", "L1000"), ("1/2A6-2", "1/2A6"), ("8429-M2020-IM-P", "M2020"), ("my motor", "my motor"),
])
def test_common_names(designation, short):
    assert common_name(designation) == short


def test_manufacturer_abbreviations():
    names = {"CTI": "Cesaroni", "Cesaroni Technology Inc.": "Cesaroni", "AT": "AeroTech", "Aerotech": "AeroTech", "LR": "Loki", "ES": "Estes",
             "AMW/ProX": "Animal Motor Works", "Homebrew": "Homebrew", "": ""}
    assert {k: manufacturer_name(k) for k in names} == names
