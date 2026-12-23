"""The bundled Estes F15 against the motor class of Ember v1 and the certification data."""

import numpy as np
import pytest
import torch

from ember_sim.propulsion import MotorLibrary
from ember_sim.propulsion.data import GrainEnvelope, motor_from_curve

F15 = MotorLibrary().find("Estes F15")
V1_STEPS = np.array([0.063, 0.386, 3.35, 3.4])


@pytest.fixture(scope="module")
def v1(request):
    legacy = request.config.rootpath / "legacy"
    if not legacy.is_dir():
        pytest.skip("the v1 prototype is not in this checkout")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(legacy / "src")
        from vehicle.components.motor import Motor
        from vehicle.config import VehicleConfig

        yield Motor(VehicleConfig.from_yaml(str(legacy / "configs" / "vehicles" / "atlas.yaml")).motor)


def as_array(tensor):
    return np.array(tensor.tolist())


def test_thrust_and_masses_are_those_of_v1(v1):
    t = np.linspace(0, 3.6, 7201)
    t = t[np.abs(t[:, None] - V1_STEPS).min(1) > 2e-4]
    np.testing.assert_allclose(np.interp(t, F15.time, F15.thrust), as_array(v1.get_thrust(torch.tensor(t))), atol=0.02)
    assert F15.total_impulse == pytest.approx(v1.config.total_impulse, rel=1e-4)
    assert (F15.propellant_mass, F15.total_mass) == pytest.approx((v1.config.propellant_mass, v1.config.total_mass))
    assert (F15.diameter, F15.length) == pytest.approx((2 * v1.config.total_radius, v1.config.length))


def test_v1_mass_model_is_the_special_case_of_a_core_burner(v1):
    """v1 burned the grain outward at case length with flow along sea-level thrust. Same maths, same answer."""
    c = v1.config
    m = motor_from_curve("F15", "Estes", F15.time, F15.thrust, propellant_mass=c.propellant_mass, total_mass=c.total_mass, diameter=2 * c.total_radius,
                         length=c.length, envelope=GrainEnvelope("core", 2 * c.propellant_radius, 0.0, c.length, 0.5 * c.length), exit_diameter=1e-6)
    t = torch.tensor(np.linspace(0.1, 3.3, 50).reshape(-1, 1))
    at = lambda history: np.interp(t[:, 0], m.time, history)  # noqa: E731
    np.testing.assert_allclose(at(m.prop_mass), as_array(v1.get_prop_mass(t))[:, 0], atol=5e-5 * c.propellant_mass)  # impulse agrees to 3e-5
    inertia = as_array(v1.get_propellant_mmoi(t))
    np.testing.assert_allclose(at(m.prop_inertia[:, 0]), inertia[:, 0, 0], atol=5e-5 * inertia[0, 0, 0], rtol=0)
    np.testing.assert_allclose(at(m.prop_inertia[:, 1]), inertia[:, 2, 2], atol=5e-5 * inertia[0, 2, 2], rtol=0)
    np.testing.assert_allclose(m.case_inertia, as_array(v1.casing_mmoi)[[0, 2], [0, 2]], rtol=1e-6)


def test_f15_agrees_with_its_certification():
    """ThrustCurve.org lists 49.61 N s, 14.38 N average, 3.45 s and 60 g of black powder."""
    assert F15.total_impulse == pytest.approx(49.61, rel=0.02)
    assert F15.total_impulse / F15.burn_time == pytest.approx(14.38, rel=0.02)
    assert F15.burn_time == pytest.approx(3.45, rel=0.02)
    assert F15.impulse_class == "F"
    assert F15.prop_cg[-1] - F15.prop_cg[0] == pytest.approx(0.0425), "an end burner's CG moves forward by half its length"
