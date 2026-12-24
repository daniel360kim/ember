"""Sampling of episode parameters: reproducible, independent, inside the bounds."""

import numpy as np
import pytest
import torch

from ember_sim.core.params import PARAMS, EpisodeParams
from ember_sim.geometry import build_geometry
from ember_sim.io.v1_yaml import load_vehicle
from ember_sim.sim.dispersion import sample_dispersions, usual_dispersions, usual_spreads
from ember_sim.spec import Dispersion, DispersionSpec, MissionSpec


def spec(**parameters) -> DispersionSpec:
    return DispersionSpec(parameters={k: Dispersion(**v) for k, v in parameters.items()})


EVERYTHING = spec(**{p.name: dict(low=p.spread[0], high=p.spread[1]) for p in PARAMS})


@pytest.fixture
def shape(root):
    """External shape of an example vehicle."""
    return lambda name: build_geometry(load_vehicle(root / "configs" / "vehicles" / f"{name}.yaml").stages).geometry


@pytest.mark.parametrize("vehicle, centre, force", [
    ("atlas", 0.053, 0.21),         # no fins, 76 mm: 0.4 calibres and 12 percent, one standard deviation each
    ("sparrow", 0.011, 0.10),       # fins on a tube of 42 mm: 0.15 calibres and 6 percent
    ("calisto", 0.11, 0.21),        # fins ahead of a boat-tail, 127 mm: 0.5 calibres and 12 percent
])
def test_how_well_the_side_force_is_known_depends_on_the_rocket(shape, vehicle, centre, force):
    """The limits of a uniform distribution are the square root of three standard deviations from its middle."""
    spreads = usual_spreads(shape(vehicle))
    assert spreads["cp_shift"] == pytest.approx((-centre, centre)) and spreads["cn_scale"] == pytest.approx((1.0 - force, 1.0 + force))
    assert list(spreads) == [p.name for p in PARAMS]
    assert all(spreads[p.name] == p.spread for p in PARAMS if p.name not in ("cp_shift", "cn_scale"))


def test_the_registry_holds_the_spreads_of_a_usual_rocket(shape):
    """Of what depends on the shape: fins on a tube, but 76 mm across."""
    rocket = shape("sparrow")
    wider = (value * 0.076 / rocket.ref_diameter for value in usual_spreads(rocket)["cp_shift"])
    registry = {p.name: p.spread for p in PARAMS}
    assert registry["cp_shift"] == pytest.approx(tuple(wider), rel=0.05) and registry["cn_scale"] == pytest.approx(usual_spreads(rocket)["cn_scale"])


def test_usual_dispersions_vary_what_matters(shape):
    assert usual_dispersions(shape("atlas")).parameters.keys() == {p.name for p in PARAMS}
    usual = usual_dispersions(shape("atlas"), "recovery")
    assert {p.name for p in PARAMS} - usual.parameters.keys() == {"chute_cd_scale", "deploy_delay"}
    ep = sample_dispersions(usual, 500, 0)
    assert ep.cp_shift.abs().max() > 0.05 and ep.wind_offset[:, :2].abs().max() > 2.9 and not ep.wind_offset[:, 2].any(), "the air does not rise"


def test_the_monte_carlo_mission_of_atlas_varies_it_as_usual(root, shape):
    """In round numbers. The wind is given and the rail stands on level ground, so these vary less."""
    given = MissionSpec.from_yaml(root / "configs" / "missions" / "atlas-monte-carlo.yaml").dispersions.parameters
    for name, (low, high) in usual_spreads(shape("atlas")).items():
        if name in given and name != "wind_offset":
            tolerance = 0.06 * (high - low)
            assert given[name].low == pytest.approx(low, abs=tolerance) and given[name].high == pytest.approx(high, abs=tolerance), name


def test_the_first_flight_is_nominal_and_the_others_are_not():
    ep = sample_dispersions(EVERYTHING, 5, 1)
    nominal = EpisodeParams.nominal(1, dtype=torch.float64).data[0]
    torch.testing.assert_close(ep.data[0], nominal, rtol=0, atol=0)
    assert ((ep.data[1:] != nominal).sum(1) > 40).all()


def test_a_flight_depends_on_the_seed_and_its_number_only():
    few, many = (sample_dispersions(EVERYTHING, n, 7).data for n in (10, 1000))
    torch.testing.assert_close(few, many[:10], rtol=0, atol=0)
    other = sample_dispersions(EVERYTHING, 10, 8).data
    assert (other[1:] != few[1:]).any(1).all()
    alone = sample_dispersions(spec(ca_scale=dict(low=0.9, high=1.1)), 10, 7)
    torch.testing.assert_close(alone.ca_scale, EpisodeParams(few).ca_scale, rtol=0, atol=0)
    assert sample_dispersions(EVERYTHING, 3, -5).batch == 3


def test_uniform_and_normal_distributions():
    ep = sample_dispersions(spec(thrust_scale=dict(low=0.9, high=1.2), dry_mass_scale=dict(distribution="normal", low=0.96, high=1.0)), 20001, 3)
    uniform, normal = ep.thrust_scale[1:, 0].numpy(), ep.dry_mass_scale[1:, 0].numpy()
    assert uniform.min() >= 0.9 and uniform.max() <= 1.2
    np.testing.assert_allclose([uniform.mean(), uniform.std()], [1.05, 0.3 / np.sqrt(12)], rtol=0.01)
    # low and high are two standard deviations from the mean
    np.testing.assert_allclose([normal.mean(), normal.std()], [0.98, 0.01], rtol=0.02)
    assert abs(np.corrcoef(uniform, normal)[0, 1]) < 0.02


def test_every_component_has_its_own_bounds():
    ep = sample_dispersions(spec(wind_offset=dict(low=[1.0, -2.0, 0.0], high=[2.0, -1.0, 0.0]), launch_tilt=dict(low=-0.1, high=0.1)), 500, 0)
    wind, tilt = ep.wind_offset[1:], ep.launch_tilt[1:]
    assert ((wind >= torch.tensor([1.0, -2.0, 0.0])) & (wind <= torch.tensor([2.0, -1.0, 0.0]))).all()
    assert abs(np.corrcoef(tilt.T.numpy())[0, 1]) < 0.15, "components are drawn independently"


def test_a_fixed_parameter_is_a_correction_for_every_flight():
    ep = sample_dispersions(spec(ca_scale=dict(distribution="fixed", low=1.07), launch_tilt=dict(distribution="fixed", low=[0.01, -0.02])), 3)
    np.testing.assert_allclose(ep.ca_scale, 1.07)
    np.testing.assert_allclose(ep.launch_tilt, [[0.01, -0.02]] * 3)


def test_a_spread_around_something_else_brings_its_nominal_value_along():
    """After a calibration flights vary around what was found, and the nominal one is that rocket and not the one of the file."""
    found = spec(thrust_scale=dict(distribution="normal", low=0.93, high=0.97, nominal=0.95), gimbal_bias=dict(low=-0.01, high=0.01, nominal=[0.004, -0.002]),
                 ca_scale=dict(low=0.9, high=1.1), burn_time_scale=dict(distribution="fixed", low=1.02))
    ep = sample_dispersions(found, 400, 1)
    np.testing.assert_allclose(ep.data[0], EpisodeParams.nominal(1, dtype=torch.float64).replace(thrust_scale=0.95, gimbal_bias=[0.004, -0.002], burn_time_scale=1.02).data[0])
    assert ep.thrust_scale[1:].mean() == pytest.approx(0.95, abs=0.002) and ep.thrust_scale[1:].std() == pytest.approx(0.01, rel=0.1)
    # One flight of it is the same as a flight with these values fixed, which is how a preview gets it.
    assert found.corrections == spec(thrust_scale=dict(distribution="fixed", low=0.95), gimbal_bias=dict(distribution="fixed", low=[0.004, -0.002]),
                                     burn_time_scale=dict(distribution="fixed", low=1.02))
    torch.testing.assert_close(sample_dispersions(found.corrections, 1).data, ep.data[:1], rtol=0, atol=0)
    with pytest.raises(ValueError, match="'nominal' has 2 values, but the parameter has 1"):
        sample_dispersions(spec(ca_scale=dict(low=0.9, high=1.1, nominal=[1.0, 1.0])), 3)


def test_disabled_dispersions_change_nothing():
    off = DispersionSpec(enabled=False, parameters=EVERYTHING.parameters)
    torch.testing.assert_close(sample_dispersions(off, 4).data, EpisodeParams.nominal(4, dtype=torch.float64).data)


def test_precision_of_the_vehicle():
    single, double = (sample_dispersions(EVERYTHING, 6, 2, dtype=d).data for d in (torch.float32, torch.float64))
    assert single.dtype == torch.float32
    torch.testing.assert_close(single.double(), double, rtol=1e-6, atol=1e-9)


def test_no_flight_gets_a_longer_delay_than_there_is_room_for():
    with pytest.raises(ValueError, match="control_delay can be 0.05 s at most"):
        spec(control_delay=dict(low=0.0, high=0.08))
    with pytest.raises(ValueError, match="control_delay can be 0.05 s at most"):
        spec(control_delay=dict(low=0.06, distribution="fixed"))
    with pytest.raises(ValueError, match="control_delay can be 0.05 s at most"):
        spec(control_delay=dict(low=0.0, high=0.04, nominal=0.06))
    delays = sample_dispersions(spec(control_delay=dict(low=0.03, high=0.05, distribution="normal")), 1000).control_delay
    assert float(delays.max()) == 0.05 and int((delays == 0.05).sum()) < 50, "the few draws beyond stop there"


@pytest.mark.parametrize("bad, message", [
    (dict(low=0.9), "needs 'high'"), (dict(low=1.1, high=0.9), "below 'low'"), (dict(low=[0.9, 0.9], high=1.1), "2 values, but the parameter has 1"),
])
def test_mistakes_are_explained(bad, message):
    with pytest.raises(ValueError, match=f"'ca_scale'.*{message}"):
        sample_dispersions(spec(ca_scale=bad), 3)
