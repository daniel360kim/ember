"""Sampling of episode parameters: reproducible, independent, inside the bounds."""

import numpy as np
import pytest
import torch

from ember_sim.core.params import EpisodeParams
from ember_sim.sim.dispersion import sample_dispersions
from ember_sim.spec import Dispersion, DispersionSpec


def spec(**parameters) -> DispersionSpec:
    return DispersionSpec(parameters={k: Dispersion(**v) for k, v in parameters.items()})


def test_the_first_flight_is_nominal_and_the_others_are_not():
    ep = sample_dispersions(DispersionSpec.typical(), 5, 1)
    nominal = EpisodeParams.nominal(1, dtype=torch.float64).data[0]
    torch.testing.assert_close(ep.data[0], nominal, rtol=0, atol=0)
    assert ((ep.data[1:] != nominal).sum(1) > 40).all()


def test_a_flight_depends_on_the_seed_and_its_number_only():
    few, many = (sample_dispersions(DispersionSpec.typical(), n, 7).data for n in (10, 1000))
    torch.testing.assert_close(few, many[:10], rtol=0, atol=0)
    other = sample_dispersions(DispersionSpec.typical(), 10, 8).data
    assert (other[1:] != few[1:]).any(1).all()
    alone = sample_dispersions(spec(ca_scale=dict(low=0.9, high=1.1)), 10, 7)
    torch.testing.assert_close(alone.ca_scale, EpisodeParams(few).ca_scale, rtol=0, atol=0)
    assert sample_dispersions(DispersionSpec.typical(), 3, -5).batch == 3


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


def test_disabled_dispersions_change_nothing():
    off = DispersionSpec(enabled=False, parameters=DispersionSpec.typical().parameters)
    torch.testing.assert_close(sample_dispersions(off, 4).data, EpisodeParams.nominal(4, dtype=torch.float64).data)


def test_precision_of_the_vehicle():
    single, double = (sample_dispersions(DispersionSpec.typical(), 6, 2, dtype=d).data for d in (torch.float32, torch.float64))
    assert single.dtype == torch.float32
    torch.testing.assert_close(single.double(), double, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("bad, message", [
    (dict(low=0.9), "needs 'high'"), (dict(low=1.1, high=0.9), "below 'low'"), (dict(low=[0.9, 0.9], high=1.1), "2 values, but the parameter has 1"),
])
def test_mistakes_are_explained(bad, message):
    with pytest.raises(ValueError, match=f"'ca_scale'.*{message}"):
        sample_dispersions(spec(ca_scale=bad), 3)
