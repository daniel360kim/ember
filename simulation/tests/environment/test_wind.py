"""Mean wind profiles, the compass convention and discrete gusts."""

import numpy as np
import pytest
import torch

from ember_sim.core.params import EpisodeParams
from ember_sim.environment import build_environment, profile_table
from ember_sim.spec.environment import Atmosphere, EnvironmentSpec, Gust, ProfileLevel, Site, Wind


def wind_at(heights, wind=None, **spec):
    out = profile_table(build_environment(EnvironmentSpec(wind=wind or Wind(), **spec)), heights)
    return np.stack([out["wind_east"], out["wind_north"], out["wind_up"]], axis=-1)


@pytest.mark.parametrize("from_deg, toward", [(0, (0, -1)), (90, (-1, 0)), (180, (0, 1)), (270, (1, 0)), (225, (0.5**0.5, 0.5**0.5))])
def test_wind_blows_from_the_compass_direction(from_deg, toward):
    wind = Wind(model="constant", speed=4.0, from_deg=from_deg)
    np.testing.assert_allclose(wind_at([50.0], wind), [[4 * toward[0], 4 * toward[1], 0]], atol=1e-12)
    out = profile_table(build_environment(EnvironmentSpec(wind=wind)), [50.0])
    assert out["wind_from_deg"][0] == pytest.approx(from_deg, abs=1e-9) and out["wind_speed"][0] == pytest.approx(4.0)


def test_power_law():
    wind = Wind(model="power_law", speed=5.0, reference_height=2.0, exponent=0.2, gradient_height=300.0)
    speed = wind_at([0.0, 2.0, 64.0, 300.0, 5000.0], wind)[:, 0]
    np.testing.assert_allclose(speed, [0.0, 5.0, 5 * 32**0.2, 5 * 150**0.2, 5 * 150**0.2], rtol=1e-4, atol=1e-6)


def test_log_law():
    wind = Wind(model="log", speed=5.0, reference_height=10.0, roughness_length=0.05, gradient_height=500.0)
    speed = wind_at([0.01, 10.0, 200.0, 800.0], wind)[:, 0]
    np.testing.assert_allclose(speed, [0.0, 5.0, 5 * np.log(4000) / np.log(200), 5 * np.log(10000) / np.log(200)], rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError, match="roughness_length"):
        wind_at([1.0], Wind(model="log", speed=5.0, reference_height=0.02, roughness_length=0.05))


@pytest.mark.parametrize("model", ["power_law", "log"])
def test_a_speed_measured_above_the_boundary_layer_is_met(model):
    """Say a forecast for 600 m: above the gradient height the wind has the same speed everywhere."""
    wind = Wind(model=model, speed=10.0, reference_height=600.0, gradient_height=300.0)
    speed = wind_at([10.0, 300.0, 600.0, 2000.0], wind)[:, 0]
    assert speed[0] < 8.0
    np.testing.assert_allclose(speed[1:], 10.0, rtol=1e-4)


def test_wind_from_a_sounding():
    levels = [
        ProfileLevel(altitude=1000, pressure=89876, temperature=281.65, wind_east=2, wind_north=-1),
        ProfileLevel(altitude=3000, pressure=70121, temperature=268.66, wind_east=6, wind_north=3, wind_up=0.5),
    ]
    site = Site(elevation=1400.0)
    expected = [[2.8, -0.2, 0.1], [4, 1, 0.25], [6, 3, 0.5]]
    for model in ("profile", "standard"):  # the wind may come from a sounding even if the air does not
        got = wind_at([0.0, 600.0, 4000.0], Wind(model="profile"), site=site, atmosphere=Atmosphere(model=model, profile=levels))
        np.testing.assert_allclose(got, expected, atol=1e-3)
    with pytest.raises(ValueError, match="atmosphere.profile"):
        wind_at([0.0], Wind(model="profile"))


def test_one_minus_cosine_gust():
    gusts = [Gust(altitude=100, thickness=40, speed=6, from_deg=270), Gust(altitude=120, thickness=4, speed=2, from_deg=180)]
    got = wind_at([99.0, 100.0, 110.0, 120.0, 122.0, 130.0, 140.0, 200.0], gusts=gusts)
    np.testing.assert_allclose(got[:, 0], [0, 0, 3, 6, 3 * (1 - np.cos(np.pi * 1.1)), 3, 0, 0], atol=1e-12)
    np.testing.assert_allclose(got[:, 1], [0, 0, 0, 0, 2, 0, 0, 0], atol=1e-12)


def test_episode_parameters_act_on_the_mean_wind_only():
    """A discrete gust is a deliberate test input, so randomizing the mean wind leaves it alone."""
    env = build_environment(EnvironmentSpec(wind=Wind(model="constant", speed=4.0), gusts=[Gust(altitude=0, thickness=20, speed=3)]))
    ep = EpisodeParams.nominal(3, dtype=torch.float64).replace(
        wind_scale=torch.tensor([[1.0], [0.0], [1.5]]), wind_offset=torch.tensor([[0.0, 0, 0], [0, 0, 0], [1, -2, 0.5]])
    )
    pos = torch.tensor([[0.0, 0.0, 10.0]], dtype=torch.float64).expand(3, 3)
    wind = env.sample(torch.zeros(3, 1, dtype=torch.float64), pos, ep).wind_w
    np.testing.assert_allclose(wind, [[7, 0, 0], [3, 0, 0], [10, -2, 0.5]], atol=1e-9)
