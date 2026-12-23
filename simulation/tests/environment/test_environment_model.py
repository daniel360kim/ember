"""The compiled environment as the plant sees it: shapes, episode parameters, gradients, cost."""

import numpy as np
import pytest
import torch
from support.reference_models import CylinderMotor, rod_airframe
from torch.overrides import TorchFunctionMode

from ember_sim.core.params import EpisodeParams
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import Plant
from ember_sim.environment import build_environment, profile_table
from ember_sim.spec.environment import Atmosphere, EnvironmentSpec, Gust, Site, Turbulence, Wind

F64 = torch.float64
FULL = EnvironmentSpec(
    site=Site(latitude_deg=35.3, longitude_deg=-117.8, elevation=620.0),
    atmosphere=Atmosphere(model="offset", ground_temperature=300.0, relative_humidity=0.3),
    wind=Wind(model="power_law", speed=5.0, from_deg=250.0),
    gusts=[Gust(altitude=100.0, speed=4.0, from_deg=180.0)],
    turbulence=Turbulence(model="dryden", intensity=0.2),
)
FIELDS = ("density", "pressure", "temperature", "sound_speed", "viscosity", "wind_w", "gravity_w")


def state(*positions):
    pos = torch.tensor(positions, dtype=F64)
    return torch.linspace(0, 5, len(pos), dtype=F64)[:, None], pos


def stacked(air):
    return torch.cat([getattr(air, name) for name in FIELDS], dim=-1)


def test_plant_runs_on_it():
    env, motor = build_environment(FULL), CylinderMotor(thrust=30.0)
    plant = Plant(env, motor, MassModel(rod_airframe(), motor))
    ep = EpisodeParams.nominal(3, dtype=F64)
    x = plant.layout.zeros(3, dtype=F64)
    out = plant.evaluate(torch.zeros(3, 1, dtype=F64), x, torch.zeros(3, 2, dtype=F64), plant.context(ep, ignite=True))
    assert out.xdot.shape == x.shape and torch.isfinite(out.xdot).all()
    assert [getattr(out.air, name).shape[1] for name in FIELDS] == [1, 1, 1, 1, 1, 3, 3]


def test_episode_parameters_change_only_what_they_name():
    env = build_environment(FULL)
    t, pos = state([0, 0, 50.0], [0, 0, 50.0])
    t = t * 0
    nominal = EpisodeParams.nominal(2, dtype=F64)
    base = env.sample(t, pos, nominal)
    dense = env.sample(t, pos, nominal.replace(density_scale=[1.1]))
    torch.testing.assert_close(dense.density, 1.1 * base.density)
    torch.testing.assert_close(dense.pressure, base.pressure)
    warm = env.sample(t, pos, nominal.replace(temperature_offset=[10.0]))
    torch.testing.assert_close(warm.temperature, base.temperature + 10.0)
    torch.testing.assert_close(warm.density, base.density)
    ratio = (warm.sound_speed / base.sound_speed) ** 2
    torch.testing.assert_close(ratio, 1 + 10.0 / base.temperature, rtol=3e-4, atol=0.0)  # virtual temperature is a trifle higher
    assert (warm.viscosity > base.viscosity).all()


def test_single_precision_agrees():
    t, pos = state([0, 0, 0.0], [10, -20, 90.0], [100, 50, 1500.0], [0, 900, 12000.0])
    ep = EpisodeParams.nominal(4, dtype=F64).replace(gust_seed=torch.tensor([[0.0], [0.3], [0.6], [0.9]]))
    double = stacked(build_environment(FULL).sample(t, pos, ep))
    single = stacked(build_environment(FULL).to(torch.float32).sample(t.float(), pos.float(), ep.to(torch.float32)))
    assert single.dtype == torch.float32
    torch.testing.assert_close(single.double(), double, rtol=1e-5, atol=2e-3)


def test_gradients_match_finite_differences():
    env = build_environment(FULL)
    t, pos = state([3.0, -2.0, 40.0], [0.0, 5.0, 112.0], [40.0, 0.0, 900.0])
    data = EpisodeParams.nominal(3, dtype=F64).replace(gust_seed=torch.tensor([[0.2], [0.5], [0.8]])).data
    f = lambda t, pos, data: stacked(env.sample(t, pos, EpisodeParams(data)))  # noqa: E731
    inputs = [a.clone().requires_grad_(True) for a in (t, pos, data)]
    out = f(*inputs)
    weights = 1 / out.detach().abs().clamp_min(1e-3)  # every output counts, whatever its unit
    grads = torch.autograd.grad((out * weights).sum(), inputs)
    generator = torch.Generator().manual_seed(0)
    for i, (value, grad) in enumerate(zip((t, pos, data), grads)):
        direction = torch.randn(value.shape, dtype=F64, generator=generator)
        if value is data:  # the seed is a label and carries no gradient
            ep = EpisodeParams(direction)
            direction = ep.replace(gust_seed=0.0).data
        step = 1e-5 * direction
        args_up, args_down = ([a + s * step if j == i else a for j, a in enumerate((t, pos, data))] for s in (1, -1))
        numeric = ((f(*args_up) - f(*args_down)) * weights).sum() / 2e-5
        assert float((grad * direction).sum()) == pytest.approx(float(numeric), rel=1e-4)


@pytest.mark.parametrize("spec", [
    EnvironmentSpec(turbulence=Turbulence(model="von_karman")),                                     # no wind at all
    EnvironmentSpec(wind=Wind(model="power_law", speed=5.0), gusts=[Gust(altitude=0.0)], turbulence=Turbulence(model="dryden")),
    EnvironmentSpec(wind=Wind(model="log", speed=5.0, reference_height=10.0)),
])
def test_everything_is_finite_at_awkward_points(spec):
    """At rest on the ground, below it, and far outside the table, for values and gradients."""
    env = build_environment(spec)
    t, pos = state([0, 0, 0.0], [0, 0, -5000.0], [0, 0, 1e6], [1e6, -1e6, 100.0])
    data = EpisodeParams.nominal(4, dtype=F64).data.requires_grad_(True)
    t.requires_grad_(True), pos.requires_grad_(True)
    out = stacked(env.sample(t, pos, EpisodeParams(data)))
    out.sum().backward()
    for x in (out, t.grad if t.grad is not None else out, pos.grad, data.grad):
        assert torch.isfinite(x).all()


def test_air_thins_out_above_the_standard():
    """The standard ends at 86 km; above it density must keep falling and gravity keep weakening."""
    out = profile_table(build_environment(EnvironmentSpec()), [86e3, 100e3, 120e3, 150e3])
    assert (np.diff(np.log(out["density"])) < -1).all() and (np.diff(out["gravity"]) < 0).all()
    assert out["density"][1] == pytest.approx(5.6e-7, rel=0.1)  # the standard's own value at 100 km


def test_profile_table_covers_what_a_plot_needs():
    heights = np.linspace(0, 1000, 11)
    out = profile_table(build_environment(FULL), heights)
    assert all(len(v) == 11 and np.isfinite(v).all() for v in out.values())
    np.testing.assert_allclose(out["altitude"], 620.0 + heights)
    assert out["wind_from_deg"][5] == pytest.approx(250.0)
    windy = profile_table(build_environment(FULL), heights, EpisodeParams.nominal(1, dtype=F64).replace(wind_scale=2.0))
    np.testing.assert_allclose(windy["gust_sigma_horizontal"], 2 * out["gust_sigma_horizontal"])


class CallCounter(TorchFunctionMode):
    count = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.count += getattr(func, "__name__", "") != "__get__"
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("spec, limit", [(EnvironmentSpec(), 36), (FULL, 76)])
def test_number_of_torch_calls(spec, limit):
    """At batch size 1 time goes into calls, about 2 us each, so their number is what to guard."""
    env, (t, pos), ep = build_environment(spec), state([0, 0, 50.0]), EpisodeParams.nominal(1, dtype=F64)
    env.sample(t, pos, ep)  # parameter views are cached on first use
    with CallCounter() as calls:
        env.sample(t, pos, ep)
    assert calls.count <= limit
