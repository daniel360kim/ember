"""The frozen gust field against the spectra, scale lengths and intensities of MIL-F-8785C.

The field is built from a three-dimensional energy spectrum. Everything here is checked with
the one-dimensional formulas of the specification, which the code does not contain.
"""

import numpy as np
import pytest
import torch
from scipy.special import gamma, kv

from ember_sim.core.params import EpisodeParams
from ember_sim.environment import build_environment, profile_table
from ember_sim.spec.environment import EnvironmentSpec, Turbulence, Wind

FT = 0.3048
HIGH_LENGTH = {"dryden": 1750 * FT, "von_karman": 2500 * FT}


def low_altitude(height, reference=10 * FT):
    """(Lu, Lw, sigma_u, sigma_w) from MIL-F-8785C figures 10 and 11, for unit sigma_u at 10 ft."""
    h = height / FT
    shape = 0.177 + 0.000823 * h
    at_reference = (0.177 + 0.000823 * reference / FT) ** 0.4
    return h / shape**1.2 * FT, height, at_reference / shape**0.4, at_reference


def spectrum(model, axis, wavenumber, length):
    """One-sided spectrum over wavenumber (rad/m) for unit variance, MIL-F-8785C section 3.7.1."""
    if model == "dryden":
        x = (length * wavenumber) ** 2
        return length / np.pi * (2 / (1 + x) if axis == "along" else (1 + 3 * x) / (1 + x) ** 2)
    x = (1.339 * length * wavenumber) ** 2
    return length / np.pi * (2 / (1 + x) ** (5 / 6) if axis == "along" else (1 + 8 / 3 * x) / (1 + x) ** (11 / 6))


def correlation(model, axis, distance, length):
    """Correlation coefficient at a separation: the cosine transform of ``spectrum``."""
    if model == "dryden":
        along = np.exp(-distance / length)
        return along if axis == "along" else (1 - distance / (2 * length)) * along
    z, c = distance / (1.339 * length), 2 ** (2 / 3) / gamma(1 / 3)
    along = c * z ** (1 / 3) * kv(1 / 3, z)
    return along if axis == "along" else along - c / 2 * z ** (4 / 3) * kv(2 / 3, z)


def turbulent(model="dryden", wind=None, **kw):
    kw.setdefault("sigma", 1.0)
    return build_environment(EnvironmentSpec(wind=wind or Wind(reference_height=10 * FT), turbulence=Turbulence(model=model, **kw)))


def gusts(env, points, times=0.0, seeds=1, **ep):
    """(seeds, points, 3) velocities at fixed points (P, 3) and times, for evenly spaced seeds."""
    points = torch.as_tensor(np.atleast_2d(points), dtype=torch.float64)
    times = torch.as_tensor(np.broadcast_to(times, len(points)).copy(), dtype=torch.float64)[:, None]
    params = EpisodeParams.nominal(seeds, dtype=torch.float64).replace(gust_seed=(torch.arange(seeds) + 0.5)[:, None] / seeds, **ep)
    with torch.no_grad():
        return torch.stack([env.sample(t.expand(seeds, 1), x.expand(seeds, 3), params).wind_w for x, t in zip(points, times)], dim=1).numpy()


def flight(kind, distance):
    """Points along a level flight at 60 m heading 30 degrees off east, or a climb above 2000 ft."""
    if kind == "level":
        return np.stack([0.866 * distance, 0.5 * distance, np.full_like(distance, 60.0)], axis=-1)
    return np.stack([0 * distance, 0 * distance, 2500.0 + distance], axis=-1)


def path_components(kind, u, height):
    """Unit-variance components with their axis and scale: (values, "along" or "across", length)."""
    if kind == "level":
        lu, lw, su, sw = low_altitude(60.0)
        ahead, aside = 0.866 * u[..., 0] + 0.5 * u[..., 1], 0.866 * u[..., 1] - 0.5 * u[..., 0]
        return [(ahead / su, "along", lu), (aside / su, "across", lu), (u[..., 2] / sw, "across", lw)]
    table = profile_table(turbulent(), height)  # the slow fade with height is not part of the spectrum
    return [(u[..., 0] / table["gust_sigma_horizontal"], "across", None), (u[..., 2] / table["gust_sigma_vertical"], "along", None)]


@pytest.mark.parametrize("kind", ["level", "climb"])
@pytest.mark.parametrize("model", ["dryden", "von_karman"])
def test_variance_and_scale_length(model, kind):
    lu = low_altitude(60.0)[0] if kind == "level" else HIGH_LENGTH[model]
    lags = lu * np.array([0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5])
    points = flight(kind, lags)
    u = gusts(turbulent(model), points, seeds=8192)
    for values, axis, length in path_components(kind, u, points[:, 2]):
        length = length or HIGH_LENGTH[model]
        covariance = (values * values[:, :1]).mean(axis=0)
        # Waves under 1 m are missing by design: 2 % of the variance for von Karman at 60 m.
        assert covariance[0] == pytest.approx(1.0, abs=0.05)
        expected = np.concatenate([[1.0], correlation(model, axis, lags[1:], length)])
        np.testing.assert_allclose(covariance, expected, atol=0.05)
        integral = np.trapezoid(covariance, lags)
        assert integral == pytest.approx(np.trapezoid(expected, lags), abs=0.08 * length)


@pytest.mark.parametrize("kind, step", [("level", 0.4), ("climb", 1.0)])
@pytest.mark.parametrize("model", ["dryden", "von_karman"])
def test_power_spectral_density(model, kind, step):
    """Hann-windowed periodogram along the path at constant speed, averaged over realisations."""
    n, speed = 1024, 40.0
    points = flight(kind, step * np.arange(n))
    u = gusts(turbulent(model), points, times=step * np.arange(n) / speed, seeds=256)
    window = np.hanning(n + 1)[:-1]
    w = 2 * np.pi * np.fft.rfftfreq(n, step)
    # From where window leakage is small to where the 1 m limit starts to bite.
    edges = np.geomspace(5 * w[1], 2 * np.pi / 3.5, 7)
    for values, axis, length in path_components(kind, u, points[:, 2]):
        psd = (np.abs(np.fft.rfft(values * window, axis=1)) ** 2).mean(axis=0) * 2 * step / (2 * np.pi * (window**2).sum())
        truth = spectrum(model, axis, w, length or HIGH_LENGTH[model])
        ratio = np.array([psd[(w >= a) & (w < b)].sum() / truth[(w >= a) & (w < b)].sum() for a, b in zip(edges[:-1], edges[1:])])
        np.testing.assert_allclose(ratio, 1.0, atol=0.12)


def test_intensity_and_length_follow_the_height_model():
    env = turbulent()
    heights = np.array([10.0, 30.0, 100.0, 250.0])
    u = gusts(env, [[0, 0, h] for h in heights], seeds=8192)
    lu, lw, su, sw = low_altitude(heights)
    np.testing.assert_allclose(u[..., 0].std(axis=0), su, rtol=0.04)
    np.testing.assert_allclose(u[..., 1].std(axis=0), su, rtol=0.04)
    np.testing.assert_allclose(u[..., 2].std(axis=0), sw * np.ones(4), rtol=0.04)
    out = profile_table(env, heights)
    np.testing.assert_allclose(out["gust_sigma_horizontal"], su, rtol=1e-6)
    np.testing.assert_allclose(out["gust_length_horizontal"], lu, rtol=1e-6)
    np.testing.assert_allclose(out["gust_length_vertical"], lw, rtol=1e-6)
    # Isotropic from 1000 ft, and gone in the stratosphere.
    aloft = profile_table(env, [1000 * FT, 3000.0, 15000.0])
    np.testing.assert_allclose(aloft["gust_sigma_horizontal"], aloft["gust_sigma_vertical"], rtol=1e-6)
    assert aloft["gust_length_vertical"][1] == pytest.approx(HIGH_LENGTH["dryden"]) and aloft["gust_sigma_vertical"][2] == 0


def test_pattern_drifts_with_the_mean_wind():
    """Taylor's hypothesis: what was here is 50 m downwind five seconds later."""
    env = turbulent(wind=Wind(model="constant", speed=10.0, from_deg=270.0), sigma=0.3)
    u = gusts(env, [[0, 0, 60], [50, 0, 60], [0, 0, 60]], times=[0, 5, 5], seeds=2048)
    u[..., 0] -= 10.0
    moved, stayed = ((u[:, 0] * u[:, i]).sum() / np.sqrt((u[:, 0] ** 2).sum() * (u[:, i] ** 2).sum()) for i in (1, 2))
    assert moved > 0.97 and stayed < 0.8


@pytest.mark.parametrize("height", [2.0, 5.0, 10.0])
def test_a_hovering_rocket_meets_gusts_as_fast_as_the_wind_carries_them(height):
    """At a fixed point the standard's spectrum applies with the mean wind of that height as the speed."""
    env = turbulent(wind=Wind(model="log", speed=5.0), sigma=0.5)
    seeds, n, step = 64, 512, 0.1
    mean = profile_table(env, [height])["wind_speed"][0]
    t = torch.arange(n, dtype=torch.float64).repeat(seeds)[:, None] * step
    ep = EpisodeParams.nominal(seeds * n, dtype=torch.float64).replace(gust_seed=((torch.arange(seeds) + 0.5) / seeds).repeat_interleave(n)[:, None])
    with torch.no_grad():
        east = env.sample(t, torch.tensor([[0.0, 0.0, height]], dtype=torch.float64).expand(len(t), 3), ep).wind_w[:, 0]
    u = east.reshape(seeds, n).numpy() - mean
    window, w = np.hanning(n + 1)[:-1], 2 * np.pi * np.fft.rfftfreq(n, step)
    psd = (np.abs(np.fft.rfft(u * window, axis=1)) ** 2).mean(axis=0) * 2 * step / (2 * np.pi * (window**2).sum())
    lu, _, su, _ = low_altitude(max(height, 10 * FT))
    truth = (0.5 * su) ** 2 * spectrum("dryden", "along", w / mean, lu) / mean
    felt = (w > 2 * np.pi * 0.1) & (w < 2 * np.pi * 2.0)        # what tilts a rocket and what its control loop has to fight
    assert psd[felt].sum() / truth[felt].sum() == pytest.approx(1.0, abs=0.25)


def test_hovering_in_still_air_the_gusts_still_change():
    """Eddies carried past each other at sigma: the memory of a gust is of order L / sigma, 60 s here."""
    u = gusts(turbulent(), [[0, 0, 60]] * 4, times=[0, 1, 5, 400], seeds=4096)[..., 2]
    correlation_after = [np.corrcoef(u[:, 0], u[:, i])[0, 1] for i in (1, 2, 3)]
    assert correlation_after[0] > 0.95 and 0.75 < correlation_after[1] < 0.95 and abs(correlation_after[2]) < 0.1


def test_seed_selects_the_realisation():
    env = turbulent()
    points = [[0, 0, h] for h in np.arange(50.0, 3000.0, 100.0)]
    u = gusts(env, points, seeds=200)
    np.testing.assert_array_equal(gusts(env, points[:3], seeds=200), u[:, :3])
    assert np.abs(gusts(turbulent(seed=1), points[:3], seeds=200) - u[:, :3]).max() > 0.5
    flat = u.reshape(200, -1)
    between = np.corrcoef(flat)[np.triu_indices(200, 1)]
    # Thirty heights hold perhaps ten independent values, times three components.
    assert abs(between.mean()) < 0.01 and between.std() < 0.35


def test_batch_rows_are_independent_of_each_other():
    env = turbulent()
    ep = EpisodeParams.nominal(4, dtype=torch.float64).replace(gust_seed=torch.tensor([[0.1], [0.7], [0.1], [0.3]]))
    pos = torch.tensor([[0.0, 0, 20], [5, 0, 80], [0, 0, 20], [1, 2, 300]], dtype=torch.float64)
    t = torch.tensor([[0.0], [2], [0], [9]], dtype=torch.float64)
    together = env.sample(t, pos, ep).wind_w
    alone = torch.cat([env.sample(t[i:i + 1], pos[i:i + 1], ep.index([i])).wind_w for i in range(4)])
    torch.testing.assert_close(together, alone, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(together[0], together[2])


def test_strength_follows_the_episode():
    """Intensity refers to the episode's own wind; an explicit sigma does not. Both take the scale."""
    wind = Wind(model="constant", speed=5.0, from_deg=0.0)
    relative, fixed = turbulent(wind=wind, sigma=None, intensity=0.2), turbulent(wind=wind, sigma=1.0)
    ep = EpisodeParams.nominal(4, dtype=torch.float64).replace(
        wind_scale=torch.tensor([[1.0], [2.0], [0.0], [1.0]]), wind_offset=torch.tensor([[0.0, 0, 0], [0, 0, 0], [3, 4, 7], [0, 0, 0]]),
        turbulence_scale=torch.tensor([[1.0], [1.0], [1.0], [0.5]]),
    )
    np.testing.assert_allclose(relative.turbulence.sigma(ep)[:, 0], [1.0, 2.0, 1.0, 0.5])
    np.testing.assert_allclose(fixed.turbulence.sigma(ep)[:, 0], [1.0, 1.0, 1.0, 0.5])
    calm = gusts(relative, [[0, 0, 50]], turbulence_scale=0.0)
    np.testing.assert_allclose(calm[0, 0], [0, -5, 0], atol=1e-9)


def test_integrators_keep_their_order():
    """The field is smooth, so halving an RK4 step through it still cuts the error sixteenfold."""
    env = turbulent("von_karman")
    ep = EpisodeParams.nominal(1, dtype=torch.float64)

    def fly(dt):
        """A drifting particle climbing at 20 m/s."""
        t, x = torch.zeros(1, 1, dtype=torch.float64), torch.tensor([[0.0, 0.0, 100.0]], dtype=torch.float64)
        climb = torch.tensor([[0.0, 0.0, 20.0]], dtype=torch.float64)
        rate = lambda t, x: env.sample(t, x, ep).wind_w + climb  # noqa: E731
        for _ in range(round(0.64 / dt)):
            k1 = rate(t, x)
            k2 = rate(t + dt / 2, x + dt / 2 * k1)
            k3 = rate(t + dt / 2, x + dt / 2 * k2)
            k4 = rate(t + dt, x + dt * k3)
            x, t = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), t + dt
        return x

    with torch.no_grad():
        best = fly(0.002)
        coarse, fine = ((fly(dt) - best).norm() for dt in (0.016, 0.008))
    assert 12 < coarse / fine < 24
