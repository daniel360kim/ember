"""Air properties against published tables, the hydrostatic equation and steam-table humidity."""

import numpy as np
import pytest

from ember_sim.core.constants import G0, R_AIR
from ember_sim.environment import build_environment, profile_table
from ember_sim.environment.atmosphere import air_column
from ember_sim.spec.environment import Atmosphere, EnvironmentSpec, ProfileLevel, Site

R0 = 6356766.0  # m, radius of the 1976 standard

# US Standard Atmosphere 1976 by geometric altitude, to the digits printed by
# engineeringtoolbox.com (standard-atmosphere-d_604, elevation-speed-sound-air-d_1534).
SOUND = {5000: 320.5, 10000: 299.5, 20000: 295.1, 30000: 301.7}  # m/s
# m, K, Pa, kg/m^3, Pa s
TABLE = np.array([
    [5000, 255.68, 5.405e4, 0.7364, 1.628e-5],
    [10000, 223.25, 2.650e4, 0.4135, 1.458e-5],
    [15000, 216.65, 1.211e4, 0.1948, 1.422e-5],
    [20000, 216.65, 5.529e3, 0.08891, 1.422e-5],
    [25000, 221.55, 2.549e3, 0.04008, 1.448e-5],
    [30000, 226.51, 1.197e3, 0.01841, 1.475e-5],
    [50000, 270.65, 7.978e1, 1.027e-3, 1.704e-5],
    [60000, 247.02, 2.196e1, 3.097e-4, 1.584e-5],
])
# Bases of the layers of the standard: geopotential m, K, Pa.
LAYERS = np.array([
    [0, 288.15, 101325.0], [11000, 216.65, 22632.1], [20000, 216.65, 5474.89], [32000, 228.65, 868.019],
    [47000, 270.65, 110.906], [51000, 270.65, 66.9389], [71000, 214.65, 3.95642],
])


def geometric(h):
    return R0 * h / (R0 - h)


def sounding(*rows, humidity=0.0):
    """Profile of (altitude, pressure, temperature) rows."""
    levels = [ProfileLevel(altitude=z, pressure=p, temperature=t, relative_humidity=humidity) for z, p, t in rows]
    return Atmosphere(model="profile", profile=levels)


def standard_sounding(heights, humidity=0.0):
    air = air_column(Atmosphere(relative_humidity=humidity), 0.0, heights)
    return sounding(*zip(heights, air.pressure, air.temperature), humidity=humidity)


def test_standard_matches_the_published_table():
    out = profile_table(build_environment(EnvironmentSpec()), TABLE[:, 0])
    np.testing.assert_allclose(out["temperature"], TABLE[:, 1], rtol=5e-5)
    np.testing.assert_allclose(out["pressure"], TABLE[:, 2], rtol=3e-4)
    np.testing.assert_allclose(out["density"], TABLE[:, 3], rtol=5e-4)
    np.testing.assert_allclose(out["viscosity"], TABLE[:, 4], rtol=5e-4)
    sound = profile_table(build_environment(EnvironmentSpec()), list(SOUND))["sound_speed"]
    np.testing.assert_allclose(sound, list(SOUND.values()), atol=0.051)


def test_standard_at_the_layer_boundaries():
    air = air_column(Atmosphere(), 0.0, geometric(LAYERS[:, 0]))
    np.testing.assert_allclose(air.temperature, LAYERS[:, 1], rtol=1e-7)
    np.testing.assert_allclose(air.pressure, LAYERS[:, 2], rtol=1e-5)
    # The flight table straddles the kinks in temperature, which costs a few parts in 1e4.
    out = profile_table(build_environment(EnvironmentSpec()), geometric(LAYERS[:, 0]))
    np.testing.assert_allclose(out["temperature"], LAYERS[:, 1], rtol=3e-4)
    np.testing.assert_allclose(out["pressure"], LAYERS[:, 2], rtol=2e-5)
    np.testing.assert_allclose(out["sound_speed"][[0, 1]], [340.294, 295.069], rtol=2e-4)


@pytest.mark.parametrize("atmosphere", [
    Atmosphere(),
    Atmosphere(model="offset", ground_temperature=305.0, ground_pressure=85000.0, relative_humidity=0.6),
    standard_sounding(np.array([1000.0, 2500, 6000, geometric(11000.0)]), humidity=0.7),
])
def test_hydrostatic_balance(atmosphere):
    """dp/dz = -rho g, with the gravity field that defines geopotential height."""
    site = Site(elevation=1400.0)
    z = np.array([10.0, 700, 2000, 4000, 8000, 15000, 40000, 80000])
    env, d = build_environment(EnvironmentSpec(site=site, atmosphere=atmosphere)), 1.0 + 0.002 * z
    up, down, mid = (profile_table(env, z + s * d) for s in (1, -1, 0))
    slope = (up["pressure"] - down["pressure"]) / (2 * d)
    gravity = G0 * (R0 / (R0 + z + site.elevation)) ** 2
    np.testing.assert_allclose(slope, -mid["density"] * gravity, rtol=5e-4)


def test_offset_reproduces_the_ground_readings():
    spec = Atmosphere(model="offset", ground_temperature=300.0, ground_pressure=84500.0)
    altitude = np.array([1400.0, 1400, 5000, 15000])
    air, normal = air_column(spec, 1400.0, altitude), air_column(Atmosphere(), 1400.0, altitude)
    assert air.temperature[0] == pytest.approx(300.0) and air.pressure[0] == pytest.approx(84500.0)
    np.testing.assert_allclose(air.temperature - normal.temperature, 300.0 - normal.temperature[0])
    # Hypsometric equation over a kilometre, using the mean of the reciprocal temperature.
    a, b = air_column(spec, 1400.0, np.array([1400.0, 2400.0])).pressure
    t = 300.0 - 0.0065 * np.linspace(0, 1000, 1001)
    assert np.log(a / b) == pytest.approx(G0 / R_AIR * np.trapezoid(1 / t), rel=1e-3)
    # A reading that is not given keeps its standard value.
    only_pressure = air_column(Atmosphere(model="offset", ground_pressure=84500.0), 1400.0, altitude)
    np.testing.assert_allclose(only_pressure.temperature, normal.temperature)


def test_sounding_is_met_at_its_levels_and_hydrostatic_between_them():
    """Sparse levels of a known atmosphere must bring the whole atmosphere back."""
    heights = np.array([0.0, 2000, 5000, 9000, geometric(11000.0), 16000])
    spec = standard_sounding(heights)
    np.testing.assert_allclose(air_column(spec, 0.0, heights).pressure, [lv.pressure for lv in spec.profile], rtol=1e-12)
    z = np.linspace(-300, 30000, 200)
    air, truth = air_column(spec, 0.0, z), air_column(Atmosphere(), 0.0, z)
    np.testing.assert_allclose(air.pressure, truth.pressure, rtol=1e-6)
    np.testing.assert_allclose(air.temperature, truth.temperature, rtol=1e-6)


def test_humid_air_is_lighter():
    """Saturated air at 30 C as a mixture of ideal gases, with 4246 Pa of vapour from steam tables."""
    spec = Atmosphere(model="offset", ground_temperature=303.15, ground_pressure=101325.0, relative_humidity=1.0)
    mixture = (101325 - 4246) / (R_AIR * 303.15) + 4246 / (461.5 * 303.15)
    assert air_column(spec, 0.0, 0.0).density[0] == pytest.approx(mixture, rel=2e-4)
    # Vapour is a troposphere matter: the warm stratopause must not fill with steam.
    humid, dry = (air_column(Atmosphere(relative_humidity=rh), 0.0, 50000.0) for rh in (1.0, 0.0))
    assert humid.virtual_temperature[0] == dry.virtual_temperature[0]


@pytest.mark.parametrize("spec, message", [
    (Atmosphere(model="offset", ground_temperature=25.0), "kelvin"),
    (Atmosphere(model="offset", ground_pressure=1013.0), "pascals"),
    (Atmosphere(model="offset", ground_pressure=101325.0), "sea level"),
    (sounding((0, 101325, 288), (1000, 101400, 282)), "falling with altitude"),
    (sounding((0, 101325, 15), (1000, 89876, 8.5)), "hydrostatic"),
])
def test_implausible_input_is_explained(spec, message):
    with pytest.raises(ValueError, match=message):
        build_environment(EnvironmentSpec(site=Site(elevation=1400.0 if spec.model == "offset" else 0.0), atmosphere=spec))
