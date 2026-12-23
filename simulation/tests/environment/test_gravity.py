"""Normal gravity against published constants and an independent field model; Earth rotation in flight."""

import numpy as np
import pytest
import torch
from support.reference_models import CylinderMotor, rod_airframe

from ember_sim.core.constants import EARTH_RATE, G0
from ember_sim.core.integrate import rk4_step
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import Plant
from ember_sim.environment import build_environment, profile_table
from ember_sim.environment.gravity import height_from_geopotential, normal_gravity
from ember_sim.spec.environment import EnvironmentSpec, Site

A, B, GM = 6378137.0, 6356752.314245, 3.986004418e14
ZONAL = {2: 1.082629821313e-3, 4: -2.37091222e-6, 6: 6.08346498e-9}  # J2, J4, J6 of the ellipsoid


@pytest.mark.parametrize("latitude, expected", [(0.0, 9.7803253359), (45.0, 9.80620), (90.0, 9.8321849378), (-90.0, 9.8321849378)])
def test_surface_values(latitude, expected):
    assert normal_gravity(latitude, 0.0) == pytest.approx(expected, abs=5e-6 if latitude == 45 else 1e-9)


@pytest.mark.parametrize("latitude, axis, legendre, spin", [
    (90.0, B, {2: 1.0, 4: 1.0, 6: 1.0}, 0.0),
    (0.0, A, {2: -1 / 2, 4: 3 / 8, 6: -5 / 16}, EARTH_RATE),
])
def test_decrease_with_height(latitude, axis, legendre, spin):
    """Against the radial derivative of the spherical-harmonic potential, exact on these two lines."""
    h = np.array([0.0, 1e3, 1e4, 1e5])
    r = axis + h
    field = GM / r**2 * (1 - sum((n + 1) * j * legendre[n] * (A / r) ** n for n, j in ZONAL.items())) - spin**2 * r
    assert (np.abs(normal_gravity(latitude, h) / field - 1) < [1e-9, 2e-8, 3e-7, 1e-5]).all()


@pytest.mark.parametrize("latitude", [0.0, 32.9, 78.0])
def test_height_from_geopotential_inverts_the_gravity_integral(latitude):
    for height in (150.0, 3000.0, 30000.0):
        x, w = np.polynomial.legendre.leggauss(20)
        geopotential = height / 2 * np.sum(w * normal_gravity(latitude, height * (x + 1) / 2))
        assert height_from_geopotential(geopotential, latitude) == pytest.approx(height, abs=1e-6)


def test_spec_switches():
    site = Site(latitude_deg=30.0, elevation=1000.0)
    varying = profile_table(build_environment(EnvironmentSpec(site=site)), [0.0, 9000.0])["gravity"]
    np.testing.assert_allclose(varying, normal_gravity(30.0, np.array([1000.0, 10000.0])), rtol=1e-7)
    env = build_environment(EnvironmentSpec(site=site, gravity="constant", earth_rotation=False))
    np.testing.assert_allclose(profile_table(env, [0.0, 9000.0])["gravity"], G0)
    assert not env.earth_rate_w.any()


def test_falling_body_drifts_east():
    """Free fall for time t from rest lands (1/3) Omega g t^3 cos(latitude) east of the plumb line."""
    env = build_environment(EnvironmentSpec(site=Site(latitude_deg=40.0), gravity="constant"))
    motor = CylinderMotor(thrust=0.0)
    plant = Plant(env, motor, MassModel(rod_airframe(), motor))
    ctx, u = plant.context(EpisodeParams.nominal(1, dtype=torch.float64)), torch.zeros(1, 2, dtype=torch.float64)
    x, t = plant.layout.zeros(1, dtype=torch.float64), torch.zeros(1, 1, dtype=torch.float64)
    x[:, 2] = 2000.0
    for _ in range(100):
        x, t = rk4_step(lambda tt, xx: plant(tt, xx, u, ctx), t, x, 0.1), t + 0.1
    east, north, _ = x[0, S.POS].tolist()
    assert east == pytest.approx(EARTH_RATE * G0 * 1000.0 * np.cos(np.radians(40.0)) / 3, rel=1e-3)
    assert abs(north) < 1e-3 * east
