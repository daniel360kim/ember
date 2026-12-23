"""Gravity and Earth rotation at the launch site.

Normal gravity of the WGS84 ellipsoid (NGA.STND.0036, formerly NIMA TR8350.2). It already
contains the centrifugal acceleration of the rotating Earth, so in the launch-site frame
the only other rotation term is Coriolis, which the plant adds from ``earth_rate_w``.

Height above mean sea level stands in for height above the ellipsoid. The two differ by at
most about 100 m, worth 3e-4 m/s^2.
"""

from __future__ import annotations

import numpy as np

from ..core.constants import EARTH_RATE

SEMI_MAJOR_AXIS = 6378137.0             # m
FLATTENING = 1 / 298.257223563
ECCENTRICITY_SQ = FLATTENING * (2 - FLATTENING)
GRAVITY_EQUATOR = 9.7803253359          # m/s^2, normal gravity on the ellipsoid
SOMIGLIANA_K = 0.00193185265241
ROTATION_RATIO = 0.00344978650684       # omega^2 a^2 b / GM


def surface_gravity(latitude_deg: float) -> float:
    """Normal gravity on the ellipsoid, m/s^2 (Somigliana's closed form)."""
    s2 = np.sin(np.radians(latitude_deg)) ** 2
    return GRAVITY_EQUATOR * (1 + SOMIGLIANA_K * s2) / np.sqrt(1 - ECCENTRICITY_SQ * s2)


def effective_radius(latitude_deg: float) -> float:
    """Radius, m, whose inverse-square law has the ellipsoid's gravity gradient at the surface.

    The height formula of TR8350.2 starts ``g/g0 = 1 - (2/a)(1 + f + m - 2 f sin^2 lat) h``.
    """
    s2 = np.sin(np.radians(latitude_deg)) ** 2
    return SEMI_MAJOR_AXIS / (1 + FLATTENING + ROTATION_RATIO - 2 * FLATTENING * s2)


def normal_gravity(latitude_deg: float, height: np.ndarray) -> np.ndarray:
    """Normal gravity at ``height`` metres, m/s^2, positive down.

    Inverse-square form of the TR8350.2 height formula, chosen because it can be integrated
    and inverted (:func:`height_from_geopotential`). It is within 2e-7 of the exact field of
    the ellipsoid up to 10 km and 6e-6 up to 100 km.
    """
    r = effective_radius(latitude_deg)
    return surface_gravity(latitude_deg) * (r / (r + np.asarray(height, float))) ** 2


def height_from_geopotential(geopotential: np.ndarray, latitude_deg: float) -> np.ndarray:
    """Geometric height, m, of a geopotential in m^2/s^2, by inverting ``integral of g dz``.

    Weather services publish geopotential, or that divided by 9.80665. Dividing by the
    standard value and ignoring latitude is wrong by up to 0.27 %, 27 m at 10 km.
    """
    phi = np.asarray(geopotential, float)
    r = effective_radius(latitude_deg)
    return phi * r / (surface_gravity(latitude_deg) * r - phi)


def earth_rate_enu(latitude_deg: float) -> np.ndarray:
    """Earth's angular velocity in the launch-site frame (east, north, up), rad/s."""
    lat = np.radians(latitude_deg)
    return EARTH_RATE * np.array([0.0, np.cos(lat), np.sin(lat)])
