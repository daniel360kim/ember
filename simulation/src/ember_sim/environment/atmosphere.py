"""Still-air properties against height.

Three models share one calculation: the US Standard Atmosphere 1976, the same shifted to a
reading taken at the site, and a sounding. Each supplies a temperature curve, a humidity
curve and one or more heights of known pressure; the hydrostatic equation does the rest.

Heights are geometric metres above mean sea level. Internally everything is a function of
geopotential height ``H = r0 z / (r0 + z)``, which absorbs the decrease of gravity with
height so that ``d(ln p)/dH = -g0 / (R Tv)`` holds with a constant ``g0``. ``Tv`` is virtual
temperature: the temperature at which dry air would have the density of the moist air.

Numpy, run once per vehicle to fill the flight model's table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..core.constants import G0, P_SL, R_AIR
from ..spec.environment import Atmosphere, ProfileLevel

STANDARD_RADIUS = 6356766.0     # m, r0 of the 1976 standard

# Break points of the 1976 standard, extended down at the same lapse rate so that sites and
# levels below sea level work. Above the last one (86 km geometric) temperature is held,
# which keeps density falling plausibly but is no longer the standard. The temperature is
# the molecular-scale one; the kinetic temperature is up to 0.04 % lower from 80 to 86 km.
_BREAK_HEIGHT = np.array([-5000.0, 0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0, 84852.0])
_BREAK_TEMPERATURE = np.array([320.65, 288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.946])

# Ratio of the molar masses of water and dry air.
_EPSILON = 0.62198
# Above this pressure level water vapour is at most a few parts in 1e4 and is ignored.
_DRY_ABOVE = 10000.0            # Pa

# Plausible ground readings, just wider than the weather records (about 870 and 1089 hPa at
# sea level, 184 and 330 K). Outside them the unit is wrong, or the pressure was corrected
# to sea level.
_PRESSURE_RATIO = (0.85, 1.08)  # over the standard pressure at the same height
_TEMPERATURE_RANGE = (180.0, 335.0)  # K


def geopotential_height(altitude: np.ndarray) -> np.ndarray:
    """Geopotential height of the 1976 standard, m, at ``altitude`` metres above sea level."""
    altitude = np.asarray(altitude, float)
    return STANDARD_RADIUS * altitude / (STANDARD_RADIUS + altitude)


def standard_temperature(h: np.ndarray) -> np.ndarray:
    """1976 standard temperature, K, at geopotential height ``h``."""
    return np.interp(h, _BREAK_HEIGHT, _BREAK_TEMPERATURE)


def saturation_vapour_pressure(temperature: np.ndarray) -> np.ndarray:
    """Over liquid water, Pa. Bolton (1980), Mon. Wea. Rev. 108, eq. 10, within 0.3 % from -35 to 35 C."""
    c = np.asarray(temperature, float) - 273.15
    return 611.2 * np.exp(17.67 * c / (c + 243.5))


def virtual_temperature(temperature: np.ndarray, pressure: np.ndarray, relative_humidity: np.ndarray) -> np.ndarray:
    """``T / (1 - (1 - eps) e/p)``, from Dalton's law for dry air plus vapour at pressure e."""
    fraction = np.where(pressure > _DRY_ABOVE, relative_humidity * saturation_vapour_pressure(temperature) / pressure, 0.0)
    return temperature / (1 - (1 - _EPSILON) * fraction)


@dataclass(frozen=True)
class AirColumn:
    """Air at a list of heights. ``altitude`` in metres above sea level, SI throughout."""

    altitude: np.ndarray
    temperature: np.ndarray
    virtual_temperature: np.ndarray
    pressure: np.ndarray

    @property
    def density(self) -> np.ndarray:
        return self.pressure / (R_AIR * self.virtual_temperature)


@dataclass(frozen=True)
class _Curves:
    """What distinguishes one atmosphere model from another, against geopotential height."""

    temperature: Callable[[np.ndarray], np.ndarray]
    humidity: Callable[[np.ndarray], np.ndarray]
    known_height: np.ndarray        # (A,) where pressure is prescribed, ascending
    known_pressure: np.ndarray      # (A,)


def air_column(spec: Atmosphere, elevation: float, altitude: np.ndarray) -> AirColumn:
    """Evaluate an atmosphere model.

    Args:
        spec: the model and its data.
        elevation: height of the launch site above sea level, m, where 'offset' readings
            were taken.
        altitude: heights to evaluate, m above sea level.
    """
    build = {"standard": _standard, "offset": _offset, "profile": _profile}[spec.model]
    return _solve(build(spec, elevation), altitude)


def _solve(curves: _Curves, altitude: np.ndarray) -> AirColumn:
    altitude = np.atleast_1d(np.asarray(altitude, float))
    h = geopotential_height(altitude)
    # Integrating over every kink makes the result independent of the requested heights and,
    # for the dry standard, exact.
    nodes = np.unique(np.concatenate([h, _BREAK_HEIGHT, curves.known_height]))
    t, rh = curves.temperature(nodes), curves.humidity(nodes)
    tv = t
    for _ in range(3):  # the vapour fraction needs pressure; each pass gains three digits
        p = _hydrostatic_pressure(nodes, tv, curves.known_height, curves.known_pressure)
        tv = virtual_temperature(t, p, rh)
    i = np.searchsorted(nodes, h)
    return AirColumn(altitude, t[i], tv[i], p[i])


def _hydrostatic_pressure(h: np.ndarray, tv: np.ndarray, known_h: np.ndarray, known_p: np.ndarray) -> np.ndarray:
    """Pressure at the nodes ``h`` for virtual temperature linear between them.

    Between two known pressures the hydrostatic shape is kept and stretched to meet both, so
    a sounding is reproduced at its levels. Outside them it is integrated outward.
    """
    column = _inverse_temperature_integral(h, tv)
    known_column = column[np.searchsorted(h, known_h)]
    ln_known = np.log(known_p)
    inside = np.interp(column, known_column, ln_known)
    below = ln_known[0] - G0 / R_AIR * (column - known_column[0])
    above = ln_known[-1] - G0 / R_AIR * (column - known_column[-1])
    return np.exp(np.where(h < known_h[0], below, np.where(h > known_h[-1], above, inside)))


def _inverse_temperature_integral(h: np.ndarray, tv: np.ndarray) -> np.ndarray:
    """``integral dH / Tv`` from the first node, exact for piecewise-linear ``Tv``."""
    rise = np.diff(tv) / tv[:-1]
    small = np.abs(rise) < 1e-8
    mean = np.where(small, 1 - rise / 2, np.log1p(rise) / np.where(small, 1.0, rise))
    return np.concatenate([[0.0], np.cumsum(np.diff(h) * mean / tv[:-1])])


def _standard(spec: Atmosphere, elevation: float) -> _Curves:
    return _shifted_standard(spec, 0.0, 0.0, P_SL)


def _offset(spec: Atmosphere, elevation: float) -> _Curves:
    """The standard moved to agree with the site's thermometer and barometer.

    The temperature difference is carried unchanged to every height, like the "ISA + 10" of
    aviation, and pressure re-integrated from the station reading. A reading that was not
    given keeps its standard value.
    """
    normal = air_column(Atmosphere(), elevation, elevation)
    temperature, pressure = float(normal.temperature[0]), float(normal.pressure[0])
    offset = 0.0
    if spec.ground_temperature is not None:
        _check_temperature(spec.ground_temperature, "atmosphere.ground_temperature")
        offset = spec.ground_temperature - temperature
    if spec.ground_pressure is not None:
        _check_pressure(spec.ground_pressure, pressure, elevation, "atmosphere.ground_pressure")
        pressure = spec.ground_pressure
    return _shifted_standard(spec, offset, float(geopotential_height(elevation)), pressure)


def _shifted_standard(spec: Atmosphere, offset: float, height: float, pressure: float) -> _Curves:
    # Constant relative humidity makes vapour fall off with a scale height near 2 km, like
    # the real troposphere, because saturation pressure follows temperature.
    return _Curves(
        temperature=lambda h: standard_temperature(h) + offset,
        humidity=lambda h: np.full_like(h, spec.relative_humidity),
        known_height=np.array([height]),
        known_pressure=np.array([pressure]),
    )


def _profile(spec: Atmosphere, elevation: float) -> _Curves:
    """A sounding: temperature linear between levels, the shifted standard beyond them."""
    levels = sorted(spec.profile, key=lambda level: level.altitude)
    _check_levels(levels)
    h = geopotential_height([level.altitude for level in levels])
    t = np.array([level.temperature for level in levels])
    rh = np.array([level.relative_humidity for level in levels])

    def temperature(q: np.ndarray) -> np.ndarray:
        below = standard_temperature(q) + t[0] - standard_temperature(h[0])
        above = standard_temperature(q) + t[-1] - standard_temperature(h[-1])
        return np.where(q < h[0], below, np.where(q > h[-1], above, np.interp(q, h, t)))

    return _Curves(temperature, lambda q: np.interp(q, h, rh), h, np.array([level.pressure for level in levels]))


def _check_temperature(value: float, name: str) -> None:
    low, high = _TEMPERATURE_RANGE
    if not low <= value <= high:
        raise ValueError(f"{name} is {value:g} K, outside {low:g} to {high:g} K. Temperatures are in kelvin: add 273.15 to degrees Celsius")


def _check_pressure(value: float, normal: float, altitude: float, name: str) -> None:
    low, high = _PRESSURE_RATIO
    if not low <= value / normal <= high:
        raise ValueError(
            f"{name} is {value:g} Pa, but the standard atmosphere has {normal:.0f} Pa at {altitude:g} m above sea level. "
            "Check that it is in pascals (1 hPa = 100 Pa) and that it is the pressure measured there, not a value corrected to sea level"
        )


def _check_levels(levels: list[ProfileLevel]) -> None:
    """Reject soundings that cannot be an atmosphere, which nearly always means wrong units."""
    z = np.array([level.altitude for level in levels])
    p = np.array([level.pressure for level in levels])
    t = np.array([level.temperature for level in levels])
    rh = np.array([level.relative_humidity for level in levels])
    bad = np.flatnonzero((np.diff(z) <= 0) | (np.diff(p) >= 0))
    if len(bad):
        i = int(bad[0])
        raise ValueError(
            "atmosphere.profile must have pressure falling with altitude: "
            f"{p[i]:g} Pa at {z[i]:g} m is followed by {p[i + 1]:g} Pa at {z[i + 1]:g} m"
        )
    normal = float(air_column(Atmosphere(), 0.0, z[0]).pressure[0])
    _check_pressure(p[0], normal, z[0], "the pressure of the lowest level in atmosphere.profile")

    # Thickness of each layer against the hypsometric equation. The tolerance leaves room
    # for rounding (0.02 in ln p is 0.1 hPa at the 5 hPa level) and for thin layers.
    column = _inverse_temperature_integral(geopotential_height(z), virtual_temperature(t, p, rh))
    expected = G0 / R_AIR * np.diff(column)
    actual = -np.diff(np.log(p))
    bad = np.flatnonzero(np.abs(actual - expected) > 0.1 * expected + 0.02)
    if len(bad):
        i = int(bad[0])
        raise ValueError(
            f"atmosphere.profile is not in hydrostatic balance: from {z[i]:g} m to {z[i + 1]:g} m pressure falls by a factor "
            f"{np.exp(-actual[i]):.3f}, but air at {t[i]:g} to {t[i + 1]:g} K gives {np.exp(-expected[i]):.3f}. "
            "Check the units: altitude in metres above sea level, pressure in Pa, temperature in K"
        )
