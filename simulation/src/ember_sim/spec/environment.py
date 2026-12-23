"""Where and in what air the rocket flies, and how it leaves the ground."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import model_validator

from .base import METRES, F, Spec


class Site(Spec):
    name: str = F("sea level", "Launch site")
    latitude_deg: float = F(40.0, "Latitude, north positive", unit="deg", ge=-90, le=90)
    longitude_deg: float = F(0.0, "Longitude, east positive", unit="deg", ge=-180, le=180)
    elevation: float = F(0.0, "Ground height above mean sea level", unit="m", display=METRES)


class ProfileLevel(Spec):
    """One level of a sounding or forecast."""

    altitude: float = F(..., "Height above mean sea level", unit="m", display=METRES)
    pressure: float = F(..., "Pressure", unit="Pa", gt=0)
    temperature: float = F(..., "Temperature", unit="K", gt=0)
    wind_east: float = F(0.0, "Air velocity toward east", unit="m/s")
    wind_north: float = F(0.0, "Air velocity toward north", unit="m/s")
    wind_up: float = F(0.0, "Air velocity upward", unit="m/s")
    relative_humidity: float = F(0.0, "Relative humidity, 0 to 1", ge=0, le=1)


class Atmosphere(Spec):
    model: Literal["standard", "offset", "profile"] = F("standard", "US Standard 1976, the same shifted to match ground readings, or a sounding")
    ground_temperature: Optional[float] = F(None, "Measured temperature at the site, for 'offset'", unit="K", gt=0)
    ground_pressure: Optional[float] = F(None, "Measured station pressure at the site, for 'offset'", unit="Pa", gt=0)
    relative_humidity: float = F(0.0, "Ground relative humidity (lowers density slightly)", ge=0, le=1)
    profile: list[ProfileLevel] = F(doc="Levels for 'profile', lowest first", default_factory=list)
    source: str = F("", "Where the profile came from")

    @model_validator(mode="after")
    def _profile_present(self) -> "Atmosphere":
        if self.model == "profile" and len(self.profile) < 2:
            raise ValueError("atmosphere model 'profile' needs at least two levels")
        return self


class Wind(Spec):
    model: Literal["none", "constant", "power_law", "log", "profile"] = F("none", "'profile' takes wind from the atmosphere levels")
    speed: float = F(0.0, "Mean speed at the reference height", unit="m/s", ge=0)
    from_deg: float = F(270.0, "Compass direction the wind blows FROM (0 north, 90 east)", unit="deg")
    reference_height: float = F(2.0, "Height above ground of the measured speed", unit="m", display=METRES, gt=0)
    exponent: float = F(0.143, "Power-law shear exponent (0.1 water, 0.14 open field, 0.25 trees)", ge=0, le=1)
    roughness_length: float = F(0.03, "Surface roughness for 'log'", unit="m", gt=0)
    gradient_height: float = F(300.0, "Height above which the mean wind stops growing", unit="m", display=METRES, gt=0)


class Gust(Spec):
    """Discrete one-minus-cosine gust fixed at a height."""

    altitude: float = F(..., "Height above ground where it starts", unit="m", display=METRES)
    thickness: float = F(30.0, "Vertical extent of the full gust", unit="m", display=METRES, gt=0)
    speed: float = F(5.0, "Peak speed", unit="m/s")
    from_deg: float = F(270.0, "Compass direction it blows from", unit="deg")


class Turbulence(Spec):
    model: Literal["none", "dryden", "von_karman"] = F("none", "Spectrum")
    intensity: float = F(0.1, "Standard deviation of the along-wind gusts over the mean wind at the reference height. MIL-F-8785C corresponds to 0.19 at 6 m. Without mean wind this gives no turbulence; set sigma instead", ge=0, le=1)
    sigma: Optional[float] = F(None, "Standard deviation, overrides intensity", unit="m/s", ge=0)
    seed: int = F(0, "Realization seed")


class EnvironmentSpec(Spec):
    site: Site = F(doc="Launch site", default_factory=Site)
    datetime: Optional[str] = F(None, "Launch time, ISO 8601, ideally with its UTC offset: 2026-06-15T09:30-05:00 (used to fetch weather)")
    atmosphere: Atmosphere = F(doc="Air properties", default_factory=Atmosphere)
    wind: Wind = F(doc="Mean wind", default_factory=Wind)
    gusts: list[Gust] = F(doc="Discrete gusts", default_factory=list)
    turbulence: Turbulence = F(doc="Continuous turbulence", default_factory=Turbulence)
    gravity: Literal["constant", "wgs84"] = F("wgs84", "WGS84 varies with latitude and height")
    earth_rotation: bool = F(True, "Include the Coriolis acceleration")


class LaunchSpec(Spec):
    mode: Literal["rail", "pad", "free"] = F("rail", "Guided by a rail, standing on a pad until thrust exceeds weight, or already flying")
    rail_length: float = F(1.5, "Effective guided length", unit="m", display=METRES, gt=0)
    elevation_deg: float = F(90.0, "Rail or pad elevation, 90 is vertical", unit="deg", ge=0, le=90)
    azimuth_deg: float = F(0.0, "Compass direction the rail leans toward", unit="deg")
    roll_deg: float = F(0.0, "Initial roll about the body axis", unit="deg", advanced=True)
    rail_friction: float = F(0.0, "Sliding friction coefficient on the rail", ge=0, advanced=True)
    height: float = F(0.0, "Height of the vehicle's aft end above ground at ignition", unit="m", display=METRES, ge=0)
    velocity: tuple[float, float, float] = F((0.0, 0.0, 0.0), "Initial velocity for 'free' (east, north, up)", unit="m/s", advanced=True)
