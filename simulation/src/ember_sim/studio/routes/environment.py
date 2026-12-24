"""Air and wind: profiles for plotting, and real weather.

``environment`` loads torch, so it is imported when the first request needs it.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import quote

import numpy as np
from fastapi import APIRouter, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field

from ...spec.environment import EnvironmentSpec
from ..configs import ConfigError, buildable, validate
from ..deps import Physics
from ..uploads import stored

if TYPE_CHECKING:
    from ...environment.weather import Weather

router = APIRouter(prefix="/environment", dependencies=[Physics])

#: Heights above the site at which a profile is given: close together at the ground, where wind shear is strong.
HEIGHTS = 10_000.0 * np.linspace(0.0, 1.0, 161) ** 2


class ProfileRequest(BaseModel):
    environment: dict[str, Any]


class PlaceAndTime(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    time: datetime


@router.post("/profile")
def profile(body: ProfileRequest) -> dict[str, list[float]]:
    from ...environment import build_environment, profile_table

    spec = validate(EnvironmentSpec, body.environment)
    with buildable():
        table = profile_table(build_environment(spec), HEIGHTS)
    columns = {k: table[k] for k in ("altitude", "temperature", "pressure", "density", "sound_speed", "wind_east", "wind_north")}
    columns["sigma"] = table.get("gust_sigma_horizontal", np.zeros_like(HEIGHTS))
    return {name: column.tolist() for name, column in columns.items()}


@router.post("/weather")
def weather(body: PlaceAndTime, response: Response) -> dict[str, Any]:
    from ...environment.weather import from_open_meteo

    return _atmosphere(response, lambda: from_open_meteo(body.latitude, body.longitude, body.time))


@router.post("/sounding")
def sounding(
    file: UploadFile, response: Response,
    latitude: float | None = Form(None), longitude: float | None = Form(None), time: datetime | None = Form(None),
) -> dict[str, Any]:
    """NetCDF files cover a region, so they need the place, and the time if they hold several."""
    from ...environment.weather import from_csv, from_netcdf, from_wyoming

    with stored(file, (".nc", ".nc4", ".csv", ".txt", ".html", ".htm")) as path:
        if path.suffix.startswith(".nc"):
            if latitude is None or longitude is None:
                raise ConfigError("a NetCDF file covers a region; send 'latitude' and 'longitude' with it")
            return _atmosphere(response, lambda: from_netcdf(path, latitude, longitude, time))
        if path.suffix == ".csv":
            return _atmosphere(response, lambda: from_csv(path))
        return _atmosphere(response, lambda: from_wyoming(path))


def _atmosphere(response: Response, read: Callable[[], "Weather"]) -> dict[str, Any]:
    """Answers with the profile, and with the assumptions made on the way in a header."""
    try:
        found = read()
    except ConnectionError as e:
        raise HTTPException(502, str(e)) from None
    except (ValueError, OSError) as e:
        raise ConfigError(str(e)) from None
    response.headers["x-ember-notes"] = quote(json.dumps(found.notes))
    return found.atmosphere.model_dump(mode="json")
