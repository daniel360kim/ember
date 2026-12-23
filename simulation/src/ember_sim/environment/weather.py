"""Real weather for a launch: reanalysis files, soundings and forecasts as an ``Atmosphere``.

Each ``from_*`` function returns a :class:`Weather`: an ``Atmosphere(model="profile")`` to put
into an ``EnvironmentSpec``, and a record of where it came from. Set ``wind.model`` to
``"profile"`` as well to fly in the measured wind.

Weather services give *geopotential* height. It is converted to metres above sea level with
the gravity of the launch latitude, which shifts levels by up to 0.3 % compared with tools
that divide by 9.80665 everywhere.
"""

from __future__ import annotations

import bisect
import csv
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import product
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..core.constants import G0, R_AIR
from ..spec.environment import Atmosphere, ProfileLevel
from .atmosphere import air_column, saturation_vapour_pressure
from .gravity import height_from_geopotential
from .wind import blowing_from


@dataclass(frozen=True)
class Weather:
    """An imported atmosphere and its provenance."""

    atmosphere: Atmosphere
    origin: str                         # file or URL it was read from
    time: datetime | None = None        # UTC, the moment the levels describe
    latitude_deg: float | None = None
    longitude_deg: float | None = None
    elevation: float | None = None      # m, ground height reported by the source
    notes: tuple[str, ...] = ()         # assumptions made on the way, for the user to read


# -- shared pieces -------------------------------------------------------------------------

# Unit spelling -> (factor, offset) to SI, per quantity. Spellings are compared in lower
# case with spaces, brackets, "^" and "**" removed.
_UNITS: dict[str, dict[str, tuple[float, float]]] = {
    "length": {"m": (1, 0), "meters": (1, 0), "metres": (1, 0), "gpm": (1, 0), "km": (1000, 0), "ft": (0.3048, 0), "feet": (0.3048, 0)},
    "pressure": {
        "pa": (1, 0), "hpa": (100, 0), "mb": (100, 0), "mbar": (100, 0), "millibar": (100, 0), "millibars": (100, 0), "kpa": (1000, 0),
    },
    "temperature": {
        "k": (1, 0), "kelvin": (1, 0), "c": (1, 273.15), "degc": (1, 273.15), "°c": (1, 273.15), "celsius": (1, 273.15),
        "f": (5 / 9, 459.67 * 5 / 9), "degf": (5 / 9, 459.67 * 5 / 9), "°f": (5 / 9, 459.67 * 5 / 9),
    },
    "speed": {
        "m/s": (1, 0), "ms-1": (1, 0), "ms": (1, 0), "mps": (1, 0), "km/h": (1 / 3.6, 0), "kmh": (1 / 3.6, 0), "kph": (1 / 3.6, 0),
        "kt": (1852 / 3600, 0), "kts": (1852 / 3600, 0), "knot": (1852 / 3600, 0), "knots": (1852 / 3600, 0), "mph": (0.44704, 0),
    },
    "angle": {"deg": (1, 0), "degrees": (1, 0), "degree": (1, 0), "°": (1, 0)},
    "fraction": {"%": (0.01, 0), "percent": (0.01, 0), "pct": (0.01, 0), "1": (1, 0), "fraction": (1, 0)},
}

_MAX_LEVELS = 200
# How far thinning may move temperature (K), humidity and the two wind components (m/s).
_THINNING = np.array([0.2, 0.02, 0.3, 0.3])


def _to_si(values: np.ndarray, unit: str, quantity: str, name: str) -> np.ndarray:
    spelling = re.sub(r"[\s\[\]()^]|\*\*", "", unit.lower())
    known = _UNITS[quantity]
    if spelling not in known:
        raise ValueError(f"unknown unit {unit!r} for {name}; use one of {', '.join(known)}")
    factor, offset = known[spelling]
    return np.asarray(values, float) * factor + offset


def _atmosphere(
    source: str, notes: list[str], altitude: np.ndarray, pressure: np.ndarray, temperature: np.ndarray,
    humidity: np.ndarray | None, wind: tuple[np.ndarray, np.ndarray] | None,
) -> Atmosphere:
    """Clean up raw columns (NaN marks a gap) and wrap them as a profile.

    Gaps in wind and humidity are filled linearly in altitude, because soundings report wind
    on levels of its own. Levels without temperature are dropped after that.
    """
    located = np.flatnonzero(np.isfinite(altitude) & np.isfinite(pressure))
    rows = located[_consistent_levels(altitude[located], pressure[located])]
    if len(rows) < len(located):
        notes.append(f"dropped {len(located) - len(rows)} of {len(located)} levels whose altitude and pressure disagree with the rest")
    z, p = altitude[rows], pressure[rows]

    def filled(column: np.ndarray | None, name: str) -> np.ndarray:
        good = np.zeros(len(z), bool) if column is None else np.isfinite(column[rows])
        if not good.any():
            notes.append(f"no {name} in the data, assumed zero")
            return np.zeros(len(z))
        return np.interp(z, z[good], column[rows][good])

    east, north = (None, None) if wind is None else wind
    columns = np.column_stack([
        temperature[rows], np.clip(filled(humidity, "humidity"), 0.0, 1.0), filled(east, "east wind"), filled(north, "north wind"),
    ])
    complete = np.isfinite(columns[:, 0])
    z, p, columns = z[complete], p[complete], columns[complete]
    if len(z) < 2:
        raise ValueError(f"{source}: fewer than two levels have altitude, pressure and temperature")
    if len(z) > _MAX_LEVELS:
        chosen = _significant_levels(z, columns, _THINNING)
        t, rh, u, _ = _THINNING
        notes.append(f"thinned from {len(z)} to {len(chosen)} levels, within {t:g} K, {100 * rh:g} % humidity and {u:g} m/s of the original")
        z, p, columns = z[chosen], p[chosen], columns[chosen]

    levels = [
        ProfileLevel(
            altitude=round(zi, 2), pressure=float(f"{pi:.7g}"), temperature=round(t, 3), relative_humidity=round(h, 4),
            wind_east=round(u, 3), wind_north=round(v, 3),
        )
        for zi, pi, (t, h, u, v) in zip(z.tolist(), p.tolist(), columns.tolist())
    ]
    atmosphere = Atmosphere(model="profile", profile=levels, source=source)
    air_column(atmosphere, 0.0, z)  # rejects wrong units now, while the source is at hand
    return atmosphere


def _consistent_levels(altitude: np.ndarray, pressure: np.ndarray) -> list[int]:
    """Largest set of levels, lowest first, in which altitude rises as pressure falls.

    A longest increasing subsequence, so one corrupt level cannot take the good ones with it.
    Repeated heights or pressures, common in rounded reports, are reduced to one level.
    """
    ends: list[float] = []          # lowest altitude that ends a climb of each length
    at: list[int] = []              # the level it belongs to
    below: dict[int, int | None] = {}
    for i in np.lexsort((-altitude, -pressure)).tolist():
        length = bisect.bisect_left(ends, altitude[i])
        below[i] = at[length - 1] if length else None
        ends[length:length + 1], at[length:length + 1] = [altitude[i]], [i]
    chain, i = [], at[-1] if at else None
    while i is not None:
        chain.append(i)
        i = below[i]
    return chain[::-1]


def _significant_levels(z: np.ndarray, columns: np.ndarray, tolerance: np.ndarray) -> list[int]:
    """Levels between which linear interpolation stays within ``tolerance`` of the rest.

    Splits at the worst level until none is out of tolerance, the way significant levels are
    selected for radiosonde reports.
    """
    keep, spans = {0, len(z) - 1}, [(0, len(z) - 1)]
    while spans:
        a, b = spans.pop()
        if b - a < 2:
            continue
        fraction = ((z[a + 1:b] - z[a]) / (z[b] - z[a]))[:, None]
        error = (np.abs(columns[a + 1:b] - columns[a] - fraction * (columns[b] - columns[a])) / tolerance).max(axis=1)
        worst = int(error.argmax())
        if error[worst] > 1:
            keep.add(a + 1 + worst)
            spans += [(a, a + 1 + worst), (a + 1 + worst, b)]
    return sorted(keep)


def _components(speed: np.ndarray, from_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """East and north wind from the speed and direction that weather services report."""
    toward = np.array([blowing_from(a) for a in from_deg])
    return speed * toward[:, 0], speed * toward[:, 1]


def _parse_time(time: datetime | str) -> datetime:
    if isinstance(time, datetime):
        return time
    try:
        return datetime.fromisoformat(time.strip().replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"cannot read time {time!r}; write it as 2024-06-15T09:30-05:00") from None


def _place(latitude: float, longitude: float) -> str:
    return f"{abs(latitude):.3f} {'N' if latitude >= 0 else 'S'} {abs(longitude):.3f} {'E' if longitude >= 0 else 'W'}"


# -- gridded pressure-level files ------------------------------------------------------------

# CF standard name, then the short names used by ERA5, CMIP, MERRA-2, NCEP, NOMADS, THREDDS.
_FIELDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "geopotential": ("geopotential", ("z", "phi")),
    "geopotential height": ("geopotential_height", ("zg", "gh", "hgt", "hgtprs", "h", "geopotential_height_isobaric")),
    "temperature": ("air_temperature", ("t", "ta", "air", "tmpprs", "temperature_isobaric")),
    "eastward wind": ("eastward_wind", ("u", "ua", "uwnd", "ugrdprs", "u-component_of_wind_isobaric")),
    "northward wind": ("northward_wind", ("v", "va", "vwnd", "vgrdprs", "v-component_of_wind_isobaric")),
    "relative humidity": ("relative_humidity", ("r", "rh", "hur", "rhum", "rhprs", "relative_humidity_isobaric")),
    "specific humidity": ("specific_humidity", ("q", "hus", "shum", "qv")),
}
# Neighbouring grid points further apart than this are the edges of a hole, not a cell.
_LARGEST_CELL = {"latitude": 10.0, "longitude": 10.0, "time": 86400.0}  # deg, deg, s


def from_netcdf(path: str | Path, latitude_deg: float, longitude_deg: float, time: datetime | str | None = None) -> Weather:
    """Pressure-level file from ERA5 or another reanalysis or forecast, at one place and time.

    Interpolates linearly in latitude, longitude and time on each pressure level.

    Args:
        path: NetCDF file (or OPeNDAP address) with geopotential or geopotential height,
            temperature and wind on pressure levels. Humidity is used if present.
        latitude_deg, longitude_deg: launch site, east positive.
        time: with a UTC offset. May be omitted when the file holds a single time.
    """
    try:
        import netCDF4
    except ImportError:
        raise ImportError("reading NetCDF weather files needs the netCDF4 package: pip install netCDF4") from None
    when = None if time is None else _parse_time(time)
    if when is not None and when.tzinfo is None:
        raise ValueError(f"time {time} has no UTC offset. Add one, for example 2024-06-15T09:30-05:00, or Z for UTC")

    with netCDF4.Dataset(str(path)) as data:
        moment = _only_time(data) if when is None else when.timestamp()
        site = {"latitude": latitude_deg, "longitude": longitude_deg, "time": moment}
        found = {name: _column(data, name, site) for name in _FIELDS}
    when = datetime.fromtimestamp(moment, timezone.utc)

    missing = [name for name in ("temperature", "eastward wind", "northward wind") if found[name] is None]
    if found["geopotential"] is None and found["geopotential height"] is None:
        missing.append("geopotential")
    if missing:
        raise ValueError(
            f"{path} has no pressure-level data for {', '.join(missing)}. Download geopotential, temperature and wind on pressure levels"
        )

    levels, temperature, unit = found["temperature"]
    temperature = _to_si(temperature, unit or "K", "temperature", "temperature")
    # Fields of one file may come on different sets of levels.
    on_levels = lambda name: np.interp(np.log(levels), np.log(found[name][0]), found[name][1], left=np.nan, right=np.nan)  # noqa: E731
    geopotential = on_levels("geopotential") if found["geopotential"] is not None else on_levels("geopotential height") * G0
    humidity = None
    if found["relative humidity"] is not None:
        humidity = _to_si(on_levels("relative humidity"), found["relative humidity"][2] or "%", "fraction", "relative humidity")
    elif found["specific humidity"] is not None:
        q = on_levels("specific humidity")
        humidity = q * levels / (0.622 + 0.378 * q) / saturation_vapour_pressure(temperature)

    notes: list[str] = []
    atmosphere = _atmosphere(
        f"{Path(str(path)).name}, {_place(latitude_deg, longitude_deg)}, {when:%Y-%m-%d %H:%M} UTC", notes,
        height_from_geopotential(geopotential, latitude_deg), levels, temperature, humidity,
        (on_levels("eastward wind"), on_levels("northward wind")),
    )
    return Weather(atmosphere, str(path), when, latitude_deg, longitude_deg, notes=tuple(notes))


def _axis_kind(data: Any, dimension: str) -> str | None:
    """What a dimension measures, from the units of its coordinate as the CF conventions ask."""
    unit = getattr(data.variables.get(dimension), "units", "").lower().replace(" ", "")
    if unit.startswith("degree"):
        return "latitude" if unit.endswith(("n", "north")) else "longitude"
    if "since" in unit:
        return "time"
    return "level" if unit in _UNITS["pressure"] else None


def _seconds(coordinate: Any) -> np.ndarray:
    """A NetCDF time coordinate as POSIX seconds."""
    import netCDF4

    dates = np.atleast_1d(netCDF4.num2date(coordinate[:], coordinate.units, getattr(coordinate, "calendar", "standard")))
    return np.array([datetime(d.year, d.month, d.day, d.hour, d.minute, d.second, tzinfo=timezone.utc).timestamp() for d in dates])


def _only_time(data: Any) -> float:
    times = [name for name in data.dimensions if _axis_kind(data, name) == "time"]
    if len(times) != 1 or len(data.dimensions[times[0]]) != 1:
        raise ValueError("the file does not hold exactly one time; say which time to use")
    return float(_seconds(data.variables[times[0]])[0])


def _column(data: Any, name: str, site: dict[str, float]) -> tuple[np.ndarray, np.ndarray, str] | None:
    """(pressures ascending in Pa, values, unit) of a field interpolated to the site, or None."""
    standard_name, short_names = _FIELDS[name]
    profiles = [v for v in data.variables.values() if len(v.dimensions) > 1 and "level" in [_axis_kind(data, d) for d in v.dimensions]]
    matching = [v for v in profiles if getattr(v, "standard_name", "") == standard_name]
    matching = matching or [v for v in profiles if v.name.lower() in short_names]
    if not matching:
        return None
    variable = matching[0]

    choices = []  # per dimension, the (index, weight) pairs to combine
    for dimension in variable.dimensions:
        kind = _axis_kind(data, dimension)
        if kind == "level":
            coordinate = data.variables[dimension]
            pressure = _to_si(np.asarray(coordinate[:]), coordinate.units, "pressure", dimension)
            choices.append([(slice(None), 1.0)])
        elif kind is not None:
            choices.append(_bracket(data.variables[dimension], kind, site[kind]))
        elif len(data.dimensions[dimension]) == 1:
            choices.append([(0, 1.0)])
        else:
            raise ValueError(
                f"{variable.name} has {len(data.dimensions[dimension])} entries along {dimension!r}. Extract one of them before importing"
            )
    values = 0.0
    for corner in product(*choices):
        block = np.ma.asarray(variable[tuple(index for index, _ in corner)], float)
        values = values + math.prod(weight for _, weight in corner) * np.ma.filled(block, np.nan)
    order = np.argsort(pressure)
    return pressure[order], np.ravel(values)[order], getattr(variable, "units", "")


def _bracket(coordinate: Any, kind: str, target: float) -> list[tuple[int, float]]:
    """Grid points on either side of ``target`` with their linear weights."""
    values = _seconds(coordinate) if kind == "time" else np.asarray(coordinate[:], float)
    distance = values - target
    if kind == "longitude":  # files count from -180 or from 0, and may cross the seam
        distance = (distance + 180.0) % 360.0 - 180.0
    if np.abs(distance).min() < 1e-6:
        return [(int(np.abs(distance).argmin()), 1.0)]
    below = int(np.where(distance < 0, distance, -np.inf).argmax())
    above = int(np.where(distance > 0, distance, np.inf).argmin())
    gap = distance[above] - distance[below]
    if distance[below] > 0 or distance[above] < 0 or gap > _LARGEST_CELL[kind]:
        def shown(x: float) -> str:
            return f"{datetime.fromtimestamp(x, timezone.utc):%Y-%m-%d %H:%M} UTC" if kind == "time" else f"{x:g}"

        first, last = shown(target + distance.min()), shown(target + distance.max())
        raise ValueError(f"the file has no data around {kind} {shown(target)}. It covers {first} to {last}, possibly with gaps")
    weight = float(-distance[below] / gap)
    return [(below, 1.0 - weight), (above, weight)]


# -- soundings -------------------------------------------------------------------------------

# Column title in lower case with underscores -> (field, quantity).
_COLUMNS: dict[str, tuple[str, str]] = {
    **dict.fromkeys(("altitude", "alt", "height", "z"), ("altitude", "length")),
    **dict.fromkeys(("geopotential_height", "hght", "gph"), ("geopotential height", "length")),
    **dict.fromkeys(("pressure", "press", "pres", "p"), ("pressure", "pressure")),
    **dict.fromkeys(("temperature", "temp", "air_temperature"), ("temperature", "temperature")),
    **dict.fromkeys(("dew_point", "dewpoint", "dwpt", "td"), ("dew point", "temperature")),
    **dict.fromkeys(("relative_humidity", "humidity", "relh", "rh"), ("humidity", "fraction")),
    **dict.fromkeys(("wind_speed", "speed", "sknt", "sped"), ("wind speed", "speed")),
    **dict.fromkeys(("wind_from", "wind_direction", "wind_dir", "direction", "drct"), ("wind from", "angle")),
    **dict.fromkeys(("wind_east", "u", "u_wind", "wind_u"), ("wind east", "speed")),
    **dict.fromkeys(("wind_north", "v", "v_wind", "wind_v"), ("wind north", "speed")),
}
_SI = {"length": "m", "pressure": "Pa", "temperature": "K", "speed": "m/s", "angle": "deg"}


def from_csv(source: str | Path, *, latitude_deg: float = 45.0) -> Weather:
    """Sounding from a delimited text file with one header row.

    Columns are recognized by name, in any order, with the unit in brackets or appended:
    ``pressure (hPa)``, ``temperature_C``, ``wind_speed [kt]``. SI is assumed where no unit is
    given, except that humidity above 1 is taken as percent. Needed are altitude above sea
    level (or geopotential_height), pressure and temperature. Used if present:
    relative_humidity or dew_point, and wind as wind_speed with wind_from (compass direction
    it comes from) or as wind_east with wind_north. Other columns are ignored, as are lines
    starting with ``#``.

    Args:
        source: path, or the text itself.
        latitude_deg: used only to convert geopotential heights.
    """
    text, origin = _read_text(source)
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if len(lines) < 3:
        raise ValueError(f"{origin}: expected a header row and at least two levels")
    header, *rows = csv.reader(lines, delimiter=max(",;\t", key=lines[0].count))
    columns: dict[str, np.ndarray] = {}
    for i, title in enumerate(header):
        match = _match_column(title)
        if match is not None and match[0] not in columns:
            field, quantity, unit = match
            values = np.array([_number(row[i]) if i < len(row) else math.nan for row in rows])
            unit = unit or _SI.get(quantity) or ("%" if np.nanmax(values, initial=0.0) > 1 else "1")
            columns[field] = _to_si(values, unit, quantity, f"column {title.strip()!r}")
    notes: list[str] = []
    atmosphere = _sounding(columns, latitude_deg, origin, notes, f"sounding {Path(origin).name}")
    return Weather(atmosphere, origin, notes=tuple(notes))


def from_wyoming(source: str | Path) -> Weather:
    """University of Wyoming upper-air sounding, "Text: List" output, as saved text or HTML.

    Reads both the older pages (wind in knots, station details after the table) and the
    current ones (wind in m/s). Station position and elevation are returned if the page has
    them.

    Args:
        source: path, or the text itself.
    """
    text, origin = _read_text(source)
    plain = re.sub(r"<[^>]*>", "\n", text)
    lines = plain.splitlines()
    start = next((i for i, line in enumerate(lines[:-2]) if {"PRES", "HGHT", "TEMP"} <= set(line.split())), None)
    if start is None:
        raise ValueError(f"{origin}: no table with PRES, HGHT and TEMP columns. Save the page with output type 'Text: List'")
    names, units = lines[start].split(), lines[start + 1].split()
    ends = [m.end() for m in re.finditer(r"\S+", lines[start])]
    table = []
    for line in lines[start + 2:]:
        if set(line.strip()) == {"-"}:
            continue
        if not line.strip():
            break
        table.append(_fixed_width(line, ends))
    columns = {}
    for name, unit, values in zip(names, units, np.array(table, float).reshape(-1, len(names)).T):
        if name.lower() in _COLUMNS:
            field, quantity = _COLUMNS[name.lower()]
            columns[field] = _to_si(values, unit, quantity, f"column {name}")

    details = {k: float(v) for k, v in re.findall(r"Station (latitude|longitude|elevation):\s*(-?[\d.]+)", plain)}
    title = re.search(r"^\s*(\S.*?)\s+Observations at (\d\d)Z (\d{1,2} \w{3} \d{4})", plain, re.MULTILINE)
    time = datetime.strptime(f"{title[3]} {title[2]}", "%d %b %Y %H").replace(tzinfo=timezone.utc) if title else None
    notes: list[str] = []
    if "latitude" not in details:
        notes.append("station latitude is not in the file; heights converted for 45 degrees")
    label = f"University of Wyoming sounding {title[1]}, {time:%Y-%m-%d %H:%M} UTC" if title else "University of Wyoming sounding"
    atmosphere = _sounding(columns, details.get("latitude", 45.0), origin, notes, label)
    return Weather(atmosphere, origin, time, details.get("latitude"), details.get("longitude"), details.get("elevation"), tuple(notes))


def _read_text(source: str | Path) -> tuple[str, str]:
    """(text, origin) of a file, or of the text itself when it spans several lines."""
    if isinstance(source, str) and "\n" in source:
        return source, "pasted text"
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"weather file {path} does not exist")
    return path.read_text(encoding="utf-8-sig", errors="replace"), str(path)


def _match_column(title: str) -> tuple[str, str, str] | None:
    """(field, quantity, unit) of a header cell, unit "" when not given, or None."""
    bracketed = re.fullmatch(r"(.*?)\s*[(\[](.*)[)\]]\s*", title)
    words = re.split(r"[\s_]+", (bracketed[1] if bracketed else title).strip().lower())
    for n in range(len(words), 0, -1):
        known = _COLUMNS.get("_".join(words[:n]))
        if known is not None:
            return (*known, bracketed[2] if bracketed else "".join(words[n:]))
    return None


def _number(cell: str) -> float:
    """NaN for blanks, text and the -999 or -9999 that mark missing data."""
    try:
        value = float(cell)
    except ValueError:
        return math.nan
    return value if value > -999.0 else math.nan


def _fixed_width(line: str, ends: list[int]) -> list[float]:
    """Split a table row whose empty cells are blank, by the right edges of the column titles."""
    cells = line.split()
    if len(cells) != len(ends):
        cells = [line[a:b] for a, b in zip([0, *ends[:-1]], ends)]
    return [_number(cell) for cell in cells]


def _sounding(columns: dict[str, np.ndarray], latitude: float, origin: str, notes: list[str], source: str) -> Atmosphere:
    """Derive altitude, humidity and wind components from whichever columns are there."""
    if "altitude" not in columns and "geopotential height" in columns:
        columns["altitude"] = height_from_geopotential(columns["geopotential height"] * G0, latitude)
    missing = [name for name in ("altitude", "pressure", "temperature") if name not in columns]
    if missing:
        raise ValueError(f"{origin}: no column for {', '.join(missing)}. Recognized names: {', '.join(_COLUMNS)}")
    if "humidity" not in columns and "dew point" in columns:
        columns["humidity"] = saturation_vapour_pressure(columns["dew point"]) / saturation_vapour_pressure(columns["temperature"])
    if {"wind east", "wind north"} <= columns.keys():
        wind = columns["wind east"], columns["wind north"]
    elif {"wind speed", "wind from"} <= columns.keys():
        wind = _components(columns["wind speed"], columns["wind from"])
    else:
        wind = None
    return _atmosphere(source, notes, columns["altitude"], columns["pressure"], columns["temperature"], columns.get("humidity"), wind)


# -- Open-Meteo forecast -----------------------------------------------------------------------

_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_ARCHIVE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
_LEVELS_HPA = (1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30)
_LEVEL_VARIABLES = ("temperature", "relative_humidity", "geopotential_height", "wind_speed", "wind_direction")
_SURFACE_VARIABLES = ("temperature_2m", "relative_humidity_2m", "surface_pressure", "wind_speed_10m", "wind_direction_10m")


def _http_get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()


def from_open_meteo(
    latitude_deg: float, longitude_deg: float, time: datetime | str, *,
    model: str = "best_match", fetch: Callable[[str], bytes] = _http_get,
) -> Weather:
    """Forecast, or archived forecast, from the Open-Meteo API (free for non-commercial use).

    Pressure levels above ground are joined to the 2 m temperature, 10 m wind and surface
    pressure the service gives for the site, entered as one level 10 m above ground. Hourly
    values are interpolated in time. Written from the documented format; not yet tried
    against the live service.

    Args:
        latitude_deg, longitude_deg: launch site, east positive.
        time: launch time, up to about 16 days ahead. Without a UTC offset it is taken as
            local time at the site.
        model: weather model, for example ``gfs_seamless``, ``ecmwf_ifs025`` or ``icon_seamless``.
        fetch: ``url -> response body``. Replace it to add caching or a proxy, or for tests.
    """
    wanted = _parse_time(time)
    day = timedelta(days=1)  # the days around it contain the launch hour in every time zone
    query = {
        "latitude": f"{latitude_deg:.5f}",
        "longitude": f"{longitude_deg:.5f}",
        "hourly": ",".join([*_SURFACE_VARIABLES, *(f"{name}_{p}hPa" for p in _LEVELS_HPA for name in _LEVEL_VARIABLES)]),
        "models": model,
        "wind_speed_unit": "ms",
        "timeformat": "unixtime",
        "timezone": "auto",
        "start_date": f"{wanted - day:%Y-%m-%d}",
        "end_date": f"{wanted + day:%Y-%m-%d}",
    }
    aware = wanted if wanted.tzinfo else wanted.replace(tzinfo=timezone.utc)
    url = _ARCHIVE_URL if aware < datetime.now(timezone.utc) - 2 * day else _FORECAST_URL
    url += "?" + urllib.parse.urlencode(query, safe=",")
    reply = _request_json(url, fetch)
    if wanted.tzinfo is None:
        wanted = wanted.replace(tzinfo=timezone(timedelta(seconds=reply.get("utc_offset_seconds", 0))))
    when = wanted.astimezone(timezone.utc)
    notes: list[str] = []
    source = f"Open-Meteo {model}, {_place(latitude_deg, longitude_deg)}, {when:%Y-%m-%d %H:%M} UTC"
    atmosphere = _parse_open_meteo(reply, latitude_deg, when, notes, source)
    return Weather(atmosphere, url, when, latitude_deg, longitude_deg, reply.get("elevation"), tuple(notes))


def _request_json(url: str, fetch: Callable[[str], bytes]) -> dict:
    """Fetch and decode, turning every way this can fail into one sentence for the user."""
    host = urllib.parse.urlsplit(url).netloc
    try:
        body = fetch(url)
    except urllib.error.HTTPError as error:
        body = error.read()  # refusals carry {"error": true, "reason": "..."}
    except OSError as error:
        raise ConnectionError(
            f"could not reach {host} ({getattr(error, 'reason', error)}). Check the network connection, or import a sounding or reanalysis file instead"
        ) from error
    try:
        reply = json.loads(body)
    except ValueError:
        raise ConnectionError(f"{host} did not answer with weather data. Try again later, or import a file instead") from None
    if reply.get("error"):
        raise ValueError(f"{host} rejected the request: {reply.get('reason', 'no reason given')}")
    return reply


def _parse_open_meteo(reply: dict, latitude: float, time: datetime, notes: list[str], source: str) -> Atmosphere:
    hourly = reply.get("hourly") or {}
    stamps = np.array(hourly.get("time", []), float)
    if not len(stamps) or not stamps[0] <= time.timestamp() <= stamps[-1]:
        raise ValueError(
            f"Open-Meteo returned no data for {time:%Y-%m-%d %H:%M} UTC. Forecasts reach about 16 days ahead and the archive starts in 2021"
        )

    def series(name: str) -> np.ndarray:
        values = hourly.get(name) or [None] * len(stamps)
        return np.array([math.nan if v is None else v for v in values], float)

    def level(suffix: str) -> list[float]:
        """Temperature is on 2 m where wind is on 10 m, hence two suffixes at the surface."""
        air, wind = ("2m", "10m") if suffix == "surface" else (suffix, suffix)
        # Interpolate wind components: direction jumps from 360 to 0.
        components = _components(series(f"wind_speed_{wind}"), series(f"wind_direction_{wind}"))
        columns = (series(f"temperature_{air}") + 273.15, series(f"relative_humidity_{air}") / 100, *components)
        return [float(np.interp(time.timestamp(), stamps, column)) for column in columns]

    rows = []
    for p in _LEVELS_HPA:
        height = np.interp(time.timestamp(), stamps, series(f"geopotential_height_{p}hPa"))
        rows.append([float(height_from_geopotential(height * G0, latitude)), 100.0 * p, *level(f"{p}hPa")])
    ground, surface = reply.get("elevation"), level("surface")
    pressure = 100.0 * float(np.interp(time.timestamp(), stamps, series("surface_pressure")))
    if ground is not None and math.isfinite(pressure + surface[0]):
        # Levels at or below the ground are extrapolated by the weather model; replace them.
        rows = [row for row in rows if row[0] > ground + 20.0]
        rows.append([ground + 10.0, pressure * math.exp(-10.0 * G0 / (R_AIR * surface[0])), *surface])
    else:
        notes.append("no surface values in the reply; the lowest pressure level is used down to the ground")
    altitude, pressures, temperature, humidity, east, north = np.array(rows).T
    return _atmosphere(source, notes, altitude, pressures, temperature, humidity, (east, north))
