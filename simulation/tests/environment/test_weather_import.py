"""Weather importers: exact answers on synthetic files, RocketPy on real ones, refusals that explain."""

import io
import json
import math
import urllib.error
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from ember_sim.core.constants import G0
from ember_sim.environment import build_environment, profile_table
from ember_sim.environment.atmosphere import air_column, saturation_vapour_pressure
from ember_sim.environment.gravity import height_from_geopotential
from ember_sim.environment.weather import from_csv, from_netcdf, from_open_meteo, from_wyoming
from ember_sim.spec.environment import Atmosphere, EnvironmentSpec, Site, Wind

UTC = timezone.utc
ROCKETPY_WEATHER = Path("/home/user/rocketpy-team/rocketpy/data/weather")


def columns(weather):
    levels = weather.atmosphere.profile
    return {name: np.array([getattr(level, name) for level in levels]) for name in type(levels[0]).model_fields}


# -- gridded files ---------------------------------------------------------------------------

PRESSURE = np.array([1000.0, 850, 700, 500, 300])  # hPa


def truth(latitude, longitude, hours):
    """A made-up atmosphere linear in position and time, so linear interpolation is exact."""
    z = np.linspace(0, 12000, 2000)
    standard = air_column(Atmosphere(), 0.0, z)
    height = np.interp(-np.log(PRESSURE * 100), -np.log(standard.pressure), z)
    shift = 3.0 * (latitude - 40) - 2.0 * (longitude + 90) + 0.5 * hours
    return {
        "geopotential": G0 * (height + 2 * shift),
        "temperature": np.interp(height, z, standard.temperature) + 0.1 * shift,
        "u": PRESSURE / 100 + shift,
        "v": np.full(5, -5.0 + 0.5 * shift),
        "relative_humidity": np.full(5, 0.5 + 0.01 * shift),
    }


def write_grid(path, *, new_style=False, humidity=None, members=0, centre=-90.0):
    """An ERA5-like file: 39 to 41 N, a degree either side of ``centre``, 0 to 12 h on 15 June 2024."""
    import netCDF4

    latitude, longitude, hours = np.array([41.0, 40.0, 39.0]), centre + np.array([-1.0, 0.0, 1.0]), np.array([0.0, 6.0, 12.0])
    names = ("valid_time", "pressure_level") if new_style else ("time", "level")
    with netCDF4.Dataset(path, "w") as d:
        for name, n in ((names[0], 3), (names[1], 5), ("latitude", 3), ("longitude", 3), *([("number", members)] if members else [])):
            d.createDimension(name, n)
        dims = (*(["number"] if members else []), names[0], names[1], "latitude", "longitude")

        def add(name, dimensions, units, values, standard_name=""):
            v = d.createVariable(name, "f8", dimensions)
            v.units, v[:] = units, values
            if standard_name:
                v.standard_name = standard_name

        if new_style:
            seconds = (datetime(2024, 6, 15) - datetime(1970, 1, 1)).total_seconds()
            add(names[0], names[:1], "seconds since 1970-01-01", seconds + 3600 * hours)
        else:
            days = (datetime(2024, 6, 15) - datetime(1900, 1, 1)).days
            add(names[0], names[:1], "hours since 1900-01-01 00:00:00.0", 24 * days + hours)
        add(names[1], names[1:], "hPa" if new_style else "millibars", PRESSURE)
        add("latitude", ("latitude",), "degrees_north", latitude)
        add("longitude", ("longitude",), "degrees_east", longitude % 360 if new_style else longitude)
        grid = [[[truth(la, lo, h) for lo in longitude] for la in latitude] for h in hours]
        field = lambda name: np.moveaxis([[[cell[name] for cell in row] for row in step] for step in grid], -1, 1)  # noqa: E731
        add("z", dims, "m**2 s**-2", field("geopotential"), "geopotential")
        add("t", dims, "K", field("temperature"), "" if new_style else "air_temperature")
        add("u", dims, "m s**-1", field("u"), "eastward_wind")
        add("v", dims, "m s**-1", field("v"), "northward_wind")
        if humidity == "relative":
            add("r", dims, "%", 100 * field("relative_humidity"), "relative_humidity")
        if humidity == "specific":
            vapour = field("relative_humidity") * saturation_vapour_pressure(field("temperature"))
            pressure = PRESSURE[None, :, None, None] * 100
            add("q", dims, "kg kg**-1", 0.622 * vapour / (pressure - 0.378 * vapour))
    return path


@pytest.mark.parametrize("new_style, humidity", [(False, None), (False, "relative"), (True, "specific")])
def test_netcdf_interpolates_in_place_and_time(tmp_path, new_style, humidity):
    pytest.importorskip("netCDF4")
    path = write_grid(tmp_path / "grid.nc", new_style=new_style, humidity=humidity)
    weather = from_netcdf(path, 39.3, -90.4, "2024-06-15T04:00-05:00")  # 09:00 UTC, between 6 and 12 h
    expected, got = truth(39.3, -90.4, 9.0), columns(weather)
    np.testing.assert_allclose(got["pressure"], PRESSURE * 100)
    np.testing.assert_allclose(got["temperature"], expected["temperature"], atol=1e-3)
    np.testing.assert_allclose(got["wind_east"], expected["u"], atol=1e-3)
    np.testing.assert_allclose(got["wind_north"], expected["v"], atol=1e-3)
    np.testing.assert_allclose(got["altitude"], height_from_geopotential(expected["geopotential"], 39.3), atol=0.02)
    np.testing.assert_allclose(got["relative_humidity"], expected["relative_humidity"] if humidity else 0.0, atol=2e-3)
    assert weather.time == datetime(2024, 6, 15, 9, tzinfo=UTC)
    assert "39.300 N 90.400 W, 2024-06-15 09:00 UTC" in weather.atmosphere.source
    assert any("humidity" in note for note in weather.notes) == (humidity is None)


@pytest.mark.parametrize("place, time, message", [
    ((45.0, -90.0), "2024-06-15T06:00Z", "latitude 45"),
    ((40.0, 100.0), "2024-06-15T06:00Z", "longitude 100"),
    ((40.0, -90.0), "2024-06-16T06:00Z", "2024-06-15 00:00 UTC to 2024-06-15 12:00 UTC"),
    ((40.0, -90.0), "2024-06-15T06:00", "UTC offset"),
    ((40.0, -90.0), "noon", "cannot read time"),
    ((40.0, -90.0), None, "which time"),
])
def test_netcdf_refuses_what_it_cannot_answer(tmp_path, place, time, message):
    pytest.importorskip("netCDF4")
    with pytest.raises(ValueError, match=message):
        from_netcdf(write_grid(tmp_path / "grid.nc"), *place, time)


def test_netcdf_across_the_greenwich_seam(tmp_path):
    """Files that count longitude from 0 to 360 put a site at 0.4 W between the last and first columns."""
    pytest.importorskip("netCDF4")
    path = write_grid(tmp_path / "grid.nc", new_style=True, centre=0.0)
    got = columns(from_netcdf(path, 40.0, -0.4, "2024-06-15T06:00Z"))
    np.testing.assert_allclose(got["temperature"], truth(40.0, -0.4, 6.0)["temperature"], atol=1e-3)


def test_netcdf_refuses_an_ensemble(tmp_path):
    pytest.importorskip("netCDF4")
    with pytest.raises(ValueError, match="'number'"):
        from_netcdf(write_grid(tmp_path / "grid.nc", members=2), 40.0, -90.0, "2024-06-15T06:00Z")


@pytest.mark.parametrize("name, latitude, longitude, elevation, time", [
    ("ndrt_2020_weather_data_ERA5.nc", 41.775447, -86.572467, 206.0, datetime(2020, 2, 23, 16, tzinfo=UTC)),
    ("bella_lui_weather_data_ERA5.nc", 47.213476, 9.003336, 407.0, datetime(2020, 2, 22, 13, tzinfo=UTC)),
])
def test_era5_against_rocketpy(name, latitude, longitude, elevation, time):
    """Same file, place and hour. RocketPy takes 9.80665 for gravity when it converts heights,
    which moves its levels by up to 1.5 m here, hence the tolerances."""
    pytest.importorskip("netCDF4")
    rocketpy = pytest.importorskip("rocketpy")
    if not (ROCKETPY_WEATHER / name).exists():
        pytest.skip("RocketPy's weather files are not on this machine")
    path = str(ROCKETPY_WEATHER / name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = rocketpy.Environment(date=time, latitude=latitude, longitude=longitude, elevation=elevation)
        other.set_atmospheric_model(type="Reanalysis", file=path, dictionary="ECMWF")
    z = np.sort(np.asarray(other.height, float))  # at its levels, where its linear pressure is exact
    spec = EnvironmentSpec(
        site=Site(latitude_deg=latitude, longitude_deg=longitude, elevation=elevation),
        atmosphere=from_netcdf(path, latitude, longitude, time).atmosphere, wind=Wind(model="profile"),
    )
    ours = profile_table(build_environment(spec), z - elevation)
    theirs = lambda f: np.array([f(h) for h in z])  # noqa: E731
    np.testing.assert_allclose(ours["pressure"], theirs(other.pressure), rtol=3e-4)
    np.testing.assert_allclose(ours["temperature"], theirs(other.temperature), atol=0.02)
    np.testing.assert_allclose(ours["density"], theirs(other.density), rtol=3e-4)
    np.testing.assert_allclose(ours["wind_east"], theirs(other.wind_velocity_x), atol=0.02)
    np.testing.assert_allclose(ours["wind_north"], theirs(other.wind_velocity_y), atol=0.02)


# -- soundings -------------------------------------------------------------------------------

def test_csv_units_and_column_names():
    text = """# balloon, 15 June
Time (s), Altitude [ft], pressure_hPa, Temp (°C), RH (%), wind speed (kt), wind_from_deg
0,        0,             1013.25,      15.0,      50,     10,              270
60,       3280.84,       898.746,      8.501,     60,     ,
120,      6561.68,       795.014,      2.004,     -9999,  20,              180
"""
    got = columns(from_csv(text))
    knot = 1852 / 3600
    np.testing.assert_allclose(got["altitude"], [0, 1000, 2000], atol=0.01)
    np.testing.assert_allclose(got["pressure"], [101325, 89874.6, 79501.4])
    np.testing.assert_allclose(got["temperature"], [288.15, 281.651, 275.154])
    np.testing.assert_allclose(got["relative_humidity"], [0.5, 0.6, 0.6])
    np.testing.assert_allclose(got["wind_east"], [10 * knot, 5 * knot, 0], atol=1e-3)
    np.testing.assert_allclose(got["wind_north"], [0, 10 * knot, 20 * knot], atol=1e-3)


def test_csv_in_si_with_wind_components(tmp_path):
    path = tmp_path / "sounding.csv"
    path.write_text("altitude;pressure;temperature;dew_point;u;v\n0;101325;288.15;288.15;1;2\n1000;89874.6;281.651;275;3;4\n")
    weather = from_csv(path)
    got = columns(weather)
    np.testing.assert_allclose(got["wind_east"], [1, 3])
    assert got["relative_humidity"][0] == 1.0 and 0.5 < got["relative_humidity"][1] < 0.7
    assert weather.origin == str(path) and "sounding.csv" in weather.atmosphere.source


@pytest.mark.parametrize("text, message", [
    ("altitude,temperature\n0,288\n1000,282\n", "no column for pressure"),
    ("altitude_furlong,pressure,temperature\n0,101325,288\n1,89875,282\n", "unknown unit 'furlong'"),
    ("altitude,pressure,temperature\n0,1013.25,288\n1000,898.75,282\n", "pascals"),
    ("altitude,pressure,temperature\n0,101325,15\n1000,89875,8.5\n", "hydrostatic"),
    ("altitude,pressure,temperature\n0,101325,288\n", "two levels"),
])
def test_csv_mistakes_are_explained(text, message):
    with pytest.raises(ValueError, match=message):
        from_csv(text)


def test_long_soundings_are_thinned_without_losing_shape():
    z = np.arange(0.0, 15000.0, 5.0)
    air = air_column(Atmosphere(), 0.0, z)
    wind = 10 * np.sin(z / 2000)
    rows = [f"{a:.1f},{p:.3f},{t:.3f},{u:.3f},0" for a, p, t, u in zip(z, air.pressure, air.temperature, wind)]
    weather = from_csv("\n".join(["altitude,pressure,temperature,u,v", *rows]))
    got = columns(weather)
    assert len(got["altitude"]) < 100 and "thinned from 3000" in " ".join(weather.notes)
    np.testing.assert_allclose(np.interp(z, got["altitude"], got["wind_east"]), wind, atol=0.31)
    np.testing.assert_allclose(air_column(weather.atmosphere, 0.0, z).pressure, air.pressure, rtol=1e-4)


# Layout of weather.uwyo.edu "Text: List" pages. The 1000 and 925 hPa rows are from station
# 94998 (Macquarie Island), 26 March 2017 00Z; the rest continue them hydrostatically.
WYOMING = """<HTML><BODY><H2>94998 YMMQ Macquarie Island Observations at 00Z 26 Mar 2017</H2>
<PRE>
-----------------------------------------------------------------------------
   PRES   HGHT   TEMP   DWPT   RELH   MIXR   DRCT   SKNT   THTA   THTE   THTV
    hPa     m      C      C      %    g/kg    deg   knot     K      K      K 
-----------------------------------------------------------------------------
 1010.0    -41                                                               
 1004.0      8    6.6    2.8     77   4.69    265     21  279.4  292.7  280.2
 1000.0     40    6.4    2.6     77   4.64    265     21  279.6  292.7  280.3
  925.0    674    3.6  -18.4     18   0.97    255     21  283.0  286.1  283.2
  850.0   1353   -1.0   -4.0     80   3.36                285.1  295.2  285.7
  700.0   2877   -9.0  -15.0     62   1.72    245     41  292.5  298.1  292.8
</PRE><H3>Station information and sounding indices</H3><PRE>
                         Station identifier: YMMQ
                             Station number: 94998
                           Observation time: 170326/0000
                           Station latitude: -54.50
                          Station longitude: 158.95
                          Station elevation: 8.0
</PRE></BODY></HTML>
"""


def test_wyoming_text_list():
    weather = from_wyoming(WYOMING)
    got = columns(weather)
    np.testing.assert_allclose(got["pressure"], [100400, 100000, 92500, 85000, 70000])  # underground level dropped
    np.testing.assert_allclose(got["temperature"], [279.75, 279.55, 276.75, 272.15, 264.15])
    np.testing.assert_allclose(got["relative_humidity"], [0.77, 0.77, 0.18, 0.80, 0.62])
    # At 54.5 S gravity exceeds the 9.80665 behind geopotential metres, so true heights are smaller.
    assert -4.0 < got["altitude"][-1] - 2877 < 0.0
    # Wind from the south west quadrant blows east and north; the missing one is filled in between.
    speed = np.hypot(got["wind_east"], got["wind_north"]) * 3600 / 1852
    np.testing.assert_allclose(speed[[0, 1, 2, 4]], [21, 21, 21, 41], atol=0.01)
    assert (got["wind_east"] > 0).all() and 21 < speed[3] < 41
    assert weather.time == datetime(2017, 3, 26, tzinfo=UTC)
    assert (weather.latitude_deg, weather.longitude_deg, weather.elevation) == (-54.5, 158.95, 8.0)
    build_environment(EnvironmentSpec(site=Site(elevation=8.0), atmosphere=weather.atmosphere, wind=Wind(model="profile")))


def test_wyoming_current_pages(tmp_path):
    """Since 2025 the wind column is SPED in m/s and the station block is gone."""
    table = WYOMING.split("</PRE><H3>")[0].replace("SKNT", "SPED").replace("knot", " m/s") + "</PRE>"
    path = tmp_path / "sounding.html"
    path.write_text(table)
    weather = from_wyoming(path)
    got = columns(weather)
    assert math.hypot(got["wind_east"][0], got["wind_north"][0]) == pytest.approx(21.0, abs=1e-3)
    assert weather.elevation is None and any("latitude" in note for note in weather.notes)


def test_wyoming_page_without_a_table():
    with pytest.raises(ValueError, match="Text: List"):
        from_wyoming("<html>\nCan't get 72357 Observations at 00Z.\n</html>")


# -- Open-Meteo ------------------------------------------------------------------------------

LEVELS_HPA = (1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30)


def open_meteo_reply(day, *, offset=0, elevation=612.0):
    """Body in the documented format (open-meteo.com/en/docs, timeformat=unixtime): standard air,
    hourly for three days, wind veering from 350 to 10 degrees between 09:00 and 10:00 UTC."""
    start = datetime(day.year, day.month, day.day, tzinfo=UTC) - timedelta(days=1)
    stamps = [int((start + timedelta(hours=h)).timestamp()) for h in range(72)]
    direction = [350.0 if s <= int((start + timedelta(hours=33)).timestamp()) else 10.0 for s in stamps]
    z = np.linspace(0, 40000, 8000)
    air = air_column(Atmosphere(), 0.0, z)
    hourly = {"time": stamps}
    for p in LEVELS_HPA:
        height = float(np.interp(-math.log(p * 100), -np.log(air.pressure), z))
        known = p != 30  # models that stop lower return nulls
        geopotential_height = 6356766.0 * height / (6356766.0 + height)
        hourly[f"temperature_{p}hPa"] = [float(np.interp(height, z, air.temperature)) - 273.15 if known else None] * 72
        hourly[f"relative_humidity_{p}hPa"] = [40 if known else None] * 72
        hourly[f"geopotential_height_{p}hPa"] = [geopotential_height if known else None] * 72
        hourly[f"wind_speed_{p}hPa"] = [12.0 if known else None] * 72
        hourly[f"wind_direction_{p}hPa"] = direction if known else [None] * 72
    ground = air_column(Atmosphere(), 0.0, elevation)
    hourly |= {
        "temperature_2m": [float(ground.temperature[0]) - 273.15] * 72, "relative_humidity_2m": [55] * 72,
        "surface_pressure": [float(ground.pressure[0]) / 100] * 72, "wind_speed_10m": [3.0] * 72, "wind_direction_10m": [270.0] * 72,
    }
    return {
        "latitude": 35.35, "longitude": -117.8, "generationtime_ms": 0.4, "utc_offset_seconds": offset, "timezone": "America/Los_Angeles",
        "timezone_abbreviation": "PDT", "elevation": elevation, "hourly_units": {"time": "unixtime"}, "hourly": hourly,
    }


def tomorrow(hour, minute=0):
    day = datetime.now(UTC) + timedelta(days=1)
    return day.replace(hour=hour, minute=minute, second=0, microsecond=0)


def test_open_meteo_forecast():
    asked = []
    when = tomorrow(9, 30)

    def fetch(url):
        asked.append(url)
        return json.dumps(open_meteo_reply(when)).encode()

    weather = from_open_meteo(35.3472, -117.8083, when, fetch=fetch)
    got = columns(weather)
    # Surface level 10 m up, underground pressure levels gone, empty 30 hPa level gone.
    assert got["altitude"][0] == pytest.approx(622.0) and got["altitude"][1] > 632 and got["pressure"][-1] == 5000
    assert got["pressure"][0] == pytest.approx(air_column(Atmosphere(), 0.0, 622.0).pressure[0], rel=1e-4)
    np.testing.assert_allclose([got["wind_east"][0], got["wind_north"][0]], [3.0, 0.0], atol=1e-3)
    # Halfway between 350 and 10 degrees the wind is from the north, not from the south.
    np.testing.assert_allclose(got["wind_north"][1:], -12 * math.cos(math.radians(10)), atol=1e-3)
    np.testing.assert_allclose(got["wind_east"][1:], 0.0, atol=1e-3)
    assert weather.elevation == 612.0 and weather.time == when

    address, query = urlsplit(asked[0]), parse_qs(urlsplit(asked[0]).query)
    assert address.netloc == "api.open-meteo.com" and address.path == "/v1/forecast"
    assert query["latitude"] == ["35.34720"] and query["wind_speed_unit"] == ["ms"] and query["timeformat"] == ["unixtime"]
    assert {"geopotential_height_850hPa", "wind_direction_10m", "surface_pressure"} <= set(query["hourly"][0].split(","))


def test_open_meteo_local_time_and_archive():
    """Without an offset, 02:30 means local time at the site: 09:30 UTC in California in June."""
    asked = []

    def fetch(url):
        asked.append(url)
        return json.dumps(open_meteo_reply(datetime(2024, 6, 15), offset=-7 * 3600)).encode()

    assert from_open_meteo(35.35, -117.8, "2024-06-15T02:30", fetch=fetch).time == datetime(2024, 6, 15, 9, 30, tzinfo=UTC)
    assert urlsplit(asked[0]).netloc == "historical-forecast-api.open-meteo.com"
    assert parse_qs(urlsplit(asked[0]).query)["start_date"] == ["2024-06-14"]


def raising(error):
    def fetch(url):
        raise error
    return fetch


REFUSAL = urllib.error.HTTPError("u", 400, "Bad Request", {}, io.BytesIO(b'{"error": true, "reason": "Out of allowed range"}'))


@pytest.mark.parametrize("fetch, error, message", [
    (raising(urllib.error.URLError("Name or service not known")), ConnectionError, "could not reach api.open-meteo.com .*network"),
    (raising(TimeoutError("timed out")), ConnectionError, "timed out"),
    (raising(REFUSAL), ValueError, "Out of allowed range"),
    (lambda url: b"<html>gateway</html>", ConnectionError, "did not answer with weather data"),
    (lambda url: b'{"hourly": {"time": []}}', ValueError, "no data for"),
])
def test_open_meteo_failures_are_explained(fetch, error, message):
    with pytest.raises(error, match=message):
        from_open_meteo(35.0, -117.0, tomorrow(12), fetch=fetch)
