"""Rebuilds the .csv files next to this one from a checkout of RocketPy.

    python extract.py /path/to/rocketpy

It documents what was done to the published data: which file and columns, units, the clock, which
part was kept. The .yaml files are written by hand; this script reads the site and the time from
them. README.md has the background.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import yaml
from scipy.optimize import least_squares

from ember_sim.core.constants import R_AIR
from ember_sim.environment import weather
from ember_sim.environment.gravity import normal_gravity

HERE = Path(__file__).resolve().parent
FOOT = 0.3048               # m
EARTH_RADIUS = 6.371e6      # m
TOP = 12000.0               # m above sea level, weather is kept up to here
FINE, COARSE = 20.0, 1.0    # Hz, sampling of records up to shortly after apogee and during the descent
LINGER = 5.0                # s after apogee until which a record is kept in full

Table = dict[str, np.ndarray]


# --- reading ------------------------------------------------------------------------------


def read(path: Path, **columns: int) -> Table:
    """Numeric columns of a CSV file by position, sorted by the first one. Rows with a gap in it are dropped."""
    def number(cell: str) -> float:
        try:
            return float(cell)
        except ValueError:
            return np.nan

    with path.open(encoding="utf-8-sig") as f:
        rows = [[number(row[i]) if i < len(row) else np.nan for i in columns.values()] for row in csv.reader(f)]
    table = np.array(rows)
    table = table[np.isfinite(table[:, 0])]
    _, first = np.unique(table[:, 0], return_index=True)
    return dict(zip(columns, table[first].T))


def write(case: str, name: str, about: str, columns: dict[str, tuple[np.ndarray, int]]) -> None:
    """``columns``: heading to values and decimals; NaN is left blank."""
    text = [f"# {line}" for line in about.splitlines()] + [",".join(columns)]
    for row in zip(*(values for values, _ in columns.values())):
        text.append(",".join("" if np.isnan(v) else f"{v:.{digits}f}" for v, (_, digits) in zip(row, columns.values())))
    (HERE / case / name).write_text("\n".join(text) + "\n", encoding="utf-8")


# --- weather ------------------------------------------------------------------------------

#: ERA5 pressure levels as published by RocketPy in data/weather.
REANALYSIS = {
    "andromeda": "euroc_2022_all_windows.nc", "astra": "euroc_2022_all_windows.nc", "erebus": "euroc_2022_all_windows.nc",
    "camoes": "euroc_2023_all_windows.nc", "cavour": "euroc_2023_all_windows.nc", "genesis": "euroc_2023_all_windows.nc",
    "halcyon": "euroc_2023_all_windows.nc", "lince": "euroc_2023_all_windows.nc", "hedy": "hedy_euroc_2025_weather_data.nc",
    "bella_lui": "bella_lui_weather_data_ERA5.nc", "ndrt": "ndrt_2020_weather_data_ERA5_new.nc",
    "juno3": "spaceport_america_pressure_levels_2023_hourly.nc",
}


def reanalysis(case: str, file: Path) -> None:
    environment = yaml.safe_load((HERE / case / "flight.yaml").read_text(encoding="utf-8"))["environment"]
    site, time = environment["site"], environment["datetime"]
    found = weather.from_netcdf(file, site["latitude_deg"], site["longitude_deg"], time)
    levels = [level for level in found.atmosphere.profile if level.altitude < TOP]
    write_weather(case, f"ERA5, {found.atmosphere.source}", *np.array([(v.altitude, v.pressure, v.temperature, v.wind_east, v.wind_north) for v in levels]).T)


def write_weather(case: str, about: str, altitude, pressure, temperature, east, north) -> None:
    write(case, "weather.csv", about, {
        "altitude (m)": (altitude, 1), "pressure (Pa)": (pressure, 0), "temperature (K)": (temperature, 2),
        "wind_east (m/s)": (east, 2), "wind_north (m/s)": (north, 2),
    })


def weather_from_descent(case: str, files: list[Path]) -> None:
    """The air a rocket fell through under its parachutes, from its barometer and satellite receiver.

    Height against pressure gives the temperature: a constant lapse rate is fitted through the
    hydrostatic equation, with the delay of the receiver as another unknown. The drift is the wind.
    Both flight computers are used and averaged.
    """
    site = yaml.safe_load((HERE / case / "flight.yaml").read_text(encoding="utf-8"))["environment"]["site"]
    gravity = float(normal_gravity(site["latitude_deg"], site["elevation"] + 2000.0))
    height = np.arange(0.0, 4001.0, 250.0)
    fits, winds = [], []
    for file in files:
        d = altus_metrum(file)
        pad = float(np.median(d["pressure"][d["time"] < -0.05]))
        fresh = np.append(True, np.any(np.diff([d[k] for k in ("gps", "north", "east")]) != 0, axis=0))
        falling = fresh & (d["time"] > 36.0) & (d["time"] < 228.0)      # from below apogee to the ground
        t, p, z, north, east = (d[k][falling] for k in ("time", "pressure", "gps", "north", "east"))
        speed = np.gradient(z, t)

        def miss(q: np.ndarray) -> np.ndarray:
            ground, lapse, delay, offset = q
            return ground / lapse * (1.0 - (p / pad) ** (R_AIR * lapse / gravity)) + offset - delay * speed - z

        fits.append([pad, *least_squares(miss, [300.0, 0.0065, 0.5, 0.0], x_scale=[1.0, 1e-4, 0.1, 1.0]).x[:2]])
        winds.append([[np.polyfit(t[near], q[near], 1)[0] for q in (east, north)] for h in height for near in [np.abs(z - h) < 250.0]])
    pad, ground, lapse = np.mean(fits, axis=0)
    temperature = ground - lapse * height
    wind = np.mean(winds, axis=0)
    write_weather(case, f"Measured by the rocket on its way down: {', '.join(f.name for f in files)}", site["elevation"] + height,
                  pad * (temperature / ground) ** (gravity / (R_AIR * lapse)), temperature, wind[:, 0], wind[:, 1])


# --- drag ---------------------------------------------------------------------------------

#: Files with Mach number and drag coefficient, power off and, where it differs, power on; then the
#: range of Mach numbers that means something. Curves plotted from an OpenRocket flight start with
#: the rocket at rest on the pad.
DRAG = {
    "andromeda": (["andromeda/drag_coefficient.csv"], (0.05, 2.0)), "astra": (["astra/drag_coefficient.csv"], (0.05, 2.0)),
    "camoes": (["camoes/drag_coefficient_power_off.csv"], (0.0, 2.0)), "defiance": (["defiance/DragCurve.csv"], (0.05, 2.0)),
    "cavour": (["polito/drag_coefficient_power_off.csv", "polito/drag_coefficient_power_on.csv"], (0.05, 2.0)),
    "erebus": (["erebus11/drag_curve.csv"], (0.05, 2.0)), "genesis": (["genesis/drag_coefficient_power_off.csv"], (0.0, 2.0)),
    "halcyon": (["astg/DragCoeffOR_off.csv"], (0.0, 2.0)), "lince": (["lince/drag_coefficient_power_off.csv"], (0.0, 2.0)),
    "hedy": (["hedy/hedy_power_off_drag.csv", "hedy/hedy_power_on_drag.csv"], (0.05, 2.0)),
    "juno3": (["juno3/drag_curve.csv"], (0.05, 1.0)),       # beyond Mach 1 the file has 0.002
    "valetudo": (["valetudo/Cd_PowerOff_RASAero.csv", "valetudo/Cd_PowerOn_RASAero.csv"], (0.02, 2.0)),
}
JUNO_CD = 0.38      # at Mach 0.6: the notebook scales the whole curve to this value from the team's CFD


def drag(case: str, files: list[Path], span: tuple[float, float]) -> None:
    """Average the samples in bins of 0.02 in Mach number; digitised plots have up to 1270 of them in any order."""
    rows = []
    for power_on, file in enumerate(files):
        d = read(file, mach=0, cd=1)
        inside = (d["mach"] >= span[0]) & (d["mach"] <= span[1])
        mach, cd = d["mach"][inside], d["cd"][inside]
        if case == "juno3":
            cd = cd * JUNO_CD / np.interp(0.6, mach, cd)
        bins = np.floor(mach / 0.02 + 1e-6)
        rows += [(mach[bins == b].mean(), cd[bins == b].mean(), power_on) for b in np.unique(bins)]
    mach, cd, power_on = np.array(rows).T
    write(case, "drag.csv", "Zero-lift drag coefficient on the body cross-section, as the team used it\n" + ", ".join(f"data/rockets/{f.parent.name}/{f.name}" for f in files),
          {"mach": (mach, 3), "cd": (cd, 4), "power_on": (power_on, 0)})


# --- flight records -----------------------------------------------------------------------


def altus_metrum(file: Path) -> Table:
    """TeleMetrum or TeleMega log. Some columns share a name, so the last 'altitude' is that of the satellite receiver."""
    with file.open(encoding="utf-8") as f:
        head = [h.strip().lstrip("#") for h in next(csv.reader(f))]
    at = {h: head.index(h) for h in ("time", "pressure", "height", "speed", "acceleration", "latitude", "longitude")}
    d = read(file, **at, gps=len(head) - 1 - head[::-1].index("altitude"))
    d = {k: v[np.isfinite(d["gps"])] for k, v in d.items()}
    d["north"] = np.radians(d["latitude"] - d["latitude"][0]) * EARTH_RADIUS
    d["east"] = np.radians(d["longitude"] - d["longitude"][0]) * EARTH_RADIUS * np.cos(np.radians(d["latitude"][0]))
    d["gps"] = d["gps"] - d["gps"][0]
    return d


def telemetrum(file: Path) -> Table:
    """Its accelerometer looks along the rocket, which means something vertical only until apogee."""
    d = altus_metrum(file)
    rising = d["time"] < d["time"][np.argmax(d["gps"])]
    return {"time": d["time"], "altitude": d["height"], "speed": d["speed"], "acceleration": np.where(rising, d["acceleration"], np.nan)}


def cats(file: Path) -> Table:
    """Filtered data of a CATS Vega. From apogee on it writes zero for the acceleration."""
    d = read(file, time=0, altitude=1, acceleration=2)
    return {**d, "acceleration": np.where(d["acceleration"] != 0.0, d["acceleration"], np.nan)}


def hedy(file: Path) -> Table:
    speed = read(file.with_name("flightInfo.csv"), time=0, speed=2)
    d = cats(file)
    return {**d, "speed": np.interp(d["time"], speed["time"], speed["speed"])}


def raven(file: Path) -> Table:
    """The two halves of the table have clocks of their own: acceleration to 4.5 s in g, altitude in feet."""
    axial, d = read(file, time=0, g=1), read(file, time=3, altitude=4)
    rest = np.median(axial["g"][axial["time"] < 0.1])
    acceleration = np.interp(d["time"], axial["time"], (axial["g"] - rest) * 9.80665, right=np.nan)
    return {"time": d["time"], "altitude": d["altitude"] * FOOT, "acceleration": acceleration}


@dataclass(frozen=True)
class Record:
    file: str
    reader: Callable[[Path], Table]
    liftoff: float          # s on the clock of the file
    how: str                # the liftoff time was found
    end: float = np.inf     # s on the clock of the file


ACCELEROMETER = "from the accelerometer"
EXTRAPOLATED = "extrapolated from the square root of altitude"
RECORDS = {
    "andromeda": Record("andromeda/flight_data.csv", lambda f: read(f, time=0, altitude=3), -0.19, EXTRAPOLATED, end=318.0),
    "astra": Record("astra/flight_data.csv", lambda f: read(f, time=0, altitude=1), -0.9, EXTRAPOLATED + " and good to half a second"),
    "bella_lui": Record("EPFL_Bella_Lui/bella_lui_flight_data_filtered.csv", lambda f: read(f, time=2, altitude=3, speed=4), -0.05, EXTRAPOLATED, end=35.0),
    "camoes": Record("camoes/flight_data.csv", cats, -0.10, ACCELEROMETER),
    "cavour": Record("polito/altimeter_cavour.csv", lambda f: read(f, time=0, altitude=1, speed=2), -0.08, EXTRAPOLATED),
    "genesis": Record("genesis/flight_data_faraday.csv", cats, -0.06, ACCELEROMETER),
    "halcyon": Record("astg/altimeter_halcyon.csv", cats, -0.17, ACCELEROMETER),
    "hedy": Record("hedy/cats_tust/filteredDataInfo.csv", hedy, -0.05, ACCELEROMETER),
    "juno3": Record("juno3/cots_altimeter.csv", lambda f: read(f, time=0, altitude=1), -0.5, "by comparison with the satellite receiver", end=30.0),
    "lince": Record("lince/main_data.csv", cats, -0.08, ACCELEROMETER),
    "ndrt": Record("NDRT_2020/ndrt_2020_flight_data.csv", raven, 0.13, ACCELEROMETER),
    "prometheus": Record("prometheus/2022-06-24-serial-5115-flight-0001-TeleMetrum.csv", telemetrum, -0.03, ACCELEROMETER),
    "valkyrie": Record("valkyrie/flightInfo_merged.csv", lambda f: read(f, time=0, altitude=1), -0.08, EXTRAPOLATED),
}
UNITS = {"altitude": ("altitude (m)", 1), "speed": ("vertical speed (m/s)", 1), "acceleration": ("vertical acceleration (m/s^2)", 2)}


def record(case: str, r: Record, file: Path) -> None:
    d = r.reader(file)
    t = d["time"] - r.liftoff
    apogee = t[np.nanargmax(np.where(t < 60.0, d["altitude"], np.nan))]
    # One sample per bin: the first one, without averaging.
    bins = np.where(t < apogee + LINGER, np.floor(t * FINE), 1e6 + np.floor(t * COARSE))
    kept = np.sort(np.unique(bins, return_index=True)[1])
    kept = kept[(t[kept] >= -0.2) & (t[kept] <= r.end - r.liftoff)]
    about = f"data/rockets/{r.file}, thinned to {FINE:g} Hz, and {COARSE:g} Hz during the descent\ntime 0 is liftoff, at {r.liftoff:g} s on the clock of that file, {r.how}"
    write(case, "record.csv", about, {"time (s)": (t[kept], 2), **{UNITS[k][0]: (d[k][kept], UNITS[k][1]) for k in UNITS if k in d}})


def main(checkout: Path) -> None:
    data = checkout / "data"
    if not (data / "rockets").is_dir():
        raise SystemExit(f"{checkout} is not a checkout of RocketPy: it has no data/rockets")
    for case, name in REANALYSIS.items():
        reanalysis(case, data / "weather" / name)
    weather_from_descent("prometheus", sorted((data / "rockets" / "prometheus").glob("*.csv")))
    for case, (files, span) in DRAG.items():
        drag(case, [data / "rockets" / f for f in files], span)
    for case, r in RECORDS.items():
        record(case, r, data / "rockets" / r.file)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
