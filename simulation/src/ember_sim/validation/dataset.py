"""Recorded flights of real rockets, ready to be simulated.

    for case in load_dataset():
        own = compile_vehicle(case.vehicle, case.environment, case.launch)
        with_team_drag = compile_vehicle(case.vehicle, case.environment, case.launch, database=case.drag)
        ...  # compare with case.apogee and case.record

``data/README.md`` says where every number comes from and how far to trust it.

Heights here are true heights above the pad, which is not what the instruments showed. A rocket
altimeter converts pressure with the standard atmosphere whatever the weather, and in warm air a
given pressure is found higher up. The altimeters of this dataset therefore read 3 to 4.5 percent
low in Portugal in October and 6 to 8 percent low in New Mexico in June. :func:`true_height`
corrects for it with the temperature profile of the launch; :func:`altimeter_reading` is the
inverse.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np

from ..aero.database import AeroDatabase, AeroPoint
from ..core.constants import G0, P_SL, R_AIR, T_SL
from ..environment import weather
from ..environment.atmosphere import air_column
from ..spec.base import METRES, F, Spec
from ..spec.environment import EnvironmentSpec, LaunchSpec
from ..spec.vehicle import VehicleSpec

DATA = Path(__file__).parent / "data"

_LAPSE = 0.0065                         # K/m, standard troposphere
_EXPONENT = R_AIR * _LAPSE / G0


# --- the files ----------------------------------------------------------------------------


class Measured(Spec):
    """Headline numbers. Heights count from the pad, times from liftoff."""

    altimeter: Literal["barometric", "unknown"] = F(..., "What the readings come from")
    apogee_reading: float = F(..., "Highest altimeter reading before a parachute disturbed it", unit="m", display=METRES)
    apogee_time: Optional[float] = F(None, "Time of apogee", unit="s")
    official_apogee: Optional[float] = F(None, "Reading on the flight card or published by the team", unit="m", display=METRES)
    gnss_apogee: Optional[float] = F(None, "Apogee by satellite navigation, a true height", unit="m", display=METRES)
    drift: Optional[tuple[float, float]] = F(None, "Position at apogee east and north of the pad, by satellite navigation", unit="m", display=METRES)


class Notebook(Spec):
    """What RocketPy's notebook about this flight computes, to check our copy of its inputs."""

    apogee: float = F(..., "Apogee in the stored output", unit="m", display=METRES)
    apogee_time: float = F(..., "Time of apogee in the stored output", unit="s")
    rerun: Optional[float] = F(None, "Apogee when the notebook is run with RocketPy 1.14.0", unit="m", display=METRES)


class BrakeSchedule(Spec):
    """How far the airbrakes were open, 0 to 1, linear between the samples."""

    time: list[float] = F(..., "Time since liftoff", unit="s")
    deployment: list[float] = F(..., "Fraction of full deployment")


class FlightFile(Spec):
    """``flight.yaml``: everything about a flight that is neither vehicle nor table."""

    name: str
    team: str
    event: str
    source: str = F(..., "Notebook in RocketPy's repository")
    environment: EnvironmentSpec = F(..., "Site and time; weather.csv supplies the air")
    launch: LaunchSpec = F(..., "Rail. Its length is the distance to where the upper rail button leaves")
    measured: Measured
    airbrakes: Optional[BrakeSchedule] = None
    notebook: Notebook
    tuned: list[str] = F(doc="Inputs that were measured in or adjusted after the flight, so that a simulation is not a prediction", default_factory=list)
    published: dict[str, Any] = F(doc="Values of the notebook that we think are wrong, by path, for example launch.elevation_deg", default_factory=dict)
    notes: list[str] = F(doc="What to know before drawing conclusions", default_factory=list)


# --- a flight -----------------------------------------------------------------------------


@dataclass(frozen=True)
class FlightRecord:
    """What the flight computer logged. Gaps are NaN."""

    time: np.ndarray                    # (N,) s since liftoff
    altitude: np.ndarray                # (N,) m, true height above the pad, except that altimeters read low while the rocket is fast, see data/README.md
    reading: np.ndarray                 # (N,) m, as logged
    vertical_speed: np.ndarray | None   # (N,) m/s, estimated on board
    acceleration: np.ndarray | None     # (N,) m/s^2, vertical, 0 on the pad and -9.8 in free fall; until apogee


@dataclass(frozen=True)
class FlightCase:
    """A recorded flight.

    ``drag`` replaces Ember's prediction at zero incidence. Two things remain of the latter: how
    drag changes with height through the Reynolds number, and what the exhaust saves in base drag.
    Without the second, ``PhysicsOptions(power_on_base_drag=False)``, the motor-off curve of the
    team holds for the whole flight. Its motor-on curve, which only four teams have, is used by
    ``rocketpy_oracle``.
    """

    key: str                            # folder name
    about: FlightFile
    vehicle: VehicleSpec
    environment: EnvironmentSpec        # with the weather of the launch
    launch: LaunchSpec
    drag: AeroDatabase                  # zero-lift drag that the team used
    record: FlightRecord | None

    @property
    def name(self) -> str:
        return self.about.name

    @property
    def measured(self) -> Measured:
        return self.about.measured

    @property
    def apogee(self) -> float:
        """Best estimate of the true apogee above the pad, m: by satellite navigation, or from the altimeter."""
        m = self.measured
        if m.gnss_apogee is not None:
            return m.gnss_apogee
        return float(true_height(self.environment, m.apogee_reading)) if m.altimeter == "barometric" else m.apogee_reading

    def as_published(self) -> "FlightCase":
        """The case with the values of the notebook also where we think they are wrong.

        Only for checking the transcription. Weather from the wrong day is not brought back.
        """
        specs: dict[str, Any] = {k: getattr(self, k).model_dump(by_alias=True) for k in ("vehicle", "environment", "launch")}
        for path, value in self.about.published.items():
            *way, last = path.split(".")
            node: Any = specs
            for step in way:
                node = node[int(step)] if isinstance(node, list) else node[step]
            node[last] = value
        return replace(self, vehicle=VehicleSpec.model_validate(specs["vehicle"]), environment=EnvironmentSpec.model_validate(specs["environment"]),
                       launch=LaunchSpec.model_validate(specs["launch"]))


def load_dataset() -> list[FlightCase]:
    """All flights, in alphabetical order."""
    return [load_case(path.parent.name) for path in sorted(DATA.glob("*/flight.yaml"))]


def load_case(key: str) -> FlightCase:
    """One flight by the name of its folder in ``data``, for example ``"andromeda"``."""
    folder = DATA / key
    if not (folder / "flight.yaml").is_file():
        raise KeyError(f"no flight {key!r}; there are {', '.join(sorted(p.parent.name for p in DATA.glob('*/flight.yaml')))}")
    about, vehicle = FlightFile.from_yaml(folder / "flight.yaml"), VehicleSpec.from_yaml(folder / "vehicle.yaml")
    environment = about.environment
    if (folder / "weather.csv").exists():
        profile = weather.from_csv(folder / "weather.csv").atmosphere.model_copy(update={"source": _first_comment(folder / "weather.csv")})
        environment = environment.model_copy(update={"atmosphere": profile, "wind": environment.wind.model_copy(update={"model": "profile"})})
    record = _record(folder / "record.csv", environment) if (folder / "record.csv").exists() else None
    return FlightCase(key, about, vehicle, environment, about.launch, _drag(folder / "drag.csv", vehicle, environment.site.elevation), record)


def _first_comment(path: Path) -> str:
    return path.read_text(encoding="utf-8").splitlines()[0].lstrip("# ")


def _table(path: Path) -> dict[str, np.ndarray]:
    """Columns by title, without the unit. Lines starting with ``#`` are comments."""
    title, *rows = [line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    values = np.genfromtxt(rows, delimiter=",", ndmin=2)
    return {name.split(" (")[0]: column for name, column in zip(title.split(","), values.T)}


def _drag(path: Path, vehicle: VehicleSpec, altitude: float) -> AeroDatabase:
    """Samples at zero incidence that say nothing about lift, moments or roll.

    They lie close together because Ember corrects its own curve by the difference at each sample,
    with straight lines in between. Beyond its ends the team's curve is held, as RocketPy does.
    """
    diameter = max(d for c in vehicle.stages[0].body for d in ((c.fore_diameter, c.aft_diameter) if c.type == "transition" else (c.diameter,)))
    t, unknown = _table(path), dict.fromkeys(("cn", "cm", "cl"), np.nan)
    mach = np.arange(0.02, 2.5, 0.01)
    points = []
    for powered in np.unique(t["power_on"]):
        given = t["power_on"] == powered
        cd = np.interp(mach, t["mach"][given], t["cd"][given])
        points += [AeroPoint(m, 0.0, c, **unknown, altitude=altitude, power_on=bool(powered), source="team") for m, c in zip(mach.tolist(), cd.tolist())]
    return AeroDatabase(np.pi / 4 * diameter**2, diameter, points, description=f"{vehicle.name}: drag coefficient used by the team")


def _record(path: Path, environment: EnvironmentSpec) -> FlightRecord:
    t = _table(path)
    return FlightRecord(t["time"], true_height(environment, t["altitude"]), t["altitude"], t.get("vertical speed"), t.get("vertical acceleration"))


# --- altimeters ---------------------------------------------------------------------------


def altimeter_reading(environment: EnvironmentSpec, height: float | np.ndarray) -> np.ndarray:
    """What a barometric altimeter zeroed on the pad shows at a true ``height`` above it, m."""
    return _standard_altitude(_pressure(environment, height)) - _standard_altitude(_pressure(environment, 0.0))


def true_height(environment: EnvironmentSpec, reading: float | np.ndarray) -> np.ndarray:
    """Height above the pad, m, at which a barometric altimeter zeroed there shows ``reading``."""
    reading = np.asarray(reading, float)
    altitude = _standard_altitude(_pressure(environment, 0.0)) + reading
    pressure = P_SL * (1.0 - altitude * _LAPSE / T_SL) ** (1.0 / _EXPONENT)
    height = np.arange(min(float(reading.min()), 0.0) - 200.0, 1.3 * max(float(reading.max()), 0.0) + 200.0, 10.0)
    return np.interp(-np.log(pressure), -np.log(_pressure(environment, height)), height)


def _pressure(environment: EnvironmentSpec, height: float | np.ndarray) -> np.ndarray:
    site = environment.site.elevation
    return air_column(environment.atmosphere, site, np.ravel(site + np.asarray(height, float))).pressure.reshape(np.shape(height))


def _standard_altitude(pressure: np.ndarray) -> np.ndarray:
    """Height above sea level with this pressure in the standard troposphere: the formula inside the altimeters."""
    return T_SL / _LAPSE * (1.0 - (pressure / P_SL) ** _EXPONENT)
