"""OpenRocket as an oracle: mass, aerodynamics and flights of an ``.ork`` file, without its GUI.

    export EMBER_OPENROCKET_JAR=/path/to/OpenRocket.jar

    describe("rocket.ork").configuration().mass["launch"].cg
    aero_sweep("rocket.ork", machs=[0.1, 0.3], alphas=np.radians([0, 5]))["cd"]
    simulate("rocket.ork", rail_length=1.5, wind_speed=4, wind_from_deg=270).summary["apogee"]

OpenRocket (GPL-3) runs in a separate Java process through ``tools/openrocket/OrOracle.java``,
our own program on its public API. A call starts a Java machine, about 4 seconds; use
:meth:`OpenRocket.run` to answer many requests in one.

Results are converted to Ember's conventions (docs/architecture.md): stations are measured
from the aft end of the body toward the nose, and aerodynamic coefficients follow
``aero/database.py``. OpenRocket's axes are x aft, y and z lateral, so Ember's body axes are
``(x, y, z) = (y_or, -z_or, body_aft_x - x_or)``. Only ``Branch.history`` keeps OpenRocket's
own variables, in SI units and radians.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..aero.database import AeroDatabase, AeroPoint
from ..geometry.model import MassItem
from ..spec.vehicle import ThrustCurve

ENV_VAR = "EMBER_OPENROCKET_JAR"
REQUIRES = "OpenRocket 26.11 or newer and a JDK (not just a runtime), 17 or newer"
HARNESS = Path(__file__).resolve().parents[3] / "tools" / "openrocket" / "OrOracle.java"


class OpenRocketNotFound(FileNotFoundError):
    """No usable OpenRocket on this machine; the message says what to install or set."""


class OpenRocketError(RuntimeError):
    """OpenRocket ran and reported a problem with the request."""


# --- running it ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenRocket:
    """An OpenRocket build and the Java that runs it."""

    java: str
    classpath: tuple[Path, ...]

    def run(self, requests: Sequence[Mapping[str, Any]], *, timeout: float = 600.0) -> list[dict]:
        """Raw answers, in OpenRocket's conventions, to requests sent to one Java process.

        A request is ``{"command": "describe" | "aero" | "simulate", "file": ..., ...}`` with the
        fields used by the functions below. Raises :class:`OpenRocketError` if any of them fails.
        """
        lines = "".join(json.dumps(r) + "\n" for r in requests)
        # A private home keeps the user's OpenRocket preferences and motor files out of the
        # result, and lets several processes run at once.
        with tempfile.TemporaryDirectory(prefix="ember-openrocket-") as home:
            command = [
                self.java, "-Xmx1g", "-XX:+UseSerialGC", "-XX:TieredStopAtLevel=1", "-Djava.awt.headless=true",
                f"-Duser.home={home}", f"-Djava.util.prefs.userRoot={home}", f"-Djava.io.tmpdir={home}",
                "-cp", os.pathsep.join(map(str, self.classpath)), str(HARNESS),
            ]
            done = subprocess.run(command, input=lines, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
        answers = [json.loads(line) for line in done.stdout.splitlines()]
        if len(answers) != len(requests):
            raise OpenRocketError(f"OpenRocket exited with code {done.returncode}; this needs {REQUIRES}\n{done.stderr[-2000:]}")
        for request, answer in zip(requests, answers):
            if "error" in answer:
                raise OpenRocketError(f"{request['command']} {request['file']}: {answer['error']}")
        return [a["result"] for a in answers]


def find_openrocket(jar: str | Path | None = None) -> OpenRocket:
    """Locate OpenRocket from ``jar`` or the environment variable ``EMBER_OPENROCKET_JAR``.

    Accepts a released ``OpenRocket-*.jar``, which contains everything, or the ``core-*.jar`` of a
    source build, whose dependencies are then taken from Gradle's cache. Older releases lack
    parts of the interface that the harness uses; 26.11 is the version it was written for.
    """
    jar = jar or os.environ.get(ENV_VAR)
    if not jar:
        raise OpenRocketNotFound(f"set {ENV_VAR} to an OpenRocket jar: download one from openrocket.info, or run './gradlew core:jar' in its source ({REQUIRES})")
    jar = Path(jar).expanduser()
    if not jar.is_file():
        raise OpenRocketNotFound(f"no OpenRocket jar at {jar} (from {ENV_VAR} or the 'jar' argument)")
    if not HARNESS.is_file():
        raise OpenRocketNotFound(f"{HARNESS} is missing; the oracle needs a source checkout of Ember, not an installed wheel")
    java = shutil.which("java")
    if java is None:
        raise OpenRocketNotFound(f"no 'java' on the PATH; install {REQUIRES}")
    return OpenRocket(java, (jar, *_dependencies(jar)))


def _dependencies(jar: Path) -> list[Path]:
    """Jars a core-only build needs besides itself; none for a release."""
    with zipfile.ZipFile(jar) as z:
        if "com/google/inject/Guice.class" in z.namelist():
            return []
    gradle = Path(os.environ.get("GRADLE_USER_HOME", Path.home() / ".gradle")) / "caches" / "modules-2" / "files-2.1"
    cached = [p for p in gradle.glob("*/*/*/*/*.jar") if not p.stem.endswith(("-sources", "-javadoc")) and "plugin" not in p.name]
    if not any(p.name.startswith("guice-") for p in cached):
        raise OpenRocketNotFound(f"{jar.name} does not contain its dependencies and Gradle's cache {gradle} does not have them; use a released OpenRocket jar")
    bundled = sorted((jar.parents[2] / "libs").glob("*.jar")) if len(jar.parents) > 2 else []
    return [*bundled, *sorted(cached)]


# --- mass and motors ----------------------------------------------------------------------


@dataclass(frozen=True)
class Motor:
    """A motor as mounted in one configuration, with the data OpenRocket flies it with."""

    mount: str
    designation: str
    manufacturer: str
    diameter: float             # m
    length: float               # m
    launch_mass: float          # kg
    burnout_mass: float         # kg
    total_impulse: float        # N s
    burn_time: float            # s
    ignition_event: str         # AUTOMATIC, LAUNCH, EJECTION_CHARGE, BURNOUT or NEVER
    ignition_delay: float       # s
    ejection_delay: float       # s, infinite when plugged
    aft_positions: np.ndarray   # (K, 3) m, nozzle end of each motor of the cluster, body axes
    time: np.ndarray            # (N,) s
    thrust: np.ndarray          # (N,) N
    mass: np.ndarray            # (N,) kg, case and remaining propellant

    def spec(self) -> ThrustCurve:
        """The same thrust curve for an Ember motor mount, so both simulators fly one motor.

        Declared a core burner because OpenRocket, too, leaves the propellant CG in place.
        """
        return ThrustCurve(
            name=self.designation, manufacturer=self.manufacturer, time=self.time.tolist(), thrust=self.thrust.tolist(),
            propellant_mass=self.launch_mass - self.burnout_mass, total_mass=self.launch_mass, diameter=self.diameter, length=self.length,
        )


@dataclass(frozen=True)
class Configuration:
    """A flight configuration: the rocket with a particular choice of motors."""

    id: str
    name: str
    ref_diameter: float         # m, largest body diameter
    ref_area: float             # m^2
    length: float               # m, body only; fins may reach further aft
    mass: dict[str, MassItem]   # "empty" (no motors), "launch", "burnout", "motors" (loaded, alone)
    motors: list[Motor]


@dataclass(frozen=True)
class Component:
    """One component as OpenRocket sees it, for finding out where two mass models disagree."""

    name: str
    type: str                   # OpenRocket class name
    parent: str
    stage: int                  # 0 is the uppermost
    mass: float                 # kg, share of the total: all copies, after overrides
    computed_mass: float        # kg, the same before overrides
    cg_z: float                 # m, station of the CG of its first instance
    aft_z: float                # m, station of the aft end of its first instance
    length: float               # m
    instances: int
    overridden: bool


@dataclass(frozen=True)
class Design:
    name: str
    configurations: list[Configuration]
    selected: str               # id of the configuration selected in the file
    components: list[Component]
    simulations: list[dict]     # stored simulations: name, configuration id, conditions, stored_summary
    warnings: list[str]

    def configuration(self, which: str | int | None = None) -> Configuration:
        """By name, id or index; the one selected in the file when ``which`` is None."""
        if isinstance(which, int):
            return self.configurations[which]
        which = which or self.selected
        for c in self.configurations:
            if which in (c.id, c.name):
                return c
        raise KeyError(f"no flight configuration {which!r}; the file has {[c.name for c in self.configurations]}")


def describe(path: str | Path, *, openrocket: OpenRocket | None = None) -> Design:
    """Mass properties and motors of every flight configuration, and the component list."""
    return describe_all([path], openrocket=openrocket)[0]


def describe_all(paths: Sequence[str | Path], *, openrocket: OpenRocket | None = None) -> list[Design]:
    """:func:`describe` for many files in one Java process."""
    requests = [{"command": "describe", "file": _existing(p)} for p in paths]
    return [_design(d) for d in (openrocket or find_openrocket()).run(requests)]


def _design(d: dict) -> Design:
    aft = max(c["body_aft_x"] for c in d["configurations"])
    return Design(d["name"], [_configuration(c) for c in d["configurations"]], d["selected"],
                  [_component(c, aft) for c in d["components"]], d["simulations"], d["load_warnings"])


def _configuration(c: dict) -> Configuration:
    aft = c["body_aft_x"]
    return Configuration(c["id"], c["name"], c["reference_diameter"], c["reference_area"], aft - c["body_fore_x"],
                         {k: _mass_item(k, v, aft) for k, v in c["mass"].items()}, [_motor(m, aft) for m in c["motors"]])


def _body_axes(point: Sequence[float], aft: float) -> np.ndarray:
    x, y, z = point
    return np.array([y, -z, aft - x])


def _mass_item(name: str, b: dict, aft: float) -> MassItem:
    ixx, iyy, izz = b["inertia"]
    return MassItem(name, b["mass"], _body_axes(b["cg"], aft), np.diag([iyy, izz, ixx]))


def _motor(m: dict, aft: float) -> Motor:
    positions = np.array([_body_axes((x + m["length"], y, z), aft) for x, y, z in m["fore_positions"]])
    return Motor(m["mount"], m["designation"], m["manufacturer"], m["diameter"], m["length"], m["launch_mass"], m["burnout_mass"],
                 m["total_impulse"], m["burn_time"], m["ignition_event"], m["ignition_delay"], m["ejection_delay"], positions,
                 np.array(m["time"]), np.array(m["thrust"]), np.array(m["mass"]))


def _component(c: dict, aft: float) -> Component:
    fore = c["fore_positions"][0][0]
    return Component(c["name"], c["type"], c["parent"], c["stage"], c["mass"], c["computed_mass"], aft - fore - c["cg_from_fore"],
                     aft - fore - c["length"], c["length"], len(c["fore_positions"]), c["mass_overridden"])


# --- aerodynamics -------------------------------------------------------------------------


@dataclass(frozen=True)
class AeroSweep:
    """Coefficients on a Mach by angle-of-attack grid; ``sweep["cd"]`` has shape (M, A).

    ``ca, cn, cm, cl`` follow ``aero/database.py`` (``cm`` about the aft end, ``cl`` about +z).
    ``cd`` and its parts ``cd_friction, cd_pressure, cd_base, cd_override`` are along the
    airflow. ``cn_alpha`` is per radian, ``z_cp`` a station in metres. ``cl_forcing`` is the part
    of ``cl`` from fin cant and ``cl_damping`` the part from ``roll_rate``, taken as opposing it.
    """

    mach: np.ndarray            # (M,)
    alpha: np.ndarray           # (A,) rad
    coefficients: dict[str, np.ndarray]
    components: dict[str, dict[str, np.ndarray]]  # the same per component, filled when asked for
    ref_area: float
    ref_diameter: float
    length: float               # m, body only
    air: dict[str, float]       # density, sound_speed, kinematic_viscosity
    warnings: list[str] = field(default_factory=list)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.coefficients[name]

    def database(self) -> AeroDatabase:
        """The sweep as an aerodynamic database, to fly Ember's dynamics on OpenRocket's coefficients."""
        points = [
            AeroPoint(float(m), float(a), **{k: float(self[k][i, j]) for k in ("ca", "cn", "cm", "cl")}, source="openrocket",
                      reynolds=float(m) * self.air["sound_speed"] * self.ref_diameter / self.air["kinematic_viscosity"])
            for i, m in enumerate(self.mach) for j, a in enumerate(self.alpha)
        ]
        return AeroDatabase(self.ref_area, self.ref_diameter, points, description="OpenRocket, extended Barrowman")


def aero_sweep(
    path: str | Path,
    machs: Sequence[float],
    alphas: Sequence[float],
    *,
    configuration: str | int | None = None,
    altitude: float = 0.0,
    temperature: float | None = None,
    pressure: float | None = None,
    phi: float = 0.0,
    roll_rate: float = 0.0,
    pitch_rate: float = 0.0,
    exhaust_area: float = 0.0,
    by_component: bool = False,
    openrocket: OpenRocket | None = None,
) -> AeroSweep:
    """OpenRocket's coefficients at every combination of Mach number and angle of attack.

    Args:
        alphas: rad.
        configuration: name, id or index; it matters only for stages that are switched off.
        altitude: m, sets standard air unless ``temperature`` (K) or ``pressure`` (Pa) replace it.
        phi: direction of the lateral airflow, rad about the body axis.
        roll_rate: rad/s about +z.
        pitch_rate: rad/s; its damping moment about the launch CG is included in ``cm``.
        exhaust_area: m^2 of nozzle exits filling the base of the lowest stage, which lowers base drag.
        by_component: also fill ``components``.
    """
    fields = {
        "configuration": configuration, "mach": [float(m) for m in machs], "alpha": [float(a) for a in alphas], "altitude": altitude,
        "temperature": temperature, "pressure": pressure, "theta": -phi, "roll_rate": roll_rate, "pitch_rate": pitch_rate,
        "exhaust_area": exhaust_area, "by_component": by_component,
    }
    r = _ask("aero", path, fields, openrocket)
    shape = (len(fields["mach"]), len(fields["alpha"]))
    aft, d = r["body_aft_x"], r["reference_diameter"]
    parts: dict[str, dict[str, np.ndarray]] = {}
    for name in r["points"][0].get("components", {}) if r["points"] else {}:
        parts[name] = _coefficients([p["components"][name] for p in r["points"]], shape, aft, d)
    return AeroSweep(
        np.array(fields["mach"]), np.array(fields["alpha"]), _coefficients(r["points"], shape, aft, d), parts, r["reference_area"], d,
        aft - r["body_fore_x"], {k: r[k] for k in ("density", "sound_speed", "kinematic_viscosity")}, r["warnings"],
    )


def _coefficients(points: list[dict], shape: tuple[int, int], aft: float, diameter: float) -> dict[str, np.ndarray]:
    raw = {k: np.array([p[k] for p in points]).reshape(shape) for k in points[0] if k != "components"}
    # OpenRocket's moment is about the nose, positive for a normal force behind it.
    raw["cm"] = raw["cn"] * aft / diameter - raw.pop("cm_nose")
    raw["z_cp"] = aft - raw.pop("cp_x")
    return raw


# --- flights ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    type: str                   # LAUNCH, IGNITION, LIFTOFF, LAUNCHROD, BURNOUT, APOGEE, GROUND_HIT, ...
    time: float                 # s
    source: str | None          # component that caused it


@dataclass(frozen=True)
class Branch:
    """What happened to one separately flying part, the uppermost stage first."""

    name: str
    events: list[Event]
    history: dict[str, np.ndarray]  # OpenRocket's variables, e.g. time, altitude, velocity_z, aoa, drag_coeff

    def event(self, kind: str) -> Event | None:
        return next((e for e in self.events if e.type == kind), None)


@dataclass(frozen=True)
class Flight:
    """``summary``: apogee, time_to_apogee, max_velocity, max_mach, max_acceleration,
    rail_exit_velocity, deployment_velocity, landing_velocity, flight_time, optimum_delay."""

    summary: dict[str, float]
    branches: list[Branch]
    conditions: dict[str, Any]  # as flown, OpenRocket's names, angles in rad
    body_aft_x: float           # m from the nose; station z = body_aft_x - cg_location or cp_location
    warnings: list[str]

    @property
    def history(self) -> dict[str, np.ndarray]:
        """Variables of the uppermost stage."""
        return self.branches[0].history


def simulate(
    path: str | Path,
    *,
    configuration: str | int | None = None,
    simulation: str | int | None = None,
    rail_length: float | None = None,
    rail_elevation_deg: float | None = None,
    rail_azimuth_deg: float | None = None,
    wind_speed: float | None = None,
    wind_from_deg: float | None = None,
    wind_deviation: float | None = None,
    site_elevation: float | None = None,
    latitude_deg: float | None = None,
    longitude_deg: float | None = None,
    temperature: float | None = None,
    pressure: float | None = None,
    relative_humidity: float | None = None,
    gravity: float | None = None,
    earth: str | None = None,
    time_step: float | None = None,
    max_time: float | None = None,
    seed: int = 0,
    openrocket: OpenRocket | None = None,
) -> Flight:
    """Fly one flight configuration, or rerun a simulation stored in the file.

    Without ``simulation`` the flight starts from a vertical 1 m rail at sea level in still
    standard air at OpenRocket's default latitude, 28.61 degrees. Arguments left at None keep
    that, or the stored condition.

    Args:
        wind_from_deg: compass direction the wind blows from.
        wind_deviation: m/s, standard deviation of OpenRocket's pink-noise gusts.
        temperature, pressure, relative_humidity: K, Pa and 0 to 1 at the launch site; replace standard air.
        gravity: m/s^2, constant; None keeps WGS84.
        earth: "FLAT" (no Coriolis acceleration), "SPHERICAL" or "WGS84".
        time_step: s, OpenRocket's upper limit for its adaptive step.
        seed: OpenRocket adds small random pitch and yaw moments, so repeatability needs a seed.
    """
    rad = lambda deg: None if deg is None else math.radians(deg)  # noqa: E731
    conditions = {
        "rail_length": rail_length, "rail_angle": rad(None if rail_elevation_deg is None else 90.0 - rail_elevation_deg),
        "rail_direction": rad(rail_azimuth_deg), "wind_speed": wind_speed, "wind_from": rad(wind_from_deg), "wind_deviation": wind_deviation,
        "altitude": site_elevation, "latitude": latitude_deg, "longitude": longitude_deg, "temperature": temperature, "pressure": pressure,
        "relative_humidity": relative_humidity, "gravity": gravity, "geodetic": earth, "time_step": time_step, "max_time": max_time, "seed": seed,
    }
    r = _ask("simulate", path, {"configuration": configuration, "simulation": simulation,
                                "conditions": {k: v for k, v in conditions.items() if v is not None}}, openrocket)
    branches = [Branch(b["name"], [Event(**e) for e in b["events"]], {k: np.array(v, float) for k, v in b["history"].items()}) for b in r["branches"]]
    return Flight(r["summary"], branches, r["conditions"], r["body_aft_x"], r["warnings"])


def _ask(command: str, path: str | Path, fields: dict, openrocket: OpenRocket | None) -> dict:
    request = {"command": command, "file": _existing(path), **fields}
    return (openrocket or find_openrocket()).run([request])[0]


def _existing(path: str | Path) -> str:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"no design file {path}")
    return str(path)
