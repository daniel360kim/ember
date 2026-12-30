"""From a :class:`VehicleSpec` to dynamics that can be integrated."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from ..aero.database import AeroDatabase
from ..dynamics.actuators import gimbal_servo
from ..dynamics.mass import MassModel
from ..dynamics.plant import LaunchGuide, Plant
from ..geometry.build import BuiltGeometry, build_geometry
from ..geometry.model import MassItem
from ..propulsion import MotorBank, MotorData, resolve_motor
from ..spec.environment import EnvironmentSpec, LaunchSpec
from ..spec.simulation import PhysicsOptions
from ..spec.vehicle import Gimbal, MotorMount, Stage, VehicleSpec


@dataclass
class Mount:
    """One motor mount as installed: which stage it is on and which motors of the bank it holds."""

    spec: MotorMount
    motor: MotorData
    stage: str
    motors: slice                # indices along K in the motor bank


@dataclass
class Configuration:
    """One set of attached stages, uppermost first, with its own body frame and dynamics."""

    stages: list[Stage]
    built: BuiltGeometry
    mounts: list[Mount]
    plant: Plant
    gimbal: Gimbal | None


@dataclass
class Vehicle:
    """``configurations[0]`` is the full stack on the pad; each later one has dropped a stage."""

    spec: VehicleSpec
    configurations: list[Configuration]
    warnings: list[str] = field(default_factory=list)

    @property
    def plant(self) -> Plant:
        return self.configurations[0].plant

    @property
    def gimbal(self) -> Gimbal | None:
        return self.configurations[0].gimbal

    def to(self, *args, **kwargs) -> "Vehicle":
        for c in self.configurations:
            c.plant.to(*args, **kwargs)
        return self


def compass_direction(elevation_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit ENU vector at an elevation above the horizon toward a compass azimuth."""
    el, az = math.radians(elevation_deg), math.radians(azimuth_deg)
    return np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)])


def find_vehicle(vehicle: str | VehicleSpec, base_dir: str | Path | None = None) -> tuple[VehicleSpec, Path]:
    """A vehicle given inline or by file name, and the folder its own file references start from.

    A bare name such as ``atlas`` is looked for in ``base_dir`` and in the ``vehicles`` folder
    beside it, with or without the .yaml ending.
    """
    from ..io.v1_yaml import load_vehicle

    folder = Path(base_dir) if base_dir is not None else Path()
    if isinstance(vehicle, VehicleSpec):
        return vehicle, folder
    places = [f / (vehicle + suffix) for f in (folder, folder.parent / "vehicles") for suffix in ("", ".yaml", ".yml")]
    file = next((p for p in places if p.is_file()), None)
    if file is None:
        raise FileNotFoundError(f"no vehicle file {vehicle!r} in {folder.resolve()} or {(folder.parent / 'vehicles').resolve()}")
    return load_vehicle(file), file.parent


def compile_vehicle(
    spec: VehicleSpec,
    environment=None,
    launch: LaunchSpec | None = None,
    *,
    physics: PhysicsOptions | None = None,
    base_dir: str | Path | None = None,
    database: AeroDatabase | None = None,
    computer: bool = True,
) -> Vehicle:
    """Build the dynamics of every configuration the vehicle flies in.

    Args:
        environment: an ``EnvironmentSpec`` or an already built environment model.
        launch: rail or pad; ``None`` or mode ``"free"`` leaves the vehicle unconstrained.
        base_dir: folder that relative file references in the spec start from.
        database: aerodynamic database, overriding ``spec.aero.database``.
        computer: whether a flight computer is at work. The airframe only bends for one, because nothing else feels it,
            and to follow a fast vibration takes many times as long as the flight.
    """
    base, environment = Path(base_dir) if base_dir is not None else None, _environment(environment)
    if database is None and spec.aero.database:
        path = Path(spec.aero.database)
        database = AeroDatabase.load(path if path.is_absolute() or base is None else base / path)
    motors: dict[int, MotorData] = {}
    configurations = []
    for attached in range(len(spec.stages), 0, -1):
        stages = spec.stages[:attached]
        guide = _guide(launch) if attached == len(spec.stages) else None
        configurations.append(_configuration(spec, stages, environment, guide, motors, base, database, physics, computer))
        database = None if attached > 1 else database  # a database describes the full stack only
    # What does not fit shows in the full stack. In the others, a motor that stood in the stage below seems to stick out.
    return Vehicle(spec, configurations, list(configurations[0].built.warnings))


def relocate(vehicle: Vehicle, environment=None, launch: LaunchSpec | None = None, *, physics: PhysicsOptions | None = None) -> Vehicle:
    """The same vehicle in other air, on another rail, or with other effects switched on; the arguments are those of :func:`compile_vehicle`.

    Geometry, motors, masses and aerodynamics are shared with the vehicle given, because compiling
    them takes most of the time. So neither can move to another precision or device any more
    without taking the other along.
    """
    environment = _environment(environment)

    def moved(k: int, c: Configuration) -> Configuration:
        p = c.plant
        return replace(c, plant=Plant(environment, p.propulsion, p.mass, aero=p.aero, servo=p.servo, guide=_guide(launch) if k == 0 else None,
                                      modules=tuple(p.modules_), options=physics))

    return replace(vehicle, configurations=[moved(k, c) for k, c in enumerate(vehicle.configurations)])


def _environment(environment):
    from ..environment import build_environment

    return build_environment(environment or EnvironmentSpec()) if environment is None or isinstance(environment, EnvironmentSpec) else environment


def _guide(launch: LaunchSpec | None) -> LaunchGuide | None:
    if launch is None or launch.mode == "free":
        return None
    length = launch.rail_length if launch.mode == "rail" else 0.0
    return LaunchGuide(compass_direction(launch.elevation_deg, launch.azimuth_deg), length, (0.0, 0.0, launch.height), launch.rail_friction)


def _configuration(spec: VehicleSpec, stages: Sequence[Stage], environment, guide, motor_cache: dict[int, MotorData], base, database, physics,
                   computer: bool):
    from ..aero import build_aero

    built = build_geometry(stages, base_dir=base)
    installed: list[tuple[MotorMount, MotorData]] = []
    offsets: list[float] = []
    mounts: list[Mount] = []
    k = 0
    for stage, offset in zip(stages, built.stage_offsets):
        for m in stage.motors:
            data = motor_cache.setdefault(id(m), None) or resolve_motor(m.motor, base)
            motor_cache[id(m)] = data
            installed.append((m, data))
            offsets.append(offset)
            mounts.append(Mount(m, data, stage.name, slice(k, k + len(m.positions))))
            k += len(m.positions)
    bank = MotorBank(installed, offsets)  # an upper stage without motors is fine: it coasts

    gimbaled = [(m, o) for m, o in zip(mounts, offsets) if m.spec.gimbal is not None]
    if len(gimbaled) > 1:
        raise ValueError("only one gimbaled motor mount can be active per configuration; found " + ", ".join(m.spec.name for m, _ in gimbaled))
    gimbal, pivot, swing = None, None, None
    if gimbaled:
        m, offset = gimbaled[0]
        gimbal = m.spec.gimbal
        pivot = offset + gimbal.pivot
        if gimbal.moving_mass > 0:
            it = gimbal.moving_inertia
            swing = MassItem("gimbal mount", gimbal.moving_mass, np.array([0.0, 0.0, pivot + gimbal.moving_cg]), np.diag([it, it, it]))

    brakes = spec.airbrakes
    aero = build_aero(built.geometry, spec.aero, database, brake_area=brakes.cd * brakes.area if brakes else None)
    servo = gimbal_servo(gimbal) if gimbal else None
    modules = _modules(spec, built)
    if spec.structure.flexible and computer and len(stages) == len(spec.stages):    # nothing is steered any more once a stage has dropped off
        modules.append(_bending(spec, stages, built, bank, aero, servo, pivot, swing))
    plant = Plant(
        environment, bank, MassModel(built.airframe, bank, pivot, swing),
        aero=aero, servo=servo, guide=guide, modules=tuple(modules), options=physics,
    )
    return Configuration(list(stages), built, mounts, plant, gimbal)


def _bending(spec: VehicleSpec, stages: Sequence[Stage], built: BuiltGeometry, bank, aero, servo, pivot: float | None, swing: MassItem | None):
    """First lateral bending mode, loaded by the lift of the nose and of each fin set."""
    from ..aero.tables import small_angle
    from ..dynamics.flex import build_flex

    slow = 0  # first row of the Mach grid; subsonic slopes hardly change
    lift = [(moment[slow] / slope[slow], slope[slow]) for slope, moment in small_angle(aero.tables).values() if abs(slope[slow]) > 0]
    imu = spec.avionics.station
    return build_flex(
        spec.structure, stages, built, bank,
        gimbal_station=pivot if pivot is not None else 0.0,
        imu_station=built.stage_offsets[0] + imu if imu is not None else float(built.airframe.cg[2]),
        lift=lift, servo=servo, mount=swing,
    )


def _modules(spec: VehicleSpec, built: BuiltGeometry) -> list:
    """Optional subsystems the vehicle actually has."""
    from ..dynamics.recovery import RecoveryModule

    modules: list = []
    if built.recovery:
        modules.append(RecoveryModule(built.recovery))
    controlled = [f for f in built.geometry.fins if f.control is not None]
    if controlled:
        from ..dynamics.surfaces import ControlFinModule

        modules.append(ControlFinModule(controlled))
    if spec.airbrakes is not None:
        from ..dynamics.surfaces import AirbrakeModule

        modules.append(AirbrakeModule(spec.airbrakes))
    if spec.reaction_wheel is not None:
        from ..dynamics.wheel import ReactionWheelModule

        modules.append(ReactionWheelModule(spec.reaction_wheel))
    return modules
