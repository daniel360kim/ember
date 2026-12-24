"""Flight results: time histories, events and headline numbers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Channel:
    label: str
    unit: str                    # SI, as stored
    group: str
    components: tuple[str, ...] = ()
    display_unit: str = ""       # what people read, if different
    display_scale: float = 1.0


_DEG = dict(display_unit="deg", display_scale=180.0 / np.pi)
XYZ = ("x", "y", "z")
ENU = ("east", "north", "up")

#: Every recorded time history. The Studio builds its chart menu from this.
CHANNELS: dict[str, Channel] = {
    "position": Channel("Position", "m", "Trajectory", ENU),
    "altitude": Channel("Altitude above ground", "m", "Trajectory"),
    "velocity": Channel("Velocity", "m/s", "Trajectory", ENU),
    "speed": Channel("Speed", "m/s", "Trajectory"),
    "vertical_speed": Channel("Vertical speed", "m/s", "Trajectory"),
    "acceleration": Channel("Acceleration", "m/s^2", "Trajectory", ENU),
    "load_factor": Channel("Specific force", "m/s^2", "Trajectory", display_unit="g", display_scale=1 / 9.80665),
    "quaternion": Channel("Attitude quaternion", "", "Attitude", ("x", "y", "z", "w")),
    "tilt": Channel("Tilt from vertical", "rad", "Attitude", **_DEG),
    "attitude_error": Channel("Attitude error", "rad", "Attitude", **_DEG),     # between the nose and where the guidance wants it
    "omega": Channel("Body rates", "rad/s", "Attitude", XYZ, display_unit="deg/s", display_scale=180.0 / np.pi),
    "gimbal": Channel("Nozzle deflection", "rad", "Control", ("x", "y"), **_DEG),
    "gimbal_command": Channel("Nozzle command", "rad", "Control", ("x", "y"), **_DEG),
    "thrust": Channel("Thrust", "N", "Propulsion"),
    "mass": Channel("Mass", "kg", "Mass", display_unit="g", display_scale=1e3),
    "cg": Channel("Centre of gravity (from tail)", "m", "Mass", display_unit="mm", display_scale=1e3),
    "inertia": Channel("Moments of inertia", "kg m^2", "Mass", ("xx", "yy", "zz")),
    "mach": Channel("Mach number", "", "Aerodynamics"),
    "alpha": Channel("Angle of attack", "rad", "Aerodynamics", **_DEG),
    "dynamic_pressure": Channel("Dynamic pressure", "Pa", "Aerodynamics"),
    "axial_force": Channel("Axial aerodynamic force", "N", "Aerodynamics"),
    "normal_force": Channel("Normal aerodynamic force", "N", "Aerodynamics"),
    "cp": Channel("Centre of pressure (from tail)", "m", "Aerodynamics", display_unit="mm", display_scale=1e3),
    "stability": Channel("Static margin", "cal", "Aerodynamics"),
    "wind": Channel("Wind", "m/s", "Environment", ENU),
    "density": Channel("Air density", "kg/m^3", "Environment"),
    "pressure": Channel("Air pressure", "Pa", "Environment"),
    "nav_attitude_error": Channel("Estimator attitude error", "rad", "Navigation", **_DEG),
    "nav_tilt_error": Channel("Estimator tilt error", "rad", "Navigation", **_DEG),     # without what it has lost of the roll angle
    "nav_altitude": Channel("Estimated altitude", "m", "Navigation"),
    "nav_vertical_speed": Channel("Estimated vertical speed", "m/s", "Navigation"),
    "computer_state": Channel("State of the flight computer", "", "Navigation"),     # its place in Controller.states, so in deploy.firmware.STATES
}


#: Events of the flight computer: it enters a state, named in the detail; it orders the recovery devices to open. What it
#: takes for the apogee may be something else. Their time comes from its own log, so there need not be a sample at it.
COMPUTER_EVENTS = ("flight_computer", "release")


@dataclass
class FlightEvent:
    name: str                    # "ignition", "liftoff", "rail_exit", "burnout", "apogee", "deploy", "landing", ...
    time: float                  # s
    altitude: float              # m above ground
    speed: float                 # m/s
    detail: str = ""


@dataclass
class Flight:
    """One simulated flight, sampled uniformly plus one sample at each event."""

    time: np.ndarray             # (T,)
    data: dict[str, np.ndarray]  # channel name -> (T,) or (T, n)
    events: list[FlightEvent]
    summary: dict[str, float]    # apogee, apogee_time, max_speed, max_mach, max_acceleration, rail_exit_speed, ...
    parameters: dict[str, Any] = field(default_factory=dict)  # episode parameters that differed from nominal
    warnings: list[str] = field(default_factory=list)

    def event(self, name: str) -> FlightEvent | None:
        return next((e for e in self.events if e.name == name), None)

    def save(self, path: str | Path) -> None:
        head = {"events": [e.__dict__ for e in self.events], "summary": self.summary, "parameters": self.parameters, "warnings": self.warnings}
        np.savez_compressed(path, head=json.dumps(head), time=self.time, **{f"d_{k}": np.asarray(v, np.float32) for k, v in self.data.items()})

    @classmethod
    def load(cls, path: str | Path) -> "Flight":
        with np.load(path, allow_pickle=False) as z:
            head = json.loads(str(z["head"]))
            return cls(z["time"], {k[2:]: z[k] for k in z.files if k.startswith("d_")}, [FlightEvent(**e) for e in head["events"]],
                       head["summary"], head["parameters"], head["warnings"])
