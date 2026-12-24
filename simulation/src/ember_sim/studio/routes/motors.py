"""The motor library, motor design and the ThrustCurve.org catalogue.

``propulsion`` loads torch, so it is imported when the first request needs it.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np
from fastapi import APIRouter, HTTPException, UploadFile
from pydantic import BaseModel

from ...runs import json_safe
from ...spec.vehicle import GrainMotor, MotorMount
from ..configs import ConfigError, buildable, validate
from ..deps import Physics, WorkspaceDep
from ..uploads import stored
from ..workspace import NotFound, Workspace

if TYPE_CHECKING:
    from ...propulsion import MotorData, MotorLibrary, MotorListing
    from ...spec.vehicle import Grain

router = APIRouter(prefix="/motors", dependencies=[Physics])

_COMMON_NAME = re.compile(r"(?i)[A-O]\d+")

#: Search results by their id at ThrustCurve.org, which is all that a download request names.
_listings: dict[str, "MotorListing"] = {}

#: Points across a drawn grain section
_SECTION = 81

#: Bytes of a motor file. Those in the library have 550 on average, so this has room for every motor there is.
_LARGEST_FILE = 10_000_000


class MotorBody(BaseModel):
    motor: Any


def _summary(m: "MotorData | MotorListing", motor_id: str) -> dict[str, Any]:
    return {
        "id": motor_id, "name": m.designation, "manufacturer": m.manufacturer, "class": m.impulse_class, "diameter": m.diameter,
        "length": m.length, "impulse": m.total_impulse, "average_thrust": m.average_thrust, "burn_time": m.burn_time,
        "total_mass": m.total_mass, "propellant_mass": m.propellant_mass,
    }


def _curve(m: "MotorData") -> dict[str, Any]:
    return {**_summary(m, m.name), "time": m.time.tolist(), "thrust": m.thrust.tolist(), "mass": (m.case_mass + m.prop_mass).tolist()}


def _library(workspace: Workspace) -> "MotorLibrary":
    from ...propulsion import MotorLibrary

    workspace.use_motors()
    return MotorLibrary.default()


@router.get("")
def list_motors(workspace: WorkspaceDep, q: str = "", diameter: float | None = None) -> list[dict[str, Any]]:
    """The ``id`` of a motor is the name by which a vehicle refers to it."""
    return [_summary(m, m.name) for m in _library(workspace).search(q, diameter=diameter)]


@router.post("/import", status_code=201)
def import_motors(file: UploadFile, workspace: WorkspaceDep) -> list[dict[str, Any]]:
    from ...propulsion import load_motor_file

    with stored(file, (".eng", ".rse", ".csv"), limit=_LARGEST_FILE) as path:
        with buildable():
            motors = load_motor_file(path)
        workspace.add_motor_file(path)
    return [_summary(m, m.name) for m in motors]


@router.post("/resolve")
def resolve(body: MotorBody, workspace: WorkspaceDep) -> dict[str, Any]:
    """The motor meant by whatever a mount can hold: a library name, a file, a thrust curve or a grain design."""
    from ...propulsion import resolve_motor

    workspace.use_motors()
    ref = validate(MotorMount, {"motor": body.motor}).motor
    with buildable():
        return _curve(resolve_motor(ref, workspace.folder("vehicles")))


@router.post("/simulate")
def simulate_motor(motor: dict[str, Any]) -> dict[str, Any]:
    from ...propulsion import simulate_grain_motor

    spec = validate(GrainMotor, motor)
    with buildable():
        data, chamber = simulate_grain_motor(spec)
        sections = [_section(grain) for grain in spec.grains]
    return json_safe({
        **_curve(data), "pressure": chamber.pressure, "kn": chamber.kn, "burned_depth": chamber.burned_depth, "sections": sections,
        "specific_impulse": data.specific_impulse, "port_to_throat": chamber.port_to_throat, "expansion_ratio": chamber.expansion_ratio,
        "volume_loading": chamber.volume_loading,
    })


def _section(grain: "Grain") -> dict[str, Any]:
    """Distance from the port to every point of a square around the grain, m, for drawing how it burns."""
    from ...propulsion.grains import port_shape

    wall = 0.5 * grain.outer_diameter
    if grain.geometry == "endburner":
        return {"diameter": grain.outer_diameter, "depth": None}
    symmetry, depth = port_shape(grain)
    x, y = np.meshgrid(*2 * (np.linspace(-wall, wall, _SECTION),), indexing="xy")
    half = np.pi / symmetry  # the shape is known in half a sector on either side of +x and repeats from there
    angle = np.abs((np.arctan2(y, x) + half) % (2.0 * half) - half)
    r = np.hypot(x, y)
    return {"diameter": grain.outer_diameter, "depth": np.round(depth(r * np.cos(angle), r * np.sin(angle)), 6)}


@router.get("/online")
def search_online(q: str) -> list[dict[str, Any]]:
    """``q`` is a class and average thrust ("M1670"), a class ("M"), a maker, or a maker and one of these."""
    from ...propulsion import ThrustCurveClient, ThrustCurveError

    words = q.split()
    name = next((w for w in words if _COMMON_NAME.fullmatch(w)), None)
    letter = next((w for w in words if len(w) == 1 and w.isalpha()), None)
    maker = " ".join(w for w in words if w not in (name, letter))
    try:
        found = ThrustCurveClient().search(name, manufacturer=maker or None, impulse_class=letter)
    except ThrustCurveError as e:
        raise HTTPException(502, str(e)) from None
    except ValueError as e:
        raise ConfigError.at("q", str(e)) from None
    usable = {m.motor_id: m for m in found if m.data_files}
    _listings.update(usable)
    return [_summary(m, motor_id) for motor_id, m in usable.items()]


@router.post("/online/{motor_id}", status_code=201)
def download_motor(motor_id: str, workspace: WorkspaceDep) -> dict[str, Any]:
    """Save a motor found by the search in the workspace, where vehicles can use it."""
    from ...propulsion import ThrustCurveClient, ThrustCurveError, load_motor_file

    if motor_id not in _listings:
        raise NotFound(f"no search has found the motor {motor_id!r}; search for it first")
    try:
        path = ThrustCurveClient(workspace.folder("motors")).download(_listings[motor_id])
    except ThrustCurveError as e:
        raise HTTPException(502, str(e)) from None
    workspace.use_motors()
    motor = load_motor_file(path)[0]
    return _summary(motor, motor.name)


@router.get("/{motor_id:path}")
def get_motor(motor_id: str, workspace: WorkspaceDep) -> dict[str, Any]:
    try:
        return _curve(_library(workspace).find(motor_id))
    except LookupError as e:
        raise NotFound(str(e)) from None
