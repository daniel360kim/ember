"""The motor library, motor design and the ThrustCurve.org catalogue.

``propulsion`` loads torch, so it is imported when the first request needs it.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, UploadFile

from ...spec.vehicle import GrainMotor
from ..configs import ConfigError, buildable, validate
from ..deps import WorkspaceDep
from ..uploads import stored
from ..workspace import NotFound, Workspace

if TYPE_CHECKING:
    from ...propulsion import MotorData, MotorLibrary, MotorListing

router = APIRouter(prefix="/motors")

_COMMON_NAME = re.compile(r"(?i)[A-O]\d+")

#: Search results by their id at ThrustCurve.org, which is all that a download request names.
_listings: dict[str, "MotorListing"] = {}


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

    with stored(file, (".eng", ".rse", ".csv")) as path:
        with buildable():
            motors = load_motor_file(path)
        workspace.add_motor_file(path)
    return [_summary(m, m.name) for m in motors]


@router.post("/simulate")
def simulate_motor(motor: dict[str, Any]) -> dict[str, Any]:
    from ...propulsion import simulate_grain_motor

    spec = validate(GrainMotor, motor)
    with buildable():
        data, chamber = simulate_grain_motor(spec)
    return {**_curve(data), "pressure": chamber.pressure.tolist(), "kn": chamber.kn.tolist()}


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
