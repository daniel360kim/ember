"""Vehicle files, and everything the editor shows about a vehicle that is not saved yet."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any
from urllib.parse import quote

from fastapi import APIRouter, Form, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ...runs import json_safe
from ...spec import VehicleSpec
from .. import container
from ..aerodata import database_file
from ..configs import ConfigError, buildable, read_vehicle, validate
from ..deps import CadReaderDep, Physics, StoreDep, WorkspaceDep
from ..exchange import IMPORT_SUFFIXES, cad_report, export_vehicle, import_vehicle
from ..uploads import stored
from ..workspace import Workspace, modified, slug

if TYPE_CHECKING:
    from ..analysis import Design

router = APIRouter(prefix="/vehicles", dependencies=[Physics])


class VehicleBody(BaseModel):
    spec: dict[str, Any]


class NewVehicle(VehicleBody):
    id: str | None = None


class ExportRequest(VehicleBody):
    format: str


class CadRequest(VehicleBody):
    stage: int = Field(0, ge=0)


class AeroRequest(VehicleBody):
    machs: list[float] = Field(min_length=1, max_length=200)
    alphas_deg: list[float] = Field(min_length=1, max_length=200)
    altitude: float = 0.0
    power_on: bool = False
    database: str | None = None


# --- files ---------------------------------------------------------------------------------


@router.get("")
def list_vehicles(workspace: WorkspaceDep) -> list[dict[str, Any]]:
    motors = workspace.folder("motors")
    motors_changed = motors.stat().st_mtime_ns if motors.is_dir() else 0
    return [
        {"id": vehicle_id, "modified": modified(path), **_headline(path, path.stat().st_mtime_ns, motors_changed)}
        for vehicle_id, path in workspace.files("vehicles").items()
    ]


@lru_cache(maxsize=1024)
def _headline(path: Path, *_changed: int) -> dict[str, Any]:
    """Name and size of a vehicle, remembered until its file or the motors change. A file with mistakes is listed with the reason."""
    from ..analysis import Design

    unknown = {"length": None, "diameter": None, "mass": None}
    try:
        spec = read_vehicle(path)
        headline = {"name": spec.name, "description": spec.description}
        if any(stage.cad for stage in spec.stages):  # opening a CAD file can take a while
            return {**headline, **unknown}
        design = Design(spec, path.parent)
    except Exception as e:  # whatever is wrong with one file must not hide the others
        return {"name": path.stem, "description": "", **unknown, "error": str(e)}
    return {**headline, "length": design.geometry.length, "diameter": design.geometry.ref_diameter, "mass": design.liftoff_mass}


@router.get("/{vehicle_id}")
def get_vehicle(vehicle_id: str, workspace: WorkspaceDep) -> dict[str, Any]:
    return _document(vehicle_id, workspace.read_vehicle(vehicle_id))


@router.put("/{vehicle_id}")
def save_vehicle(vehicle_id: str, body: VehicleBody, workspace: WorkspaceDep) -> dict[str, Any]:
    spec = validate(VehicleSpec, body.spec)
    workspace.save_vehicle(vehicle_id, spec)
    return _document(vehicle_id, spec)


@router.post("", status_code=201)
def create_vehicle(body: NewVehicle, workspace: WorkspaceDep) -> dict[str, Any]:
    spec = validate(VehicleSpec, body.spec)
    return _document(workspace.create_vehicle(spec, body.id), spec)


@router.delete("/{vehicle_id}")
def delete_vehicle(vehicle_id: str, workspace: WorkspaceDep) -> dict[str, str]:
    workspace.trash(workspace.find("vehicles", vehicle_id))
    return {"id": vehicle_id}


def _document(vehicle_id: str, spec: VehicleSpec) -> dict[str, Any]:
    return {"id": vehicle_id, "spec": spec.model_dump(mode="json", by_alias=True)}


# --- a vehicle being edited -------------------------------------------------------------------
# Relative file names in a specification that is not saved start from the vehicles folder.


@router.post("/analyze")
def analyze_vehicle(body: VehicleBody, workspace: WorkspaceDep) -> dict[str, Any]:
    with buildable():
        return json_safe(_design(body, workspace).analysis())


@router.post("/mesh")
def mesh_vehicle(body: VehicleBody, workspace: WorkspaceDep) -> Response:
    with buildable():
        return Response(container.mesh_message(*_design(body, workspace).meshes()), media_type=container.MEDIA_TYPE)


@router.post("/cad")
def describe_cad(body: CadRequest, workspace: WorkspaceDep) -> dict[str, Any]:
    """How the CAD model of a stage was understood, and its parts."""
    stages = validate(VehicleSpec, body.spec).stages
    model = stages[body.stage].cad if body.stage < len(stages) else None
    if model is None:
        raise ConfigError.at("stage", f"stage {body.stage} has no CAD model")
    with buildable():
        return json_safe(cad_report(model, workspace.folder("vehicles")))


@router.post("/aero")
def vehicle_coefficients(body: AeroRequest, workspace: WorkspaceDep, store: StoreDep) -> dict[str, Any]:
    from ...aero import AeroDatabase
    from ...aero.flow import standard_air

    path = database_file(body.database, workspace, store) if body.database else None
    with buildable():
        design = _design(body, workspace)
        database = AeroDatabase.load(path) if path else None
        series = design.coefficients(body.machs, body.alphas_deg, altitude=body.altitude, power_on=body.power_on, database=database)
    return json_safe({
        "mach": body.machs, "alpha_deg": body.alphas_deg, "series": series, "air": standard_air(body.altitude), "warnings": design.warnings,
    })


def _design(body: VehicleBody, workspace: Workspace) -> "Design":
    from ..analysis import Design

    workspace.use_motors()  # the folder may have come or gone since the server started
    return Design(validate(VehicleSpec, body.spec), workspace.folder("vehicles"))


# --- other formats ------------------------------------------------------------------------------


@router.post("/import/expect", status_code=204)
def expect_file(cad_reader: CadReaderDep) -> None:
    """Somebody is choosing a file. If it is a CAD model, it will be read at once."""
    cad_reader.expect()


@router.post("/import")
def import_file(file: UploadFile, workspace: WorkspaceDep, configuration: Annotated[str | None, Form()] = None) -> dict[str, Any]:
    """The vehicle is not saved, but a CAD model is kept in the workspace, because the vehicle refers to it."""
    with stored(file, IMPORT_SUFFIXES) as path:
        result = import_vehicle(path, workspace.add_cad_file, configuration)
    return json_safe({"spec": result.spec.model_dump(mode="json", by_alias=True), "warnings": result.warnings, "report": result.report})


@router.post("/export")
def export_file(body: ExportRequest, workspace: WorkspaceDep) -> Response:
    spec = validate(VehicleSpec, body.spec)
    exported = export_vehicle(spec, workspace.folder("vehicles"), body.format)
    name = quote(f"{slug(spec.name, 'vehicle')}.{body.format}")
    return Response(exported.data, media_type="application/octet-stream", headers={
        "content-disposition": f"attachment; filename*=utf-8''{name}",
        "x-ember-notes": quote(json.dumps(exported.notes)),
    })
