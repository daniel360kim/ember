"""Mission files: flights and Monte Carlo batches that are kept to be flown again."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from ...spec import MissionSpec
from ..configs import SUFFIXES, ConfigError, absolute_paths, read_document, validate
from ..deps import WorkspaceDep
from ..workspace import Workspace, modified, slug

router = APIRouter(prefix="/missions")

#: The comment a file starts with, which says what the mission is for.
_COMMENT = re.compile(r"(?:#.*\n)*")


class MissionBody(BaseModel):
    spec: dict[str, Any]


class NewMission(MissionBody):
    id: str | None = None


@router.get("")
def list_missions(workspace: WorkspaceDep) -> list[dict[str, Any]]:
    """A file with mistakes is listed with the reason."""
    return [{"id": mission_id, "modified": modified(path), **_headline(path, workspace)} for mission_id, path in workspace.files("missions").items()]


def _headline(path: Path, workspace: Workspace) -> dict[str, Any]:
    try:
        spec = _read(path, workspace)
    except ConfigError as e:
        return {"name": path.stem, "description": "", "vehicle": None, "flights": None, "error": e.detail}
    description = " ".join(line.lstrip("# ").rstrip() for line in _comment(path).splitlines()).strip()
    return {"name": spec.name, "description": description, "vehicle": spec.vehicle if isinstance(spec.vehicle, str) else None, "flights": spec.flights}


@router.get("/{mission_id}")
def get_mission(mission_id: str, workspace: WorkspaceDep) -> dict[str, Any]:
    return _document(mission_id, _read(workspace.find("missions", mission_id), workspace))


@router.put("/{mission_id}")
def save_mission(mission_id: str, body: MissionBody, workspace: WorkspaceDep) -> dict[str, Any]:
    """The comment at the top of the file survives; others do not."""
    spec = validate(MissionSpec, body.spec)
    path = workspace.files("missions").get(mission_id)
    workspace.save("missions", mission_id, ((_comment(path) if path else "") + spec.to_yaml()).encode())
    return _document(mission_id, spec)


@router.post("", status_code=201)
def create_mission(body: NewMission, workspace: WorkspaceDep) -> dict[str, Any]:
    spec = validate(MissionSpec, body.spec)
    path = workspace.create("missions", body.id or slug(spec.name, "mission"), spec.to_yaml().encode())
    return _document(path.stem, spec)


@router.delete("/{mission_id}")
def delete_mission(mission_id: str, workspace: WorkspaceDep) -> dict[str, str]:
    workspace.trash(workspace.find("missions", mission_id))
    return {"id": mission_id}


def _document(mission_id: str, spec: MissionSpec) -> dict[str, Any]:
    return {"id": mission_id, "spec": spec.model_dump(mode="json", by_alias=True)}


def _comment(path: Path) -> str:
    return _COMMENT.match(path.read_text(encoding="utf-8")).group()


def _read(path: Path, workspace: Workspace) -> MissionSpec:
    """The vehicle by its id. Other files are named from where the mission file is, which the browser does not know."""
    spec = validate(MissionSpec, read_document(path))
    absolute_paths(spec, [path.parent, workspace.folder("vehicles"), workspace.root])
    if isinstance(spec.vehicle, str):
        name = PurePosixPath(spec.vehicle)
        vehicle_id = name.stem if name.suffix in SUFFIXES else name.name
        if vehicle_id in workspace.files("vehicles"):
            spec.vehicle = vehicle_id
    return spec
