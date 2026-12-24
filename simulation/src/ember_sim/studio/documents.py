"""Configuration files that a page lists, opens, saves and deletes: missions, trainings.

:func:`document_router` serves one kind of them. A document names its vehicle by id where there is a
file for it, and other files by absolute paths, because the browser does not know the folder that
relative ones start from.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, TypeVar

from fastapi import APIRouter
from pydantic import BaseModel

from ..spec.base import Spec
from .configs import SUFFIXES, ConfigError, absolute_paths, read_document, validate
from .deps import WorkspaceDep
from .workspace import Kind, Workspace, modified, slug

S = TypeVar("S", bound=Spec)

#: The comment a file starts with, which says what it is for.
_COMMENT = re.compile(r"(?:#.*\n)*")


class DocumentBody(BaseModel):
    spec: dict[str, Any]


class NewDocument(DocumentBody):
    id: str | None = None


def document_router(prefix: str, kind: Kind, model: type[S], facts: Mapping[str, Callable[[S], Any]]) -> APIRouter:
    """The endpoints of the files in ``configs/<kind>``.

    Args:
        prefix: of the paths, such as ``/missions``.
        model: what the files hold; it has a ``name`` and a ``vehicle``.
        facts: what the list says about a file besides its name, description and vehicle; null for files that cannot be read.
    """
    router = APIRouter(prefix=prefix)

    @router.get("")
    def list_documents(workspace: WorkspaceDep) -> list[dict[str, Any]]:
        """A file with mistakes is listed with the reason."""
        return [{"id": file_id, "modified": modified(path), **headline(path, workspace)} for file_id, path in workspace.files(kind).items()]

    def headline(path: Path, workspace: Workspace) -> dict[str, Any]:
        try:
            spec = _read(model, path, workspace)
        except ConfigError as e:
            return {"name": path.stem, "description": "", "vehicle": None, **dict.fromkeys(facts), "error": e.detail}
        description = " ".join(line.lstrip("# ").rstrip() for line in _comment(path).splitlines()).strip()
        vehicle = spec.vehicle if isinstance(spec.vehicle, str) else None
        return {"name": spec.name, "description": description, "vehicle": vehicle, **{name: fact(spec) for name, fact in facts.items()}}

    @router.get("/{file_id}")
    def get_document(file_id: str, workspace: WorkspaceDep) -> dict[str, Any]:
        return _document(file_id, _read(model, workspace.find(kind, file_id), workspace))

    @router.put("/{file_id}")
    def save_document(file_id: str, body: DocumentBody, workspace: WorkspaceDep) -> dict[str, Any]:
        """The comment at the top of the file survives; others do not."""
        spec = validate(model, body.spec)
        path = workspace.files(kind).get(file_id)
        workspace.save(kind, file_id, ((_comment(path) if path else "") + spec.to_yaml()).encode())
        return _document(file_id, spec)

    @router.post("", status_code=201)
    def create_document(body: NewDocument, workspace: WorkspaceDep) -> dict[str, Any]:
        spec = validate(model, body.spec)
        path = workspace.create(kind, body.id or slug(spec.name, kind), spec.to_yaml().encode())
        return _document(path.stem, spec)

    @router.delete("/{file_id}")
    def delete_document(file_id: str, workspace: WorkspaceDep) -> dict[str, str]:
        workspace.trash(workspace.find(kind, file_id))
        return {"id": file_id}

    return router


def _document(file_id: str, spec: Spec) -> dict[str, Any]:
    return {"id": file_id, "spec": spec.model_dump(mode="json", by_alias=True)}


def _comment(path: Path) -> str:
    return _COMMENT.match(path.read_text(encoding="utf-8")).group()


def _read(model: type[S], path: Path, workspace: Workspace) -> S:
    spec = validate(model, read_document(path))
    absolute_paths(spec, [path.parent, workspace.folder("vehicles"), workspace.root])
    if isinstance(spec.vehicle, str):
        name = PurePosixPath(spec.vehicle)
        vehicle_id = name.stem if name.suffix in SUFFIXES else name.name
        if vehicle_id in workspace.files("vehicles"):
            spec.vehicle = vehicle_id
    return spec
