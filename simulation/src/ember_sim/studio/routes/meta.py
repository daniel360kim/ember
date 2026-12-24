"""What this installation can do, and the registries the forms and charts are built from."""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from fastapi import APIRouter
from pydantic.json_schema import GenerateJsonSchema

from ...core.param_defs import PARAMS
from ...jobs import JOBS
from ...sim.result import CHANNELS
from ...spec import FINISHES, MATERIALS, VehicleSpec
from ..deps import Physics, StoreDep, WorkspaceDep
from ..tools import TOOLS, torch_info

router = APIRouter()

#: Name of a configuration document to its model; most are named like the job they configure.
DOCUMENTS = {"vehicle": VehicleSpec, **{{"flight": "mission", "train": "training"}.get(kind, kind): model for kind, (model, _) in JOBS.items()}}


class _WithComputedDefaults(GenerateJsonSchema):
    """Also reports defaults that come from a factory; a form needs them to fill a new document."""

    def get_default_value(self, schema: Any) -> Any:
        if "default_factory" in schema and not schema.get("default_factory_takes_data"):
            return schema["default_factory"]()
        return super().get_default_value(schema)


@router.get("/meta", dependencies=[Physics])
def meta(workspace: WorkspaceDep, store: StoreDep) -> dict[str, Any]:
    torch = torch_info()
    return {
        "version": package_version(), "torch": torch["version"], "devices": torch["devices"],
        "workspace": str(workspace.root), "runs": str(store.root),
        "tools": {t.name: t.found for t in TOOLS},
    }


def package_version() -> str:
    try:
        return version("ember-sim")
    except PackageNotFoundError:
        return "development"  # run from a checkout that is only on the import path


@router.get("/schemas")
@lru_cache(maxsize=1)
def schemas() -> dict[str, Any]:
    return {name: model.model_json_schema(schema_generator=_WithComputedDefaults) for name, model in DOCUMENTS.items()}


@router.get("/channels")
def channels() -> dict[str, Any]:
    return {name: asdict(channel) for name, channel in CHANNELS.items()}


@router.get("/parameters")
def parameters() -> list[dict[str, Any]]:
    return [asdict(p) for p in PARAMS]


@router.get("/materials")
def materials() -> dict[str, Any]:
    return {
        "materials": [m.model_dump() for m in MATERIALS.values()],
        "finishes": [{"name": name, "roughness": height} for name, height in FINISHES.items()],
    }
