"""Policies on their way to the flight computer, and the flight computer's code in the simulator."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ...runs import Run, RunStore, json_safe
from ...spec import MissionSpec
from ..configs import ConfigError
from ..deps import StoreDep, WorkspaceDep
from ..workspace import Workspace

router = APIRouter(prefix="/deploy")


class ExportRequest(BaseModel):
    run: str | None = None
    checkpoint: str | None = None
    target: Literal["cpp", "onnx", "torchscript"] = "cpp"
    class_name: str = Field("PolicyController", pattern=r"^[A-Z][A-Za-z0-9]*$", max_length=60)


class RehearsalRequest(BaseModel):
    run: str
    flight: int = Field(0, ge=0)


@router.get("/firmware")
def get_firmware() -> dict[str, Any]:
    from ...deploy.firmware import firmware_status

    return asdict(firmware_status())


@router.post("/export")
def export(body: ExportRequest, workspace: WorkspaceDep, store: StoreDep) -> dict[str, Any]:
    from ...deploy.export import export_policy

    checkpoint = _checkpoint(body, workspace, store)
    with _answered("checkpoint" if body.run is None else "run"):
        result = export_policy(checkpoint, body.target, class_name=body.class_name)
    return json_safe({"files": [_file(name, data) for name, data in result.files.items()], "report": result.report})


@router.post("/rehearsal")
def rehearsal(body: RehearsalRequest, store: StoreDep) -> dict[str, Any]:
    from ...deploy.rehearsal import rehearse
    from ...sim.result import COMPUTER_EVENTS

    run = _run(body.run, store)
    if run.info["kind"] != "flight":
        raise ConfigError.at("run", f"{run.id} is not a flight but of the kind {run.info['kind']!r}")
    mission = MissionSpec.model_validate(run.config)
    if body.flight >= mission.flights:
        raise ConfigError.at("flight", f"{run.id} has {mission.flights} flights, numbered from 0")
    with _answered("run"):
        result = rehearse(mission, number=body.flight, store=store)
    return json_safe({
        "moments": [asdict(m) for m in result.moments], "problems": result.problems,
        "events": [asdict(e) for e in result.flight.events if e.name not in COMPUTER_EVENTS], "summary": result.flight.summary,
    })


@contextmanager
def _answered(field: str) -> Iterator[None]:
    """Answers for what can go wrong in ``ember_sim.deploy``: a request it refuses, firmware it cannot find, code that turns out wrong."""
    try:
        yield
    except ValueError as e:
        raise ConfigError.at(field, str(e)) from None
    except FileNotFoundError as e:
        raise HTTPException(501, str(e)) from None
    except RuntimeError as e:
        raise HTTPException(500, str(e)) from None


def _run(run_id: str, store: RunStore) -> Run:
    try:
        return store.get(run_id)
    except KeyError as e:
        raise HTTPException(404, e.args[0]) from None


def _checkpoint(body: ExportRequest, workspace: Workspace, store: RunStore) -> Path:
    """A checkpoint of a run, the best one if none is named, or a .pt file in the workspace."""
    from ...learn.policy import checkpoint_path

    if body.run is None:
        if not body.checkpoint:
            raise ConfigError.at("run", "name a run or a checkpoint")
        file = (workspace.root / body.checkpoint.replace("\0", "")).resolve()
        if file.suffix != ".pt" or not file.is_relative_to(workspace.root) or not file.is_file():
            raise HTTPException(404, f"there is no checkpoint {body.checkpoint!r} in {workspace.root}")
        return file
    run = _run(body.run, store)
    if body.checkpoint is None:
        try:
            return checkpoint_path(run.id, store)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e)) from None
    if body.checkpoint not in run.checkpoints():
        raise HTTPException(404, f"run {run.id} has no checkpoint {body.checkpoint!r}")
    return run.path / "checkpoints" / body.checkpoint


def _file(name: str, data: bytes) -> dict[str, str]:
    """Source code as it is, everything else in base64."""
    if name.endswith((".h", ".cpp")):
        return {"name": name, "text": data.decode()}
    return {"name": name, "base64": base64.b64encode(data).decode()}
