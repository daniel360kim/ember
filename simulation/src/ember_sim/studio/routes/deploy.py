"""Policies on their way to the flight computer, and the flight computer's code in the simulator."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator, Literal, Union

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ...runs import Run, RunStore, json_safe
from ...spec import FirmwareSpec, LaunchSpec, MissionSpec, VehicleSpec
from ...spec.base import F, Spec
from .. import container
from ..configs import ConfigError, buildable
from ..deps import Physics, StoreDep, WorkspaceDep
from ..loops import located
from ..workspace import Workspace

router = APIRouter(prefix="/deploy", dependencies=[Physics])


class ExportRequest(BaseModel):
    run: str | None = None
    checkpoint: str | None = None
    target: Literal["cpp", "onnx", "torchscript"] = "cpp"
    class_name: str = Field("PolicyController", pattern=r"^[A-Z][A-Za-z0-9]*$", max_length=60)


class OnBoard(Spec):
    """A flight computer in its rocket."""

    vehicle: Union[str, VehicleSpec] = F(..., "Vehicle file or an inline definition")
    controller: FirmwareSpec = F(doc="What steers: the PID of the firmware with these gains, or a policy", default_factory=FirmwareSpec)


class RehearsalRequest(BaseModel):
    """A mission, or a run that has flown one."""

    mission: dict[str, Any] | None = None
    run: str | None = None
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


@router.post("/check")
def check(body: dict[str, Any], workspace: WorkspaceDep, store: StoreDep) -> dict[str, Any]:
    """What a flight computer does about the launch and about a lean, on the nominal climb of its rocket, and what it could
    make up for in the linkage."""
    from ...deploy.firmware import LINKAGE, FirmwareController, check_launch, check_steering, find_firmware, linkage, mount_problem
    from ...sim.vehicle import compile_vehicle

    spec = workspace.complete(OnBoard, body)
    with buildable():
        controller = located(spec.controller, store)
        vehicle = compile_vehicle(spec.vehicle, launch=LaunchSpec(mode="pad"))
    with _answered("controller"):
        computer = FirmwareController.from_spec(controller, vehicle, dt=1.0 / spec.vehicle.avionics.control_rate)
        launch, answers = check_launch(vehicle, computer.library), check_steering(vehicle, computer)
        folder = find_firmware(controller.source)
        change, problem = linkage(vehicle.gimbal, folder), mount_problem(vehicle.gimbal, folder)
    return json_safe({"launch": {**asdict(launch), "problem": launch.problem}, "answers": [asdict(a) for a in answers],
                      "linkage": change and {"file": LINKAGE.name, **asdict(change)}, "mount": problem})


@router.post("/rehearsal")
def rehearsal(body: RehearsalRequest, workspace: WorkspaceDep, store: StoreDep) -> Response:
    """The flight, as from a run, and what a flier should know about it."""
    from ...deploy.rehearsal import rehearse

    mission = _mission(body, workspace, store)
    if body.flight >= mission.flights:
        raise ConfigError.at("flight", f"there are {mission.flights} flights, numbered from 0")
    with buildable():
        mission = mission.model_copy(update={"controller": located(mission.controller, store)})
    with _answered("controller"):
        result = rehearse(mission, number=body.flight, store=store)
    message = container.flight_message(result.flight, moments=[asdict(m) for m in result.moments], problems=result.problems)
    return Response(message, media_type=container.MEDIA_TYPE)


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


def _mission(body: RehearsalRequest, workspace: Workspace, store: RunStore) -> MissionSpec:
    if body.mission is not None:
        return workspace.complete(MissionSpec, body.mission)
    if body.run is None:
        raise ConfigError.at("mission", "send a mission or name the run of a flight")
    run = _run(body.run, store)
    if run.info["kind"] != "flight":
        raise ConfigError.at("run", f"{run.id} is not a flight but of the kind {run.info['kind']!r}")
    return MissionSpec.model_validate(run.config)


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
