"""Control loops: how stable they are, their gains along the burn, and quick flights to try them out."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, Response

from ...spec import MissionSpec
from .. import container, loops
from ..configs import ConfigError, buildable
from ..deps import Physics, StoreDep, WorkspaceDep

router = APIRouter(prefix="/control", dependencies=[Physics])


@router.post("/analyze")
def analyze(body: dict[str, Any], workspace: WorkspaceDep, store: StoreDep) -> JSONResponse:
    spec = workspace.complete(loops.LoopSpec, body)
    with _answered():
        return JSONResponse(loops.analyze(spec, store))


@router.post("/gains")
def gains(body: dict[str, Any], workspace: WorkspaceDep, store: StoreDep) -> JSONResponse:
    spec = workspace.complete(loops.LoopSpec, body)
    with _answered():
        return JSONResponse(loops.gains(spec, store))


@router.post("/try")
def try_out(body: dict[str, Any], workspace: WorkspaceDep, store: StoreDep) -> Response:
    """A flight as from a run, without its start-up time and without a trace on the disk."""
    mission = workspace.complete(MissionSpec, body)
    if mission.flights != 1:
        raise ConfigError.at("flights", "only one flight can be tried at a time; start a run for more")
    with _answered():
        return Response(container.flight_message(loops.fly(mission, store)), media_type=container.MEDIA_TYPE)


@contextmanager
def _answered() -> Iterator[None]:
    """What cannot be built is the fault of the request. Code that cannot be compiled or integrated is not."""
    try:
        with buildable():
            yield
    except RuntimeError as e:
        raise HTTPException(500, str(e)) from None
