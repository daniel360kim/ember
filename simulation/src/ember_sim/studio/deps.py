"""What an endpoint can ask for by annotating a parameter."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException
from starlette.requests import HTTPConnection

from ..runs import Run, RunStore
from .cad_reader import CadReader
from .live import RunIndex
from .preview import Previews
from .processes import JobRunner
from .workspace import Workspace


def _workspace(connection: HTTPConnection) -> Workspace:
    return connection.app.state.workspace


def _store(connection: HTTPConnection) -> RunStore:
    return connection.app.state.runs


def _index(connection: HTTPConnection) -> RunIndex:
    return connection.app.state.index


def _jobs(connection: HTTPConnection) -> JobRunner:
    return connection.app.state.jobs


def _previews(connection: HTTPConnection) -> Previews:
    return connection.app.state.previews


def _cad_reader(connection: HTTPConnection) -> CadReader:
    return connection.app.state.cad_reader


def _physics(connection: HTTPConnection) -> None:
    connection.app.state.previews.wait()


#: For routes that use the physics. The server begins to load it when it starts, and two threads must not do that at once.
Physics = Depends(_physics)
WorkspaceDep = Annotated[Workspace, Depends(_workspace)]
StoreDep = Annotated[RunStore, Depends(_store)]
IndexDep = Annotated[RunIndex, Depends(_index)]
JobsDep = Annotated[JobRunner, Depends(_jobs)]
PreviewsDep = Annotated[Previews, Depends(_previews)]
CadReaderDep = Annotated[CadReader, Depends(_cad_reader)]


def _run(run_id: str, store: StoreDep) -> Run:
    try:
        return store.get(run_id)
    except KeyError as e:
        raise HTTPException(404, e.args[0]) from None


#: The run named by ``{run_id}`` in the path
RunDep = Annotated[Run, Depends(_run)]
