"""Flight logs: kept in the workspace, and shown the way a calibration will read them.

The id of a log is its file name with the suffix. Every answer about one is

    id, path        the path relative to the workspace, as ``log`` of a calibration takes it
    columns         titles of its columns; for a recording of the Ember rocket the quantities in it
    preview         the first rows as they are in the file
    guesses, scales what the columns probably are, in the form of ``CalibrationSpec.columns`` and ``scales``
    signals         by quantity {label, unit, display_unit, display_scale, group, source, rate, noise, time, value}, in SI units and
                    thinned out for a plot, from shortly before liftoff on; time is that of the log
    liftoff, apogee {time, uncertainty, method}, and the time of the highest point; null if there is no launch in it
    notes           what was assumed on the way
    problem         why there are no signals, null if there are
    quantities      what a column can be assigned to, {name: {label, unit, group}}
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, UploadFile
from pydantic import BaseModel, Field

from ...runs import json_safe
from ..configs import buildable
from ..deps import WorkspaceDep
from ..uploads import stored
from ..workspace import NotFound, Workspace, modified

router = APIRouter(prefix="/logs")

_POINTS = 600           # of a signal in a plot
_BEFORE = 5.0           # s before liftoff that are shown


class Reading(BaseModel):
    """How to read a log; what is left out is guessed."""

    columns: dict[str, str] = Field(default_factory=dict)
    scales: dict[str, float] = Field(default_factory=dict)
    time_offset: float | None = None


@router.get("")
def list_logs(workspace: WorkspaceDep) -> list[dict[str, Any]]:
    return [{"id": path.name, "path": _relative(path, workspace), "modified": modified(path), "size": path.stat().st_size} for path in _files(workspace)]


@router.post("", status_code=201)
def upload_log(file: UploadFile, workspace: WorkspaceDep) -> dict[str, Any]:
    from ...sysid.flightlog import SUFFIXES

    with stored(file, SUFFIXES) as path:
        with buildable():
            answer = _describe(path, Reading())
        saved = workspace.create("logs", path.stem, path.read_bytes(), (path.suffix,))
    return {"id": saved.name, "path": _relative(saved, workspace), **answer}


@router.post("/{log_id}")
def read_log(log_id: str, body: Reading, workspace: WorkspaceDep) -> dict[str, Any]:
    """The same for a log that is already here, with these columns."""
    path = next((p for p in _files(workspace) if p.name == log_id), None)
    if path is None:
        raise NotFound(f"there is no log {log_id!r} in {workspace.folder('logs')}")
    with buildable():
        return {"id": path.name, "path": _relative(path, workspace), **_describe(path, body)}


def _files(workspace: Workspace) -> list[Path]:
    from ...sysid.flightlog import SUFFIXES

    folder = workspace.folder("logs")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES and not p.name.startswith(".")) if folder.is_dir() else []


def _relative(path: Path, workspace: Workspace) -> str:
    return path.relative_to(workspace.root).as_posix()


def _describe(path: Path, how: Reading) -> dict[str, Any]:
    """Raises NotALog if there is no way to read the file. A log without a launch, or with wrong columns, is described as far as possible."""
    from ...sysid import flightlog
    from ...sysid.quantities import QUANTITIES, NotALog
    from ...sysid.tables import guess_columns, read_table

    quantities = {name: {"label": q.label, "unit": q.unit, "group": q.group} for name, q in QUANTITIES.items()}
    answer: dict[str, Any] = {"columns": [], "preview": [], "guesses": {}, "scales": {}, "signals": {}, "liftoff": None, "apogee": None, "notes": [], "problem": None,
                              "quantities": quantities}
    if not flightlog.is_recording(path):
        table = read_table(path)
        guess = guess_columns(table)
        answer.update(columns=table.titles, preview=table.preview, guesses=guess.columns, scales=guess.scales, notes=guess.notes)
    try:
        log = flightlog.read_log(path, how.columns, how.scales, how.time_offset)
    except NotALog:
        raise
    except ValueError as e:
        return {**answer, "problem": str(e)}
    signals = {name: _signal(s.between(log.liftoff.time - _BEFORE, np.inf), name) for name, s in log.signals.items()}
    return json_safe({**answer, "columns": answer["columns"] or list(log.signals), "signals": signals, "liftoff": asdict(log.liftoff),
                      "apogee": flightlog.apogee_time(log.signals), "notes": log.notes or answer["notes"]})


def _signal(signal: Any, name: str) -> dict[str, Any]:
    from ...sysid.flightlog import noise_level
    from ...sysid.quantities import QUANTITIES

    shown = np.unique(np.linspace(0, len(signal.time) - 1, min(_POINTS, len(signal.time))).round().astype(int))
    return {**{k: v for k, v in asdict(QUANTITIES[name]).items() if k != "components"}, "source": signal.source, "rate": signal.rate, "noise": noise_level(signal),
            "time": signal.time[shown], "value": signal.value[shown]}
