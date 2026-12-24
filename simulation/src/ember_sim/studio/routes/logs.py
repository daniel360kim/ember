"""Flight logs: kept in the workspace, and shown the way a calibration will read them.

The id of a log is its file name with the suffix. Every answer about one is

    id, path        the path relative to the workspace, as ``log`` of a calibration takes it
    columns         titles of its columns; for a recording of the Ember rocket the quantities in it
    preview         the first rows as they are in the file
    guesses, scales what the columns probably are, in the form of ``CalibrationSpec.columns`` and ``scales``
    signals         by quantity {label, unit, display_unit, display_scale, group, source, rate, noise, time, value}, in SI units and
                    thinned out for a plot, the way down more than the climb, from shortly before liftoff on; time is that of the log
    liftoff, apogee {time, uncertainty, method}, and the time of the highest point; null if there is no launch in it
    notes           what was assumed on the way, [{key, text}]
    problem         {key, text}, why nobody can calibrate with it yet, null if one can. "launch": there are signals, all of them and as the
                    instruments show them, but no launch in them. "columns": the titles do not say what is what. Else "other"
    quantities      what a column can be assigned to, {name: {label, unit, group}}
    simulated       {vehicle, parameters} of a log that ``example_log`` has made, null for any other: the episode parameters that a
                    calibration should find
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from fastapi import APIRouter, UploadFile
from pydantic import BaseModel, Field

from ...core.notes import Note
from ...runs import json_safe
from ..configs import buildable
from ..deps import Physics, WorkspaceDep
from ..example_log import ExampleSpec, example_log, simulated
from ..uploads import stored
from ..workspace import NotFound, Workspace, modified

router = APIRouter(prefix="/logs", dependencies=[Physics])

_POINTS = 600           # of a signal in a plot
_BEFORE = 5.0           # s before liftoff that are shown
_CLIMB = 1.2            # of the time from liftoff to the highest point that belongs to the climb in a plot


class Reading(BaseModel):
    """How to read a log; what is left out is guessed."""

    columns: dict[str, str] = Field(default_factory=dict)
    scales: dict[str, float] = Field(default_factory=dict)
    time_offset: float | None = None


@router.get("")
def list_logs(workspace: WorkspaceDep) -> list[dict[str, Any]]:
    return [{"id": path.name, "path": _relative(path, workspace), "modified": modified(path), "size": path.stat().st_size, "simulated": simulated(path)}
            for path in _files(workspace)]


@router.post("", status_code=201)
def upload_log(file: UploadFile, workspace: WorkspaceDep) -> dict[str, Any]:
    from ...sysid.flightlog import SUFFIXES

    with stored(file, SUFFIXES) as path:
        with buildable():
            answer = _describe(path, Reading())
        saved = workspace.create("logs", path.stem, path.read_bytes(), (path.suffix,))
    return {"id": saved.name, "path": _relative(saved, workspace), **answer}


@router.post("/example", status_code=201)
def make_example(body: dict[str, Any], workspace: WorkspaceDep) -> dict[str, Any]:
    """The log of a simulated flight that differs in a known way from what the vehicle and the weather in ``body`` say. A second one just like it is not kept."""
    spec = workspace.complete(ExampleSpec, body)
    with buildable():
        log = example_log(spec, base_dir=workspace.folder("vehicles"))
    name = Path(log.name)
    path = next((p for p in _files(workspace) if p.stem.startswith(name.stem) and p.read_bytes() == log.data), None) or workspace.create("logs", name.stem, log.data, (name.suffix,))
    return {"id": path.name, "path": _relative(path, workspace), **_describe(path, Reading())}


@router.post("/{log_id}")
def read_log(log_id: str, body: Reading, workspace: WorkspaceDep) -> dict[str, Any]:
    """The same for a log that is already here, with these columns."""
    path = _find(log_id, workspace)
    with buildable():
        return {"id": path.name, "path": _relative(path, workspace), **_describe(path, body)}


@router.delete("/{log_id}")
def delete_log(log_id: str, workspace: WorkspaceDep) -> dict[str, str]:
    workspace.trash(_find(log_id, workspace))
    return {"id": log_id}


def _find(log_id: str, workspace: Workspace) -> Path:
    if (path := next((p for p in _files(workspace) if p.name == log_id), None)) is None:
        raise NotFound(f"there is no log {log_id!r} in {workspace.folder('logs')}")
    return path


def _files(workspace: Workspace) -> list[Path]:
    from ...sysid.flightlog import SUFFIXES

    folder = workspace.folder("logs")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES and not p.name.startswith(".")) if folder.is_dir() else []


def _relative(path: Path, workspace: Workspace) -> str:
    return path.relative_to(workspace.root).as_posix()


def _describe(path: Path, how: Reading) -> dict[str, Any]:
    """Raises NotALog if there is no way to read the file. A log without a launch, or with wrong columns, is described as far as possible."""
    from ...sysid import flightlog
    from ...sysid.quantities import QUANTITIES, NoLaunch, NotALog, UnclearColumns
    from ...sysid.tables import guess_columns, read_table

    quantities = {name: {"label": q.label, "unit": q.unit, "group": q.group} for name, q in QUANTITIES.items()}
    answer: dict[str, Any] = {"columns": [], "preview": [], "guesses": {}, "scales": {}, "signals": {}, "liftoff": None, "apogee": None, "notes": [], "problem": None,
                              "quantities": quantities, "simulated": simulated(path)}
    if not flightlog.is_recording(path):
        table = read_table(path)
        guess = guess_columns(table)
        answer.update(columns=table.titles, preview=table.preview, guesses=guess.columns, scales=guess.scales, notes=_plain(guess.notes))
    try:
        log = flightlog.read_signals(path, how.columns, how.scales)
    except NotALog:
        raise
    except ValueError as e:
        return {**answer, "problem": asdict(Note("columns" if isinstance(e, UnclearColumns) else "other", str(e)))}
    begin, climbed = -np.inf, np.inf
    try:
        flightlog.count_from_liftoff(log, how.time_offset)
        liftoff, apogee = log.liftoff.time, flightlog.apogee_time(log.signals)
        begin, climbed = liftoff - _BEFORE, liftoff + _CLIMB * (apogee - liftoff)
        answer.update(liftoff=asdict(log.liftoff), apogee=apogee)
    except NoLaunch as e:
        answer.update(problem=asdict(Note("launch", str(e))))
    signals = {name: _signal(s.between(begin, np.inf), name, climbed) for name, s in log.signals.items()}
    return json_safe({**answer, "columns": answer["columns"] or list(log.signals), "signals": signals, "notes": _plain(log.notes)})


def _plain(notes: Sequence[Note]) -> list[dict[str, str]]:
    return [asdict(note) for note in notes]


def _signal(signal: Any, name: str, climbed: float) -> dict[str, Any]:
    """A parachute takes ten times as long as the climb, which is what a calibration looks at. So no more than half of the points are later than ``climbed``."""
    from ...sysid.flightlog import noise_level
    from ...sysid.quantities import QUANTITIES

    climb, all_of_it = int(np.searchsorted(signal.time, climbed)), len(signal.time)
    late = min(all_of_it - climb, _POINTS // 2)
    shown = np.concatenate([np.linspace(0, climb - 1, min(climb, _POINTS - late)), np.linspace(climb, all_of_it - 1, late)]).round().astype(int)
    return {**{k: v for k, v in asdict(QUANTITIES[name]).items() if k != "components"}, "source": signal.source, "rate": signal.rate, "noise": noise_level(signal),
            "time": signal.time[shown], "value": signal.value[shown]}
