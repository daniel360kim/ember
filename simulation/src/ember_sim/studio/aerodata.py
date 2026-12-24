"""Aerodynamic samples in a workspace: what flow solutions found, and the databases vehicles fly with.

A vehicle names its database by file. To put the result of a run to use it is copied into
``configs/aero`` under the id of the run, so the vehicle still flies after the run was deleted and
the numbers can be traced back to it. A sample here is an ``aero.database.AeroPoint`` with the two
quantities people look at, the normal-force slope and the centre of pressure, worked out.
"""

from __future__ import annotations

import json
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..runs import Run, RunStore
from .workspace import NotFound, Workspace, modified

SUFFIXES = (".json",)

#: rad; closer to zero incidence, slope and centre of pressure are a quotient of two small numbers.
_TILTED = np.radians(0.25)
_COEFFICIENTS = ("ca", "cn", "cm", "cy", "cl")


def run_database(run: Run) -> Path:
    path = run.path / "artifacts" / "database.json"
    if not path.is_file():
        raise NotFound(f"run {run.id} has no aerodynamic database")
    return path


def database_file(name: str, workspace: Workspace, store: RunStore) -> Path:
    """An aerodynamic database by its file in configs/aero, or by the run that computed it."""
    try:
        run = store.get(name)
    except KeyError:
        return workspace.find("aero", name, SUFFIXES)
    return run_database(run)


def describe_database(path: Path) -> dict[str, Any]:
    """``file`` is what a vehicle has to say in ``aero.database`` to use it."""
    entry = {"id": path.stem, "file": f"../aero/{path.name}", "modified": modified(path)}
    try:
        return {**entry, **_database(path, path.stat().st_mtime_ns)}
    except (ValueError, LookupError, TypeError, OSError) as e:  # one damaged file must not hide the others
        return {**entry, "error": str(e) or type(e).__name__}


def describe_run(run: Run) -> dict[str, Any]:
    """Settings and results of an aero run, also while it is still at work.

    ``samples`` are those of its database or, as long as there is none, of its converged solutions.
    ``failures`` are the conditions that the solver could not solve, and why.
    """
    entry = {"id": run.id, "solutions": [], "failures": [], "samples": [], "database": False, "geometry": None, "ref_diameter": None}
    try:
        entry |= _setup(run.path)
        stored = run.path / "artifacts" / "database.json"
        if stored.is_file():
            found = _database(stored, stored.stat().st_mtime_ns)
            entry |= {"database": True, "geometry": found["geometry"], "ref_diameter": found["ref_diameter"], "samples": found["samples"]}
        else:
            entry["geometry"], entry["ref_diameter"] = _shape(run.path)
        entry["solutions"], entry["failures"] = _solutions(run, entry["ref_diameter"]), _failures(run)
        if not entry["database"]:
            entry["samples"] = [s for s in entry["solutions"] if s["converged"] is not False]
    except (ValueError, LookupError, TypeError, OSError) as e:
        entry["error"] = str(e) or type(e).__name__
    return entry


@lru_cache(maxsize=256)
def _database(path: Path, _changed: int) -> dict[str, Any]:
    from ..aero import AeroDatabase

    db = AeroDatabase.load(path)
    return {
        "geometry": db.geometry, "ref_diameter": db.ref_diameter, "description": db.description,
        "samples": [_sample(vars(p), db.ref_diameter) for p in db.points],
    }


def _sample(values: Mapping[str, Any], diameter: float | None) -> dict[str, Any]:
    from ..aero.correction import is_inviscid

    alpha, cn, cm = (float("nan") if values[k] is None else float(values[k]) for k in ("alpha", "cn", "cm"))
    tilted = alpha > _TILTED and abs(cn) > 1e-6
    return {
        **{k: values.get(k) for k in ("mach", "alpha", "phi", *_COEFFICIENTS, "reynolds", "source")},
        "altitude": values.get("altitude", 0.0), "power_on": values.get("power_on", False),
        "viscous": not is_inviscid(values["source"], values.get("meta") or values.get("info") or {}),
        "cn_alpha": cn / alpha if tilted else None,
        "cp": diameter * cm / cn if tilted and diameter else None,
    }


@lru_cache(maxsize=1024)
def _setup(folder: Path) -> dict[str, Any]:
    """What was asked for. The configuration of a run never changes."""
    config = Run(folder).config
    vehicle = config.get("vehicle")
    fields = ("solver", "machs", "alphas_deg", "phis_deg", "altitude")
    return {"vehicle": vehicle.get("name") if isinstance(vehicle, dict) else vehicle, **{k: config[k] for k in fields if k in config}}


@lru_cache(maxsize=1024)
def _shape(folder: Path) -> tuple[str | None, float | None]:
    """Fingerprint and reference diameter of the vehicle a run was made for."""
    from ..aero import geometry_key
    from ..geometry import build_geometry
    from ..spec import VehicleSpec

    vehicle = Run(folder).config.get("vehicle")
    if not isinstance(vehicle, dict):
        return None, None
    geometry = build_geometry(VehicleSpec.model_validate(vehicle).stages).geometry
    return geometry_key(geometry), geometry.ref_diameter


def _solutions(run: Run, diameter: float | None) -> list[dict[str, Any]]:
    folder = run.path / "artifacts" / "flow"
    files = sorted((p for p in folder.glob("*.npz") if p.stem.isdigit()), key=lambda p: int(p.stem))
    found = []
    for path in files:
        try:
            head = _head(path, path.stat().st_mtime_ns)
        except (zipfile.BadZipFile, EOFError, FileNotFoundError):
            continue  # still being written, or just deleted
        info = head["info"]
        found.append({"n": int(path.stem), **_sample(head, diameter), "converged": info.get("converged"), "warnings": info.get("warnings", [])})
    return found


def _failures(run: Run) -> list[dict[str, Any]]:
    path = run.path / "artifacts" / "flow.json"
    return [entry for entry in json.loads(path.read_bytes()) if "error" in entry] if path.is_file() else []


@lru_cache(maxsize=4096)
def _head(path: Path, _changed: int) -> dict[str, Any]:
    """The numbers of a stored ``FlowSolution`` without its fields, which can be large."""
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["head"]))
