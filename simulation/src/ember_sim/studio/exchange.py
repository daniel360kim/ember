"""Vehicles from other formats and to them, for the Studio and the command line."""

from __future__ import annotations

import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from ..spec.vehicle import CadModel, Stage, VehicleSpec
from .configs import SUFFIXES, ConfigError, buildable, read_document, read_vehicle
from .workspace import vehicle_yaml

CAD_SUFFIXES = (".step", ".stp", ".iges", ".igs", ".brep", ".stl", ".obj", ".ply", ".glb", ".3mf")
IMPORT_SUFFIXES = (*SUFFIXES, ".ork", *CAD_SUFFIXES)
EXPORT_FORMATS = ("yaml", "step", "stl", "ork")


@dataclass
class Imported:
    spec: VehicleSpec
    warnings: list[str]         # what could not be carried over exactly, or needs a decision
    report: dict[str, Any]      # what else the file told


@dataclass
class Exported:
    data: bytes
    notes: list[str]            # what the format cannot hold, or holds differently


def import_vehicle(path: Path, keep_cad: Callable[[Path], str], configuration: str | None = None) -> Imported:
    """A vehicle from an Ember, OpenRocket or CAD file.

    Args:
        keep_cad: called with a CAD file once it has proved usable. Returns the name by which
            the vehicle file will refer to it.
        configuration: flight configuration of an OpenRocket design; None takes the one selected in the file.
    """
    suffix = path.suffix.lower()
    if suffix in SUFFIXES:
        spec = read_vehicle(path)
        return Imported(spec, [], {"source": {"format": "Ember 2" if "stages" in read_document(path) else "Ember 1"}})
    if suffix == ".ork":
        from ..io.ork import load_ork

        with buildable():
            spec = load_ork(path, configuration)
        report = dict(spec.metadata)
        return Imported(spec, report.pop("import_warnings", []), report)
    if suffix in CAD_SUFFIXES:
        with buildable():
            report = cad_report(CadModel(file=str(path)))
        spec = VehicleSpec(name=path.stem, stages=[Stage(cad=CadModel(file=keep_cad(path)))])
        return Imported(spec, report.pop("warnings"), report)
    raise ConfigError(f"{path.name} cannot be imported; known are {', '.join(IMPORT_SUFFIXES)}")


def cad_report(model: CadModel, folder: Path | None = None) -> dict[str, Any]:
    """What the importer concluded from a CAD model, and the parts it found. ``folder`` is where relative file names start from."""
    from ..geometry.build import read_cad

    result = read_cad(model, folder)
    parts = [
        {"name": p.name, "inside": p.inside, "mass": p.mass, "cg": p.cg, "material": p.material, "volume": p.volume, "external": p.external, "color": p.color}
        for p in result.parts
    ]
    return {"findings": [asdict(f) for f in result.report.findings], "parts": parts, "transform": result.transform, "warnings": list(result.report.warnings)}


def export_vehicle(spec: VehicleSpec, folder: Path, format: str) -> Exported:
    """The contents of a file in one of ``EXPORT_FORMATS``. ``folder`` is where file names in ``spec`` start from.

    STEP holds the single components, STL the closed outer skin, and .ork opens in OpenRocket.
    """
    if format == "yaml":
        return Exported(vehicle_yaml(spec), [])
    if format not in EXPORT_FORMATS:
        raise ConfigError(f"cannot write {format!r}; known are {', '.join(EXPORT_FORMATS)}")
    with tempfile.TemporaryDirectory(prefix="ember-") as temporary, buildable():
        path = Path(temporary) / f"vehicle.{format}"
        notes: list[str] = []
        if format == "ork":
            from ..io.ork_write import save_ork

            notes = save_ork(spec, path, base_dir=folder)
        elif format == "step":
            from ..cad.export import export_step

            notes = export_step(spec, path)
        else:
            from ..cad.export import export_stl
            from ..geometry import build_geometry, skin_mesh

            export_stl(skin_mesh(build_geometry(spec.stages, base_dir=folder).geometry), path)
        return Exported(path.read_bytes(), notes)
