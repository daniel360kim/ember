"""Vehicles from other formats and to them, for the Studio and the command line."""

from __future__ import annotations

import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..spec.vehicle import CadModel, Stage, VehicleSpec
from .configs import SUFFIXES, ConfigError, buildable, read_vehicle
from .workspace import vehicle_yaml

if TYPE_CHECKING:
    from ..cad import CadResult

CAD_SUFFIXES = (".step", ".stp", ".iges", ".igs", ".brep", ".stl", ".obj", ".ply", ".glb", ".3mf")
IMPORT_SUFFIXES = (*SUFFIXES, ".ork", *CAD_SUFFIXES)
EXPORT_FORMATS = ("yaml", "step", "stl")


@dataclass
class Imported:
    spec: VehicleSpec
    warnings: list[str]         # what could not be carried over exactly, or needs a decision
    report: dict[str, Any]      # what else the file told


def import_vehicle(path: Path, keep_cad: Callable[[Path], str]) -> Imported:
    """A vehicle from an Ember, OpenRocket or CAD file.

    Args:
        keep_cad: called with a CAD file once it has proved usable. Returns the name by which
            the vehicle file will refer to it.
    """
    suffix = path.suffix.lower()
    if suffix in SUFFIXES:
        return Imported(read_vehicle(path), [], {})
    if suffix == ".ork":
        from ..io.ork import load_ork

        with buildable():
            spec = load_ork(path)
        report = dict(spec.metadata)
        return Imported(spec, report.pop("import_warnings", []), report)
    if suffix in CAD_SUFFIXES:
        from ..cad import cad_geometry

        with buildable():
            result = cad_geometry(CadModel(file=str(path)))
        spec = VehicleSpec(name=path.stem, stages=[Stage(cad=CadModel(file=keep_cad(path)))])
        return Imported(spec, result.report.warnings, _cad_report(result))
    raise ConfigError(f"{path.name} cannot be imported; known are {', '.join(IMPORT_SUFFIXES)}")


def _cad_report(result: "CadResult") -> dict[str, Any]:
    parts = [
        {"name": p.name, "inside": p.inside, "mass": p.mass, "cg": p.cg, "material": p.material, "volume": p.volume, "external": p.external, "color": p.color}
        for p in result.parts
    ]
    return {"findings": [asdict(f) for f in result.report.findings], "parts": parts, "transform": result.transform}


def export_vehicle(spec: VehicleSpec, folder: Path, format: str) -> bytes:
    """The contents of a file in one of ``EXPORT_FORMATS``. ``folder`` is where file names in ``spec`` start from.

    STEP holds the single components, STL the closed outer skin.
    """
    if format == "yaml":
        return vehicle_yaml(spec)
    if format not in EXPORT_FORMATS:
        raise ConfigError(f"cannot write {format!r}; known are {', '.join(EXPORT_FORMATS)}")
    from ..cad.export import export_step, export_stl
    from ..geometry import build_geometry, skin_mesh

    with tempfile.TemporaryDirectory(prefix="ember-") as temporary, buildable():
        path = Path(temporary) / f"vehicle.{format}"
        if format == "step":
            export_step(spec, path)
        else:
            export_stl(skin_mesh(build_geometry(spec.stages, base_dir=folder).geometry), path)
        return path.read_bytes()
