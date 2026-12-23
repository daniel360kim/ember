"""Opens any supported CAD file as a :class:`CadAssembly` in metres."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..geometry.model import TriMesh
from .model import CadAssembly, CadPart, TreeBuilder

_FORMATS = {
    ".step": ("brep", "step"), ".stp": ("brep", "step"), ".iges": ("brep", "iges"), ".igs": ("brep", "iges"), ".brep": ("brep", "brep"),
    ".stl": ("meshes", "stl"), ".obj": ("meshes", "obj"), ".ply": ("meshes", "ply"), ".glb": ("meshes", "glb"), ".3mf": ("meshes", "3mf"),
}


def backend(module: str):
    """Import a submodule that needs a geometry kernel, naming the extra when the kernel is missing."""
    try:
        return importlib.import_module(f".{module}", __package__)
    except ModuleNotFoundError as e:
        raise ImportError(f"working with CAD files needs {e.name!r}, which is not installed; run: pip install 'ember-sim[cad]'") from e


def load_cad(path: str | Path, unit_scale: float | None = None) -> CadAssembly:
    """Read a STEP, IGES, BREP, STL, OBJ, PLY, GLB or 3MF file.

    Args:
        path: the file; its suffix selects the reader.
        unit_scale: metres per file unit. Overrides the unit stated in the file. Without it,
            files that state no unit (STL, OBJ, PLY, BREP) are read as millimetres, with a warning.
    """
    path = Path(path)
    if path.suffix.lower() not in _FORMATS:
        raise ValueError(f"{path.name}: unsupported CAD format; use one of {', '.join(sorted(_FORMATS))}")
    if not path.is_file():
        raise FileNotFoundError(f"CAD file not found: {path}")
    if unit_scale is not None and not unit_scale > 0:
        raise ValueError(f"unit_scale has to be positive, not {unit_scale}")
    module, fmt = _FORMATS[path.suffix.lower()]
    with path.open("rb") as f:
        if fmt != "3mf" and f.read(4) == b"PK\x03\x04":
            raise ValueError(f"{path.name} is a zip archive; unpack it and import the file inside")
    tree = TreeBuilder()
    read = backend(module).read_brep if module == "brep" else backend(module).read_meshes
    parts, unit, warnings = read(path, fmt, tree)
    if unit_scale is not None:
        k = unit_scale / (unit or 1e-3)
        if k != 1.0:
            parts = [_rescale(p, k) for p in parts]
    elif unit is None:
        warnings.append(f"{path.name} does not state its length unit; millimetres were assumed (set unit_scale to the metres per file unit if that is wrong)")
    source = "given" if unit_scale is not None else "file" if unit is not None else "assumed"
    return CadAssembly(path, fmt, unit_scale or unit or 1e-3, source, tree.nodes, parts, warnings)


def _rescale(p: CadPart, k: float) -> CadPart:
    return replace(p, mesh=TriMesh(p.mesh.vertices * k, p.mesh.faces), volume=p.volume * k**3, centroid=np.asarray(p.centroid) * k, inertia_per_mass=p.inertia_per_mass * k**2)
