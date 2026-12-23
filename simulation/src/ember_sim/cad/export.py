"""Writes parametric designs as CAD files.

A STEP file holds one named solid per component, grouped by stage: revolved noses, tubes and
transitions with their walls, fins with their sections, and simple shapes for the parts inside.
Its axes are those of the body frame, in millimetres.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Sequence

import numpy as np

from ..geometry import build_geometry, component_names
from ..geometry.model import TriMesh
from ..spec.vehicle import Stage, VehicleSpec
from .load import backend


def export_step(design: VehicleSpec | Sequence[Stage], path: str | Path) -> list[str]:
    """Write the stages, uppermost first, as a STEP assembly of exact surfaces.

    Returns one sentence for everything that is missing from the file or simplified in it.
    """
    name, stages = (design.name, design.stages) if isinstance(design, VehicleSpec) else ("rocket", list(design))
    for stage in stages:
        if stage.cad is not None:
            raise ValueError(f"stage {stage.name!r} is a CAD model already ({stage.cad.file}); export_step writes stages made of components")
    solids = backend("solids")
    built = build_geometry(stages)
    groups, notes = [], []
    for stage, names in zip(stages, component_names(stages)):
        parts, more = solids.stage_solids(stage, names, built)
        groups.append((stage.name, parts))
        notes += more
    solids.write_step(name, groups, Path(path))
    return notes


def export_stl(mesh: TriMesh, path: str | Path) -> None:
    """Write a mesh as binary STL in millimetres, the unit slicers and CAD programs assume."""
    corners = 1e3 * mesh.vertices[mesh.faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    facets = np.zeros(len(corners), [("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    facets["normal"] = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    facets["corners"] = corners
    Path(path).write_bytes(b"Ember, millimetres, +z toward the nose".ljust(80) + struct.pack("<I", len(facets)) + facets.tobytes())
