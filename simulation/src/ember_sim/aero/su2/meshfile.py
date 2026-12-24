"""Unstructured meshes and SU2's native file format."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

#: VTK cell type by (dimension of the cell, number of corners).
_VTK = {(1, 2): 3, (2, 3): 5, (2, 4): 9, (3, 4): 10, (3, 5): 14, (3, 6): 13, (3, 8): 12}


class MeshingError(ValueError):
    """There is no mesh for this shape; the message says why."""


@dataclass
class Mesh:
    """Cells and named boundaries.

    Coordinates are the flow axes of ``case``: x downstream from the nose tip, metres. In two
    dimensions the second coordinate is the radius.
    """

    points: np.ndarray                      # (N, 2) or (N, 3)
    cells: list[np.ndarray]                 # one array (M, corners) per cell type, node numbers
    markers: dict[str, list[np.ndarray]]    # boundary name -> faces, one array per face type
    titles: dict[str, str] = field(default_factory=dict)  # solid boundary -> segment or fin set it belongs to
    notes: list[str] = field(default_factory=list)      # what the user should know about its shape

    @property
    def dim(self) -> int:
        return self.points.shape[1]

    @property
    def cell_count(self) -> int:
        return sum(len(c) for c in self.cells)

    def merged(self, groups: Mapping[str, Sequence[str]]) -> "Mesh":
        """The same mesh with every group of boundaries joined into one."""
        gone = {name for names in groups.values() for name in names}
        markers = {name: faces for name, faces in self.markers.items() if name not in gone}
        for name, names in groups.items():
            faces = [f for n in names for f in self.markers[n]]
            markers[name] = [np.concatenate([f for f in faces if f.shape[1] == k]) for k in sorted({f.shape[1] for f in faces})]
        return Mesh(self.points, self.cells, markers)

    def write(self, path: Path) -> None:
        """Write SU2's text format."""
        with open(path, "w", encoding="ascii") as f:
            f.write(f"NDIME= {self.dim}\nNELEM= {self.cell_count}\n")
            for c in self.cells:
                _write_cells(f, c, self.dim)
            f.write(f"NPOIN= {len(self.points)}\n")
            np.savetxt(f, self.points, fmt="%.16e")
            f.write(f"NMARK= {len(self.markers)}\n")
            for name, faces in self.markers.items():
                f.write(f"MARKER_TAG= {name}\nMARKER_ELEMS= {sum(len(e) for e in faces)}\n")
                for e in faces:
                    _write_cells(f, e, self.dim - 1)

    def save(self, path: Path) -> None:
        """Write a compact copy that :meth:`load` reads back."""
        arrays = {f"c{i}": c for i, c in enumerate(self.cells)}
        arrays |= {f"m{i}/{name}": e for name, faces in self.markers.items() for i, e in enumerate(faces)}
        np.savez_compressed(path, points=self.points, titles=json.dumps(self.titles), notes=json.dumps(self.notes), **arrays)

    @classmethod
    def load(cls, path: Path) -> "Mesh":
        with np.load(path) as z:
            markers: dict[str, list[np.ndarray]] = {}
            for key in z.files:
                if "/" in key:
                    markers.setdefault(key.split("/", 1)[1], []).append(z[key])
            return cls(z["points"], [z[k] for k in z.files if k[0] == "c"], markers, json.loads(str(z["titles"])), json.loads(str(z["notes"])))


def _write_cells(f, cells: np.ndarray, dim: int) -> None:
    np.savetxt(f, np.column_stack([np.full(len(cells), _VTK[dim, cells.shape[1]]), cells]), fmt="%d")
