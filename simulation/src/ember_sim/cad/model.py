"""What a CAD file contains: parts with their triangles and mass properties, and the assembly tree."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..geometry.model import TriMesh

# Files may come from anywhere, and a few bytes can place the same part a million times.
MAX_PARTS = 50_000
MAX_TRIANGLES = 5_000_000       # take about 5 GB and two minutes


def check_size(name: str, parts: int, triangles: int = 0) -> None:
    """Refuse a model that is too large to work with, whatever the size of its file."""
    if parts > MAX_PARTS:
        raise ValueError(f"{name} has more than {MAX_PARTS} parts; export only those that matter for the shape and weight")
    if triangles > MAX_TRIANGLES:
        raise ValueError(f"{name} has more than {MAX_TRIANGLES} triangles; simplify the mesh or export it with a coarser tolerance")


@dataclass(frozen=True)
class CadNode:
    """One occurrence of a part or an assembly in the file's tree."""

    name: str                       # unique within the file
    aliases: tuple[str, ...]        # what the file calls it (product, instance); copies share these
    parent: str | None = None       # name of the enclosing assembly


@dataclass
class CadPart:
    """One solid, in metres and in the file's own axes."""

    name: str                       # its node in the tree
    mesh: TriMesh
    volume: float                   # m^3, from the exact surfaces when the file has them, 0 when open
    centroid: np.ndarray            # (3,) m
    inertia_per_mass: np.ndarray    # (3, 3) m^2 about the centroid for uniform density
    closed: bool = True             # False: a surface without thickness, treated as a thin sheet
    color: str | None = None        # "#RRGGBB"

    @property
    def bounds(self) -> np.ndarray:
        """(2, 3) lower and upper corner of the bounding box, m."""
        return np.stack([self.mesh.vertices.min(0), self.mesh.vertices.max(0)])


@dataclass
class CadAssembly:
    source: Path
    format: str                     # "step", "iges", "brep", "stl", ...
    unit_scale: float               # metres per file unit
    unit_source: str                # "file", "given" by the caller, or "assumed" to be millimetres
    nodes: dict[str, CadNode]
    parts: list[CadPart]
    warnings: list[str] = field(default_factory=list)

    @property
    def bounds(self) -> np.ndarray:
        corners = np.stack([p.bounds for p in self.parts])
        return np.stack([corners[:, 0].min(0), corners[:, 1].max(0)])

    def lineage(self, name: str) -> list[CadNode]:
        """The node, then the assemblies around it, innermost first."""
        out = []
        node = self.nodes.get(name)
        while node is not None:
            out.append(node)
            node = self.nodes.get(node.parent) if node.parent else None
        return out


class TreeBuilder:
    """Collects nodes and hands out names that are unique in the file."""

    def __init__(self) -> None:
        self.nodes: dict[str, CadNode] = {}
        self._used: dict[str, int] = {}     # last number given to each name

    def add(self, aliases: list[str], parent: str | None, fallback: str) -> str:
        """Register an occurrence known by ``aliases``, best name first, and return its unique name."""
        known = tuple(dict.fromkeys(a for a in aliases if a))
        name = base = known[0] if known else fallback
        while name in self.nodes:
            self._used[base] = self._used.get(base, 1) + 1
            name = f"{base} {self._used[base]}"
        self.nodes[name] = CadNode(name, known or (base,), parent)
        return name
