"""Reads triangle meshes (STL, OBJ, PLY, GLB, 3MF) and turns them into solids.

Every connected closed surface becomes one part, except that a surface inside another one is
the wall of a cavity. Small defects are repaired and reported; a surface that stays open has no
volume and is kept as a thin sheet.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, reduce
from pathlib import Path

import numpy as np
import trimesh

from ..geometry.model import TriMesh
from .model import CadPart, TreeBuilder, check_size
from .report import listed
from .threemf import PlacedMesh, read_3mf
from .triangles import (
    bodies, compact, consistent_winding, encloses, face_normals, fill_small_holes, is_closed, open_edges, sheet_properties, solid_properties, unique_faces, weld,
)

_OBJ_OPTIONS = {"split_objects": True, "split_groups": True, "group_material": False}


@dataclass
class _Surface:
    vertices: np.ndarray
    faces: np.ndarray
    closed: bool
    volume: float = 0.0
    filled: bool = False    # small holes were closed
    flipped: bool = False   # normals pointed inward
    assumed: bool = False   # surfaces inside were wound like solids but taken for cavities

    @cached_property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(0), self.vertices.max(0)

    def joined(self, other: "_Surface") -> "_Surface":
        """Both surfaces as one."""
        return _Surface(np.vstack([self.vertices, other.vertices]), np.vstack([self.faces, other.faces + len(self.vertices)]),
                        self.closed and other.closed, self.volume + other.volume, self.filled or other.filled, self.flipped or other.flipped,
                        self.assumed or other.assumed)


def read_meshes(path: Path, fmt: str, tree: TreeBuilder) -> tuple[list[CadPart], float | None, list[str]]:
    """Parts in metres (assuming millimetres when the file has no unit), its unit or None, warnings."""
    read, unit = read_3mf(path) if fmt == "3mf" else _read_with_trimesh(path, fmt)
    if any(len(s.faces) and not 0 <= s.faces.min() <= s.faces.max() < len(s.vertices) for s in read):
        raise ValueError(f"{path.name} is damaged: a triangle has a corner that is not in the file")
    shapes = [(s, whole) for s, whole in map(_without_lost_corners, read) if len(s.faces)]
    if not shapes:
        raise ValueError(f"{path.name} contains no triangles")
    scale = unit if unit is not None else 1e-3
    root = tree.add([path.stem], None, path.stem) if len(shapes) > 1 else None
    parts: list[CadPart] = []
    named: dict[str, _Surface] = {}
    incomplete = []
    for shape, whole in shapes:
        node = tree.add([shape.name], root, path.stem)
        incomplete += [] if whole else [node]
        surfaces = _solids(shape.vertices * scale, shape.faces)
        for k, s in enumerate(surfaces, start=1):
            name = node if len(surfaces) == 1 else tree.add([f"{node} body {k}"], node, "body")
            named[name] = s
            _, centroid, inertia = (solid_properties if s.closed else sheet_properties)(s.vertices, s.faces)
            parts.append(CadPart(name, TriMesh(s.vertices, s.faces), s.volume, centroid, inertia, s.closed, shape.color))
    notes = (
        ("small holes in the mesh were closed", lambda s: s.filled),
        ("the normals pointed inward and were flipped", lambda s: s.flipped),
        ("closed surfaces inside were taken for the walls of cavities, not for solids within a solid", lambda s: s.assumed),
        ("the surface is open, so there is no volume", lambda s: not s.closed),
    )
    affected = [("triangles with a corner at no finite position were left out", incomplete)]
    affected += [(text, [name for name, s in named.items() if applies(s)]) for text, applies in notes]
    return parts, unit, [f"{listed(names)}: {text}" for text, names in affected if names]


def _without_lost_corners(shape: PlacedMesh) -> tuple[PlacedMesh, bool]:
    """The mesh without triangles that have a NaN or infinite coordinate, and whether it had none."""
    kept = shape.faces[np.isfinite(shape.vertices).all(axis=1)[shape.faces].all(axis=1)]
    whole = len(kept) == len(shape.faces)
    return shape if whole else replace(shape, faces=kept), whole


def _read_with_trimesh(path: Path, fmt: str) -> tuple[list[PlacedMesh], float | None]:
    try:
        scene = trimesh.load_scene(path, file_type=fmt, **(_OBJ_OPTIONS if fmt == "obj" else {}))
    except Exception as e:  # trimesh raises whatever its many parsers raise
        raise ValueError(f"{path.name} is not a readable {fmt.upper()} file ({e})") from e
    shapes, triangles = [], 0
    for node in sorted(scene.graph.nodes_geometry):
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        if not isinstance(mesh, trimesh.Trimesh):
            continue
        triangles += len(mesh.faces)
        check_size(path.name, len(shapes), triangles)       # a scene can hold the same mesh many times
        faces = np.asarray(mesh.faces, np.int64)
        name = "" if node == path.name else node
        shapes.append(PlacedMesh(name, _color(mesh), trimesh.transform_points(mesh.vertices, transform), faces if np.linalg.det(transform[:3, :3]) > 0 else faces[:, ::-1]))
    unit = trimesh.units.unit_conversion(scene.units, "meters") if scene.units else None
    return shapes, unit


def _color(mesh: trimesh.Trimesh) -> str | None:
    if not mesh.visual.defined:
        return None
    rgba = mesh.visual.material.main_color if mesh.visual.kind == "texture" else mesh.visual.main_color
    return "#{:02X}{:02X}{:02X}".format(*rgba[:3])


def _solids(vertices: np.ndarray, faces: np.ndarray) -> list[_Surface]:
    """Closed bodies, largest first, with their cavities attached, then everything open as one.

    Files do not agree on how the wall of an enclosed cavity is wound, so nesting decides: the
    space between a closed surface and one inside it is material, the space inside that is not.
    """
    vertices, faces = _weld_until_closed(vertices, faces)
    label = bodies(vertices, faces)
    surfaces = [_repair(*compact(vertices, faces[label == k])) for k in range(label.max() + 1)]
    closed = sorted((s for s in surfaces if s.closed and s.volume != 0.0), key=lambda s: -abs(s.volume))
    outward = [s if s.volume > 0 else _turned(s) for s in closed]
    solids: dict[int, _Surface] = {}                        # by index in ``closed``
    for i, (s, raw) in enumerate(zip(outward, closed)):
        around = [j for j in range(i) if _around(outward[j], s)]
        if len(around) % 2:                                 # the last one is the smallest, so it is the host
            solids[around[-1]] = solids[around[-1]].joined(replace(_turned(s), assumed=raw.volume > 0))
        else:
            solids[i] = replace(s, flipped=raw.volume < 0)
    sheets = [s for s in surfaces if not s.closed]
    return sorted(solids.values(), key=lambda s: -s.volume) + ([reduce(_Surface.joined, sheets)] if sheets else [])


def _turned(s: _Surface) -> _Surface:
    """The same surface with its normals the other way."""
    return replace(s, faces=s.faces[:, ::-1], volume=-s.volume)


def _around(outer: _Surface, inner: _Surface) -> bool:
    """Whether a closed surface contains all of another one, judged by points just under some faces of that one.

    Under them, because parts touch: every corner of a bulkhead is on the bore of its tube. Faces at
    the extremes come first: they tell parts that only run into each other from cavities.
    """
    (lo, hi), (low, high) = outer.bounds, inner.bounds
    if (low < lo).any() or (high > hi).any():
        return False
    v, f = inner.vertices, inner.faces
    extreme = np.isin(f, np.concatenate([v.argmin(0), v.argmax(0)])).any(axis=1)
    probes = f[np.concatenate([np.flatnonzero(extreme), np.linspace(0, len(f) - 1, 9).astype(int)])]
    under = v[probes].mean(axis=1) - 1e-4 * np.linalg.norm(high - low) * face_normals(v, probes)[0]
    return all(encloses(outer.vertices, outer.faces, point) for point in under)


def _weld_until_closed(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge coincident vertices, with the smallest tolerance that closes the most edges."""
    size = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    best, fewest = None, np.inf
    for tol in (0.0, 1e-7 * size, 1e-6 * size, 1e-5 * size):
        v, f = weld(vertices, faces, tol)
        f = unique_faces(f)
        missing = len(open_edges(f)) if len(f) else np.inf
        if missing < fewest:
            best, fewest = (v, f), missing
        if fewest == 0:
            break
    return best if best is not None else (vertices, faces)


def _repair(vertices: np.ndarray, faces: np.ndarray) -> _Surface:
    """Make one connected surface closed if only its winding or a few triangles are wrong."""
    filled = 0              # holes
    if not is_closed(faces):
        faces = consistent_winding(faces)
    if not is_closed(faces):
        vertices, faces, filled = fill_small_holes(vertices, faces)
    closed = is_closed(faces)
    return _Surface(vertices, faces, closed, solid_properties(vertices, faces)[0] if closed else 0.0, filled > 0)
