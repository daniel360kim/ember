"""Mesh of the air around a vehicle in three dimensions.

The skin comes as triangles (``surface``). For viscous flow layers of prisms grow on it. Around that
the symmetry plane and a distant sphere are meshed, which closes the boundary, and tetrahedra fill
the space between.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .gmsh_session import gmsh_session
from .meridian import BASE, FAR, Layers
from .meshfile import Mesh, MeshingError
from .prisms import grid_lines, prisms
from .surface import Surface

SYMMETRY = "symmetry"

_GROWTH = 0.2               # increase of cell size per unit distance from the skin
_WAKE = 0.07                # cell size in the dead air behind the base, over its diameter
_SHEAR = 0.025              # the same in the layer between it and the outer flow, where that leaves the rim
_SHEAR_GROWTH = 0.03        # increase of that per unit length downstream


@dataclass(frozen=True)
class Spread:
    """Cell size in the air: that of the nearest point of the inner surface, plus ``growth`` times the distance."""

    points: np.ndarray      # (N, 3) of the inner surface
    size: np.ndarray        # (N,) m
    growth: float
    largest: float          # m
    base: tuple[float, float, float] | None     # station and diameter of the base, and what its cell sizes are divided by


@dataclass(frozen=True)
class Outer:
    """Shape of the far field: a sphere, or half of one."""

    centre: float           # x, m
    radius: float
    half: bool


def space_mesh(skin: Surface, length: float, half: bool, layers: Layers | None = None, *, refine: float = 1.0, far: float = 15.0) -> Mesh:
    """Prisms on the skin and tetrahedra out to a sphere of ``far`` body lengths.

    Every patch of the skin becomes a boundary. Without ``layers`` the tetrahedra start at the skin.
    """
    n = len(skin.points)
    points, cells, side = skin.points, [], None
    if layers is not None:
        size, rim = _vertex_sizes(skin), half & (skin.points[:, 1] == 0.0)
        rim_edges = np.concatenate([np.column_stack([loop, np.roll(loop, -1)]) for loop in rim_loops(skin)]) if half else np.zeros((0, 2), int)
        lines = grid_lines(skin.points, skin.triangles, size, layers, rim)
        points, wedges, side = prisms(skin.points, skin.triangles, lines, rim_edges)
        cells.append(wedges)
    inner = replace(skin, points=points[-n:])       # what the tetrahedra start from
    outer = Outer(0.5 * length, far * length, half)
    spread = Spread(inner.points, _vertex_sizes(inner), _GROWTH / refine**0.5, 0.25 * outer.radius, _base(skin, refine))
    shell_points, shell, on_plane = _enclosure(inner, spread, outer)
    closed = [np.concatenate([inner.triangles, shell])] if half else [shell, inner.triangles]
    air_points, tetrahedra = _fill(shell_points, closed, spread)
    _check(tetrahedra, np.concatenate(closed))
    shift = len(points) - n     # the points of the inner surface are the last ones so far
    present = np.unique(skin.patch)
    markers = {skin.markers[i]: [skin.triangles[skin.patch == i]] for i in present}
    titles = {skin.markers[i]: skin.titles[i] for i in present}
    if half:
        markers[SYMMETRY] = [shell[on_plane] + shift] + ([side] if side is not None else [])
    markers[FAR] = [shell[~on_plane] + shift]
    return Mesh(np.concatenate([points, air_points[n:]]), [*cells, tetrahedra + shift], markers, titles)


def _base(skin: Surface, refine: float) -> tuple[float, float, float] | None:
    if BASE not in skin.markers or not (on := skin.patch == skin.markers.index(BASE)).any():
        return None
    p = skin.points[np.unique(skin.triangles[on])]
    diameter = 2.0 * float(np.hypot(p[:, 1], p[:, 2]).max())
    return float(p[:, 0].mean()), diameter, refine


def _vertex_sizes(skin: Surface) -> np.ndarray:
    """Mean length of the edges at every point of the skin."""
    t = skin.triangles
    a, b = np.concatenate([t[:, 0], t[:, 1], t[:, 2]]), np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    length = np.linalg.norm(skin.points[a] - skin.points[b], axis=1)
    both = np.concatenate([a, b])
    return np.bincount(both, np.tile(length, 2)) / np.bincount(both)


def rim_loops(skin: Surface) -> list[np.ndarray]:
    """Closed lines of nodes along which the skin meets the symmetry plane."""
    t = skin.triangles
    directed = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    n = len(skin.points)
    code, back = directed[:, 0] * n + directed[:, 1], directed[:, 1] * n + directed[:, 0]
    rim = directed[~np.isin(code, back)]
    following = dict(rim.tolist())
    loops = []
    while following:
        start, node = following.popitem()
        loop = [start]
        while node != start:
            loop.append(node)
            node = following.pop(node)
        loops.append(np.array(loop))
    return loops


def _enclosure(inner: Surface, spread: Spread, outer: Outer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mesh of the symmetry plane around the inner surface and of the far field.

    Returns points, of which the first are those of the inner surface, triangles, and which of these lie on the plane.
    """
    with gmsh_session() as gmsh:
        geo, mesh = gmsh.model.geo, gmsh.model.mesh
        x0, r = outer.centre, outer.radius
        centre = geo.addPoint(x0, 0.0, 0.0)
        ring = [geo.addPoint(x0 + r * c, 0.0, r * s) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]
        arcs = [geo.addCircleArc(a, centre, b) for a, b in zip(ring, ring[1:] + ring[:1])]
        caps = []
        for side in ((1.0,) if outer.half else (1.0, -1.0)):
            pole = geo.addPoint(x0, side * r, 0.0)
            spokes = [geo.addCircleArc(p, centre, pole) for p in ring]
            loops = [geo.addCurveLoop([arcs[i], spokes[(i + 1) % 4], -spokes[i]]) for i in range(4)]
            caps += [geo.addSurfaceFilling([loop], sphereCenterTag=centre) for loop in loops]
        rim_nodes: dict[int, int] = {}
        plane, rim = [], []
        if outer.half:
            holes = []
            for loop in rim_loops(inner):
                tags = [geo.addPoint(*inner.points[i]) for i in loop]
                rim_nodes.update(zip(tags, loop.tolist()))
                lines = [geo.addLine(a, b) for a, b in zip(tags, tags[1:] + tags[:1])]
                holes.append(geo.addCurveLoop(lines))
                rim += lines
            plane = [geo.addPlaneSurface([geo.addCurveLoop(arcs), *holes])]
        _set_spread(gmsh, spread)
        for line in rim:
            mesh.setTransfiniteCurve(line, 2)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        mesh.generate(2)
        parts = [mesh.getElementsByType(2, s)[1].astype(int).reshape(-1, 3) for s in [*plane, *caps]]
        tags, xyz, _ = mesh.getNodes()
        number = np.full(int(tags.max()) + 1, -1)
        for tag, node in rim_nodes.items():
            number[int(mesh.getNodes(0, tag)[0][0])] = node
        triangles = np.concatenate(parts)
        fresh = np.unique(triangles[number[triangles] < 0])
        number[fresh] = len(inner.points) + np.arange(len(fresh))
        where = np.empty(int(tags.max()) + 1, int)
        where[tags.astype(int)] = np.arange(len(tags))
        points = np.concatenate([inner.points, xyz.reshape(-1, 3)[where[fresh]]])
    on_plane = np.arange(len(triangles)) < (len(parts[0]) if outer.half else 0)
    return points, number[triangles], on_plane


def _set_spread(gmsh, spread: Spread) -> None:
    """Hand the cell sizes to gmsh. Synchronizes the model, which forgets constraints on its curves."""
    field = gmsh.model.mesh.field
    fields = []
    group = np.round(2.0 * np.log2(spread.size / spread.size.min())).astype(int)     # points of similar size share a field
    for k in np.unique(group):
        members = np.flatnonzero(group == k)
        near = field.add("Distance")
        field.setNumbers(near, "PointsList", [gmsh.model.geo.addPoint(*spread.points[i]) for i in members])
        grow = field.add("MathEval")
        field.setString(grow, "F", f"{spread.size[members].mean():.6g} + {spread.growth:.6g} * F{near}")
        fields.append(grow)
    if spread.base is not None:
        x0, d, refine = spread.base
        beyond = lambda v, lo, hi: f"0.5 * (Fabs({v} - {lo:.9g}) + Fabs({v} - {hi:.9g}) - {hi - lo:.9g})"  # noqa: E731  distance outside an interval
        r = "Sqrt(y^2 + z^2)"
        for size, growth, inner, outer, length in ((_WAKE, 0.0, 0.0, 0.65, 2.0), (_SHEAR, _SHEAR_GROWTH, 0.42, 0.58, 1.5)):
            region = field.add("MathEval")
            field.setString(region, "F", f"({size * d:.6g} + {growth:.6g} * {beyond('x', x0, x0)}) / {refine:.6g}"
                                         f" + 0.15 * {beyond('x', x0, x0 + length * d)} + 0.3 * {beyond(r, inner * d, outer * d)}")
            fields.append(region)
    gmsh.model.geo.synchronize()
    smallest = field.add("Min")
    field.setNumbers(smallest, "FieldsList", fields)
    field.setAsBackgroundMesh(smallest)
    for option in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
        gmsh.option.setNumber(f"Mesh.{option}", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMax", spread.largest)


def _fill(points: np.ndarray, shells: list[np.ndarray], spread: Spread) -> tuple[np.ndarray, np.ndarray]:
    """Tetrahedra inside the first of some closed surfaces and outside the others. New points follow the given ones."""
    with gmsh_session() as gmsh:
        geo, mesh = gmsh.model.geo, gmsh.model.mesh
        loops = []
        for triangles in shells:
            surface = gmsh.model.addDiscreteEntity(2)
            nodes = np.unique(triangles)
            mesh.addNodes(2, surface, nodes + 1, points[nodes].ravel())
            mesh.addElementsByType(surface, 2, [], (triangles + 1).ravel())
            loops.append(geo.addSurfaceLoop([surface]))
        geo.addVolume(loops)
        _set_spread(gmsh, spread)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.Renumber", 0)       # nodes keep the tags given above
        mesh.generate(3)
        corners = mesh.getElementsByType(4)[1].astype(int).reshape(-1, 4)
        tags, xyz, _ = mesh.getNodes()
        number = np.full(int(tags.max()) + 1, -1)
        number[1:len(points) + 1] = np.arange(len(points))
        fresh = np.unique(corners[number[corners] < 0])
        number[fresh] = len(points) + np.arange(len(fresh))
        where = np.empty(int(tags.max()) + 1, int)
        where[tags.astype(int)] = np.arange(len(tags))
        return np.concatenate([points, xyz.reshape(-1, 3)[where[fresh]]]), number[corners]


def _check(tetrahedra: np.ndarray, boundary: np.ndarray) -> None:
    """Raise MeshingError unless the outer faces of the tetrahedra are exactly the triangles of the boundary."""
    faces = np.sort(np.concatenate([tetrahedra[:, k] for k in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])]), axis=1)
    single, times = np.unique(faces, axis=0, return_counts=True)
    single = single[times == 1]
    if single.shape != boundary.shape or (single != np.unique(np.sort(boundary, axis=1), axis=0)).any():
        raise MeshingError("gmsh could not fill the space around the vehicle; its skin probably intersects or touches itself")
