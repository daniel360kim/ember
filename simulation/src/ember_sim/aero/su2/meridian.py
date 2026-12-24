"""Mesh of the meridian plane of a body of revolution.

Layers of quadrilaterals are grown from the skin, thin at the wall and stretched outward, and gmsh
fills the rest with triangles that are small in the wake. Coordinates are (x, r): distance
downstream of the nose tip and from the axis. The skin is followed from the nose tip aft and down
the base to the axis, so the air is always on its left.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from ...geometry.model import VehicleGeometry
from .gmsh_session import gmsh_session
from .meshfile import Mesh, MeshingError

AXIS, FAR, BASE, STING = "axis", "far", "base", "sting"

_CORNER = np.radians(6.0)       # a sharper turn of the skin is a corner and gets a node of its own
_FAN = np.radians(20.0)         # a convex corner sharper than this gets a fan of grid lines
_FAN_STEP = np.radians(6.0)     # angle between two lines of a fan
_SPREAD = 0.3                   # how fast layers may thicken along the skin away from a concave corner
_BULGE = 4.0                    # largest height of the arc between two neighbours on the skin, in first cells


@dataclass(frozen=True)
class WallPiece:
    """Part of the skin with one name, from fore to aft."""

    name: str
    x: np.ndarray
    r: np.ndarray
    kind: str = "wall"          # or BASE or STING, whatever the name; parts of a rocket can be called anything


@dataclass(frozen=True)
class Layers:
    """Cells stacked on the wall: heights grow by ``growth`` from ``first`` to a total of ``thickness`` (m)."""

    first: float
    growth: float
    thickness: float

    @property
    def count(self) -> int:
        """Number of cells."""
        return max(4, round(np.log1p(self.thickness / self.first * (self.growth - 1.0)) / np.log(self.growth)))

    def levels(self, height: np.ndarray) -> np.ndarray:
        """Distances from the wall (C, count + 1) of the points on grid lines that end at ``height`` (C,), m.

        All lines have the same number of cells and the same first one. The cells of a lower line
        grow more slowly, and are equal if even that leaves no room for them.
        """
        n = self.count
        total = np.maximum(height / self.first, n)[:, None]
        low, high = np.full(total.shape, 1.0 + 1e-9), np.full(total.shape, 3.0)
        for _ in range(50):
            growth = 0.5 * (low + high)
            short = np.expm1(n * np.log(growth)) / (growth - 1.0) < total
            low, high = np.where(short, growth, low), np.where(short, high, growth)
        levels = np.expm1(np.arange(n + 1) * np.log(growth)) / (growth - 1.0)
        return height[:, None] * levels / levels[:, -1:]


@dataclass(frozen=True)
class Spacing:
    """Cell sizes as multiples of the reference diameter."""

    body: float = 0.12          # largest length of a cell along the skin
    nose: float = 0.005         # at the nose tip
    corner: float = 0.01        # at a corner of the skin
    base_edge: float = 0.0015   # at the edge of the base, where the wake begins
    wake: float = 0.02          # in the recirculating flow behind the base, over the base diameter
    shear: float = 0.03         # increase of cell size with the distance from the edge of the base, along the shear layer
    turn: float = 4.0           # largest change of direction from cell to cell, degrees
    growth: float = 0.12        # increase of cell size per unit length

    def refined(self, factor: float) -> "Spacing":
        return Spacing(*(v / factor for v in (self.body, self.nose, self.corner, self.base_edge, self.wake, self.shear, self.turn)), self.growth / factor**0.5)


# --- the skin ------------------------------------------------------------------------------


def wall_pieces(g: VehicleGeometry) -> list[WallPiece]:
    """The skin of the body, segment by segment, followed by the flat base if there is one.

    A step in diameter becomes a vertical wall of the wider segment. Steps under 0.5 percent of the
    diameter are left out: they are tolerances of a CAD file rather than features.
    """
    small = 0.005 * g.ref_diameter
    pieces: list[WallPiece] = []
    end = (0.0, 0.0)
    for s in reversed(g.segments):
        x, r = g.length - np.asarray(s.z, float)[::-1], np.asarray(s.r, float)[::-1]
        if abs(r[0] - end[1]) < small:
            x, r = np.append(end[0], x[1:]), np.append(end[1], r[1:])
        elif r[0] > end[1]:
            x, r = np.append(x[0], x), np.append(end[1], r)
        else:
            p = pieces[-1]
            pieces[-1] = WallPiece(p.name, np.append(p.x, x[0]), np.append(p.r, r[0]))
        pieces.append(WallPiece(s.name, x, r))
        end = (x[-1], r[-1])
    if end[1] > small:
        pieces.append(WallPiece(BASE, np.full(2, end[0]), np.array([end[1], 0.0]), BASE))
    else:
        last = pieces[-1]
        pieces[-1] = WallPiece(last.name, last.x, np.append(last.r[:-1], 0.0))
    return pieces


def rounded_tips(pieces: list[WallPiece], diameter: float, size: float = 0.01) -> list[WallPiece]:
    """Cap a pointed nose, and a pointed tail, by a tangent sphere from a radius of ``size`` diameters.

    Cells that fan out from a point are needle-shaped, and SU2 diverges on them at the time steps that
    make it fast. The default cap covers 0.04 percent of the cross-section.
    """
    pieces = list(pieces)
    nose = pieces[0]
    pieces[0] = WallPiece(nose.name, *_capped(nose.x, nose.r, size * diameter), nose.kind)
    tail = pieces[-1]
    if tail.kind != BASE:
        x, r = _capped(-tail.x[::-1], tail.r[::-1], size * diameter)
        pieces[-1] = WallPiece(tail.name, -x[::-1], r[::-1], tail.kind)
    return pieces


def _capped(x: np.ndarray, r: np.ndarray, cut: float) -> tuple[np.ndarray, np.ndarray]:
    """Line that starts on the axis, with everything up to radius ``cut`` replaced by a tangent sphere."""
    first = int(np.argmax(r >= cut))
    slope = np.arctan2(r[first] - r[first - 1], x[first] - x[first - 1])
    if first == 0 or slope > np.radians(60.0):
        return x, r
    contact = np.interp(cut, r[first - 1:first + 1], x[first - 1:first + 1])
    sphere = cut / np.cos(slope)
    angle = np.linspace(0.0, 0.5 * np.pi - slope, 41)
    centre = contact + cut * np.tan(slope)
    rest = first + (r[first] - cut < 1e-6 * cut)
    return np.concatenate([centre - sphere * np.cos(angle), x[rest:]]), np.concatenate([sphere * np.sin(angle), r[rest:]])


def with_sting(pieces: list[WallPiece], diameter: float, length: float = 10.0) -> list[WallPiece]:
    """Replace the base by a cylinder ``length`` diameters long that closes in a slender ogive.

    An inviscid flow cannot leave the edge of a base the way air does. The dead air behind a real
    base acts on the outer flow much like a continued cylinder.
    """
    if pieces[-1].kind != BASE:
        return pieces
    x0, r0 = pieces[-1].x[0], pieces[-1].r[0]
    t = np.sin(np.linspace(0.0, 0.5 * np.pi, 160))      # dense at the round end
    x = x0 + diameter * np.concatenate([[0.0], 0.5 * length * (1.0 + t)])
    r = r0 * np.concatenate([[1.0], np.sqrt(np.clip(1.0 - t**2, 0.0, 1.0)) * (1.0 - t**4)])
    return [*pieces[:-1], WallPiece(STING, x, r, STING)]


@dataclass(frozen=True)
class _Skin:
    """Grid points on the skin."""

    points: np.ndarray      # (K, 2)
    piece: np.ndarray       # (K - 1,) index of the piece each edge belongs to
    corner: np.ndarray      # (K,) bool

    @cached_property
    def arc(self) -> np.ndarray:
        """Length along the skin from the nose tip."""
        return np.append(0.0, np.cumsum(np.hypot(*np.diff(self.points, axis=0).T)))

    @cached_property
    def cell(self) -> np.ndarray:
        """Mean length of the two edges at each point."""
        ds = np.diff(self.arc)
        return 0.5 * (np.append(ds[0], ds) + np.append(ds, ds[-1]))

    @cached_property
    def _edges(self) -> np.ndarray:
        """Direction of all edges. The axis counts as a wall across the ends."""
        return np.concatenate([[0.5 * np.pi], _directions(self.points), [-0.5 * np.pi]])

    @property
    def before(self) -> np.ndarray:
        """Direction of the edge that ends at each point, rad."""
        return self._edges[:-1]

    @property
    def after(self) -> np.ndarray:
        """Direction of the edge that starts at each point, rad."""
        return self._edges[1:]

    @property
    def turn(self) -> np.ndarray:
        """Change of direction at each point, positive in a concave corner."""
        return self.after - self.before


def _directions(p: np.ndarray) -> np.ndarray:
    """Continuous direction angle of every edge of a line."""
    d = np.diff(p, axis=0)
    return np.unwrap(np.arctan2(d[:, 1], d[:, 0]))


def _place_skin_nodes(pieces: list[WallPiece], diameter: float, spacing: Spacing, first: float) -> _Skin:
    """Distribute grid points along the skin: dense at corners and where it bends. ``first`` is the height of the first cell."""
    p = np.concatenate([np.column_stack([w.x, w.r]) for w in pieces])
    owner = np.concatenate([np.full(len(w.x), i) for i, w in enumerate(pieces)])
    keep = np.append(True, np.hypot(*np.diff(p, axis=0).T) > 1e-7 * diameter)
    # Where two pieces meet the later one owns the edge that follows; dropped duplicates keep that.
    owner, p = owner[1:][keep[1:]], p[keep]
    s = np.append(0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T)))
    angle = _directions(p)
    turn = np.concatenate([[0.0], np.diff(angle), [0.0]])
    corner = np.abs(turn) > _CORNER
    seam = np.concatenate([[True], np.diff(owner) != 0, [True]])
    stops = np.flatnonzero(corner | seam)

    base = float(s[np.argmax(owner == len(pieces) - 1)]) if pieces[-1].kind == BASE else None
    size = _skin_sizes(s, turn, corner, base, diameter, spacing, first)
    points, piece = [p[:1]], []
    for a, b in zip(stops[:-1], stops[1:]):
        fine = np.unique(np.concatenate([np.linspace(s[a], s[b], 400), s[a:b + 1]]))
        count = np.append(0.0, np.cumsum(np.diff(fine) / size(0.5 * (fine[1:] + fine[:-1]))))
        n = max(1, int(np.ceil(count[-1])))
        at = np.interp(np.linspace(0.0, count[-1], n + 1), count, fine)
        line = _curve(s[a:b + 1], p[a:b + 1])(at)
        line[0], line[-1] = p[a], p[b]
        points.append(line[1:])
        piece.append(np.full(n, owner[a]))
    points = np.concatenate(points)
    is_corner = np.zeros(len(points), bool)
    is_corner[np.cumsum([0] + [len(q) for q in piece])] = corner[stops]
    return _Skin(points, np.concatenate(piece), is_corner)


def _curve(s: np.ndarray, p: np.ndarray) -> CubicHermiteSpline:
    """Smooth curve through points at arc lengths ``s``.

    The tangent at a point is the mean of the edges that meet there, weighted by length, so that a
    long straight edge stays straight next to a dense arc.
    """
    chords = np.diff(p, axis=0)
    tangent = np.concatenate([chords[:1], chords[1:] + chords[:-1], chords[-1:]])
    return CubicHermiteSpline(s, p, tangent / np.hypot(*tangent.T)[:, None])


def _skin_sizes(s: np.ndarray, turn: np.ndarray, corner: np.ndarray, base: float | None, diameter: float, spacing: Spacing, first: float):
    """Cell length along the skin as a function of arc length. The base starts at arc length ``base``.

    On a bend it is limited twice: by the change of direction, and by the height of the arc over the
    chord. SU2 extrapolates velocities along the chord, and if that passes through many cells of the
    boundary layer the solution never settles.
    """
    largest = spacing.body * diameter
    want = np.full(len(s), largest)
    ds = np.diff(s)
    between = 0.5 * (np.append(ds[0], ds) + np.append(ds, ds[-1]))
    bend = ~corner & (np.abs(turn) > 0.0)
    radius = between[bend] / np.abs(turn[bend])
    want[bend] = np.minimum(want[bend], np.minimum(np.radians(spacing.turn) * radius, np.sqrt(8.0 * radius * _BULGE * first)))
    want[corner] = np.minimum(want[corner], spacing.corner * diameter)
    want[0] = min(want[0], spacing.nose * diameter)
    if base is not None:
        want[s == base] = spacing.base_edge * diameter
    fine = np.linspace(0.0, s[-1], 4000)
    limit = np.minimum(np.min(want[:, None] + spacing.growth * np.abs(fine - s[:, None]), axis=0), largest)
    if base is not None:
        limit[fine > base] = np.minimum(limit[fine > base], 2.0 * spacing.wake * (s[-1] - base))
    return lambda q: np.interp(q, fine, limit)


# --- layers --------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Lines:
    """Grid lines that leave the skin."""

    foot: np.ndarray        # (C,) index of the skin point it starts from
    angle: np.ndarray       # (C,) direction, rad
    height: np.ndarray      # (C,) m


def _layer_heights(skin: _Skin, thickness: float) -> np.ndarray:
    """Total height of the layers at every skin point: ``thickness`` where there is room.

    Layers are thinner where the skin bends, since they would be squeezed on its hollow side and drawn
    into needles on the other, in concave corners, and between walls that face each other. They
    thicken again with the distance from there.
    """
    p, s, turn = skin.points, skin.arc, skin.turn
    limit = np.full(len(p), thickness)
    bend = ~skin.corner
    bend[[0, -1]] = False
    limit[bend] = np.minimum(limit[bend], (np.where(turn > 0.0, 0.5, 3.0) * skin.cell / np.maximum(np.abs(turn), 1e-12))[bend])
    corners = np.flatnonzero(skin.corner)
    for c in corners[turn[corners] > 0.0]:
        sides = np.append(corners[corners != c], [0, len(p) - 1])
        limit[c] = min(limit[c], 0.3 * np.abs(s[sides] - s[c]).min())
    # Opposite walls are close, but far apart along the skin, and see each other through the air.
    apart = p[None] - p[:, None]
    distance = np.hypot(apart[..., 0], apart[..., 1])
    normal = 0.5 * (skin.before + skin.after) + 0.5 * np.pi
    sight = apart[..., 0] * np.cos(normal)[:, None] + apart[..., 1] * np.sin(normal)[:, None]
    opposite = (np.abs(s - s[:, None]) > 2.0 * distance) & (sight > 0.2 * distance)
    limit = np.minimum(limit, np.where(opposite, 0.4 * distance, np.inf).min(axis=1))
    return np.min(limit + _SPREAD * np.abs(s - s[:, None]), axis=1)


def _grid_lines(skin: _Skin, thickness: float) -> _Lines:
    """One grid line per skin point along the local normal, and a fan of them at sharp convex corners.

    In a concave corner the lines would cross. Around it they are turned toward its bisector.
    """
    p, s, turn, before, after = skin.points, skin.arc, skin.turn, skin.before, skin.after
    height = _layer_heights(skin, thickness)
    ds = np.diff(s)
    behind, ahead = np.append(ds[0], ds), np.append(ds, ds[-1])
    normal = 0.5 * np.pi + (before * ahead + after * behind) / (ahead + behind)
    for c in np.flatnonzero(skin.corner & (turn > 0.0)):
        reach = 4.0 / np.pi * turn[c] * height[c]
        pull = 0.5 * turn[c] * np.clip(1.0 - np.abs(s - s[c]) / reach, 0.0, 1.0)
        normal += np.sign(s[c] - s) * pull
        normal[c] = 0.5 * (before[c] + after[c]) + 0.5 * np.pi
    normal[0], normal[-1] = np.pi, 0.0
    foot, angle = [], []
    for i in range(len(p)):
        sharp = -turn[i] > _FAN and (skin.corner[i] or i in (0, len(p) - 1))
        lines = 0.5 * np.pi + np.linspace(before[i], after[i], int(np.ceil(-turn[i] / _FAN_STEP)) + 1) if sharp else normal[i:i + 1]
        foot.append(np.full(len(lines), i))
        angle.append(lines)
    foot, angle = np.concatenate(foot), np.concatenate(angle)
    return _Lines(foot, angle, height[foot])


def _grow(skin: _Skin, lines: _Lines, levels: np.ndarray):
    """Points, quadrilaterals and triangles of the layers, and the node numbers (lines, levels).

    ``levels`` are distances from the wall (lines, levels), m.
    """
    k, c, n = len(skin.points), len(levels), levels.shape[1] - 1
    nodes = np.empty((c, n + 1), int)
    nodes[:, 0] = lines.foot
    nodes[:, 1:] = k + np.arange(c * n).reshape(c, n)
    way = np.stack([np.cos(lines.angle), np.sin(lines.angle)], axis=1)
    above = skin.points[lines.foot][:, None] + levels[:, 1:, None] * way[:, None]
    above[[0, -1], :, 1] = 0.0
    points = np.concatenate([skin.points, above.reshape(-1, 2)])
    quads = np.stack([nodes[:-1, :-1], nodes[1:, :-1], nodes[1:, 1:], nodes[:-1, 1:]], axis=-1).reshape(-1, 4)
    tip = quads[:, 0] == quads[:, 1]
    return points, quads[~tip], quads[tip][:, 1:], nodes


# --- the whole mesh ------------------------------------------------------------------------


def meridian_mesh(pieces: list[WallPiece], diameter: float, layers: Layers, *, refine: float = 1.0, far: float = 15.0) -> Mesh:
    """Mesh around the skin, with a boundary for every piece (see ``Mesh.titles``), ``AXIS`` and ``FAR``.

    ``refine`` divides all cell sizes except that at the wall. ``far`` is the distance of the outer
    boundary in body lengths.
    """
    spacing = Spacing().refined(refine)
    skin = _place_skin_nodes(pieces, diameter, spacing, layers.first)
    lines = _grid_lines(skin, layers.thickness)
    points, quads, triangles, nodes = _grow(skin, lines, layers.levels(lines.height))
    outer = nodes[:, -1]
    fill, fill_triangles, borders = _fill(points[outer], pieces, diameter, spacing, far)
    shared = len(outer)
    renumber = np.append(outer, len(points) + np.arange(len(fill) - shared))
    axis = [nodes[0], nodes[-1], *(renumber[b] for b in borders[AXIS])]
    edges = lambda line: np.column_stack([line[:-1], line[1:]])  # noqa: E731
    walls = np.column_stack([np.arange(len(skin.piece)), np.arange(1, len(skin.piece) + 1)])
    titles = {f"wall{i}" if w.kind == "wall" else w.kind: w.name for i, w in enumerate(pieces)}
    markers = {m: [walls[skin.piece == i]] for i, m in enumerate(titles)}
    markers[AXIS] = [np.concatenate([edges(line) for line in axis])]
    markers[FAR] = [np.concatenate([edges(renumber[b]) for b in borders[FAR]])]
    mesh = Mesh(np.concatenate([points, fill[shared:]]), [quads, np.concatenate([triangles, renumber[fill_triangles]])], markers, titles)
    outline = np.concatenate([np.arange(len(skin.points)), *(renumber[b] for b in borders[FAR])])
    _check(mesh, outline)
    return mesh


def _check(mesh: Mesh, outline: np.ndarray) -> None:
    """Raise MeshingError unless all cells are convex and cover the polygon ``outline`` exactly once."""
    area, convex = 0.0, True
    for cells in mesh.cells:
        p = mesh.points[cells]
        a, b = p - np.roll(p, 1, axis=1), np.roll(p, -1, axis=1) - p
        turn = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        convex &= bool((np.abs(np.sign(turn).sum(axis=1)) == cells.shape[1]).all())
        area += np.abs(_area(p)).sum()
    whole = abs(_area(mesh.points[outline]))
    if not convex or abs(area - whole) > 1e-9 * whole:
        raise MeshingError(
            "the cells on the skin overlap: the outline of the body has a groove, step or kink that they do not fit into. "
            "Simplify the outline there"
        )


def _area(p: np.ndarray) -> np.ndarray:
    """Signed area of polygons (..., corners, 2)."""
    q = np.roll(p, -1, axis=-2)
    return 0.5 * (p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]).sum(axis=-1)


def _fill(rim: np.ndarray, pieces: list[WallPiece], diameter: float, spacing: Spacing, far: float):
    """Triangles between the outermost layer and the far field.

    Returns points, of which the first are those of ``rim``, triangles, and the lines of nodes along
    the axis and the outer boundary.
    """
    length = pieces[-1].x[-1]
    radius, middle = far * length, 0.5 * length
    with gmsh_session() as gmsh:
        geo, mesh = gmsh.model.geo, gmsh.model.mesh
        for i, (x, r) in enumerate(rim):
            geo.addPoint(x, r, 0.0, tag=i + 1)
        n = len(rim)
        chain = [geo.addLine(i, i + 1) for i in range(1, n)]
        ahead, top, behind, centre = (geo.addPoint(x, r, 0.0) for x, r in ((middle - radius, 0), (middle, radius), (middle + radius, 0), (middle, 0)))
        down = geo.addLine(n, behind)
        arcs = [geo.addCircleArc(behind, centre, top), geo.addCircleArc(top, centre, ahead)]
        up = geo.addLine(ahead, 1)
        surface = geo.addPlaneSurface([geo.addCurveLoop([*chain, down, *arcs, up])])
        geo.synchronize()
        for line in chain:
            mesh.setTransfiniteCurve(line, 2)
        _size_field(gmsh, rim, chain, pieces, diameter, spacing, radius)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        mesh.generate(2)
        corners = mesh.getElementsByType(2)[1].astype(int)
        order, points = _numbering(mesh, n, corners)
        triangles = order[corners].reshape(-1, 3)
        line = lambda c: order[_curve_nodes(mesh, c)]  # noqa: E731
        borders = {AXIS: [line(down), line(up)], FAR: [line(a) for a in arcs]}
    points[np.concatenate(borders[AXIS]), 1] = 0.0
    return points, triangles, borders


def _size_field(gmsh, rim: np.ndarray, chain: list[int], pieces: list[WallPiece], diameter: float, spacing: Spacing, radius: float) -> None:
    """Cells grow with the distance from the skin and stay small in the wake."""
    field = gmsh.model.mesh.field
    sizes = np.hypot(*np.diff(rim, axis=0).T)
    fields = []
    # Edges of similar length share a field.
    group = np.floor(np.log2(sizes / sizes.min())).astype(int)
    for k in np.unique(group):
        near = field.add("Distance")
        field.setNumbers(near, "CurvesList", [chain[i] for i in np.flatnonzero(group == k)])
        field.setNumber(near, "Sampling", 3)
        grow = field.add("MathEval")
        field.setString(grow, "F", f"{np.median(sizes[group == k]):.6g} + {spacing.growth:.6g} * F{near}")
        fields.append(grow)
    if pieces[-1].kind == BASE:
        x0, r0 = pieces[-1].x[0], pieces[-1].r[0]
        off = lambda v, lo, hi: f"0.5 * (Fabs({v} - {lo:.9g}) + Fabs({v} - {hi:.9g}) - {hi - lo:.9g})"  # noqa: E731  distance outside an interval
        shear = field.add("MathEval")
        field.setString(shear, "F", f"{spacing.base_edge * diameter:.6g} + {spacing.shear:.6g} * Sqrt((x - {x0:.9g})^2 + (y - {r0:.9g})^2)"
                                    f" + 0.3 * ({off('x', x0, x0 + 4.0 * r0)} + {off('y', 0.5 * r0, 1.1 * r0)})")
        bubble = field.add("MathEval")
        field.setString(bubble, "F", f"{spacing.wake * 2.0 * r0:.6g} + 0.06 * {off('x', x0, x0 + 5.0 * r0)} + 0.25 * {off('y', 0.0, 1.1 * r0)}")
        fields += [shear, bubble]
    smallest = field.add("Min")
    field.setNumbers(smallest, "FieldsList", fields)
    field.setAsBackgroundMesh(smallest)
    for option in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
        gmsh.option.setNumber(f"Mesh.{option}", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.2 * radius)


def _numbering(mesh, first: int, used: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index by tag of the ``used`` nodes, those at the points 1 to ``first`` leading, and their coordinates in that order."""
    tags, xyz, _ = mesh.getNodes()
    lead = [int(mesh.getNodes(0, i)[0][0]) for i in range(1, first + 1)]
    chosen = np.concatenate([lead, np.setdiff1d(used, lead)])
    order = np.full(int(tags.max()) + 1, -1)
    order[chosen] = np.arange(len(chosen))
    where = np.empty(int(tags.max()) + 1, int)
    where[tags.astype(int)] = np.arange(len(tags))
    return order, xyz.reshape(-1, 3)[where[chosen], :2]


def _curve_nodes(mesh, curve: int) -> np.ndarray:
    """Tags of the nodes along a curve, in order."""
    _, edges = mesh.getElementsByType(1, curve)
    edges = edges.astype(int).reshape(-1, 2)
    return np.append(edges[:, 0], edges[-1, 1])
