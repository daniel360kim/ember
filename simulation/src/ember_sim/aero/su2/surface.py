"""Triangles on the skin of a vehicle, small where it bends or ends.

A parametric vehicle is rebuilt from solids: its body by turning the meridian about the axis, its fins
by joining section polygons. Meshing those gives far better triangles than remeshing the ones made for
display. A vehicle from a CAD file only has triangles, so gmsh has to find the smooth patches between
its sharp edges first, which is slower and can fail on a poor file.

Coordinates are flow axes. A half model keeps the side y > 0, with its rim on y = 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from ...geometry.fins import bands, fin_poses, half_thickness
from ...geometry.mesh import hollow
from ...geometry.model import FinGeometry, TriMesh, VehicleGeometry
from .case import to_flow
from .gmsh_session import gmsh_session, outside
from .meridian import BASE, STING, WallPiece, rounded_tips, wall_pieces, with_sting
from .meshfile import MeshingError

_TIP = 0.025                        # radius over diameter up to which a pointed tip is rounded
_SHARP = np.radians(20.0)           # an edge where the skin turns more than this gets small triangles
_SLIM = 1.2                         # chord over thickness below which fins get thinner
_ON_PLANE = 1e-7                    # m, how far a point of the symmetry plane may be from it
_BARYCENTRIC = np.array([[a, b, 6 - a - b] for a in range(1, 6) for b in range(1, 6 - a)]) / 6.0    # points inside a triangle


@dataclass
class Surface:
    points: np.ndarray          # (N, 3) m, flow axes
    triangles: np.ndarray       # (M, 3) node numbers, normals pointing into the air
    patch: np.ndarray           # (M,) index into ``markers`` and ``titles``
    markers: list[str]          # names for SU2; BASE and STING are special
    titles: list[str]           # segments and fin sets they belong to


@dataclass(frozen=True)
class SkinSize:
    """Edge lengths of the triangles, m."""

    body: float                 # away from edges
    fin: float
    edge: float                 # at the sharp edges of the body and its tips
    fin_edge: float
    growth: float = 0.15        # increase per unit distance from an edge

    @classmethod
    def of(cls, g: VehicleGeometry, refine: float) -> "SkinSize":
        """Some 30 triangles along the chord of a fin and 30 around the body, times ``refine``."""
        d = g.ref_diameter
        fin = min([0.08 * d] + [0.03 * f.root_chord for f in g.fins])
        thin = min([fin] + [max(f.thickness / 3.0, 0.25 * fin) for f in g.fins])
        return cls(0.1 * d / refine, fin / refine, 0.02 * d / refine, thin / refine)


def skin_surface(g: VehicleGeometry, phi: float, half: bool, *, refine: float = 1.0, inviscid: bool = False) -> Surface:
    """Mesh the skin.

    An ``inviscid`` flow turns around blunt ends instead of leaving them, which costs lift. For it the
    base goes on as a sting that closes far downstream, and square and rounded fins get a round front
    and end in a wedge. The fins in a CAD file keep their shape.
    """
    size = SkinSize.of(g, refine)
    if g.mesh is not None:
        return _from_triangles(g, g.mesh, phi, half, size, inviscid)
    return _from_solids(g, phi, half, size, inviscid)


# --- symmetry -------------------------------------------------------------------------------


def symmetric(g: VehicleGeometry, phi: float) -> bool:
    """Whether the plane through the axis at roll angle ``phi`` is a mirror plane of the vehicle."""
    tolerance = 1e-6 if g.mesh is None else 5e-3        # rad; fins recognised in a CAD file are not placed exactly
    for f in g.fins:
        roll = f.rotation - phi + 2.0 * np.pi * np.arange(f.count) / f.count
        mirrored = np.abs(np.exp(1j * roll)[:, None] - np.exp(-1j * roll)).min(axis=1)
        if abs(f.cant) > tolerance or mirrored.max() > tolerance:
            return False
    return g.mesh is None or _mesh_symmetric(to_flow(g.mesh.vertices, g.length, phi)[g.mesh.faces])


def _mesh_symmetric(corners: np.ndarray) -> bool:
    """Compare both sides of y = 0 through the harmonics of the roll angle that triangles (M, 3, 3) have in common.

    Those up to the eighth are needed: a vehicle with n equal fins, turned about its axis, shows in the nth only.
    """
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    points = np.einsum("wc,fcx->fwx", _BARYCENTRIC, corners)
    across = points[..., 2] + 1j * points[..., 1]
    x = points[..., 0] - points[..., 0].mean()
    for k in range(1, 9):
        harmonic = across**k
        for weight in (np.ones_like(x), x):
            odd = area @ (weight * harmonic.imag).mean(axis=1)
            if abs(odd) > 5e-3 * (area @ np.abs(weight * harmonic).mean(axis=1)):
                return False
    return True


# --- parametric vehicles ----------------------------------------------------------------------


def _from_solids(g: VehicleGeometry, phi: float, half: bool, size: SkinSize, inviscid: bool) -> Surface:
    pieces = rounded_tips(with_sting(wall_pieces(g), g.ref_diameter) if inviscid else wall_pieces(g), g.ref_diameter, _TIP)
    reach = 3.0 * pieces[-1].x[-1]
    with gmsh_session() as gmsh:
        occ = gmsh.model.occ
        body = _revolved(occ, pieces)
        occ.rotate([(3, body)], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0 if half else seam(g, phi))
        solids = [body] + [s for f in g.fins for s in _fin_solids(occ, g, f, phi, size, inviscid)]
        box = occ.addBox(-reach, 0.0 if half else -reach, -reach, 3.0 * reach, reach if half else 2.0 * reach, 2.0 * reach)
        air, _ = occ.cut([(3, box)], [(3, s) for s in solids])
        occ.synchronize()
        skin = [t for d, t in gmsh.model.getBoundary(air, oriented=False) if not _on_box(gmsh.model.getBoundingBox(d, t), reach, half)]
        on_fin = [min(_misfit(_middle(gmsh, t)[None], w) for w in pieces) > 1e-5 * g.ref_diameter for t in skin]
        _set_sizes(gmsh, skin, on_fin, pieces[0].x[0], size)
        points, triangles, entity = _mesh_surfaces(gmsh, skin)
    owner = np.array([_owner(points[np.unique(triangles[entity == e])], pieces, g, 0.1 * size.fin_edge) for e in range(len(skin))])
    markers = [f"wall{i}" if p.kind == "wall" else p.kind for i, p in enumerate(pieces)] + [f"wall{len(pieces) + i}" for i in range(len(g.fins))]
    return _finished(points, triangles, entity, owner[entity], markers, [p.name for p in pieces] + [f.name for f in g.fins], half)


def _revolved(occ, pieces: list[WallPiece]) -> int:
    """Solid body of revolution. Every smooth run of the meridian becomes one spline, and so one surface.

    A long straight edge next to a densely drawn curve is a run of its own; a spline would swing there.
    """
    known: dict[tuple[int, int], int] = {}

    def point(p) -> int:
        key = round(p[0] * 1e9), round(p[1] * 1e9)
        if key not in known:
            known[key] = occ.addPoint(p[0], 0.0, p[1])
        return known[key]

    curves = []
    for piece in pieces:
        p = np.column_stack([piece.x, piece.r])
        p = p[np.append(True, np.hypot(*np.diff(p, axis=0).T) > 1e-8)]
        dx, dr = np.diff(p, axis=0).T
        kink = np.abs(np.diff(np.unwrap(np.arctan2(dr, dx)))) > np.radians(6.0)
        uneven = np.abs(np.diff(np.log(np.hypot(dx, dr)))) > math.log(5.0)
        ends = np.flatnonzero(kink | uneven) + 1
        for a, b in zip([0, *ends], [*ends, len(p) - 1]):
            tags = [point(q) for q in p[a:b + 1]]
            curves.append(occ.addLine(*tags) if len(tags) == 2 else occ.addSpline(tags))
    first, last = pieces[0], pieces[-1]
    axis = occ.addLine(point((last.x[-1], last.r[-1])), point((first.x[0], first.r[0])))
    face = occ.addPlaneSurface([occ.addCurveLoop([*curves, axis])])
    return next(t for d, t in occ.revolve([(2, face)], 0, 0, 0, 1, 0, 0, 2.0 * math.pi) if d == 3)


def seam(g: VehicleGeometry, phi: float) -> float:
    """Angle about the x axis, from z, of the line where the surfaces of the body begin and end.

    No triangle crosses that line, so it has to keep away from the fins: any between it and a fin close by
    would be slivers. In a half model it lies in the symmetry plane.
    """
    fins = [phi + np.pi - f.rotation - 2.0 * np.pi * k / f.count for f in g.fins for k in range(f.count)]
    if not fins:
        return 0.0
    angle = np.sort(np.mod(fins, 2.0 * np.pi))
    gap = np.diff(np.append(angle, angle[0] + 2.0 * np.pi))
    return float(angle[np.argmax(gap)] + 0.5 * gap.max())


def _fin_solids(occ, g: VehicleGeometry, fin: FinGeometry, phi: float, size: SkinSize, inviscid: bool) -> list[int]:
    """All fins of a set, each as a stack of ruled solids that starts well inside the body."""
    turns, pivot = fin_poses(fin)
    solids = []
    for band in _fin_bands(g, fin, size.fin_edge):
        sections = [_section(fin, y, le, te, size.fin_edge, inviscid) for y, le, te in band]
        for turn in turns:
            wires = []
            for s in sections:
                p = to_flow(pivot + (s - pivot) @ turn.T, g.length, phi)
                tags = [occ.addPoint(*q) for q in p]
                wires.append(occ.addWire([occ.addLine(a, b) for a, b in zip(tags, tags[1:] + tags[:1])]))
            solids += [t for d, t in occ.addThruSections(wires, makeSolid=True, makeRuled=True) if d == 3]
    overhang = fin.root_chord - fin.z_root_le
    if overhang > 0.5 * size.fin_edge and not inviscid:
        # Behind the base a fin ends at its root edge. That may not touch the rim of the base, though: no
        # layers could grow where skin, base and the underside of the fin meet in one point.
        free = fin.body_radius - g.base_radius > size.fin_edge
        behind = occ.addCylinder(g.length, 0.0, 0.0, 2.0 * overhang, 0.0, 0.0, fin.body_radius if free else g.base_radius - size.fin_edge)
        solids = [t for _, t in occ.cut([(3, t) for t in solids], [(3, behind)])[0]]
    return solids


def _fin_bands(g: VehicleGeometry, fin: FinGeometry, detail: float) -> list[np.ndarray]:
    """Trapezoids that make up a fin, as rows (height above the root, leading edge, trailing edge) for the lower and the upper side.

    The root section passes straight through the skin, from half a cell above it to half a cell below. If
    swept edges went on along their own lines, one that ends flush with the base would cross its round rim
    at a grazing angle, with slivers of skin between the two. For the same reason an edge that nearly
    meets a joint of the body is moved onto it or, if the fin is canted and cannot meet it squarely, half a
    cell away from it. Further inside, the trailing edge leads away from the base, so as not to show there.

    Near a pointed tip, where a fin is narrower than it is thick, it gets thinner. A band ends there.
    """
    under = g.radius(fin.z_root_le - np.linspace(0.01, 0.99, 33) * fin.root_chord)
    if not (under > 0.0).any():
        raise MeshingError(f"the fins {fin.name!r} do not touch the body; check their position")
    depth = fin.body_radius - 0.5 * under[under > 0.0].min()
    joints = fin.z_root_le - np.unique([z for s in g.segments for z in (s.z[0], s.z[-1])])
    out = []
    for y0, y1, le0, te0, le1, te1 in bands(_simplified(fin.outline, detail)):
        if y0 <= 1e-9 * fin.span:
            reach = 0.5 * detail
            away = reach if fin.cant else 0.0
            le0, te0 = _snapped(le0, joints, reach, away), _snapped(te0, joints, reach, -away)
            skin = min(float(g.radius(max(fin.z_root_le - te0, 0.0))) - fin.body_radius, 0.0)     # where the trailing edge goes in
            y0 = 0.5 * min(detail, y1)
            below = np.array([skin - reach, le0, te0])
            out += [np.array([[-depth, le0, 0.5 * (le0 + te0)], below]), np.array([below, [y0, le0, te0]])]
        low, high = np.array([[y0, le0, te0], [y1, le1, te1]])
        chords = np.array([te0 - le0, te1 - le1]) - _SLIM * fin.thickness
        if chords[0] * chords[1] < 0.0:
            s = chords[0] / (chords[0] - chords[1])
            if min(s, 1.0 - s) * (y1 - y0) > detail:
                middle = low + s * (high - low)
                out.append(np.array([low, middle]))
                low = middle
        out.append(np.array([low, high]))
    return out


def _snapped(edge: float, joints: np.ndarray, reach: float, away: float) -> float:
    """Position of the edge of a fin: ``away`` from a joint of the body if there is one within ``reach``."""
    joint = float(joints[np.argmin(np.abs(joints - edge))])
    return joint + away if abs(joint - edge) < reach else edge


def _simplified(outline: np.ndarray, spacing: float) -> np.ndarray:
    """The outline without points of a rounded edge that are closer together than ``spacing``."""
    kept = [outline[0]]
    for before, p, after in zip(outline[:-2], outline[1:-1], outline[2:]):
        a, b = p - before, after - p
        corner = abs(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)) > _SHARP
        if corner or np.linalg.norm(p - kept[-1]) > 2.0 * spacing:
            kept.append(p)
    return np.array([*kept, outline[-1]])


def _section(fin: FinGeometry, y: float, le: float, te: float, detail: float, inviscid: bool) -> np.ndarray:
    """Corners (K, 3) of the section at height ``y``, in the body frame of a fin at roll angle zero.

    ``detail`` is the edge length of the triangles there. All trailing edges are sharp in ``inviscid``
    flow. Otherwise none is thinner than a tenth of the fin, since layers cannot grow on a knife edge.
    """
    chord = max(te - le, 0.02 * fin.root_chord)
    x = lambda u: 0.5 * (le + te) + (u - 0.5) * chord  # noqa: E731
    if fin.section in ("square", "rounded"):
        thickness = min(fin.thickness, chord / _SLIM) if inviscid or fin.section == "rounded" else fin.thickness
        u, t = _plate(fin.section == "rounded", thickness / chord, fin.thickness > 1.5 * detail, inviscid)
        t = 0.5 * thickness * t
    else:
        # An airfoil gets points that are dense at both ends, but about ``detail`` apart there.
        count = 2 if fin.section == "double_wedge" else int(np.clip(np.pi / np.arccos(1.0 - 2.0 * detail / fin.root_chord), 6, 16))
        u = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, count + 1)))
        t = half_thickness(fin, x(u), np.full(len(u), max(y, 0.0)), np.full(len(u), x(0.0)), np.full(len(u), x(1.0)))
        t = np.maximum(t, 0.0 if inviscid else 0.1 * t.max())
    ring = np.concatenate([np.column_stack([x(u), -t]), np.column_stack([x(u), t])[::-1]])
    ring = ring[np.hypot(*(ring - np.roll(ring, 1, axis=0)).T) > 1e-9]      # sharp edges have one point, not two
    return np.column_stack([np.full(len(ring), fin.body_radius + y), ring[:, 1], fin.z_root_le - ring[:, 0]])


def _plate(rounded: bool, thickness: float, fine: bool, wedge: bool) -> tuple[np.ndarray, np.ndarray]:
    """Section of a flat plate: stations over the chord, and the half thickness there over its largest value.

    A round edge is a semicircle of three points on either side, or a chamfer if the triangles are not
    ``fine`` enough to show more. ``thickness`` is over the chord.
    """
    edge, height = ((0.0, 0.146, 0.5), (0.0, 0.707, 1.0)) if fine else ((0.0, 0.5), (0.0, 1.0))
    front = thickness * np.array(edge)
    if wedge:
        # Closed any faster, the rear of a thick fin loses its load: air leaves the side as from a real one.
        return np.append(front, [1.0 - min(6.0 * thickness, 0.5), 1.0]), np.append(height, [1.0, 0.0])
    if rounded and fine:
        return np.append(front, 1.0 - front[::-1]), np.append(height, height[::-1])
    return np.array([0.0, 1.0]), np.ones(2)


def _on_box(bounds, reach: float, half: bool) -> bool:
    x0, y0, z0, x1, y1, z1 = bounds
    return max(-x0, x1, abs(y0), y1, -z0, z1) > 0.9 * reach or (half and max(abs(y0), abs(y1)) < 1e-6)


def _middle(gmsh, surface: int) -> np.ndarray:
    """A point on a surface."""
    low, high = gmsh.model.getParametrizationBounds(2, surface)
    return np.array(gmsh.model.getValue(2, surface, list(0.5 * (low + high))))


def _misfit(p: np.ndarray, piece: WallPiece) -> float:
    """Mean distance (m) of points (N, 3) from the surface of revolution of ``piece``."""
    q = np.column_stack([p[:, 0], np.hypot(p[:, 1], p[:, 2])])[:, None]
    a = np.column_stack([piece.x, piece.r])
    d = np.diff(a, axis=0)
    t = np.clip(((q - a[:-1]) * d).sum(axis=-1) / np.maximum((d**2).sum(axis=-1), 1e-30), 0.0, 1.0)
    return float(np.linalg.norm(a[:-1] + t[..., None] * d - q, axis=-1).min(axis=1).mean())


def _owner(points: np.ndarray, pieces: list[WallPiece], g: VehicleGeometry, tolerance: float) -> int:
    """Index of the piece of the body or, after those, of the fin set that a surface with these points belongs to.

    ``tolerance`` is the largest mean distance (m) of points on a piece from its outline.
    """
    p = points[:: max(1, len(points) // 60)]
    misfit = [_misfit(p, w) for w in pieces]
    if min(misfit) < tolerance or not g.fins:
        return int(np.argmin(misfit))
    station, radius = g.length - p[:, 0], np.hypot(p[:, 1], p[:, 2])
    outside = []
    for f in g.fins:
        aft, tip = f.z_root_le - f.outline[:, 0].max(), f.body_radius + f.span
        outside.append(np.maximum(np.maximum(aft - station, station - f.z_root_le), np.maximum(radius - tip, 0.0)).mean())
    return len(pieces) + int(np.argmin(outside))


# --- vehicles made of triangles ----------------------------------------------------------------


def _from_triangles(g: VehicleGeometry, mesh: TriMesh, phi: float, half: bool, size: SkinSize, inviscid: bool) -> Surface:
    """Remesh an exact skin with gmsh, which finds its smooth patches and flattens them one by one."""
    solid = _solid(to_flow(mesh.vertices, g.length, phi), mesh.faces)
    if inviscid:
        solid += _sting_solid(g, phi)
    solid = solid.simplify(1e-3 * g.ref_diameter)       # drops the slivers left where parts were united
    solid = solid.trim_by_plane((1.0, 0.0, 0.0), _blunt_from(g))
    if half:
        solid = solid.trim_by_plane((0.0, 1.0, 0.0), 0.0)
    clean = solid.to_mesh64()
    vertices, faces = np.array(clean.vert_properties)[:, :3], np.array(clean.tri_verts).astype(int)
    if half:
        faces = faces[~(np.abs(vertices[faces][:, :, 1]) < _ON_PLANE).all(axis=1)]
    used, faces = np.unique(faces, return_inverse=True)
    vertices, faces = vertices[used], faces.reshape(-1, 3)
    with gmsh_session() as gmsh:
        whole = gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(2, whole, np.arange(1, len(vertices) + 1), vertices.ravel())
        gmsh.model.mesh.addElementsByType(whole, 2, [], (faces + 1).ravel())
        gmsh.model.mesh.classifySurfaces(np.radians(35.0), True, True, np.radians(45.0))
        gmsh.model.mesh.createGeometry()
        skin = [t for _, t in gmsh.model.getEntities(2)]
        places = [(g.length - f.z_root_le, g.length - f.z_root_le + f.root_chord, 0.98 * f.body_radius) for f in g.fins]
        _set_sizes(gmsh, skin, None, float(vertices[:, 0].min()), size, places)
        points, triangles, entity = _mesh_surfaces(gmsh, skin)
    patch = _nearest_group(points[triangles].mean(axis=1), g, mesh, phi)
    titles = [*mesh.groups, STING]
    markers = [title if title in (BASE, STING) else f"wall{i}" for i, title in enumerate(titles)]
    out = _finished(points, triangles, entity, patch, markers, titles, half)
    corners = out.points[out.triangles]
    edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
    if edges.min() < 0.02 * size.fin_edge:
        raise MeshingError("remeshing the skin of the CAD model left degenerate triangles")
    return out


def _blunt_from(g: VehicleGeometry) -> float:
    """Station (x, m) in front of which a pointed nose is cut off, since layers of cells would be needles on it."""
    nose = wall_pieces(g)[0]
    pointed = rounded_tips([nose], g.ref_diameter, _TIP)[0].x[0] > nose.x[0]
    return float(np.interp(0.5 * _TIP * g.ref_diameter, nose.r, nose.x)) if pointed else -g.length


def _solid(vertices: np.ndarray, faces: np.ndarray):
    """The triangles as a manifold3d solid."""
    try:
        from manifold3d import Manifold, ManifoldError, Mesh64
    except ImportError as e:
        raise ImportError("solving the flow around a CAD model needs manifold3d: pip install 'ember-sim[cad]'") from e
    try:
        return Manifold(Mesh64(np.ascontiguousarray(vertices, np.float64), np.ascontiguousarray(faces, np.uint64)))
    except ManifoldError as e:
        raise MeshingError(f"the skin of the CAD model is not a closed surface: {e}") from e


def _sting_solid(g: VehicleGeometry, phi: float):
    """The sting of :func:`with_sting`, a little thinner than the base so that no slivers appear between their facets."""
    r = 0.97 * g.base_radius
    piece = rounded_tips(with_sting([WallPiece(BASE, np.full(2, g.length), np.array([r, 0.0]), BASE)], g.ref_diameter), g.ref_diameter, 0.05)[-1]
    z, radius = g.length - np.append(g.length - 0.1 * g.ref_diameter, piece.x)[::-1], np.append(r, piece.r)[::-1]
    solid = hollow((z, radius), (z, np.zeros(len(z))), 48)
    return _solid(to_flow(solid.vertices, g.length, phi), solid.faces)


def _nearest_group(centres: np.ndarray, g: VehicleGeometry, mesh: TriMesh, phi: float) -> np.ndarray:
    """Number of the group of the original skin nearest to every new triangle. Those behind the vehicle, the sting, come after all groups."""
    group = np.zeros(len(mesh.faces), int)
    for i, (start, stop) in enumerate(mesh.groups.values()):
        group[start:stop] = i
    corners = to_flow(mesh.vertices, g.length, phi)[mesh.faces]
    # Several points per triangle, since those of a long tube are long too.
    samples = np.einsum("wc,fcx->fwx", _BARYCENTRIC, corners)
    _, near = cKDTree(samples.reshape(-1, 3)).query(centres)
    patch = group[near // len(_BARYCENTRIC)]
    return np.where(centres[:, 0] > g.length + 1e-3 * g.ref_diameter, len(mesh.groups), patch)


# --- meshing ------------------------------------------------------------------------------------


def _set_sizes(gmsh, skin: list[int], on_fin: list[bool] | None, nose: float, size: SkinSize, places: Sequence[tuple[float, float, float]] = ()) -> None:
    """Small triangles at sharp edges and at the nose tip, growing with the distance from them.

    ``on_fin`` tells which surfaces belong to fins. If that is not known, all edges count as those of the
    body, and ``places`` are the stations x (m) between which there are fins, and the radius they begin at.
    """
    fin = dict(zip(skin, on_fin or [False] * len(skin)))
    edges: dict[float, list[int]] = {size.edge: [], size.fin_edge: [], 0.5 * size.fin: []}
    for _, c in gmsh.model.getBoundary([(2, t) for t in skin], combined=False, oriented=False):
        beside = sorted({int(t) for t in gmsh.model.getAdjacencies(1, c)[0]} & fin.keys())
        if len(beside) == 2 and _is_sharp(gmsh, c, *beside, exact=on_fin is not None):
            both = fin[beside[0]] + fin[beside[1]]
            edges[(size.edge, 0.5 * size.fin, size.fin_edge)[both]].append(c)
    field = gmsh.model.mesh.field
    fields = []
    for length, curves in edges.items():
        if curves:
            near = field.add("Distance")
            field.setNumbers(near, "CurvesList", sorted(set(curves)))
            field.setNumber(near, "Sampling", 200)
            grow = field.add("MathEval")
            field.setString(grow, "F", f"{length:.6g} + {size.growth:.6g} * F{near}")
            fields.append(grow)
    tip = field.add("MathEval")
    field.setString(tip, "F", f"{0.5 * size.edge:.6g} + {size.growth:.6g} * Sqrt((x - {nose:.9g})^2 + y^2 + z^2)")
    fields.append(tip)
    for start, stop, radius in places:
        around = field.add("MathEval")
        field.setString(around, "F", f"{size.fin:.6g} + {size.growth:.6g} * ({outside('x', start, stop)} + {outside('Sqrt(y^2 + z^2)', radius, 1e3)})")
        fields.append(around)
    if any(fin.values()):
        flat = field.add("Constant")
        field.setNumbers(flat, "SurfacesList", [t for t, f in fin.items() if f])
        field.setNumber(flat, "VIn", size.fin)
        field.setNumber(flat, "VOut", 1e22)
        fields.append(flat)
    smallest = field.add("Min")
    field.setNumbers(smallest, "FieldsList", fields)
    field.setAsBackgroundMesh(smallest)
    for option in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
        gmsh.option.setNumber(f"Mesh.{option}", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size.body)


def _is_sharp(gmsh, curve: int, first: int, second: int, exact: bool) -> bool:
    """Whether two surfaces meet at an angle or, if they are ``exact``, fold back on each other like those at a thin edge."""
    low, high = gmsh.model.getParametrizationBounds(1, curve)
    t = [0.5 * (float(low[0]) + float(high[0]))]
    p = np.array(gmsh.model.getValue(1, curve, t))
    normals = [np.array(gmsh.model.getNormal(s, gmsh.model.reparametrizeOnSurface(1, curve, t, s))) for s in (first, second)]
    folded = exact and (_middle(gmsh, first) - p) @ (_middle(gmsh, second) - p) > 0.0
    return bool(abs(normals[0] @ normals[1]) < math.cos(_SHARP) or folded)


def _mesh_surfaces(gmsh, skin: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mesh only these surfaces. Returns points, triangles, and the position in ``skin`` of each triangle's surface."""
    gmsh.model.setVisibility(gmsh.model.getEntities(), 0)
    gmsh.model.setVisibility([(2, t) for t in skin], 1, recursive=True)
    gmsh.option.setNumber("Mesh.MeshOnlyVisible", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    corners = [gmsh.model.mesh.getElementsByType(2, t)[1].astype(int).reshape(-1, 3) for t in skin]
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    used, triangles = np.unique(np.concatenate(corners), return_inverse=True)
    where = np.zeros(int(tags.max()) + 1, int)
    where[tags.astype(int)] = np.arange(len(tags))
    entity = np.repeat(np.arange(len(skin)), [len(c) for c in corners])
    return xyz.reshape(-1, 3)[where[used]], triangles.reshape(-1, 3), entity


def _finished(points: np.ndarray, triangles: np.ndarray, entity: np.ndarray, patch: np.ndarray, markers: list[str], titles: list[str], half: bool) -> Surface:
    """Wind all triangles outward and check that the skin is closed. ``entity`` tells which triangles were meshed together."""
    if half:
        points[np.abs(points[:, 1]) < _ON_PLANE, 1] = 0.0
        points, triangles, entity, patch = _without_ears(points, triangles, entity, patch)
    triangles = _wound_alike(triangles, entity, int(entity.max()) + 1)
    p = points[triangles]
    if (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * p.mean(axis=1)).sum() < 0.0:
        triangles = triangles[:, ::-1]
    edges, times = np.unique(np.sort(_edges(triangles), axis=1), axis=0, return_counts=True)
    rim = edges[times == 1]
    if times.max() > 2 or (len(rim) and not (half and (points[rim][..., 1] == 0.0).all())):
        raise MeshingError("the mesh of the skin has holes or overlaps; check that fins and body parts of the vehicle join cleanly")
    return Surface(points, triangles, patch, markers, titles)


def _without_ears(points: np.ndarray, triangles: np.ndarray, entity: np.ndarray, patch: np.ndarray):
    """Drop triangles with all corners on the symmetry plane, as they occur at a pointed tip. They enclose nothing."""
    kept = (points[triangles][..., 1] != 0.0).any(axis=1)
    used, corners = np.unique(triangles[kept], return_inverse=True)
    return points[used], corners.reshape(-1, 3), entity[kept], patch[kept]


def _edges(triangles: np.ndarray) -> np.ndarray:
    """Directed edges (3 M, 2), those of one triangle M apart."""
    return np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])


def _wound_alike(triangles: np.ndarray, entity: np.ndarray, count: int) -> np.ndarray:
    """Flip whole surfaces until neighbours traverse their common edges in opposite directions."""
    directed = _edges(triangles)
    owner = np.tile(entity, 3)
    key = np.sort(directed, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    same = (key[order[1:]] == key[order[:-1]]).all(axis=1)
    a, b = order[:-1][same], order[1:][same]
    across = owner[a] != owner[b]
    a, b = a[across], b[across]
    agree = np.zeros((count, count), int)
    np.add.at(agree, (owner[a], owner[b]), np.where(directed[a, 0] == directed[b, 0], -1, 1))
    agree += agree.T
    sign = np.zeros(count, int)
    for seed in range(count):
        if sign[seed]:
            continue
        sign[seed], front = 1, [seed]
        while front:
            i = front.pop()
            for j in np.flatnonzero(agree[i]):
                if not sign[j]:
                    sign[j] = sign[i] * np.sign(agree[i, j])
                    front.append(int(j))
    return np.where(sign[entity][:, None] > 0, triangles, triangles[:, ::-1])
