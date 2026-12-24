"""The surface the air sees, as one closed mesh.

Parts on the outside are united with a plug, a solid of revolution that ends just under the
measured body outline. The plug swallows every internal part, closes the open tail and leaves
the outer surface of the parts untouched. A flat fin root meets a round tube along a line only,
so parts that stop a hair short of the body are moved in to touch it. When a mesh is too broken
for solid modelling the skin is wrapped around it on a voxel grid instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, Manifold, ManifoldError, Mesh64, OpType
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..geometry.mesh import BASE
from ..geometry.model import TriMesh
from .outline import Outline
from .triangles import compact, encloses, face_normals, joined

OPENINGS = "openings"       # group of the faces that close holes in the side of the body
_FACETS = 96                # of the plug; only its flat end is normally visible
_CELLS = 8_000_000          # of the grid a broken mesh is wrapped on, unless
_POINTS = 1_000_000         # marks on its surface or
_LONGEST = 20_000           # cells along its longest side would be exceeded, by something flat or thin
_SAMPLES = 300_000          # points on the skin at most, to look for parts that are not on it
_CLEARANCE = 2.5e-3         # of the plug below the outer surface, over the body radius; walls have to be thicker
_HAIRLINE = 0.01            # widest gap beside the body that is closed, over the body radius


@dataclass
class Skin:
    solid: Manifold                 # parts where the file puts them, cavities included
    mesh: TriMesh                   # groups: part names, the flat aft end, closed openings
    sources: dict[int, str]         # part name by the original id manifold3d gave it
    detached: int                   # pieces that float beside the body
    cell: float = 0.0               # m, grid spacing if the skin is wrapped, 0 if it is exact


def to_solid(mesh: TriMesh) -> Manifold | None:
    """The mesh as a solid, or None if its topology does not allow it."""
    try:
        solid = Manifold(Mesh64(np.ascontiguousarray(mesh.vertices, np.float64), np.ascontiguousarray(mesh.faces, np.uint64)))
        return solid.as_original() if solid.volume() > 0 else None
    except ManifoldError:
        return None


def union(solids: list[Manifold]) -> Manifold:
    return Manifold.batch_boolean(solids, OpType.Add)


def build_skin(solids: dict[str, Manifold], outline: Outline, aft: float) -> Skin:
    """Unite the parts on the outside with the plug. ``aft`` is the station of the aft end."""
    plug = _plug(outline, aft).as_original()
    sources = {s.original_id(): name for name, s in solids.items()}
    exact = union([*solids.values(), plug])
    shells = _shells(exact, sources, outline)
    overlap = (2.0 * outline.rings.sagitta + 1e-3) * outline.r.max()    # to reach the flats of the facets
    moves = {name: s.inward(overlap) for s in shells if not s.core and s.gap <= _HAIRLINE * outline.r.max() for name in s.parts}
    if moves:
        touching = union([*(s.translate(moves[name]) if name in moves else s for name, s in solids.items()), plug])
        shells = _shells(touching, sources, outline)
    return Skin(exact, _grouped(shells, outline, aft, 1e-6 * float(np.ptp(outline.z))), sources, _detached(shells, outline))


def wrap_skin(meshes: dict[str, TriMesh], outline: Outline, aft: float) -> Skin:
    """Closed surface around meshes that need not be closed, consistent or free of overlaps.

    The meshes and the plug are marked on a grid. Everything that a flood from outside cannot
    reach through gaps of up to four cells is solid; its boundary is then pulled back onto the
    original triangles. Raises ValueError when that is not possible.
    """
    try:
        from skimage.measure import marching_cubes  # slow to import and rarely needed
    except ImportError:
        raise ValueError("wrapping broken meshes needs scikit-image; run: pip install 'ember-sim[cad]'") from None
    names = list(meshes)
    vertices, faces, owner = joined([meshes[n] for n in names])
    lo, hi = vertices.min(0), vertices.max(0)
    h = _grid_spacing(vertices, faces)
    points, source = _scatter(vertices, faces, 0.5 * h)
    origin = lo - 5 * h
    shape = np.ceil((hi - lo) / h).astype(int) + 10
    marked = np.zeros(shape, bool)
    marked[tuple(((points - origin) / h).astype(int).T)] = True
    marked |= _plug_cells(outline, aft, origin, h, shape)

    reach = 2
    outside, _ = ndimage.label(~ndimage.binary_dilation(marked, iterations=reach))
    solid = ndimage.binary_erosion(outside != outside[0, 0, 0], iterations=reach)
    v, f, *_ = marching_cubes(ndimage.gaussian_filter(solid.astype(np.float32), 0.7), 0.5)
    f = f[:, ::-1] if _signed_volume(v, f) < 0 else f
    near = _Near(points, source)
    solid = to_solid(TriMesh(_pull_back(origin + (v + 0.5) * h, vertices, faces, near, h), f))
    if solid is None:
        raise ValueError("the outer surface could not be closed; repair the mesh in a CAD or mesh editor and import it again")
    solid = solid.simplify(0.05 * h)                    # thousands of cells lie on every flat facet
    shells = _shells(solid, {}, outline)
    for s in shells:
        s.owner = np.array(names, dtype=object)[owner[near(s.vertices[s.faces].mean(1))[2]]]
    return Skin(solid, _grouped(shells, outline, aft, 0.5 * h), {}, _detached(shells, outline), cell=h)


def _grid_spacing(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Cell size that fills the box around a mesh with ``_CELLS``, or a larger one that keeps within the other limits, m."""
    size, area = np.ptp(vertices, axis=0), float(face_normals(vertices, faces)[1].sum())
    return max(float(np.prod(size) / _CELLS) ** (1 / 3), 2.0 * float(np.sqrt(area / _POINTS)), float(size.max()) / _LONGEST)


def missing(meshes: dict[str, TriMesh], skin: Skin, outline: Outline) -> list[str]:
    """Names of the meshes with corners well outside of the body that are not on the skin."""
    if not meshes:
        return []
    v, f = skin.mesh.vertices, skin.mesh.faces
    reach = 0.1 * float(outline.r.max()) + 3.0 * skin.cell
    near = _Near(*_scatter(v, f, max(0.3 * reach, float(np.sqrt(face_normals(v, f)[1].sum() / _SAMPLES)))))
    out = []
    for name, m in meshes.items():
        outside = m.vertices[np.hypot(m.vertices[:, 0], m.vertices[:, 1]) > outline.radius(m.vertices[:, 2]) + reach]
        if np.isinf(near(outside, reach)[0]).any():
            out.append(name)
    return out


class _Near:
    """Nearest of many points spread over the triangles, and the face it lies on."""

    def __init__(self, points: np.ndarray, source: np.ndarray):
        self.points, self.source = points, source
        self.tree = cKDTree(points, balanced_tree=False, compact_nodes=False)

    def __call__(self, v: np.ndarray, reach: float = np.inf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Distance (inf beyond ``reach``), nearest point and its face."""
        distance, k = self.tree.query(v, distance_upper_bound=reach)
        k = np.minimum(k, len(self.points) - 1)
        return distance, self.points[k], self.source[k]


def _scatter(vertices: np.ndarray, faces: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Points spread evenly over the triangles, about ``spacing`` apart, and their faces."""
    count = np.ceil(face_normals(vertices, faces)[1] / spacing**2).astype(int) + 1
    source = np.repeat(np.arange(len(faces)), count)
    k = np.arange(len(source)) - np.repeat(np.cumsum(count) - count, count)
    # Additive recurrence with the plastic number: low discrepancy in the unit square (M. Roberts, 2018).
    u, v = (0.5 + 0.7548776662466927 * k) % 1.0, (0.5 + 0.5698402909980532 * k) % 1.0
    u, v = np.where(u + v > 1.0, 1.0 - u, u), np.where(u + v > 1.0, 1.0 - v, v)
    a, b, c = (vertices[faces[source, i]] for i in range(3))
    points = a + u[:, None] * (b - a) + v[:, None] * (c - a)
    corners = faces.ravel()
    return np.concatenate([points, vertices[corners]]), np.concatenate([source, np.repeat(np.arange(len(faces)), 3)])


def _plug_cells(o: Outline, aft: float, origin: np.ndarray, h: float, shape: np.ndarray) -> np.ndarray:
    x, y, z = (origin[k] + (np.arange(shape[k]) + 0.5) * h for k in range(3))
    r = np.where(z > aft, o.radius(z), 0.0) - h
    return np.hypot(x[:, None], y[None])[:, :, None] < r[None, None]


def _pull_back(v: np.ndarray, vertices: np.ndarray, faces: np.ndarray, near: _Near, h: float) -> np.ndarray:
    """Move grid vertices onto the plane of the nearest original triangle, or onto its nearest point past an edge."""
    distance, point, source = near(v, 2.0 * h)
    normal = face_normals(vertices, faces)[0][source]
    foot = v - np.einsum("ij,ij->i", v - point, normal)[:, None] * normal
    past = np.linalg.norm(foot - point, axis=1) > 0.6 * h
    return np.where(np.isinf(distance)[:, None], v, np.where(past[:, None], point, foot))


def _signed_volume(v: np.ndarray, f: np.ndarray) -> float:
    return float(np.einsum("ij,ij->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])))


def revolved(z: np.ndarray, r: np.ndarray, facets: int) -> Manifold:
    """Solid of revolution about z under the profile ``r(z)``, ascending ``z``."""
    tolerance = 2e-5 * float(z[-1] - z[0])
    outline = np.concatenate([[(0.0, z[0])], np.column_stack([r, z]), [(0.0, z[-1])]])
    return Manifold.revolve(CrossSection([outline]).simplify(tolerance), facets)


def _plug(o: Outline, aft: float) -> Manifold:
    """Solid of revolution just inside the body's facets, from the aft end to near the tip.

    A cavity that remains ahead of it is enclosed, so it is dropped with the other cavities.
    """
    k = o.body & (o.z >= aft) & (o.r > 0.15 * o.r.max())
    z, rho, r = o.z[k], o.rho[k], o.r[k]
    on_body = np.where(o.round[k][:, None], np.abs(rho - r[:, None]) < 3.0 * o.tolerance * r[:, None], rho > 0)
    inner = np.where(on_body, rho, np.inf).min(1)       # rays that look into a hole are not on the body
    inner = np.where(np.isinf(inner), (1.0 - 1.5 * o.tolerance) * r, inner)
    inner = np.minimum(np.minimum(np.append(inner[1:], inner[-1]), np.append(inner[0], inner[:-1])), inner)
    return revolved(np.append(aft, z), np.append(inner[0], inner) - _CLEARANCE * r.max(), _FACETS)


def _with_owner(solid: Manifold, sources: dict[int, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices, faces, and the name of the part every face comes from."""
    mesh = solid.to_mesh64()
    runs = np.diff(np.asarray(mesh.run_index, np.int64)) // 3
    names = np.array([sources.get(int(i), OPENINGS) for i in mesh.run_original_id], dtype=object)
    return np.array(mesh.vert_properties[:, :3]), np.asarray(mesh.tri_verts, np.int64), np.repeat(names, runs)


@dataclass
class _Shell:
    """One connected outer surface."""

    vertices: np.ndarray
    faces: np.ndarray
    owner: np.ndarray       # part name per face
    gap: float              # smallest distance to the body, m; about 0 or less for what reaches it
    core: bool              # the body itself, with everything joined to it

    @property
    def parts(self) -> set[str]:
        return set(self.owner)

    def inward(self, overlap: float) -> np.ndarray:
        """Move toward the axis that closes the gap and a little more."""
        x, y, _ = self.vertices.mean(0)
        distance = np.hypot(x, y)
        return -np.array([x, y, 0.0]) / distance * (self.gap + overlap) if distance > 0.0 else np.zeros(3)


def _shells(solid: Manifold, sources: dict[int, str], outline: Outline) -> list[_Shell]:
    """The connected outer surfaces, largest first. Walls of enclosed cavities are dropped."""
    size = float(np.ptp(outline.z))
    vertices, faces, owner = _with_owner(solid.simplify(1e-6 * size), sources)      # without the slivers rounding leaves at seams
    n = len(vertices)
    a, b = faces[:, [0, 1]].ravel(), faces[:, [1, 2]].ravel()
    label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1][faces[:, 0]]
    p, q, s = (vertices[faces[:, k]] for k in range(3))
    volume = np.bincount(label, weights=np.einsum("ij,ij->i", p, np.cross(q, s)))
    inside = np.array([0.0, 0.0, float(outline.z[outline.r.argmax()])])
    shells = []
    for k in np.argsort(-volume):
        if volume[k] > 1e-9 * volume.max():
            v, f = compact(vertices, faces[label == k])
            height = np.hypot(v[:, 0], v[:, 1]) - outline.radius(v[:, 2])
            shells.append(_Shell(v, f, owner[label == k], float(height.min()), encloses(v, f, inside)))
    if not shells:
        raise ValueError("nothing solid is left of the outside")
    return shells


def _detached(shells: list[_Shell], outline: Outline) -> int:
    """Number of pieces that float clear of the body."""
    return sum(not s.core and s.gap > _HAIRLINE * outline.r.max() for s in shells)


def _grouped(shells: list[_Shell], outline: Outline, aft: float, tolerance: float) -> TriMesh:
    """One mesh with its faces sorted by part, and the aft end of the body, flat to ``tolerance``, as a group of its own."""
    vertices, faces, _ = joined([TriMesh(s.vertices, s.faces) for s in shells])
    owner = np.concatenate([s.owner for s in shells])
    area, centre = face_normals(vertices, faces)[1], vertices[faces].mean(1)
    flat = (np.abs(vertices[faces][:, :, 2] - aft) < tolerance).all(1) & (np.hypot(centre[:, 0], centre[:, 1]) < outline.r[outline.body][0])
    sliver = (owner == OPENINGS) & (area < 1e-9 * area.sum())       # in the seam between two parts, from rounding
    names, index = np.unique(np.where(flat | sliver, BASE, owner).astype(str), return_inverse=True)
    order = np.argsort(index, kind="stable")
    count = np.bincount(index)
    stop = np.cumsum(count)
    return TriMesh(vertices, faces[order], {str(n): (int(b - c), int(b)) for n, b, c in zip(names, stop, count)})
