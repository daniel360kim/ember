"""Panel layout: the body as a structured grid of flat panels, the fins as vortex lattices.

Coordinates are body axes in metres. The body grid runs from the nose tip aft. Behind a blunt
base it continues as a long closed cylinder standing in for the separated wake, so that the flow
leaves the base edge smoothly instead of turning around it.

Two alignments carry most of the accuracy near the fins: every fin stands on a grid line of the
body, and the rows of the body meet the root corners of its vortex rings. The potential jump
across a fin root, which is the lift carried over onto the body, then falls between panels and
is represented exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...geometry.model import FinGeometry, VehicleGeometry
from .singularities import Quads
from .skin import fin_azimuths, skin_radii

AXIS = np.array([0.0, 0.0, 1.0])

_CORNER = np.radians(8.0)   # a sharper kink in the contour is a corner and gets its own row edge
_WAKE_LENGTH = 10.0         # length of the body wake over the largest diameter, fins included
_FAR = 100.0                # length of the fin wakes over radius + span + chord


@dataclass(frozen=True)
class Resolution:
    """Panel density. :meth:`scaled` spreads the error evenly: at factor 1, halving any one of
    these sizes moves the normal force of a typical finned rocket by at most 0.2 percent and its
    centre of pressure by 0.01 calibres."""

    sectors: int             # panels around the body, more if the fins need them
    chordwise: int           # lattice panels along the chord of each fin
    spanwise: int            # and along its span
    axial: float             # largest length of a body panel over the reference diameter

    @classmethod
    def scaled(cls, factor: float) -> Resolution:
        """Every direction refined together; 1 gives about 2400 panels on a typical rocket."""
        return cls(max(8, round(32 * factor)), max(3, round(8 * factor)), max(4, round(10 * factor)), 0.6 / factor)


@dataclass
class BodyGrid:
    points: np.ndarray       # (rows + 1, sectors, 3), nose tip to end of wake; points[:, k] is grid line k
    skin_rows: int           # rows on the real surface; the others continue the base downstream
    azimuth: np.ndarray      # (sectors,) rad, of the grid lines
    warnings: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return self.points.shape[0] - 1, self.points.shape[1]

    def corners(self, rows: int) -> np.ndarray:
        """Vertex numbers (rows * sectors, 4) of the panels of the first ``rows`` rows."""
        n = self.shape[1]
        i, k = np.meshgrid(np.arange(rows), np.arange(n), indexing="ij")
        k1 = (k + 1) % n
        return np.stack([i * n + k, (i + 1) * n + k, (i + 1) * n + k1, i * n + k1], axis=-1).reshape(-1, 4)

    def quads(self, stretch: np.ndarray) -> Quads:
        """All panels, row by row, with the coordinates multiplied by ``stretch``."""
        return Quads(self.points.reshape(-1, 3) * stretch, self.corners(self.shape[0]))

    def line_radius(self, line: int, z: np.ndarray) -> np.ndarray:
        """Radius of the surface along a grid line at stations ``z``."""
        p = self.points[::-1, line]
        return np.interp(z, p[:, 2], np.hypot(p[:, 0], p[:, 1]))


@dataclass
class FinLattice:
    """Vortex rings of one fin. Arrays run (chordwise, spanwise), from leading edge and root."""

    fin_set: int             # index into ``VehicleGeometry.fins``
    line: int | None         # grid line of the body it stands on
    rings: np.ndarray        # (nc + 1, ns + 1, 3) ring corners, the last row on the trailing edge
    control: np.ndarray      # (nc, ns, 3) points where the flow must be tangential
    normal: np.ndarray       # (3,) of the lattice plane, toward increasing azimuth
    tangency: np.ndarray     # (3,) normal of the real fin, which the cant tilts
    wake: np.ndarray         # (nw + 1, ns + 1, 3) from the trailing edge downstream
    planform: np.ndarray     # (nc + 1, ns + 1, 3) corners of panels covering the real, canted fin


def panel_layout(g: VehicleGeometry, panels: int) -> tuple[BodyGrid | None, list[FinLattice]]:
    """Body grid and fin lattices with about ``panels`` panels in total, body wake included.

    A finned rocket needs some 400 for the fewest rows and strips that make sense; asking for less
    gives that. A geometry without body segments gives the fins alone.
    """
    if panels < 100:
        raise ValueError(f"the resolution is a number of panels, 100 or more, not {panels}")
    if not g.segments and not g.fins:
        raise ValueError("the vehicle has neither a body nor fins to solve the flow around")
    factor = 1.0
    for _ in range(4):
        res = Resolution.scaled(factor)
        grid = body_grid(g, res) if g.segments else None
        count = sum(f.count for f in g.fins) * res.chordwise * res.spanwise + (int(np.prod(grid.shape)) if grid else 0)
        if 0.9 < count / panels < 1.1:
            break
        factor *= np.sqrt(panels / count)
    return grid, fin_lattices(g, res, grid)


# --- body --------------------------------------------------------------------------


def body_profile(g: VehicleGeometry) -> np.ndarray:
    """Outer contour (N, 2) as (z, r), from the nose tip to the edge of the base."""
    pts = np.concatenate([np.column_stack([s.z, s.r]) for s in g.segments])[::-1]
    if pts[0, 1] > 0:
        pts = np.vstack([[pts[0, 0], 0.0], pts])                # a flat front face closes the body
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-7 * g.length]
    return pts[keep]


def body_grid(g: VehicleGeometry, res: Resolution) -> BodyGrid:
    """Structured panels over the skin, from the CAD mesh where there is one, and the body's wake."""
    profile = body_profile(g)
    size = res.axial * g.ref_diameter
    rings = _ring_fractions(res.chordwise)
    fin_z = np.concatenate([np.empty(0), *(f.z_root_le - rings * f.root_chord for f in g.fins)])
    fin_size = np.repeat([f.root_chord / res.chordwise for f in g.fins], len(rings))
    on_body = (fin_z > 0) & (fin_z < g.length)
    s = _arc_length(profile)
    edges = _row_edges(profile, fin_z[on_body], fin_size[on_body], size, 3.0 * np.pi / res.sectors)
    z, r = np.interp(edges, s, profile[:, 0]), np.interp(edges, s, profile[:, 1])

    azimuth = _grid_lines(g.fins, res)
    radii, warnings = np.tile(r[:, None], len(azimuth)), []
    if g.mesh is not None:
        radii, warnings = skin_radii(g, z, r, azimuth)
    skin_rows = len(z) - 1
    if r[-1] > 1e-6 * g.ref_diameter:
        reach = max([g.ref_diameter] + [2 * (f.body_radius + f.span) for f in g.fins])
        back = z[-1] - _wake_stations(edges[-1] - edges[-2], _WAKE_LENGTH * reach)
        z = np.r_[z, back, back[-1]]
        radii = np.vstack([radii, np.tile(radii[-1], (len(back), 1)), np.zeros(len(azimuth))])

    # The polygon through points of a circle has less than its area. Scaling makes every cross
    # section exact, and with it the slender-body normal force.
    width = np.diff(np.r_[azimuth, azimuth[0] + 2 * np.pi])
    radii = radii * np.sqrt(2 * np.pi / np.sin(width).sum())
    points = np.stack([radii * np.cos(azimuth), radii * np.sin(azimuth), np.tile(z[:, None], len(azimuth))], axis=-1)
    return BodyGrid(points, skin_rows, azimuth, warnings)


def _arc_length(profile: np.ndarray) -> np.ndarray:
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]


def _graded_count(x: np.ndarray, marks: np.ndarray, sizes: np.ndarray, largest: float, growth: float) -> np.ndarray:
    """Number of cells between ``x[0]`` and ``x`` if they measure ``sizes`` at ``marks`` and grow
    by ``growth`` per unit distance from there up to ``largest``."""
    size = np.minimum(largest, (sizes + growth * np.abs(x[:, None] - marks)).min(1))
    return np.r_[0.0, np.cumsum(0.5 * (1 / size[1:] + 1 / size[:-1]) * np.diff(x))]


def _row_edges(profile: np.ndarray, fin_z: np.ndarray, fin_size: np.ndarray, largest: float, turn: float) -> np.ndarray:
    """Arc lengths of the row edges along the contour.

    Rows are short at the nose tip, corners, base and fin roots, longer in between, and bend by
    at most about ``turn`` radians each. Corners and the stations ``fin_z`` are row edges.
    """
    s = _arc_length(profile)
    slope = np.arctan2(np.diff(profile[:, 1]), -np.diff(profile[:, 0]))
    bend = np.abs(np.diff(slope))
    corner = bend > _CORNER
    marks = np.r_[0.0, s[-1], s[1:-1][corner], np.interp(-fin_z, -profile[:, 0], s)]
    sizes = np.r_[0.25 * largest, 0.4 * largest, np.full(corner.sum(), 0.3 * largest), fin_size]

    x = np.unique(np.r_[np.linspace(0.0, s[-1], 2000), s])
    count = _graded_count(x, marks, sizes, largest, 0.25)
    turned = np.r_[0.0, np.cumsum(np.where(corner, 0.0, bend))]
    count = count + np.interp(x, 0.5 * (s[1:] + s[:-1]), turned) / turn

    edges: list[float] = []
    for mark, size in zip(marks, sizes):                        # first come, first served
        if all(abs(mark - e) > 0.35 * size for e in edges):
            edges.append(float(mark))
    c = np.interp(np.sort(edges), x, count)
    steps = np.maximum(1, np.round(np.diff(c))).astype(int)
    fine = np.concatenate([a + (b - a) * np.arange(n) / n for a, b, n in zip(c[:-1], c[1:], steps)])
    return np.interp(np.r_[fine, c[-1]], count, x)


def _wake_stations(first: float, length: float) -> np.ndarray:
    """Distances behind the base, each step 1.8 times the last."""
    n = int(np.ceil(np.log1p(0.8 * length / first) / np.log(1.8)))
    d = 1.8 ** np.arange(1, n + 1) - 1.0
    return d * length / d[-1]


def _grid_lines(fins: list[FinGeometry], res: Resolution) -> np.ndarray:
    """Azimuths of the grid lines: one on every fin, the gaps between fins graded.

    Next to a fin a panel is 0.6 fin strips wide. A wider one shows the first control points of
    the fin the individual edges of the body panels instead of a smooth surface. At least three
    panels separate neighbouring fins, the least that one-sided differences need.
    """
    full, largest = 2.0 * np.pi, 2.0 * np.pi / res.sectors
    if not fins:
        return np.arange(res.sectors) * largest
    at = np.concatenate([np.mod(fin_azimuths(f) + 1e-9, full) - 1e-9 for f in fins])
    size = np.concatenate([np.full(f.count, 0.6 * f.span / (res.spanwise * f.body_radius)) for f in fins])
    order = np.argsort(at)
    at, size = at[order], np.minimum(size[order], largest)
    first = np.flatnonzero(np.r_[True, np.diff(at) > 1e-6])     # fins of two sets may be in line
    at, size = at[first], np.minimum.reduceat(size, first)
    lines = []
    for a0, a1, h0, h1 in zip(at, np.r_[at[1:], at[0] + full], size, np.r_[size[1:], size[0]]):
        x = np.linspace(0.0, a1 - a0, 400)
        count = _graded_count(x, np.array([0.0, a1 - a0]), np.array([h0, h1]), largest, 0.2)
        n = max(3, int(np.ceil(count[-1])))
        lines.append(a0 + np.interp(np.arange(n) * count[-1] / n, count, x))
    return np.concatenate(lines)


# --- fins --------------------------------------------------------------------------


def chord_lines(f: FinGeometry, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leading and trailing edge behind the root leading edge at heights ``y`` above the root.

    A notched planform is bridged: the chord runs from its foremost to its aftmost point. The
    root itself runs along the body, which on a cone is not where the outline crosses y = 0.
    """
    a, b = f.outline, np.roll(f.outline, -1, axis=0)
    crossing = np.abs(b[:, 1] - a[:, 1]) > 1e-9 * f.span
    a, b = a[crossing], b[crossing]
    y = np.clip(np.asarray(y, float), f.outline[:, 1].min(), f.outline[:, 1].max())
    t = (y[:, None] - a[:, 1]) / (b[:, 1] - a[:, 1])
    hit = (t > -1e-9) & (t < 1.0 + 1e-9)
    x = a[:, 0] + t * (b[:, 0] - a[:, 0])
    root = y <= 0
    return np.where(root, 0.0, np.where(hit, x, np.inf).min(1)), np.where(root, f.root_chord, np.where(hit, x, -np.inf).max(1))


def _ring_fractions(nc: int) -> np.ndarray:
    """Chord fractions of the bound vortices, a quarter into each panel, and the trailing edge."""
    return np.r_[(np.arange(nc) + 0.25) / nc, 1.0]


def fin_lattices(g: VehicleGeometry, res: Resolution, grid: BodyGrid | None) -> list[FinLattice]:
    """One lattice per fin, vortices at the quarter and control points at the three-quarter chord
    of each panel.

    The strips have equal widths and end a quarter strip short of the tip, the inset that makes
    the lift converge quickly (Hough, J. Aircraft 10, 1973). On rectangular, delta, swept and
    circular wings it came within 0.3 percent at the default density, where cosine spacing up to
    the tip was still 1 to 4 percent high.

    The lattice is not tilted by the cant. That enters through the tangency condition, as
    incidence does in thin-aerofoil theory, so the root stays on the grid line of the body.
    """
    return [_lattice(f, i, a, res, grid) for i, f in enumerate(g.fins) for a in fin_azimuths(f)]


def _lattice(f: FinGeometry, fin_set: int, azimuth: float, res: Resolution, grid: BodyGrid | None) -> FinLattice:
    nc, ns = res.chordwise, res.spanwise
    out = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    normal = np.cross(AXIS, out)
    line = None if grid is None else int(np.argmax(np.cos(grid.azimuth - azimuth)))

    def surface(xi: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Points at chord fractions ``xi`` and heights ``y``, with y = 0 on the skin."""
        le, te = chord_lines(f, y)
        z = f.z_root_le - (le + xi[:, None] * (te - le))
        root = f.body_radius if grid is None else grid.line_radius(line, z)
        r = root + (f.body_radius + f.span - root) * (y / f.span)
        return r[..., None] * out + z[..., None] * AXIS

    y = f.span * np.arange(ns + 1) / (ns + 0.25)
    rings = surface(_ring_fractions(nc), y)
    control = surface((np.arange(nc) + 0.75) / nc, y)
    planform = surface(np.arange(nc + 1) / nc, np.r_[y[:-1], f.span])
    lever = planform[..., 2:] - planform[[0, -1], 0, 2].mean()  # the cant turns the fin about the middle of its root
    return FinLattice(
        fin_set, line, rings, 0.5 * (control[:, 1:] + control[:, :-1]), normal,
        tangency=np.cos(f.cant) * normal - np.sin(f.cant) * AXIS,
        wake=_trailing_sheet(rings[-1], out, f, grid, line),
        planform=planform + lever * (np.sin(f.cant) * normal + (np.cos(f.cant) - 1.0) * AXIS),
    )


def _trailing_sheet(edge: np.ndarray, out: np.ndarray, f: FinGeometry, grid: BodyGrid | None, line: int | None) -> np.ndarray:
    """Wake of the trailing edge ``edge`` (ns + 1, 3), parallel to the body axis.

    Where the body tapers behind the fin the sheet follows it with ``r^2 - r_body^2`` constant,
    the streamlines of an axisymmetric displacement flow, so its inner edge stays on the skin.
    """
    sheet = edge[None]
    if grid is not None:
        rows = grid.points[:-1, line]
        rows = rows[rows[:, 2] < edge[0, 2] - 1e-9]
        radius = edge @ out
        r = np.sqrt(np.maximum(radius**2 - radius[0] ** 2 + (rows[:, :2] ** 2).sum(1)[:, None], 0.0))
        z = np.minimum(rows[:, 2:], edge[:, 2])                 # a swept tip may trail behind the first rows
        sheet = np.concatenate([sheet, r[..., None] * out + z[..., None] * AXIS])
    far = sheet[-1] - _FAR * (f.body_radius + f.span + f.root_chord) * AXIS
    return np.concatenate([sheet, far[None]])
