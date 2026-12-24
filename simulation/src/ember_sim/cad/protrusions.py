"""Finds and measures what sticks out of the body: fins, launch lugs, rail buttons, the rest.

Cutting the body of revolution out of the skin leaves one solid per protrusion. A fin is a flat
one whose plane holds the axis; its outline is the shadow it casts along its own normal.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
from manifold3d import Manifold

from ..geometry.fins import fin_outline, half_thickness
from ..geometry.model import DragItem, FinGeometry
from ..spec.vehicle import FinSet
from .skin import Skin, revolved
from .triangles import solid_properties

Surface = Callable[[np.ndarray], np.ndarray]    # body radius at given stations

_CLEARANCES = (0.005, 0.02, 0.05, 0.1, 0.2)     # of the cut above the body, over its radius
_SECTIONS = ("square", "rounded", "double_wedge", "airfoil")
_MAX_TILT = np.sin(np.radians(20.0))


@dataclass
class Protrusion:
    solid: Manifold
    vertices: np.ndarray
    faces: np.ndarray
    part: str | None        # CAD part it belongs to
    clearance: float        # it was cut off this far above the body, m
    height: float           # above the body, m
    blur: float             # m, detail below this is an artefact of a wrapped skin


@dataclass
class Fin:
    """One measured fin."""

    part: str | None
    angle: float            # roll position of the root mid-chord, rad from body +x
    cant: float             # rad, positive spins the rocket about +z
    lean: float             # rad between the fin's plane and the radial direction
    z_root_le: float
    body_radius: float      # at the root leading edge
    outline: np.ndarray     # (M, 2) as in FinGeometry
    root_chord: float
    span: float
    thickness: float
    taper: float            # largest over smallest thickness along the span
    section: str
    holes: float            # share of the outline that is cut out


def find_protrusions(skin: Skin, z: np.ndarray, radius: Surface) -> list[Protrusion]:
    """Solids left of the skin outside the body profile, which is sampled at stations ``z``."""
    scale = float(radius(z).max())
    # Wrapping fills the corner between a fin and the body, so cut above that.
    clearances = [c * scale + 2.5 * skin.cell for c in _CLEARANCES]
    found: list[Protrusion] = []
    todo = [(skin.solid, 0)]
    while todo:
        solid, level = todo.pop()
        clearance = clearances[level]
        for piece in (solid - _body(z, radius, clearance)).decompose():
            mesh = piece.to_mesh64()
            v, f = np.array(mesh.vert_properties[:, :3]), np.asarray(mesh.tri_verts, np.int64)
            rho = np.hypot(v[:, 0], v[:, 1])
            height = float((rho - radius(v[:, 2])).max())
            if height < 3.0 * clearances[0]:
                continue                                                # texture, lettering, seams
            if level + 1 < len(clearances) and _wraps_around(v) and height > 3.0 * clearances[level + 1]:
                todo.append((piece, level + 1))                         # fins joined by their fillets
                continue
            found.append(Protrusion(piece, v, f, _owner(mesh, v, f, skin.sources), clearance, height, 0.5 * skin.cell))
    return sorted(found, key=lambda p: (round(p.vertices[:, 2].min() / scale, 2), np.arctan2(*p.vertices.mean(0)[1::-1]) % (2 * np.pi)))


def _body(z: np.ndarray, radius: Surface, clearance: float) -> Manifold:
    """The body of revolution, thickened by ``clearance`` all around and a little ahead of and behind its steps."""
    side = clearance * np.array([-3.0, -2.0, 0.0, 2.0, 3.0])        # the outermost keep the end of a widened step from leaning over to the next station
    stations = np.unique(np.clip(z[:, None] + side, z[0], z[-1]))
    r = _widest(radius, stations, 2.0 * clearance, z[0], z[-1]) + clearance
    return revolved(np.r_[z[0] - clearance, stations, z[-1] + clearance], np.r_[r[0], r, r[-1]], 180)


def _widest(radius: Surface, z: np.ndarray, reach: float, lo: float = -np.inf, hi: float = np.inf) -> np.ndarray:
    """Largest body radius within ``reach`` of each station, so that a step does not cut into what stands beside it."""
    return np.max([radius(np.clip(z + s, lo, hi)) for s in (-reach, 0.0, reach)], axis=0)


def _wraps_around(v: np.ndarray) -> bool:
    """Whether a solid reaches more than 100 degrees around the axis."""
    angle = np.sort(np.arctan2(v[:, 1], v[:, 0]))
    gap = max(float(np.diff(angle).max(initial=0.0)), float(angle[0] + 2 * np.pi - angle[-1]))
    return gap < np.radians(260.0)


def _owner(mesh, v: np.ndarray, f: np.ndarray, sources: dict[int, str]) -> str | None:
    """The CAD part that contributes most of a solid's surface."""
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    runs = np.asarray(mesh.run_index, np.int64) // 3
    share: dict[str, float] = {}
    for i, a, b in zip(mesh.run_original_id, runs[:-1], runs[1:]):
        if int(i) in sources:
            share[sources[int(i)]] = share.get(sources[int(i)], 0.0) + float(area[a:b].sum())
    return max(share, key=share.get) if share else None


# --- fins -----------------------------------------------------------------------------------


def measure_fin(p: Protrusion, radius: Surface) -> Fin | None:
    """Dimensions of a protrusion that is a fin, None if it is something else."""
    _, centre, inertia = solid_properties(p.vertices, p.faces)
    variance, axes = np.linalg.eigh(0.5 * np.trace(inertia) * np.eye(3) - inertia)
    variance = np.maximum(variance, 0.0)
    if variance[0] > 0.35**2 * variance[1]:
        return None                                                     # not a plate
    normal = axes[:, 0]
    angle = float(np.arctan2(centre[1], centre[0]))
    # The roll position is that of the root mid-chord, which is known once the outline is.
    for _ in range(4):
        plane = _plane(normal, angle)
        if plane is None:
            return None
        planform = _planform(p, plane, centre, angle, radius)
        if planform is None:
            return None
        points, holes = planform
        root = plane.T @ [0.5 * (points[0, 0] + points[-1, 0]), 0.5 * (points[0, 1] + points[-1, 1]), plane[2] @ centre]
        angle = float(np.arctan2(root[1], root[0]))
    body_radius, points = float(points[0, 1]), points - points[0]
    chord, span = float(points[-1, 0]), float(points[:, 1].max())
    if min(chord, span) < 1.5 * np.sqrt(12.0 * variance[0]):
        return None                                                     # a stub
    points[points[:, 1] > span - max(1e-3 * span, p.blur), 1] = span    # a square tip is level
    points[-1, 1] *= abs(points[-1, 1]) > 1e-3 * span                   # so is the root on a tube
    try:
        outline = fin_outline(FinSet(name=p.part or "fin", shape="freeform", points=[tuple(q) for q in points.tolist()]))
    except ValueError:
        return None                                                     # too odd a shape for a fin
    sideways, aft = plane[2], plane[0]
    cant = float(np.arctan2(-aft @ [-np.sin(angle), np.cos(angle), 0.0], -aft[2]))
    cuts = [c for c in (_section(p, plane, float(np.hypot(root[0], root[1])) + f * span) for f in (0.25, 0.5, 0.75)) if c is not None]
    if not cuts:
        return None
    thick = [float(np.ptp(c[:, 1])) for c in cuts]
    z_le = float(root[2] + 0.5 * chord)
    fin = Fin(p.part, _positive(angle), cant if abs(cant) > 1e-4 else 0.0, float(np.arcsin(np.clip(sideways @ [np.cos(angle), np.sin(angle), 0.0], -1, 1))),
              z_le, body_radius, outline, chord, span, float(np.median(thick)), max(thick) / min(thick), "square", holes)
    return replace(fin, section=_section_shape(fin, cuts[len(cuts) // 2]))


def _plane(normal: np.ndarray, angle: float) -> np.ndarray | None:
    """Rotation into the fin's plane, rows aft, outward and sideways; None if it does not lie along the axis."""
    out = np.array([np.cos(angle), np.sin(angle), 0.0])
    if abs(normal @ out) > _MAX_TILT:
        return None
    up = out - (normal @ out) * normal
    up /= np.linalg.norm(up)
    aft = np.cross(up, normal)
    aft *= -np.sign(aft[2]) or 1.0
    return np.stack([aft, up, np.cross(aft, up)]) if -aft[2] > np.sqrt(1.0 - _MAX_TILT**2) else None


def _planform(p: Protrusion, plane: np.ndarray, centre: np.ndarray, angle: float, radius: Surface) -> tuple[np.ndarray, float] | None:
    """Outline in the fin's plane from the root leading edge around the tip to the root trailing edge.

    The cut left the fin a little above the body, and its foot is distorted by thickness, cant
    and fillets, so the lowest part of both edges is replaced by a straight extension of what
    is above it. Also returns the share of the outline taken by holes. None if the solid is
    too small to have an outline.
    """
    size = float(np.linalg.norm(np.ptp(p.vertices, axis=0)))
    polygons = p.solid.transform(np.column_stack([plane, np.zeros(3)])).project().simplify(max(3e-4 * size, p.blur)).to_polygons()
    if not polygons:
        return None
    areas = [_area(q) for q in polygons]
    outline = np.asarray(polygons[int(np.argmax(areas))])               # counter-clockwise, x aft, y outward
    holes = -sum(a for a in areas if a < 0) / max(areas)

    # The body under each corner; a canted root leaves the fin's middle plane sideways. Beside a step in
    # diameter there are two: the foot stands on the narrower one, and the cut reached up to the wider.
    middle = lambda q: np.column_stack([q, np.full(len(q), plane[2] @ centre)]) @ plane  # noqa: E731
    spots = middle(outline)
    under = np.stack([_widest(radius, spots[:, 2] + s, 2.0 * p.clearance) for s in (-p.clearance, p.clearance)])
    lift = outline[:, 1] - np.sqrt(np.maximum(under**2 - (spots @ [-np.sin(angle), np.cos(angle), 0.0]) ** 2, 0.0))
    lowest = lift.max(0).min() + 1.5 * p.clearance
    foot, on_cut = np.flatnonzero(lift.max(0) <= lowest), lift.min(0) <= lowest
    le, te = foot[outline[foot, 0].argmin()], foot[outline[foot, 0].argmax()]
    path = np.roll(np.arange(len(outline)), -te)[: (le - te) % len(outline) + 1][::-1]
    around, on_cut = outline[path], on_cut[path]                        # leading edge, tip, trailing edge

    def corner(edge: np.ndarray, on_cut: np.ndarray, inward: float) -> tuple[np.ndarray, float]:
        """Where an edge that starts at its foot meets the body radius, and the height below which it is replaced."""
        start, end = edge[0, 1], edge[:, 1].max()
        low = float(edge[: len(edge) if on_cut.all() else on_cut.argmin(), 1].max())
        low = (low if low < 0.5 * (start + end) else start) + 2.0 * p.clearance + p.blur
        high = low + max(3.0 * p.clearance, 0.05 * float(np.ptp(edge[:, 1])))
        x0, x1 = _crossing(edge, low), _crossing(edge, high)
        slope = (x1 - x0) / (high - low)
        # The line of the body goes on straight from inside the root, because the diameter may step at its end.
        z0, z1 = middle(edge[:1])[0, 2] + inward * np.array([3.0, 4.0])
        r0, r1 = radius(np.array([z0, z1]))
        q = np.array([x0, low])
        for _ in range(3):
            y = float(r0 + (r1 - r0) / (z1 - z0) * (middle(q[None])[0, 2] - z0))
            q = np.array([x0 + slope * (y - low), y])
        return q, low

    first, low = corner(around, on_cut, -p.clearance)
    last, high = corner(around[::-1], on_cut[::-1], p.clearance)
    top = int(around[:, 1].argmax())
    keep = np.where(np.arange(len(around)) <= top, around[:, 1] > low, around[:, 1] > high)
    return np.vstack([first, around[keep], last]), holes


def _crossing(edge: np.ndarray, height: float) -> float:
    """Position along the chord where a polyline first passes a height, or that of its highest point."""
    above = np.flatnonzero(edge[:, 1] >= height)
    if len(above) == 0:
        return float(edge[edge[:, 1].argmax(), 0])
    k = max(int(above[0]), 1)
    (x0, y0), (x1, y1) = edge[k - 1], edge[k]
    return float(x0 + (x1 - x0) * np.clip((height - y0) / (y1 - y0), 0.0, 1.0)) if y1 > y0 else float(x1)


def _area(q: np.ndarray) -> float:
    x, y = np.asarray(q).T
    return 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def _section(p: Protrusion, plane: np.ndarray, height: float) -> np.ndarray | None:
    """Cross-section (aft, sideways) of a fin at a distance from the axis."""
    aft, up, sideways = plane
    cut = p.solid.transform(np.column_stack([np.stack([aft, -sideways, up]), np.zeros(3)])).slice(height).to_polygons()
    return max((np.asarray(q) for q in cut), key=_area, default=None)


def _section_shape(fin: Fin, cut: np.ndarray) -> str:
    """The section of ``geometry.fins`` whose thickness along the chord is closest to the cut."""
    x0, chord, thick = float(cut[:, 0].min()), float(np.ptp(cut[:, 0])), float(np.ptp(cut[:, 1]))
    edge = np.array([0.05, 0.1, 0.2, 0.35]) * thick
    x = np.concatenate([edge, np.linspace(0.02, 0.98, 25) * chord, chord - edge])
    measured = np.array([_width(cut, x0 + xi) for xi in x])
    model = FinGeometry("", 1, 0.0, chord, chord, 1.0, 0.0, np.array([(0.0, 0.0), (chord, 0.0)]), thick, "square", 0.0)
    zero, full = np.zeros_like(x), np.full_like(x, chord)
    error = [np.sqrt(np.mean((2.0 * half_thickness(replace(model, section=s), x, zero, zero, full) - measured) ** 2)) for s in _SECTIONS]
    return _SECTIONS[int(np.argmin(error))]


def _width(polygon: np.ndarray, x: float) -> float:
    """Extent of a polygon across the line at ``x``."""
    a, b = polygon, np.roll(polygon, -1, axis=0)
    k = (a[:, 0] - x) * (b[:, 0] - x) < 0
    y = a[k, 1] + (x - a[k, 0]) / (b[k, 0] - a[k, 0]) * (b[k, 1] - a[k, 1])
    return float(np.ptp(y)) if len(y) else 0.0


def fin_sets(fins: list[Fin]) -> list[list[Fin]]:
    """Fins of the same shape at the same station, each set ordered by roll angle."""
    sets: list[list[Fin]] = []
    for f in fins:
        for s in sets:
            g = s[0]
            size = max(g.root_chord, g.span)
            if max(abs(f.z_root_le - g.z_root_le), abs(f.root_chord - g.root_chord), abs(f.span - g.span)) < 0.02 * size and abs(f.thickness - g.thickness) < 0.2 * g.thickness:
                s.append(f)
                break
        else:
            sets.append([f])
    return [sorted(s, key=lambda f: f.angle) for s in sets]


def spacing_error(fins: list[Fin]) -> tuple[float, float]:
    """Roll angle of the first fin of an evenly spaced set, and the largest deviation from it, rad."""
    n = len(fins)
    angles = np.array([f.angle for f in fins])
    phase = _positive(float(np.angle(np.exp(1j * n * angles).mean()))) / n
    off = np.angle(np.exp(1j * n * (angles - phase))) / n
    slots = np.round((angles - phase) * n / (2 * np.pi)).astype(int) % n
    return phase, float(np.abs(off).max()) if len(set(slots)) == n else np.pi / n


def _positive(angle: float) -> float:
    """The angle within one turn from 0; rounding must not turn 0 into 360 degrees."""
    angle %= 2 * np.pi
    return angle if 2 * np.pi - angle > 1e-6 else 0.0


def fin_geometry_of(fins: list[Fin], name: str, rotation: float, roughness: float) -> FinGeometry:
    """The set as the parametric builder would describe it, with the mean dimensions."""
    f = fins[0]
    mean = lambda get: float(np.mean([get(g) for g in fins]))  # noqa: E731
    tip = f.outline[f.outline[:, 1] > f.span * (1.0 - 1e-9), 0]
    return FinGeometry(
        name=name, count=len(fins), z_root_le=mean(lambda g: g.z_root_le), root_chord=f.root_chord, tip_chord=float(np.ptp(tip)), span=f.span,
        sweep=float(tip.min()), outline=f.outline, thickness=mean(lambda g: g.thickness), section=f.section, body_radius=mean(lambda g: g.body_radius),
        cant=mean(lambda g: g.cant), rotation=rotation, roughness=roughness,
    )


# --- everything else ------------------------------------------------------------------------


def drag_item(p: Protrusion, name: str, body_diameter: float) -> DragItem | None:
    """A protrusion that is not a fin, recognised as a launch lug or rail button if it looks like one.

    A wide tube beside the body, such as a tube fin, stays a protuberance but keeps its
    diameters. None for a sliver that shows no area to the air.
    """
    z0, z1 = float(p.vertices[:, 2].min()), float(p.vertices[:, 2].max())
    shadow = p.solid.project()
    area = float(shadow.area())
    if area <= 0.0:
        return None
    front = [np.asarray(q) for q in shadow.to_polygons()]
    centre = _centroid(front)
    tube = _tube_end_on(front)
    if tube is not None and z1 - z0 >= tube[2]:
        centre, inner, outer = tube
        if outer < 0.5 * body_diameter:
            return DragItem(name, "launch_lug", 0.5 * (z0 + z1), 0.25 * np.pi * outer**2, None, z1 - z0, centre, inner, outer)
        return DragItem(name, "protuberance", 0.5 * (z0 + z1), area, None, z1 - z0, centre, inner, outer)
    button = _button(p, centre, body_diameter)
    if button is not None:
        return DragItem(name, "rail_button", 0.5 * (z0 + z1), area, None, button, centre, 0.0, button)
    return DragItem(name, "protuberance", 0.5 * (z0 + z1), area, None, z1 - z0, centre, 0.0, float(np.sqrt(4.0 * area / np.pi)))


def _tube_end_on(front: list[np.ndarray]) -> tuple[tuple[float, float], float, float] | None:
    """Centre, inner and outer diameter of a tube seen along the body axis."""
    holes = [q for q in front if _area(q) < 0]
    if not holes:
        return None
    hole = min(holes, key=_area)
    centre = _centroid([hole])
    inner = 2.0 * float(np.hypot(*(hole - centre).T).mean())
    around = np.vstack([q for q in front if _area(q) > 0]) - centre
    outer = 2.0 * float(np.median(np.hypot(*around[around @ centre > 0].T)))    # its outer half; the inner one meets the body
    return (centre, inner, outer) if inner > 0.3 * outer else None


def _button(p: Protrusion, centre: tuple[float, float], body_diameter: float) -> float | None:
    """Largest diameter of a short round stud that stands on the body."""
    out = np.array([*centre, 0.0]) / np.hypot(*centre)
    tangent = np.array([-out[1], out[0], 0.0])
    seen = [q for q in p.solid.transform(np.column_stack([np.stack([tangent, [0.0, 0.0, 1.0], out]), np.zeros(3)])).project().to_polygons() if _area(q) > 0]
    q = np.asarray(max(seen, key=_area))
    reach = np.hypot(*(q - _centroid([q])).T)
    diameter = 2.0 * float(np.median(reach))
    is_round = len(q) >= 8 and float(np.ptp(reach)) < 0.05 * reach.max()
    return diameter if is_round and 0.25 < p.height / diameter < 4.0 and diameter < 0.4 * body_diameter else None


def _centroid(polygons: list[np.ndarray]) -> tuple[float, float]:
    total, moment = 0.0, np.zeros(2)
    for q in polygons:
        nxt = np.roll(q, -1, axis=0)
        cross = q[:, 0] * nxt[:, 1] - q[:, 1] * nxt[:, 0]
        total += 0.5 * cross.sum()
        moment += ((q + nxt) * cross[:, None]).sum(0) / 6.0
    x, y = moment / total
    return float(x), float(y)


def pair_buttons(items: list[DragItem]) -> list[DragItem]:
    """Rail buttons in one line become one item, as the parametric builder writes them."""
    lines: list[list[DragItem]] = []
    rest = [i for i in items if i.kind != "rail_button"]
    for item in (i for i in items if i.kind == "rail_button"):
        for line in lines:
            if np.hypot(*np.subtract(item.lateral, line[0].lateral)) < item.outer_diameter and abs(item.outer_diameter - line[0].outer_diameter) < 0.1 * item.outer_diameter:
                line.append(item)
                break
        else:
            lines.append([item])
    joined = [replace(line[0], z=float(np.mean([i.z for i in line])), frontal_area=sum(i.frontal_area for i in line)) for line in lines]
    return rest + joined
