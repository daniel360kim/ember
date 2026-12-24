"""From a CAD file to the shape and mass the simulator flies.

The steps, each with a note in the report: read the parts, find the axis, decide which end is
the nose, measure the outline of the body and split it into nose, tubes and transitions, close
the outer skin, cut the body out of it to find fins and other protrusions, and weigh the parts.
The mesh of the skin is always the file's own shape, so panel and CFD solvers do not depend on
how well the decomposition went.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from ..geometry.model import BodySegment, FinGeometry, MassItem, TriMesh, VehicleGeometry, combine_mass
from ..spec.materials import FINISHES
from ..spec.vehicle import CadModel
from .axis import Frame, find_axis, frame_along
from .load import backend, load_cad
from .mass import match_parts, weigh
from .model import CadAssembly, CadPart
from .outline import Outline, measure_outline, nose_evidence
from .profile import Piece, body_span, find_pieces
from .report import CadReport, listed, mm
from .triangles import face_normals, joined, radial_outline

if TYPE_CHECKING:  # these load a geometry kernel
    from .protrusions import Fin
    from .skin import Skin

_DIRECTIONS = {sign + axis: s * np.eye(3)[k] for sign, s in (("+", 1.0), ("-", -1.0)) for k, axis in enumerate("xyz")}


@dataclass
class PartInfo:
    """A part as the viewer shows it, in the body frame."""

    name: str
    inside: tuple[str, ...]     # the assemblies around it, innermost first
    mesh: TriMesh
    mass: float                 # kg
    cg: np.ndarray              # (3,) m
    material: str               # "" when its mass was given
    volume: float               # m^3, 0 for an open surface
    external: bool              # touches the airstream
    color: str | None           # "#RRGGBB"


@dataclass
class CadResult:
    geometry: VehicleGeometry
    items: list[MassItem]
    parts: list[PartInfo]
    transform: np.ndarray       # (4, 4) homogeneous, file coordinates in file units to the body frame in metres
    report: CadReport

    def to_body(self, points: np.ndarray) -> np.ndarray:
        """Body-frame position (m) of points read off the CAD model in its own axes and units."""
        return np.asarray(points, float) @ self.transform[:3, :3].T + self.transform[:3, 3]


def cad_geometry(model: CadModel, *, base_dir: Path | None = None) -> CadResult:
    """Shape, mass and parts of the rocket in ``model.file``, which is relative to ``base_dir``.

    Raises ValueError for a file that holds nothing like a rocket and for part names in
    ``model`` that are not in the file. Everything else that is doubtful goes into the report.
    """
    assembly = load_cad(Path(base_dir or ".") / model.file, model.unit_scale)
    report = CadReport(warnings=list(assembly.warnings))
    ignored = match_parts(assembly, model.ignore_parts, "ignore_parts")
    parts = [p for p in assembly.parts if p.name not in ignored]
    if not parts:
        raise ValueError(f"ignore_parts leaves nothing of {assembly.source.name}")
    weighed = weigh(assembly, parts, model, report)

    frame, outline = _locate(parts, model.nose_direction, assembly.source.name, report)
    meshes = {p.name: TriMesh(frame.points(p.mesh.vertices), p.mesh.faces) for p in parts}
    geometry, external = _shape(meshes, outline, assembly, FINISHES[model.finish], report)
    _check_units(assembly, geometry.length, report)

    items, info = [], []
    for w in weighed:
        p, cg = w.part, frame.points(w.part.centroid)
        items.append(MassItem(p.name, w.mass, cg, w.mass * frame.tensor(p.inertia_per_mass), "cad"))
        inside = tuple(n.name for n in assembly.lineage(p.name)[1:])
        info.append(PartInfo(p.name, inside, meshes[p.name], w.mass, cg, w.material, p.volume, p.name in external, p.color))
    _describe_mass(items, info, geometry, report)

    transform = np.eye(4)
    transform[:3, :3] = frame.axes.T * assembly.unit_scale
    transform[:3, 3] = -frame.axes.T @ frame.origin
    return CadResult(geometry, items, info, transform, report)


# --- position ---------------------------------------------------------------------------------


def _locate(parts: list[CadPart], nose_direction: str, file: str, report: CadReport) -> tuple[Frame, Outline]:
    """Body frame with its origin at the aft end of the body, and the outline of the vehicle in it."""
    vertices, faces, _ = joined([p.mesh for p in parts])
    if not face_normals(vertices, faces)[1].sum() > 0.0:
        raise ValueError(f"{file}: its surfaces have no area, so there is nothing to work with")
    wanted = _DIRECTIONS.get(nose_direction)
    axis = find_axis(vertices, faces)
    if wanted is not None and abs(axis.direction @ wanted) < np.cos(np.radians(5.0)):
        report.warn(f"nose_direction is {nose_direction}, but the model is roundest about {_vector(axis.direction)}; {nose_direction} is used")
        axis = find_axis(vertices, faces, wanted)
    frame = Frame(frame_along(axis.direction), axis.point)
    outline = measure_outline(frame.points(vertices), faces, stations=200)
    if not outline.body.any():
        raise ValueError(f"{file}: no closed outline around any axis, so this does not look like a rocket")

    hints = [float((p.centroid - axis.point) @ axis.direction) for p in parts if "nose" in p.name.lower()]
    score, reasons = nose_evidence(outline, hints)
    if wanted is not None:
        score, reasons = np.inf * np.sign(axis.direction @ wanted), ["set by nose_direction"]
    if score < 0:
        frame = Frame(frame_along(-axis.direction), axis.point)
    sure = 1.0 / (1.0 + np.exp(-abs(score)))
    round_share = outline.round_share
    report.add("axis", f"runs along {_vector(frame.axes[:, 2])} in the file; the body is round about it over {round_share:.0%} of its length", round_share)
    report.add("nose end", "; ".join(reasons) or "nothing tells the two ends apart", sure)
    if sure < 0.8:
        report.warn("it is not clear which end is the nose; set nose_direction to the file axis that points at it")
    if round_share < 0.7:
        report.warn("much of the body is not round; the engineering aerodynamics use the circle of equal area, so prefer the panel or CFD solver")
    aligned = frame.points(vertices)
    outline = measure_outline(aligned, faces)
    if np.count_nonzero(outline.body) < 3:
        raise ValueError(f"{file}: next to nothing of it goes around its axis, so this does not look like a rocket; is there something far away from it?")
    aft = body_span(aligned, outline)[0]
    return frame.raised(aft), outline.moved(-aft)


def _check_units(assembly: CadAssembly, length: float, report: CadReport) -> None:
    """Point out a rocket of absurd size and the unit that would make it a sensible one."""
    source = {"file": "as stated in the file", "given": "as given", "assumed": "assumed, because the file does not say"}[assembly.unit_source]
    plausible = 0.05 < length < 30.0
    sure = 1.0 if assembly.unit_source != "assumed" else 0.7 if plausible else 0.1
    report.add("units", f"1 file unit is {assembly.unit_scale * 1e3:g} mm, {source}; the rocket is {length:.3g} m long", sure)
    if not plausible:
        units = {"metres": 1.0, "inches": 0.0254, "centimetres": 0.01, "millimetres": 1e-3}
        fits = [f"{k} (unit_scale {v:g})" for k, v in units.items() if 0.1 < length / assembly.unit_scale * v < 10.0]
        report.warn(f"the rocket would be {length:.3g} m long; check the unit" + (f", perhaps the file is in {' or '.join(fits)}" if fits else ""))


# --- shape ------------------------------------------------------------------------------------


class _Names:
    """Hands out unique names for the pieces of the geometry."""

    def __init__(self) -> None:
        self.used: set[str] = set()

    def __call__(self, wanted: str) -> str:
        name, k = wanted, 2
        while name in self.used:
            name, k = f"{wanted} {k}", k + 1
        self.used.add(name)
        return name


def _shape(meshes: dict[str, TriMesh], outline: Outline, assembly: CadAssembly, roughness: float, report: CadReport) -> tuple[VehicleGeometry, set[str]]:
    """External geometry in the body frame, and the names of the parts that form it."""
    pieces = find_pieces(np.concatenate([m.vertices for m in meshes.values()]), outline)
    pieces[0].z[0] = 0.0
    z, r = np.concatenate([p.z for p in pieces]), np.concatenate([p.r for p in pieces])
    radius = lambda at: np.interp(at, z, r)  # noqa: E731
    external = {name: m for name, m in meshes.items() if _reaches_out(m, z, r)}

    names = _Names()
    owners = [_owner(p, external, radius) for p in pieces]
    segments = [BodySegment(names(o if o and owners.count(o) == 1 else p.kind), p.kind, p.z, p.r, roughness, p.shape, p.param, p.tip_radius) for p, o in zip(pieces, owners)]
    geometry = VehicleGeometry(segments, [], [], ref_diameter=2.0 * float(r.max()), length=float(z[-1]), base_radius=float(r[0]))
    _describe_body(geometry, pieces, report)

    skin = _skin(external, assembly, outline, pieces, report)
    if skin is None:
        return geometry, set(external)
    geometry.mesh = skin.mesh
    solids = backend("protrusions")
    measured = [(p, solids.measure_fin(p, radius)) for p in solids.find_protrusions(skin, z, radius)]
    fins, rest = [f for _, f in measured if f is not None], [p for p, f in measured if f is None]
    for group in solids.fin_sets(fins):
        geometry.fins += _fin_set(group, assembly, names, roughness, report)
    # The corners of a body that is not round are part of the circle of equal area, not something on it.
    rest = [p for p in rest if outline.round_at(p.vertices[:, 2].min(), p.vertices[:, 2].max())]
    items = [solids.drag_item(p, p.part or "protuberance", geometry.ref_diameter) for p in rest]
    items = [replace(i, name=names(i.name)) for i in items if i is not None and i.frontal_area > 2e-4 * geometry.ref_area]
    geometry.drag_items = solids.pair_buttons(items)
    _describe_items(geometry, report)
    return geometry, set(external)


def _reaches_out(mesh: TriMesh, z: np.ndarray, r: np.ndarray) -> bool:
    """Whether a part touches the airstream: it reaches the body outline or sticks out of the ends."""
    at, rho = mesh.vertices[:, 2], np.hypot(mesh.vertices[:, 0], mesh.vertices[:, 1])
    slack = 1e-6 * z[-1]
    return bool(((at < -slack) | (at > z[-1] + slack) | (rho > np.interp(at, z, r) - 0.005 * r.max())).any())


def _owner(piece: Piece, external: dict[str, TriMesh], radius: Callable[[np.ndarray], np.ndarray]) -> str | None:
    """The part that contributes most of the surface of a piece of the body, None if it is not clear."""

    def area(m: TriMesh) -> float:
        centre = m.vertices[m.faces].mean(1)
        rho, r = np.hypot(centre[:, 0], centre[:, 1]), radius(centre[:, 2])
        on = (centre[:, 2] > piece.z[0]) & (centre[:, 2] < piece.z[-1]) & (np.abs(rho - r) < 0.03 * piece.r.max())
        return float(face_normals(m.vertices, m.faces)[1][on].sum())

    areas = {name: area(m) for name, m in external.items()}
    best = max(areas, key=areas.get)
    return best if areas[best] > 0.0 else None


def _skin(external: dict[str, TriMesh], assembly: CadAssembly, outline: Outline, pieces: list[Piece], report: CadReport) -> Skin | None:
    """Closed outer surface, by solid modelling if the parts allow it, else wrapped, else None."""
    solids = backend("skin")
    closed = {p.name for p in assembly.parts if p.closed}
    firm = {n: s for n, m in external.items() if n in closed and (s := solids.to_solid(m)) is not None}
    loose = [n for n in external if n not in firm]
    if loose and firm and _covers([external[n] for n in firm], outline):
        report.add("skin", f"{listed(loose)} only decorate the outside and are left out of the mesh")
        loose = []
    skin = None
    try:
        if not loose:
            skin = solids.build_skin(firm, outline, 0.0)
            volume = sum(np.pi / 3.0 * float(((p.r[1:] ** 2 + p.r[1:] * p.r[:-1] + p.r[:-1] ** 2) * np.diff(p.z)).sum()) for p in pieces)
            if skin.solid.volume() < 0.97 * (1.0 - 4.0 / 3.0 * outline.rings.sagitta) * volume:     # a polygon is that much smaller than its circle
                skin = None     # the plug and a very thin wall did not meet
        if skin is None:
            skin = solids.wrap_skin(external, outline, 0.0)
            cause = f"{listed(loose)} cannot be joined into a solid" if loose else "the outer parts do not close"
            report.warn(f"{cause}, so the outer mesh is wrapped around them, which blurs edges by up to {mm(skin.cell)}; repair the file for an exact one")
    except ValueError as e:
        report.warn(f"no closed outer mesh: {e}. The panel and CFD solvers will use the simplified shape")
        return None
    report.add("skin", f"closed outer mesh with {len(skin.mesh.faces)} triangles", 0.6 if skin.cell else 1.0)
    lost = solids.missing({n: external[n] for n in external if n not in closed}, skin, outline)
    if lost:
        report.warn(f"{listed(lost)}: missing from the outer mesh, because the surface has no thickness; give it one in the CAD model or add the fins to the stage")
    if skin.detached:
        report.warn(f"{skin.detached} pieces of the outside do not touch the body; close the gaps in the CAD model if they should")
    return skin


def _covers(meshes: list[TriMesh], outline: Outline) -> bool:
    """Whether these meshes alone have the same outline as everything together."""
    vertices, faces, _ = joined(meshes)
    alone = radial_outline(vertices, faces, outline.z, outline.rho.shape[1])
    return float(np.mean(np.abs(alone - outline.rho) > 0.01 * outline.r.max())) < 1e-3


def _fin_set(group: list[Fin], assembly: CadAssembly, names: _Names, roughness: float, report: CadReport) -> list[FinGeometry]:
    """One fin set if the fins are evenly spaced, else one per fin."""
    solids = backend("protrusions")
    parts = {f.part for f in group if f.part is not None}
    labels = {assembly.nodes[p].aliases[0] for p in parts}
    name = labels.pop() if len(labels) == 1 and len(parts) == len(group) else "fins"
    rotation, error = solids.spacing_error(group)
    if error < np.radians(2.0):
        sets = [solids.fin_geometry_of(group, names(name), rotation, roughness)]
    else:
        sets = [solids.fin_geometry_of([f], names(name), f.angle, roughness) for f in group]
        report.warn(f"{len(group)} fins like {name!r} are not evenly spaced (up to {np.degrees(error):.0f} deg off), so each is modelled as a set of one")
    f = sets[0]
    lean, holes, taper = max(abs(g.lean) for g in group), max(g.holes for g in group), max(g.taper for g in group)
    text = (f"{name}: {len(group)} fin{'s' * (len(group) > 1)}, root {mm(f.root_chord)}, tip {mm(f.tip_chord)}, span {mm(f.span)}, sweep {mm(f.sweep)}, {mm(f.thickness)} thick, "
            f"{f.section.replace('_', ' ')} section, cant {np.degrees(f.cant):.2f} deg, first at {np.degrees(f.rotation):.1f} deg")
    report.add("fins", text, 0.98 - 5.0 * error - 2.0 * lean - holes - 0.2 * (taper - 1.0))
    if lean > np.radians(3.0):
        report.warn(f"{name}: the fins lean {np.degrees(lean):.0f} deg out of the radial direction, which the engineering aerodynamics ignore")
    if holes > 0.02:
        report.warn(f"{name}: holes take {holes:.0%} of the fin area; the engineering aerodynamics count it as solid")
    if taper > 1.15:
        report.warn(f"{name}: the thickness varies by a factor of {taper:.2f} from root to tip; the value halfway out is used")
    return sets


# --- wording ----------------------------------------------------------------------------------


def _describe_body(g: VehicleGeometry, pieces: list[Piece], report: CadReport) -> None:
    report.add("body", f"{mm(g.length)} long, {mm(g.ref_diameter)} in diameter, {mm(2 * g.base_radius)} at the aft end")
    for s, p in zip(reversed(g.segments), reversed(pieces)):
        if p.kind == "tube":
            report.add("body", f"{s.name}: tube, {mm(s.length)} long, {mm(2 * p.r[0])} in diameter")
            continue
        size = f"{mm(s.length)} long, from {mm(2 * p.r[-1])} to {mm(2 * p.r[0])} in diameter" if p.r[-1] > 0 else f"{mm(s.length)} long, {mm(2 * p.r[0])} at the base"
        tip = f", tip radius {mm(p.tip_radius)}" if p.tip_radius > 0 else ""
        if p.named:
            report.add("body", f"{s.name}: {p.kind}, {_family(p)}, {size}{tip}", 1.0 - 50.0 * p.misfit)
        else:
            closest = f"; closest is a {_family(p)}, off by {p.misfit:.1%} of the radius" if np.isfinite(p.misfit) else ""
            report.add("body", f"{s.name}: {p.kind} of no standard shape, {size}{closest}", 0.5)
    if g.segments[-1].kind != "nose":
        report.warn(f"the front end is a flat face {mm(2 * float(g.segments[-1].r[-1]))} across, not a nose cone")


def _family(p: Piece) -> str:
    match p.shape:
        case "ogive":
            return "tangent ogive" if p.param > 0.995 else f"secant ogive (parameter {p.param:.3f})"
        case "haack":
            return "von Karman" if p.param < 0.005 else "LV-Haack" if abs(p.param - 1 / 3) < 0.005 else f"Haack series (C {p.param:.3f})"
        case "parabolic":
            return f"parabola (K' {p.param:.3f})"
        case "power":
            return f"power series (exponent {p.param:.3f})"
        case "elliptical":
            return "ellipse"
    return "cone"


def _describe_items(g: VehicleGeometry, report: CadReport) -> None:
    items = sorted(g.drag_items, key=lambda i: -i.frontal_area)
    for item in items[:10]:
        where = f"at {mm(item.z)}"
        if item.kind == "launch_lug":
            report.add("outside parts", f"{item.name}: launch lug {mm(item.length)} long, {mm(item.outer_diameter)} outside, {mm(item.inner_diameter)} bore, {where}", 0.95)
        elif item.kind == "rail_button":
            report.add("outside parts", f"{item.name}: rail button, {mm(item.outer_diameter)} across, {where}", 0.8)
        else:
            report.add("outside parts", f"{item.name}: protuberance {mm(item.length)} long with {item.frontal_area * 1e4:.2f} cm^2 of frontal area, {where}", 0.7)
    if len(items) > 10:
        report.add("outside parts", f"{len(items) - 10} smaller ones", 0.7)
    lifting = [i.name for i in items if i.kind == "protuberance" and (i.inner_diameter > 0.0 or i.frontal_area > 0.25 * g.ref_area)]
    if lifting:
        report.warn(f"{listed(lifting)}: large parts beside the body, such as tube fins or pods; the engineering aerodynamics count their drag only, the panel and CFD solvers also their lift")


def _describe_mass(items: list[MassItem], info: list[PartInfo], g: VehicleGeometry, report: CadReport) -> None:
    total = combine_mass(items)
    given = sum(1 for p in info if not p.material)
    materials = sorted({p.material for p in info if p.material and p.mass > 0})
    text = f"{len(items)} part{'s weigh' if len(items) > 1 else ' weighs'} {total.mass:.3f} kg, CG {mm(total.cg[2])} from the aft end"
    if materials:
        text += f"; computed as {', '.join(materials)}"
    if given:
        text += f"; {given} given"
    report.add("mass", text, given / len(items) + 0.6 * (1 - given / len(items)))
    body = g.ref_area * g.length
    for p in info:
        if p.material and p.volume > 0.6 * body:
            report.warn(f"{p.name} is one solid block that fills the rocket, {p.mass:.2f} kg of {p.material}; if the real airframe is hollow, give its weight in part_masses or measure the stage")
        words = set(p.name.lower().replace("_", " ").replace("-", " ").split())
        if words & {"motor", "engine", "propellant"} and not words & {"mount", "tube", "retainer", "block", "hook", "ring", "holder", "adapter", "gimbal"}:
            report.warn(f"{p.name} sounds like the motor, whose mass the motor mount already adds; list it in ignore_parts if it is")
    _check_overlap(info, report)


def _check_overlap(info: list[PartInfo], report: CadReport) -> None:
    """Material modelled twice where parts run through each other weighs twice."""
    solids = backend("skin")
    firm = [s for p in info if p.volume > 0 and p.material and (s := solids.to_solid(p.mesh)) is not None]
    if len(firm) < 2:
        return
    separate = sum(s.volume() for s in firm)
    shared = separate - solids.union(firm).volume()
    if shared > 0.01 * separate:
        report.warn(f"parts run through each other: {shared * 1e6:.1f} cm^3 ({shared / separate:.0%}) of material is counted twice; fix the CAD model or give weighed masses")


def _vector(v: np.ndarray) -> str:
    for name, d in _DIRECTIONS.items():
        if np.allclose(v, d, atol=1e-6):
            return name
    return "({:.3f}, {:.3f}, {:.3f})".format(*(v + 0.0))
