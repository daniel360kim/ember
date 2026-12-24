"""From the declarative stages to the shape and mass of one flight configuration.

Stages are listed uppermost first and stand on each other, so the last one has its aft end at
z = 0. Every station below is a body-frame z in that assembled stack.
"""

from __future__ import annotations

import itertools
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, NamedTuple, Sequence

import numpy as np

from ..spec.materials import FINISHES, resolve_material
from ..spec.vehicle import BodyComponent, CadModel, FinSet, NoseCone, Part, Placement, Stage
from .fins import fin_geometry, fin_set_mass, root_chord
from .massprops import cylinder, shell, tube_mass, with_mass
from .mesh import BASE, joined_skin
from .model import BodySegment, DragItem, FinGeometry, MassItem, RecoveryItem, TriMesh, VehicleGeometry, combine_mass
from .parts import Cylinder, axial_length, bore, cylinders, drag_item, rail_side, recovery_item
from .shapes import DEFAULT_PARAM, component_profile, resample

if TYPE_CHECKING:
    from ..cad import CadResult

SEGMENT_POINTS = 121  # samples along a curved segment; its volume is then within 5e-5 of the true shape
_SLACK = 1e-4         # m, a mismatch smaller than this is not worth a warning
_OVERHANG = 0.5       # calibres that a part may stick out of the tail; the motor tubes in OpenRocket's 16 example designs do by 0.2 at most

Span = tuple[float, float]


@dataclass
class BuiltGeometry:
    """Shape and mass of one flight configuration.

    ``stations`` gives (z_aft, z_fore) of every component by name: the exposed part of a nose
    cone, the root chord of a fin set, the extent of a part of a CAD model. Names are those of
    the spec or of the CAD file, made unique as described at :func:`component_names`.

    The moving mass of a gimbal is not added here. It has to be one of the parts, or be included
    in the measured airframe, because ``dynamics.MassModel`` takes it out of the airframe.
    """

    geometry: VehicleGeometry
    airframe: MassItem          # everything except motors, after the 'measured' overrides
    items: list[MassItem]       # one per component, before the 'measured' overrides
    recovery: list[RecoveryItem]
    stage_offsets: list[float]  # z of each stage's aft end, in the order of the stages
    stations: dict[str, Span]
    warnings: list[str]
    cad_parts: dict[str, TriMesh] = field(default_factory=dict)  # body-frame meshes of the parts of CAD models
    base_dir: Path | None = None                                 # what relative file names in the stages refer to


def build_geometry(stages: Sequence[Stage], *, base_dir: Path | None = None) -> BuiltGeometry:
    """Build the vehicle made of these stages, uppermost first.

    After a separation, call it again with the stages that are left; the names and shapes of
    their components do not change. ``base_dir`` resolves relative CAD paths.
    """
    return _Builder(stages, base_dir).build()


def component_names(stages: Sequence[Stage]) -> list[dict[str, str]]:
    """Per stage, the vehicle-wide unique name of every component by its name in the spec.

    A name already used by a stage above gets its own stage's name in front, so nothing is
    renamed when a lower stage drops off.
    """
    taken: set[str] = set()
    return [{c.name: _claim(c.name, stage, taken) for c in [*stage.body, *stage.parts, *stage.motors]} for stage in stages]


def _claim(name: str, stage: Stage, taken: set[str]) -> str:
    """``name``, or the first variant of it that is not in ``taken``; adds it there."""
    long = f"{stage.name}/{name}"
    unique = next(n for n in itertools.chain([name, long], (f"{long} {k}" for k in itertools.count(2))) if n not in taken)
    taken.add(unique)
    return unique


class _Body(NamedTuple):
    """The body of one stage in the stack."""

    items: list[MassItem]
    parents: dict[str | None, tuple[str, Span]]  # what parts can be attached to, by the name in the spec; None is the default
    span: Span
    segments: list[BodySegment]                 # tail to nose
    cad: bool = False
    skin: TriMesh | None = None                 # exact shape of a CAD model


class _Builder:
    """Walks through the stages and collects the pieces."""

    def __init__(self, stages: Sequence[Stage], base_dir: Path | None):
        self.stages, self.base_dir = stages, base_dir
        self.names = component_names(stages)
        self.fins: list[FinGeometry] = []
        self.drag_items: list[DragItem] = []
        self.recovery: list[RecoveryItem] = []
        self.stations: dict[str, Span] = {}
        self.warnings: list[str] = []
        self.sticking_out: set[str] = set()         # parts that there is a warning about already
        self.cad_parts: dict[str, TriMesh] = {}

    def build(self) -> BuiltGeometry:
        models = self._cad_models()
        # Bodies come first, from the tail up, because parts are placed against them.
        bodies: list[_Body] = []
        z = 0.0
        for k in reversed(range(len(self.stages))):
            bodies.insert(0, self._cad_body(self.stages[k], *models[k], z) if k in models else self._body(self.stages[k], self.names[k], z))
            z = bodies[0].span[1]
        self.segments = [s for body in reversed(bodies) for s in body.segments]
        self._check_bodies(bodies)
        self.geometry = VehicleGeometry(
            self.segments, self.fins, self.drag_items, ref_diameter=2.0 * max(float(s.r.max()) for s in self.segments), length=z,
            base_radius=float(self.segments[0].r[0]),
        )
        in_cad = len(self.fins)
        items = [body.items + self._parts(stage, names, body.parents) for stage, names, body in zip(self.stages, self.names, bodies)]
        self._check_places(itertools.chain(*items))
        airframe = combine_mass([self._stage_mass(stage, i, body.span) for stage, i, body in zip(self.stages, items, bodies)], "airframe")
        if models:
            self.geometry.mesh = self._exact_skin(bodies, self.fins[in_cad:])
        return BuiltGeometry(
            self.geometry, airframe, list(itertools.chain(*items)), self.recovery, [body.span[0] for body in bodies], self.stations, self.warnings,
            self.cad_parts, self.base_dir,
        )

    # -- body ------------------------------------------------------------------------

    def _body(self, stage: Stage, names: dict[str, str], z: float) -> _Body:
        """Stack the stage's components on top of what is there, up from station ``z``."""
        items: list[MassItem] = []
        parents: dict[str | None, tuple[str, Span]] = {}
        segments: list[BodySegment] = []
        z_aft = z
        for c in reversed(stage.body):
            name = names[c.name]
            x, r = component_profile(c)
            stations, radii = (z + c.length - x)[::-1], r[::-1]
            density = resolve_material(c.material).density
            item = shell(name, density, stations, radii, c.wall_thickness)
            if c.type == "nose_cone" and c.shoulder_length > 0.0:
                item = combine_mass([item, self._shoulder(c, density, z)], name)
            items.insert(0, _finish(item, c, z))
            segments.append(_segment(c, name, stations, radii))
            wall = c.wall_thickness or 0.0
            if wall > radii.max() + _SLACK:
                self.warnings.append(f"{name!r}: the wall ({_mm(wall)}) is thicker than the radius ({_mm(radii.max())}), so it is solid")
            self.stations[name] = (z, z + c.length)
            parents[c.name] = name, self.stations[name]
            parents.setdefault(None, parents[c.name])
            z += c.length
        return _Body(items, parents, (z_aft, z), segments)

    @staticmethod
    def _shoulder(nose: NoseCone, density: float, z_base: float) -> MassItem:
        hole = bore(nose.shoulder_diameter, nose.shoulder_wall_thickness or nose.wall_thickness)
        mass = tube_mass(density, nose.shoulder_length, nose.shoulder_diameter, hole)
        return cylinder("shoulder", mass, z_base - nose.shoulder_length, nose.shoulder_length, nose.shoulder_diameter, hole)

    def _check_bodies(self, bodies: list[_Body]) -> None:
        in_cad = {s.name for body in bodies if body.cad for s in body.segments}
        for below, above in zip(self.segments, self.segments[1:]):
            if {below.name, above.name} <= in_cad:
                continue
            d0, d1 = 2.0 * below.r[-1], 2.0 * above.r[0]
            if below.kind == "nose":
                self.warnings.append(f"{below.name!r}: a nose cone has to be the foremost component; it now sits under {above.name!r}")
            elif abs(d0 - d1) > _SLACK:
                self.warnings.append(f"the diameter steps from {_mm(d1)} at {above.name!r} to {_mm(d0)} at {below.name!r}")
        if self.segments[-1].kind != "nose":
            self.warnings.append(f"there is no nose cone; {self.segments[-1].name!r} ends in a flat face")
        body = [c for s in self.stages for c in s.body]
        for nose, tube in zip(body, body[1:]):
            if nose.type == "nose_cone" and nose.shoulder_length > 0.0 and tube.type == "body_tube":
                inside = bore(tube.diameter, tube.wall_thickness)
                width = nose.shoulder_diameter
                if width == 0.0:
                    self.warnings.append(f"{nose.name!r}: the shoulder has no diameter, so it weighs nothing")
                elif width > inside + _SLACK:
                    self.warnings.append(f"{nose.name!r}: the shoulder ({_mm(width)}) does not fit into {tube.name!r} ({_mm(inside)} inside)")

    # -- CAD models ------------------------------------------------------------------

    def _cad_models(self) -> dict[int, tuple[CadResult, dict[str, str]]]:
        """The CAD model of every stage that has one, by stage index, and unique names for its pieces."""
        taken = {n for names in self.names for n in names.values()}
        models = {}
        for k, stage in enumerate(self.stages):
            if stage.cad:
                cad = read_cad(stage.cad, self.base_dir)
                g = cad.geometry
                pieces = dict.fromkeys(p.name for p in [*cad.parts, *cad.items, *g.segments, *g.fins, *g.drag_items])
                models[k] = cad, {name: _claim(name, stage, taken) for name in pieces}
        return models

    def _cad_body(self, stage: Stage, cad: CadResult, names: dict[str, str], z: float) -> _Body:
        """The stage's body as found in its CAD file, moved up to station ``z``."""
        self.warnings += [f"{stage.cad.file}: {w}" for w in cad.report.warnings]
        g, up, span = cad.geometry, np.array([0.0, 0.0, z]), (z, z + cad.geometry.length)
        self.fins += [replace(f, name=names[f.name], z_root_le=f.z_root_le + z) for f in g.fins]
        self.drag_items += [replace(d, name=names[d.name], z=d.z + z) for d in g.drag_items]
        parents: dict[str | None, tuple[str, Span]] = {None: (stage.cad.file, span)}
        for part in cad.parts:
            name, vertices = names[part.name], part.mesh.vertices + up
            self.cad_parts[name] = TriMesh(vertices, part.mesh.faces)
            self.stations[name] = float(vertices[:, 2].min()), float(vertices[:, 2].max())
            parents[part.name] = name, self.stations[name]
        skin = None
        if g.mesh is not None:
            named = {**names, BASE: BASE if z == 0.0 else f"{stage.name}/{BASE}"}
            skin = TriMesh(g.mesh.vertices + up, g.mesh.faces, {named.get(n, n): faces for n, faces in g.mesh.groups.items()})
        return _Body(
            [replace(i, name=names[i.name], cg=i.cg + up) for i in cad.items], parents, span,
            [replace(s, name=names[s.name], z=s.z + z) for s in g.segments], cad=True, skin=skin,
        )

    def _exact_skin(self, bodies: list[_Body], added: list[FinGeometry]) -> TriMesh | None:
        """Skins of the CAD models joined with the bodies and fins of the spec; None if that is impossible."""
        exact, drawn = [b.skin for b in bodies if b.cad], [b.segments for b in bodies if not b.cad]
        if any(skin is None for skin in exact):
            return None
        if len(exact) == 1 and not drawn and not added:
            return exact[0]
        try:
            return joined_skin(exact, drawn, added, self.geometry, n_theta=96)
        except ValueError as e:
            self.warnings.append(f"the skin of the CAD model could not be joined with the rest, so flow solvers see a simplified shape: {e}")
            return None

    # -- attached parts --------------------------------------------------------------

    def _parts(self, stage: Stage, names: dict[str, str], parents: dict[str | None, tuple[str, Span]]) -> list[MassItem]:
        items = []
        for part in stage.parts:
            if part.parent not in parents:
                known = ", ".join(sorted(n for n in parents if n))
                raise ValueError(f"{part.name!r} is attached to {part.parent!r}, which the CAD model does not have; it has {known}")
            name, (parent, span) = names[part.name], parents[part.parent]
            length = root_chord(part) if part.type == "fin_set" else axial_length(part)
            z = _place(part.placement, span, length)
            self.stations[name] = (z, z + length)
            item = self._fin_set(part, name, z, parent, span) if part.type == "fin_set" else self._part(part, name, rail_side(stage))
            items.append(replace(_finish(item, part, z), kind=part.kind if part.type == "mass" else part.type))
        return items

    def _fin_set(self, part: FinSet, name: str, z: float, parent: str, span: Span) -> MassItem:
        fin = fin_geometry(part, name, z, self.geometry.radius, (0.0, self.geometry.length))
        self.fins.append(fin)
        room, over = span[1] - span[0], max(span[0] - z, z + fin.root_chord - span[1])
        if fin.root_chord > room + _SLACK:
            self.warnings.append(f"{name!r}: the root chord ({_mm(fin.root_chord)}) is longer than {parent!r} ({_mm(room)})")
        elif over > _SLACK:
            self.warnings.append(f"{name!r}: the root chord reaches {_mm(over)} past the end of {parent!r}")
        return fin_set_mass(fin, resolve_material(part.material).density, self.geometry.radius)

    def _part(self, part: Part, name: str, side: float) -> MassItem:
        z, fore = self.stations[name]
        body = cylinders(part, z, float(self.geometry.radius(0.5 * (z + fore))), side)
        drag = drag_item(part, name, body)
        if drag is not None:
            self.drag_items.append(drag)
        if overhang := self._overhang(z, fore):
            self.warnings.append(f"{name!r}: {overhang}")
            self.sticking_out.add(name)
        elif drag is None:
            self._check_room(name, body, float(self.geometry.radius(np.clip([z, fore], 0.0, self.geometry.length)).min()))
        if part.type == "bulkhead" and part.count > 1 and part.spacing < part.thickness:
            self.warnings.append(f"{name!r}: its {part.count} rings are in the same place; set 'spacing' to the distance between them")
        if part.type in ("parachute", "streamer"):
            self.recovery.append(recovery_item(part, name, fore))
        masses = [c.item(name) for c in body]
        total = combine_mass(masses, name)
        return total if total.mass > 0.0 else replace(total, cg=np.mean([m.cg for m in masses], axis=0))

    def _overhang(self, z: float, fore: float) -> str:
        """Says how a part between two stations reaches past an end of the airframe; blank if it does so by no more than a motor tube may."""
        length = self.geometry.length
        if fore - z > length + _SLACK:
            return f"is longer ({_mm(fore - z)}) than the whole airframe ({_mm(length)})"
        if fore > length + _SLACK:
            return f"reaches {_mm(fore - length)} past the front of the airframe"
        return f"reaches {_mm(-z)} past the tail" if -z > _OVERHANG * self.geometry.ref_diameter else ""

    def _check_room(self, name: str, body: Sequence[Cylinder], room: float) -> None:
        """Whether a part has room in an airframe of the radius ``room``."""
        centre, half = max(((float(np.hypot(*c.xy)), 0.5 * c.diameter) for c in body), key=sum)
        outside = centre > room >= centre - half - _SLACK       # against the wall, like a tube fin or the fillet of a fin
        if centre + half > room + _SLACK and not outside:
            self.warnings.append(f"{name!r}: reaches {_mm(centre + half)} from the axis, but the airframe around it only {_mm(room)}")

    def _check_places(self, items: Iterable[MassItem]) -> None:
        for item in items:
            z, length = item.cg[2], self.geometry.length
            if item.name not in self.sticking_out and max(-z, z - length) > self.geometry.ref_diameter:
                where = f"{_mm(-z)} behind the tail" if z < 0.0 else f"{_mm(z - length)} ahead of the nose"
                self.warnings.append(f"{item.name!r}: its CG is {where}; check its cg_override, which is in metres")

    # -- totals ----------------------------------------------------------------------

    def _stage_mass(self, stage: Stage, items: list[MassItem], span: Span) -> MassItem:
        """Sum of the stage's components, or the bench measurement if there is one."""
        total = combine_mass(items, stage.name)
        m, where = stage.measured, f"stage {stage.name!r}"
        if m is None:
            return total
        computed = with_mass(total, m.mass).inertia
        if m.inertia is not None:
            xy, xz, yz = m.products
            inertia = np.diag(m.inertia) + np.array([[0.0, xy, xz], [xy, 0.0, yz], [xz, yz, 0.0]])
            self._check_inertia(where, inertia, computed)
        elif total.mass > 0.0:
            inertia = computed
        else:
            raise ValueError(f"{where}: give 'inertia' with the measured mass, since there are no component masses to derive it from")
        if total.mass > 1.1 * m.mass:
            self.warnings.append(f"{where}: the components weigh {total.mass:.3g} kg, the measured airframe {m.mass:.3g} kg; check materials and walls")
        if not 0.0 <= m.cg[2] <= span[1] - span[0]:
            self.warnings.append(f"{where}: the measured CG lies outside the airframe; count it from the stage's aft end toward the nose")
        return MassItem(stage.name, m.mass, np.array(m.cg) + [0.0, 0.0, span[0]], inertia)

    def _check_inertia(self, where: str, inertia: np.ndarray, computed: np.ndarray) -> None:
        small, middle, large = np.linalg.eigvalsh(inertia)
        if small <= 0.0:
            raise ValueError(f"{where}: the measured inertia tensor is not positive definite; check 'inertia' and 'products'")
        if large > (small + middle) * (1.0 + 1e-9):
            self.warnings.append(f"{where}: no rigid body has the measured inertia; the largest principal value cannot exceed the sum of the others")
        measured, expected = inertia[0, 0] + inertia[1, 1], computed[0, 0] + computed[1, 1]
        if not expected < 3.0 * measured < 9.0 * expected and expected > 0.0:
            times = f"{measured / expected:.1f} times larger" if measured > expected else f"{expected / measured:.1f} times smaller"
            self.warnings.append(f"{where}: the measured transverse inertia is {times} than the components suggest; check units and measurement")


# --- helpers ------------------------------------------------------------------------------


@dataclass(frozen=True)
class _CadSource:
    """A CAD file and how to read it. Copies of a file in different folders are the same source."""

    model: str                      # settings as JSON, with the bare name of the file
    content: bytes                  # digest
    folder: Path = field(compare=False)


def _read_here(model: CadModel, folder: Path) -> CadResult:
    from ..cad import cad_geometry  # loads a geometry kernel

    return cad_geometry(model, base_dir=folder)


_reading_cad = Lock()
_reader: Callable[[CadModel, Path], CadResult] = _read_here


@contextmanager
def cad_read_by(reader: Callable[[CadModel, Path], CadResult]) -> Iterator[None]:
    """Let somebody else do the work of ``cad.cad_geometry`` in this program for a while: a file can take down whoever reads it."""
    global _reader
    before, _reader = _reader, reader
    try:
        yield
    finally:
        _reader = before


def read_cad(model: CadModel, base_dir: Path | None = None) -> CadResult:
    """``cad.cad_geometry``, which takes seconds, remembered until the file or the settings change.

    A vehicle is built anew after every edit, and few edits concern its CAD model. Threads that
    ask for the same model at the same time share one reading. Do not modify the result.
    """
    path = Path(base_dir or ".") / model.file
    content = b""
    if path.is_file():
        with path.open("rb") as f:
            content = file_digest(f, "sha256").digest()
    source = _CadSource(model.model_copy(update={"file": path.name}).model_dump_json(), content, path.parent)
    with _reading_cad:
        result = _read_cad(source)
    if isinstance(result, str):
        raise ValueError(result)
    return result


@lru_cache(maxsize=4)
def _read_cad(source: _CadSource) -> CadResult | str:
    """What is in the file, or what is wrong with it. To find that out can take minutes, too, so it is also remembered."""
    try:
        return _reader(CadModel.model_validate_json(source.model), source.folder)
    except ValueError as e:
        return str(e)


def _segment(c: BodyComponent, name: str, z: np.ndarray, r: np.ndarray) -> BodySegment:
    if c.type == "body_tube":
        return BodySegment(name, "tube", z, r, FINISHES[c.finish])
    param = DEFAULT_PARAM[c.shape] if c.shape_param is None else c.shape_param
    tip = c.tip_radius if c.type == "nose_cone" else 0.0
    z, r = resample(z, r, SEGMENT_POINTS)
    return BodySegment(name, "nose" if c.type == "nose_cone" else "transition", z, r, FINISHES[c.finish], c.shape, param, tip)


def _place(p: Placement, parent: Span, length: float) -> float:
    """Station of the aft end of a part ``length`` long."""
    aft, fore = parent
    return {"aft": aft, "middle": 0.5 * (aft + fore - length), "fore": fore - length}[p.anchor] + p.offset


def _finish(item: MassItem, c: BodyComponent | Part, z_aft: float) -> MassItem:
    """Apply the weighed mass and the measured CG of a component whose aft end is at ``z_aft``."""
    if c.mass_override is not None:
        item = with_mass(item, c.mass_override)
    if c.cg_override is not None:
        item = replace(item, cg=np.array([item.cg[0], item.cg[1], z_aft + c.cg_override]))
    return replace(item, kind=c.type)


def _mm(metres: float) -> str:
    return f"{metres * 1e3:.1f} mm"
