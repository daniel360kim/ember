"""OpenCASCADE solids for the components of a design, and the STEP writer. Millimetres."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCP.GeomAPI import GeomAPI_Interpolate
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TColgp import TColgp_HArray1OfPnt
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Edge, TopoDS_Shape, TopoDS_Wire
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool

from ..geometry import BuiltGeometry, FinGeometry
from ..geometry.fins import Surface, bands, fin_poses, half_thickness, planform
from ..geometry.massprops import inner_profile
from ..geometry.parts import bore, cylinders, rail_side
from ..geometry.shapes import component_profile, resample
from ..spec.vehicle import BodyComponent, Part, Stage
from .occ import quiet

_CURVE_POINTS = 61      # through which the spline of a curved profile runs
_SECTION_POINTS = 25    # per side of a fin section
_SINK = 2e-3            # depth of outside parts in the body, over its radius; keeps them from floating beside it


@dataclass
class NamedSolid:
    name: str
    shape: TopoDS_Shape
    color: str | None
    places: list[TopLoc_Location]       # one for every copy


def stage_solids(stage: Stage, names: dict[str, str], built: BuiltGeometry) -> tuple[list[NamedSolid], list[str]]:
    """Every component of a stage that has a shape, nose first, in the frame of the whole vehicle, and what was simplified."""
    g, here = built.geometry, [TopLoc_Location()]
    out = [NamedSolid(names[c.name], _body(c, built.stations[names[c.name]][0]), c.color, here) for c in stage.body]
    notes = []
    fins = {f.name: f for f in g.fins}
    for part in stage.parts:
        name = names[part.name]
        if part.type == "fin_set":
            shape, exact = _fin(fins[name], g.radius)
            out.append(NamedSolid(name, shape, part.color, _fin_places(fins[name])))
            if not exact:
                notes.append(f"{name}: written as flat plates without their {part.section.replace('_', ' ')} section, because of their outline")
            continue
        z, fore = built.stations[name]
        copies = _part(part, z, float(g.radius(0.5 * (z + fore))), rail_side(stage))
        if copies is None:
            notes.append(f"{name}: left out, because it has no dimensions")
        else:
            out.append(NamedSolid(name, copies[0], part.color, copies[1]))
    return out, notes + [f"{names[m.name]}: left out, because it is a motor" for m in stage.motors]


# --- bodies of revolution ---------------------------------------------------------------------


def _body(c: BodyComponent, z_aft: float) -> TopoDS_Shape:
    x, r = component_profile(c)
    z, r = (z_aft + c.length - x)[::-1], r[::-1]
    inner = inner_profile(z, r, c.wall_thickness) if c.wall_thickness is not None else (z[[0, -1]], np.zeros(2))
    shape = _revolved((z, r), inner)
    if c.type == "nose_cone" and c.shoulder_length * c.shoulder_diameter > 0.0:
        hole = bore(c.shoulder_diameter, c.shoulder_wall_thickness or c.wall_thickness)
        shape = BRepAlgoAPI_Fuse(shape, _cylinder(z_aft - c.shoulder_length, c.shoulder_length, c.shoulder_diameter, hole)).Shape()
    return shape


def _revolved(outer: tuple[np.ndarray, np.ndarray], inner: tuple[np.ndarray, np.ndarray]) -> TopoDS_Shape:
    """Solid between two profiles that run from tail to nose, metres."""
    outer, inner = np.column_stack(outer), np.column_stack(inner)
    hollow = np.flatnonzero(inner[:, 1] > 0.0)
    if len(hollow):
        # The cavity ends where its radius first reaches zero; points beyond that are not its wall.
        inner = inner[max(hollow[0] - 1, 0) : hollow[-1] + 2]
    else:
        inner = np.column_stack([outer[[0, -1], 0], [0.0, 0.0]])
    corners = [outer[0], outer[-1], inner[-1], inner[0]]
    wire = BRepBuilderAPI_MakeWire()
    for edge in (_curve(outer), _line(corners[1], corners[2]), _curve(inner[::-1]), _line(corners[3], corners[0])):
        if edge is not None:
            wire.Add(edge)
    face = BRepBuilderAPI_MakeFace(wire.Wire()).Face()
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))).Shape()


def _curve(points: np.ndarray) -> TopoDS_Edge | None:
    """Straight line or smooth spline through points (station, radius)."""
    chord = points[-1] - points[0]
    length = np.hypot(*chord)
    if length < 1e-9:
        return None
    off = np.abs((points - points[0]) @ [chord[1], -chord[0]]) / length
    if off.max() < 1e-8:
        return _line(points[0], points[-1])
    z, r = resample(points[:, 0], points[:, 1], _CURVE_POINTS)
    return _spline(np.column_stack([r, np.zeros_like(r), z]))


def _line(a: np.ndarray, b: np.ndarray) -> TopoDS_Edge | None:
    if np.hypot(*(a - b)) < 1e-9:
        return None
    return BRepBuilderAPI_MakeEdge(_point(a[1], 0.0, a[0]), _point(b[1], 0.0, b[0])).Edge()


def _spline(points: np.ndarray) -> TopoDS_Edge:
    """Interpolating B-spline through points (N, 3) in metres."""
    knots = TColgp_HArray1OfPnt(1, len(points))
    for i, p in enumerate(points, start=1):
        knots.SetValue(i, _point(*p))
    fit = GeomAPI_Interpolate(knots, False, 1e-6)
    fit.Perform()
    return BRepBuilderAPI_MakeEdge(fit.Curve()).Edge()


def _cylinder(z: float, length: float, diameter: float, hole: float) -> TopoDS_Shape:
    if hole <= 0.0:
        return BRepPrimAPI_MakeCylinder(gp_Ax2(_point(0.0, 0.0, z), gp_Dir(0, 0, 1)), 500.0 * diameter, 1e3 * length).Shape()
    ends = np.array([z, z + length])
    return _revolved((ends, np.full(2, 0.5 * diameter)), (ends, np.full(2, 0.5 * hole)))


# --- parts ------------------------------------------------------------------------------------


def _part(part: Part, z: float, skin: float, side: float) -> tuple[TopoDS_Shape, list[TopLoc_Location]] | None:
    """Shape of an attached part whose aft end is at ``z``, and the places of its copies. None if it has no size.

    Parts on the outside sink into the skin a little, to touch it.
    """
    sunk = skin * (1.0 - _SINK)
    pieces = cylinders(part, z, sunk, side)
    first = pieces[0]
    if min(first.length, first.diameter) <= 0.0:
        return None
    if part.type == "rail_buttons":     # studs that point outward, not cylinders along the axis
        side = np.arctan2(*first.xy[::-1])
        foot = gp_Ax2(_point(sunk * np.cos(side), sunk * np.sin(side), 0.5 * part.diameter), gp_Dir(np.cos(side), np.sin(side), 0.0))
        stud = BRepPrimAPI_MakeCylinder(foot, 500.0 * part.diameter, 1e3 * (part.height + skin - sunk)).Shape()
        return stud, [_shift(0.0, 0.0, c.z) for c in pieces]
    return _cylinder(0.0, first.length, first.diameter, first.bore), [_shift(*c.xy, c.z) for c in pieces]


def _fin(fin: FinGeometry, surface: Surface) -> tuple[TopoDS_Shape, bool]:
    """A fin at roll angle zero, and whether it has its real section or had to become a flat plate.

    The root sinks into the body so that a thick or canted fin leaves no gap. Sections other than
    flat plates are lofted over the outline cut into strips, which needs a root that is level or
    a fin that is a single strip, and no notches.
    """
    r, half = fin.body_radius, 0.5 * fin.thickness
    sink = min(_SINK * r + r - np.sqrt(max(r**2 - half**2, 0.0)), 0.9 * r)
    root = planform(fin, lambda z: np.maximum(surface(z) - sink, 0.0))[len(fin.outline) :]  # along the body, trailing edge first
    if len(root) == 0:                                          # there is no body under it
        root = np.array([(fin.root_chord, 0.0), (0.0, 0.0)])
    if fin.section != "square":
        sections = _sections(fin, root)
        if sections is not None:
            loft = BRepOffsetAPI_ThruSections(True, True)
            loft.CheckCompatibility(False)
            for le, te in sections:
                loft.AddWire(_section(fin, le, te))
            loft.Build()
            return loft.Shape(), True
    outline = _corners(np.vstack([fin.outline, root, (0.0, root[-1, 1])]))
    corners = [(fin.body_radius + y, -0.5 * fin.thickness, fin.z_root_le - x) for x, y in outline]
    plate = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(_polygon(corners)).Face(), gp_Vec(0.0, 1e3 * fin.thickness, 0.0)).Shape()
    return plate, fin.section == "square"


def _sections(fin: FinGeometry, root: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Leading and trailing edge points (x, y) of the sections to loft, root first; None if that will not do."""
    c, low = fin.root_chord, root[:, 1].min()
    strips = bands(fin.outline)
    levels = [(np.array([le, y]), np.array([te, y])) for y, le, te in [*strips[:, [0, 2, 3]], strips[-1, [1, 4, 5]]]]
    if len(np.unique(strips[:, 0])) < len(strips):
        return None                                             # a notch puts two strips side by side
    if np.ptp(root[:, 1]) < 0.02 * fin.body_radius:             # a tube, perhaps with some cant
        return [(np.array([0.0, low]), np.array([c, low])), *levels]
    if len(strips) == 1:                                        # on a cone the root is a tilted line, under the body all along
        fore, aft = root[-1, 1], root[0, 1]
        below = max(0.0, float((fore + (aft - fore) * root[:, 0] / c - root[:, 1]).max()))
        return [(np.array([0.0, fore - below]), np.array([c, aft - below])), levels[-1]]
    return None


def _section(fin: FinGeometry, le: np.ndarray, te: np.ndarray) -> TopoDS_Wire:
    """Closed section curve of a fin between two points of its outline, from the trailing edge over one side and back."""
    chord = max(te[0] - le[0], 1e-3 * fin.root_chord)           # a pointed tip keeps a sliver of chord
    u = np.linspace(0.0, 0.5 * np.pi, _SECTION_POINTS)
    if fin.section == "rounded":                                # crowd the points into the two round edges, which must not meet: all sections need as many points
        edge = 0.5 * min(fin.thickness, 0.98 * chord) / chord * (1.0 - np.cos(u))
        s = np.concatenate([edge, 1.0 - edge[::-1]])
    else:
        s = np.array([0.0, 0.5, 1.0]) if fin.section == "double_wedge" else 0.5 * (1.0 - np.cos(2.0 * u))
    zero = np.zeros_like(s)
    h = half_thickness(fin, s * chord, zero, zero, zero + chord)
    x, y = le[0] + s * chord, le[1] + s * (te[1] - le[1])
    side = np.column_stack([fin.body_radius + y, h, fin.z_root_le - x])
    points = np.vstack([side[::-1], side[1:] * [1.0, -1.0, 1.0]])
    if fin.section == "airfoil":
        return BRepBuilderAPI_MakeWire(_spline(points)).Wire()
    return _polygon(points)


def _polygon(points: np.ndarray | list) -> TopoDS_Wire:
    polygon = BRepBuilderAPI_MakePolygon()
    closed = np.linalg.norm(np.subtract(points[0], points[-1])) < 1e-9
    for p in points[:-1] if closed else points:
        polygon.Add(_point(*p))
    polygon.Close()
    return polygon.Wire()


def _corners(polygon: np.ndarray) -> np.ndarray:
    """The polygon without repeated points and points on straight edges."""
    polygon = polygon[np.linalg.norm(np.roll(polygon, -1, axis=0) - polygon, axis=1) > 1e-9]
    before, after = polygon - np.roll(polygon, 1, axis=0), np.roll(polygon, -1, axis=0) - polygon
    area = np.abs(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0])
    return polygon[area > 1e-11 * np.ptp(polygon, axis=0).max() ** 2]


def _fin_places(fin: FinGeometry) -> list[TopLoc_Location]:
    turns, pivot = fin_poses(fin)
    return [_location(turn, pivot - turn @ pivot) for turn in turns]


# --- file -------------------------------------------------------------------------------------


def write_step(name: str, stages: list[tuple[str, list[NamedSolid]]], path: Path) -> None:
    """One assembly per stage in an assembly called ``name``."""
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    XCAFApp_Application.GetApplication_s().InitDocument(doc)
    shapes, colors = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()), XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    def named(label, text: str):
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(text, True))      # as UTF-8, not one character per byte
        return label

    root = named(shapes.NewShape(), name)
    for stage, solids in stages:
        group = named(shapes.NewShape(), stage)
        for s in solids:
            product = named(shapes.AddShape(s.shape, False), s.name)
            if s.color:
                color = Quantity_Color()
                Quantity_Color.ColorFromHex_s(s.color, color)
                colors.SetColor(product, color, XCAFDoc_ColorSurf)
            for k, place in enumerate(s.places, start=1):
                named(shapes.AddComponent(group, product, place), s.name if len(s.places) == 1 else f"{s.name} {k}")
        named(shapes.AddComponent(root, group, TopLoc_Location()), stage)
    shapes.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    with quiet():
        written = writer.Transfer(doc, STEPControl_AsIs) and writer.Write(str(path)) == IFSelect_RetDone
    if not written:
        raise OSError(f"could not write {path}")


def _point(x: float, y: float, z: float) -> gp_Pnt:
    return gp_Pnt(1e3 * float(x), 1e3 * float(y), 1e3 * float(z))


def _shift(x: float, y: float, z: float) -> TopLoc_Location:
    return _location(np.eye(3), np.array([x, y, z]))


def _location(turn: np.ndarray, shift: np.ndarray) -> TopLoc_Location:
    t = gp_Trsf()
    t.SetValues(*(float(v) for row, d in zip(turn, 1e3 * shift) for v in (*row, d)))
    return TopLoc_Location(t)
