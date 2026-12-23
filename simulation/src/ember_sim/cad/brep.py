"""Reads STEP, IGES and BREP files with OpenCASCADE.

Names, colours and the assembly tree come from the XCAF document. Volume, centroid and
inertia are integrated over the exact surfaces, so they do not depend on the triangles.
OpenCASCADE converts lengths to millimetres while reading; results leave this module in metres.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.Geom import Geom_Curve, Geom_RectangularTrimmedSurface, Geom_SurfaceOfRevolution, Geom_TrimmedCurve
from OCP.GeomAbs import GeomAbs_BSplineCurve, GeomAbs_BSplineSurface, GeomAbs_SurfaceOfExtrusion, GeomAbs_SurfaceOfRevolution
from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESCAFControl import IGESCAFControl_Reader
from OCP.IMeshTools import IMeshTools_Parameters
from OCP.Quantity import Quantity_Color
from OCP.Resource import Resource_DataMapOfAsciiStringAsciiString
from OCP.ShapeFix import ShapeFix_Face
from OCP.ShapeUpgrade import ShapeUpgrade_ShapeConvertToBezier
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TColStd import TColStd_SequenceOfAsciiString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence, TDF_Tool
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_SHELL, TopAbs_SOLID, TopAbs_WIRE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Face, TopoDS_Shape
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

from ..geometry.model import TriMesh
from .model import CadPart, TreeBuilder, check_size
from .occ import quiet, static
from .report import listed
from .triangles import fill_small_holes, is_closed, sheet_properties, solid_properties, weld

MM = 1e-3

# Metres per unit, by OpenCASCADE's spelling of STEP length units.
_STEP_UNITS = {"millimetre": 1e-3, "centimetre": 1e-2, "metre": 1.0, "micrometre": 1e-6, "kilometre": 1e3, "inch": 0.0254, "foot": 0.3048, "mil": 2.54e-5, "mile": 1609.344}

_MOST_SPLINES = 200     # faces per solid that are cut into patches at some 20 ms each; more are lettering, which hardly weighs

# Placeholder names written by exporters.
_MEANINGLESS = re.compile(r"Open CASCADE STEP translator.*|=>\[.*|(SOLID|COMPOUND|SHELL|NONE|Unnamed)[\s_\d]*")


@dataclass
class _Body:
    """A solid (or an open surface) in the axes of its own product, millimetres."""

    label: str
    color: str | None
    vertices: np.ndarray
    faces: np.ndarray
    volume: float
    centroid: np.ndarray
    inertia_per_mass: np.ndarray
    closed: bool
    sound: bool     # every face has triangles, and those of a solid close and enclose the volume of the exact surfaces


def read_brep(path: Path, fmt: str, tree: TreeBuilder) -> tuple[list[CadPart], float | None, list[str]]:
    """Parts in metres, the length unit stated in the file (metres per unit, None if it has none), warnings."""
    doc = _new_document()
    with quiet(), static("xstep.cascade.unit", "MM"):
        unit = {"step": _transfer_step, "iges": _transfer_iges, "brep": _transfer_brep}[fmt](path, doc)
        reader = _DocumentReader(doc, tree, path, fmt)
    if not reader.parts:
        raise ValueError(f"{path.name} contains no solids or surfaces")
    return reader.parts, unit, reader.warnings


def _new_document() -> TDocStd_Document:
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    XCAFApp_Application.GetApplication_s().InitDocument(doc)
    return doc


def _transfer_step(path: Path, doc: TDocStd_Document, *, heal_faces: bool = True) -> float | None:
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    with static("read.stepcaf.subshapes.name", "On"):  # names of the bodies inside a multi-body part
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            raise ValueError(f"{path.name} is not a readable STEP file")
        if not heal_faces:
            options = Resource_DataMapOfAsciiStringAsciiString()
            options.Bind(TCollection_AsciiString("FixShape.FixFaceMode"), TCollection_AsciiString("0"))
            reader.SetShapeFixParameters(options)
        if not reader.Transfer(doc):
            raise ValueError(f"{path.name} holds no geometry that can be read")
    lengths, angles, solid_angles = (TColStd_SequenceOfAsciiString() for _ in range(3))
    reader.ChangeReader().FileUnits(lengths, angles, solid_angles)
    names = [lengths.Value(i + 1).ToCString().strip().lower() for i in range(lengths.Length())]
    known = [_STEP_UNITS[n] for n in names if n in _STEP_UNITS]
    return Counter(known).most_common(1)[0][0] if known else None


def _transfer_iges(path: Path, doc: TDocStd_Document) -> float | None:
    reader = IGESCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.Transfer(doc):
        raise ValueError(f"{path.name} is not a readable IGES file")
    unit = reader.IGESModel().GlobalSection().UnitValue()  # millimetres per file unit
    return unit * MM if unit > 0 else None


def _transfer_brep(path: Path, doc: TDocStd_Document) -> None:
    shape = TopoDS_Shape()
    with path.open("rb") as f:
        known = b"CASCADE Topology V" in f.read(200)    # the reader complains to standard output about anything else
    if not known or not BRepTools.Read_s(shape, str(path), BRep_Builder()) or shape.IsNull():
        raise ValueError(f"{path.name} is not a readable BREP file")
    XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()).AddShape(shape, True)


class _DocumentReader:
    """Walks the assembly tree; every distinct product is meshed and integrated once."""

    def __init__(self, doc: TDocStd_Document, tree: TreeBuilder, path: Path, fmt: str):
        self.shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        self.colors = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
        self.tree, self.path, self.fmt = tree, path, fmt
        self.unhealed: TDocStd_Document | None = None
        self.parts: list[CadPart] = []
        self.triangles = 0
        self.products: dict[str, list[_Body]] = {}
        self.inexact: list[str] = []    # products weighed by their triangles
        self.damaged: list[str] = []    # products with surfaces that could not be read
        self.open: list[str] = []       # products with surfaces that enclose nothing
        roots = TDF_LabelSequence()
        self.shapes.GetFreeShapes(roots)
        roots = _labels(roots)
        known: dict[str, int] = {}
        check_size(path.name, sum(_occurrences(root, known) for root in roots))
        self.mesh_options = _mesh_options(_diagonal([XCAFDoc_ShapeTool.GetShape_s(r) for r in roots]))
        for root in roots:
            self._visit(root, None, TopLoc_Location(), None, None)

    @property
    def warnings(self) -> list[str]:
        out = []
        if self.inexact:
            out.append(f"{listed(self.inexact)}: the exact surfaces contradict each other, so the mass is computed from the triangles")
        if self.damaged:
            out.append(f"{listed(self.damaged)}: some surfaces could not be read, so shape and mass are unreliable; export the file again, for instance as STL")
        if self.open:
            out.append(f"{listed(self.open)}: there are surfaces that do not enclose a solid, so they have no volume")
        return out

    def _visit(self, label: TDF_Label, parent: str | None, location: TopLoc_Location, color: str | None, inherited: str | None, outer: tuple[str, ...] = ()) -> None:
        """Read one occurrence.

        ``color`` was given to this very occurrence, ``inherited`` to an assembly around it, and
        ``outer`` are the names of single-child wrappers around it.
        """
        names, product = [], label
        if XCAFDoc_ShapeTool.IsReference_s(label):
            location = location * XCAFDoc_ShapeTool.GetLocation_s(label)
            color = self._label_color(label) or color
            product = _product(label)
            names = [_name(label)]
        names = [n for n in (_name(product), *names, *outer) if n]
        if XCAFDoc_ShapeTool.IsAssembly_s(product):
            children = _components(product)
            if len(children) == 1 and parent is not None:  # board exporters wrap every part in its own assembly
                self._visit(children[0], parent, location, color, self._label_color(product) or inherited, tuple(names))
                return
            node = self.tree.add(names, parent, self.path.stem)
            for child in children:
                self._visit(child, node, location, None, color or self._label_color(product) or inherited)
            return
        bodies = self._bodies(product, names)
        if not bodies:
            return
        self.triangles += sum(len(b.faces) for b in bodies)
        check_size(self.path.name, len(self.parts), self.triangles)
        node = self.tree.add(names, parent, self.path.stem)
        if len(bodies) == 1:
            self.parts.append(_place(bodies[0], node, location, color or bodies[0].color or inherited))
            return
        shared = self.tree.nodes[node].aliases[0]
        for k, body in enumerate(bodies, start=1):  # the bodies of one product become its children
            name = self.tree.add([body.label] if body.label else [f"{node} body {k}", f"{shared} body {k}"], node, "body")
            self.parts.append(_place(body, name, location, color or body.color or inherited))

    def _bodies(self, product: TDF_Label, names: list[str]) -> list[_Body]:
        entry = _entry(product)
        if entry not in self.products:
            bodies = self._read_product(product)
            if not all(b.sound for b in bodies):
                bodies = self._repaired(product, bodies)
            shown = next((n for n in names if n), self.path.stem)
            for k, b in enumerate(bodies):
                if not b.sound and is_closed(b.faces):
                    volume, centroid, inertia = solid_properties(b.vertices, b.faces)
                    bodies[k] = replace(b, volume=volume, centroid=centroid, inertia_per_mass=inertia)
                    self.inexact.append(shown)
                elif not b.sound:
                    self.damaged.append(shown)
            if any(not b.closed for b in bodies):
                self.open.append(shown)
            self.products[entry] = bodies
        return self.products[entry]

    def _read_product(self, product: TDF_Label) -> list[_Body]:
        shape = XCAFDoc_ShapeTool.GetShape_s(product)
        return self._measured(shape, *_solids_and_surface(shape), self._body_names(product), self._label_color(product))

    def _measured(self, shape: TopoDS_Shape, solids: list[TopoDS_Shape], surface: TopoDS_Shape | None, names: list[tuple[TopoDS_Shape, str]], default: str | None) -> list[_Body]:
        bodies = []
        for s in solids:
            label = next((n for sub, n in names if sub.IsSame(s)), "")
            bodies.append(_measure(s, True, label, self._shape_color(s) or default, self.mesh_options))
        if surface is not None:
            bodies.append(_measure(surface, False, "", self._shape_color(shape) or default, self.mesh_options))
        return bodies

    def _repaired(self, product: TDF_Label, bodies: list[_Body]) -> list[_Body]:
        """Second attempt at a product with damaged faces.

        Its faces are healed one by one, see :func:`_restore_pole`, and sewn together again. If
        that does not help, STEP files are read once more without the automatic healing, which
        does part of the damage.
        """
        shape = XCAFDoc_ShapeTool.GetShape_s(product)
        out = self._healed(shape, product, bodies)
        if self.fmt != "step" or all(b.sound for b in out):
            return out
        if self.unhealed is None:
            self.unhealed = _new_document()
            _transfer_step(self.path, self.unhealed, heal_faces=False)
        label = TDF_Label()
        TDF_Tool.Label_s(self.unhealed.GetData(), TCollection_AsciiString(_entry(product)), label)
        return out if label.IsNull() else self._healed(XCAFDoc_ShapeTool.GetShape_s(label), product, out)

    def _healed(self, shape: TopoDS_Shape, product: TDF_Label, bodies: list[_Body]) -> list[_Body]:
        """``bodies`` with those that are not sound replaced, as far as possible, by what healing the faces of ``shape`` gives."""
        solids = _explore(shape, TopAbs_SOLID)
        if not solids:
            again = self._measured(shape, *_solids_and_surface(shape, heal=True), [], self._label_color(product))
            return again if all(b.sound for b in again) else bodies
        if len(solids) != sum(b.closed for b in bodies):        # they come first in ``bodies``
            return bodies
        return [b if b.sound else _rebuilt(solid, b, self.mesh_options) or b for b, solid in zip(bodies, solids)] + bodies[len(solids):]

    def _body_names(self, product: TDF_Label) -> list[tuple[TopoDS_Shape, str]]:
        subs = TDF_LabelSequence()
        XCAFDoc_ShapeTool.GetSubShapes_s(product, subs)
        solids = [(XCAFDoc_ShapeTool.GetShape_s(s), s) for s in _labels(subs)]
        return [(shape, _name(s)) for shape, s in solids if not shape.IsNull() and shape.ShapeType() == TopAbs_SOLID]

    def _label_color(self, label: TDF_Label) -> str | None:
        color = Quantity_Color()
        for kind in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
            if self.colors.GetColor_s(label, kind, color):
                return _hex(color)
        return None

    def _shape_color(self, shape: TopoDS_Shape) -> str | None:
        """Colour of the body, else the commonest colour of its faces."""
        color = Quantity_Color()
        for kind in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
            if self.colors.GetColor(shape, kind, color):
                return _hex(color)
        seen = Counter(_hex(color) for f in _explore(shape, TopAbs_FACE) if self.colors.GetColor(f, XCAFDoc_ColorSurf, color))
        return seen.most_common(1)[0][0] if seen else None


def _measure(shape: TopoDS_Shape, solid: bool, label: str, color: str | None, mesh_options: IMeshTools_Parameters) -> _Body:
    BRepMesh_IncrementalMesh(shape, mesh_options)
    vertices, faces = _triangles(shape)
    props = GProp_GProps()
    if not solid:
        BRepGProp.SurfaceProperties_s(shape, props)
        return _Body(label, color, vertices, faces, 0.0, *_moments(props), closed=False, sound=all(_is_meshed(f) for f in _explore(shape, TopAbs_FACE)))
    BRepGProp.VolumeProperties_s(_without_splines(shape), props)
    volume = props.Mass()
    if volume < 0:  # an inside-out solid
        faces = faces[:, ::-1]
    sound = False
    if len(faces):
        enclosed, area = solid_properties(vertices, faces)[0], sheet_properties(vertices, faces)[0]
        sound = is_closed(faces) and abs(enclosed - abs(volume)) < 0.005 * abs(volume) + area * mesh_options.Deflection
    return _Body(label, color, vertices, faces, abs(volume), *_moments(props), closed=True, sound=sound)


def _rebuilt(solid: TopoDS_Shape, body: _Body, mesh_options: IMeshTools_Parameters) -> _Body | None:
    """The body measured on faces healed one by one and sewn together, None if that does not help."""
    try:
        solids, surface = _solids_and_surface(_compound(_explore(solid, TopAbs_FACE)), heal=True)
    except Exception:  # as in _without_splines
        return None
    if surface is not None or len(solids) != 1:
        return None
    again = _measure(solids[0], True, body.label, body.color, mesh_options)
    return again if again.sound else None


def _without_splines(shape: TopoDS_Shape) -> TopoDS_Shape:
    """The same shape with its spline surfaces cut into Bezier patches, for integration.

    OpenCASCADE integrates every face with a fixed number of Gauss points. That is exact to
    rounding on analytic surfaces and on single patches, but can be off by 20 percent on a
    spline with many knots; its adaptive integrators are inexact in the inertia or take minutes.
    """
    patchwork = sum(_is_patchwork(BRepAdaptor_Surface(TopoDS.Face_s(f))) for f in _explore(shape, TopAbs_FACE))
    if not 0 < patchwork <= _MOST_SPLINES:
        return shape
    converter = ShapeUpgrade_ShapeConvertToBezier(shape)    # of the whole shape: a face on its own may come out distorted
    converter.Set2dConversion(True)
    converter.SetSurfaceConversion(True)
    converter.SetRevolutionMode(True)
    converter.SetExtrusionMode(True)
    converter.SetBSplineMode(True)
    converter.SetPlaneMode(False)
    try:
        converter.Perform()
        return converter.Result()
    except Exception:  # OpenCASCADE's exceptions have no common base class in Python
        return shape    # the comparison with the triangles tells whether it matters


def _is_patchwork(surface: BRepAdaptor_Surface) -> bool:
    """Whether a surface is a spline of more than one polynomial patch."""
    kind = surface.GetType()
    if kind == GeomAbs_BSplineSurface:
        return max(surface.NbUKnots(), surface.NbVKnots()) > 2
    if kind in (GeomAbs_SurfaceOfRevolution, GeomAbs_SurfaceOfExtrusion):
        curve = surface.BasisCurve()
        return curve.GetType() == GeomAbs_BSplineCurve and curve.NbKnots() > 2
    return False


def _moments(props: GProp_GProps) -> tuple[np.ndarray, np.ndarray]:
    """Centroid, and inertia about it per unit mass, in mm and mm^2."""
    m, c = props.MatrixOfInertia(), props.CentreOfMass()
    inertia = np.array([[m.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    return np.array(c.Coord()), inertia / (props.Mass() or 1.0)


def _place(body: _Body, name: str, location: TopLoc_Location, color: str | None) -> CadPart:
    m = _matrix(location)
    rot, shift = m[:, :3], m[:, 3]
    faces = body.faces if np.linalg.det(rot) > 0 else body.faces[:, ::-1]
    return CadPart(
        name=name,
        mesh=TriMesh((body.vertices @ rot.T + shift) * MM, faces),
        volume=body.volume * MM**3,
        centroid=(rot @ body.centroid + shift) * MM,
        inertia_per_mass=rot @ body.inertia_per_mass @ rot.T * MM**2,
        closed=body.closed,
        color=color,
    )


def _solids_and_surface(shape: TopoDS_Shape, *, heal: bool = False) -> tuple[list[TopoDS_Shape], TopoDS_Shape | None]:
    """Solids in ``shape``, including any its loose faces close into, and what remains open."""
    solids = _explore(shape, TopAbs_SOLID)
    loose = _explore(shape, TopAbs_SHELL, avoid=TopAbs_SOLID) + _explore(shape, TopAbs_FACE, avoid=TopAbs_SHELL)
    if not loose:
        return solids, None
    faces = [TopoDS.Face_s(f) for s in loose for f in _explore(s, TopAbs_FACE)]
    if heal:
        faces = [_restore_pole(f) for f in faces]
    # Edges that only overlap are cut to fit if nothing else closes the surface: where two parts touch it can join them wrongly.
    closed, remaining = min((_sewn(faces, cutting) for cutting in (False, True)), key=lambda result: len(result[1]))
    return solids + closed, _compound(remaining) if remaining else None


def _sewn(faces: list[TopoDS_Face], cutting: bool) -> tuple[list[TopoDS_Shape], list[TopoDS_Shape]]:
    """Solids that loose faces close into, and the faces and shells that remain. Touching solids may come out as one."""
    sewing = BRepBuilderAPI_Sewing(1e-3, True, True, cutting, False)
    for f in faces:
        sewing.Add(f)
    sewing.Perform()
    shape = sewing.SewedShape()
    solids, remaining = [], _explore(shape, TopAbs_FACE, avoid=TopAbs_SHELL)
    for shell in _explore(shape, TopAbs_SHELL):
        if not BRep_Tool.IsClosed_s(shell):
            remaining.append(shell)
            continue
        solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shell)).Solid()
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props)
        if abs(props.Mass()) > 1e-9 * _diagonal([solid]) ** 3:     # else two faces in contact, one from each part
            solids.append(solid)
    return solids, remaining


def _restore_pole(face: TopoDS_Face) -> TopoDS_Face:
    """Heal a face, making sure that the pointed end of a nose is one.

    STEP stores the meridian of an ogive or elliptical nose as a whole circle or ellipse. Its
    crossing with the axis is then interior to the surface, OpenCASCADE does not recognise it as
    a pole, and its automatic healing collapses the face. On a meridian that is cut at the ends
    of the face the pole is the end of the surface, which the healer handles. IGES stores the
    meridian cut, but the boundary of the face can get lost; a face that covers all or nothing
    of such a surface is made anew.
    """
    forward, loc = TopoDS.Face_s(face.Oriented(TopAbs_FORWARD)), TopLoc_Location()
    surface = BRep_Tool.Surface_s(forward, loc)
    if isinstance(surface, Geom_RectangularTrimmedSurface):
        surface = surface.BasisSurface()
    if isinstance(surface, Geom_SurfaceOfRevolution):
        meridian = surface.BasisCurve()
        whole = None
        if isinstance(meridian, Geom_TrimmedCurve):
            meridian = meridian.BasisCurve()
            whole = TopoDS.Face_s(BRepBuilderAPI_MakeFace(surface, 1e-3).Face().Moved(loc))     # ends narrower than a micrometre are poles
        if whole is not None and not 1e-6 < _area(forward) / _area(whole) < 1.0 - 1e-6:
            forward = whole
        elif (span := _meridian_span(forward, meridian, loc)) is not None:
            wires, builder = _explore(forward, TopAbs_WIRE), BRep_Builder()
            tolerance = BRep_Tool.Tolerance_s(forward)
            forward = TopoDS_Face()
            builder.MakeFace(forward, Geom_SurfaceOfRevolution(Geom_TrimmedCurve(meridian, *span), surface.Axis()), loc, tolerance)
            for w in wires:
                builder.Add(forward, w)
    healer = ShapeFix_Face(forward)
    healer.Perform()
    return TopoDS.Face_s(healer.Face().Oriented(face.Orientation()))


def _area(face: TopoDS_Face) -> float:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return props.Mass()


def _meridian_span(face: TopoDS_Face, meridian: Geom_Curve, loc: TopLoc_Location) -> tuple[float, float] | None:
    """Parameter range of the face's edges that run along ``meridian``, None when there are none."""
    to_surface = loc.Transformation().Inverted()
    span: list[float] = []
    for e in _explore(face, TopAbs_EDGE):
        curve = BRepAdaptor_Curve(TopoDS.Edge_s(e))
        at = np.linspace(curve.FirstParameter(), curve.LastParameter(), 9)
        hits = [GeomAPI_ProjectPointOnCurve(curve.Value(t).Transformed(to_surface), meridian) for t in at]
        if all(h.NbPoints() > 0 and h.LowerDistance() < 1e-4 for h in hits):
            v = np.array([h.LowerDistanceParameter() for h in hits])
            if meridian.IsPeriodic():
                v = np.unwrap(v, period=meridian.Period())
            span += [float(v.min()), float(v.max())]
    return (min(span), max(span)) if span and max(span) - min(span) > 1e-9 else None


def _is_meshed(face: TopoDS_Shape) -> bool:
    """Whether the mesher found something to cover; if not, the boundary of the face is damaged."""
    triangulation = BRep_Tool.Triangulation_s(TopoDS.Face_s(face), TopLoc_Location())
    return triangulation is not None and triangulation.NbTriangles() > 0


def _triangles(shape: TopoDS_Shape) -> tuple[np.ndarray, np.ndarray]:
    """Welded triangles of a meshed shape, mm. Faces the mesher gave up on leave a hole."""
    vertices, faces, start = [np.zeros((0, 3))], [np.zeros((0, 3), np.int64)], 0
    for f in _explore(shape, TopAbs_FACE):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(TopoDS.Face_s(f), loc)
        if tri is None:
            continue
        v = np.array([tri.Node(i).Coord() for i in range(1, tri.NbNodes() + 1)])
        t = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)], dtype=np.int64) - 1
        m = _matrix(loc)
        vertices.append(v @ m[:, :3].T + m[:, 3])
        faces.append((t[:, ::-1] if f.Orientation() == TopAbs_REVERSED else t) + start)
        start += len(v)
    v, f = np.vstack(vertices), np.vstack(faces)
    if len(f) == 0:
        return v, f
    # Neighbouring faces share the nodes of their common edge to rounding; sloppy files need more.
    for tol in (1e-7, 1e-5, 1e-3):
        welded = weld(v, f, tol)
        if is_closed(welded[1]):
            return welded
    return fill_small_holes(*welded)[:2]    # the mesher can miss the pointed end of a fillet


def _mesh_options(size_mm: float) -> IMeshTools_Parameters:
    """Fine enough for the outline (63 facets around a tube), without meshing screw threads in detail."""
    p = IMeshTools_Parameters()
    p.Deflection = max(1e-4 * size_mm, 0.02)
    p.Angle = 0.1
    p.MinSize = max(2e-4 * size_mm, 0.05)   # the round leading edge of a small fin, but not every bond wire on a circuit board
    p.InParallel = False
    return p


def _diagonal(shapes: list[TopoDS_Shape]) -> float:
    box = Bnd_Box()
    for s in shapes:
        BRepBndLib.Add_s(s, box)
    return 1.0 if box.IsVoid() else float(np.sqrt(box.SquareExtent()))


def _compound(shapes: list[TopoDS_Shape]) -> TopoDS_Compound:
    out, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(out)
    for s in shapes:
        builder.Add(out, s)
    return out


def _explore(shape: TopoDS_Shape, kind, avoid=None) -> list[TopoDS_Shape]:
    e = TopExp_Explorer(shape, kind) if avoid is None else TopExp_Explorer(shape, kind, avoid)
    out = []
    while e.More():
        out.append(e.Current())
        e.Next()
    return out


def _labels(seq: TDF_LabelSequence) -> list[TDF_Label]:
    return [seq.Value(i + 1) for i in range(seq.Length())]


def _product(label: TDF_Label) -> TDF_Label:
    """The part or assembly that a component refers to, else the label itself."""
    product = TDF_Label()
    return product if XCAFDoc_ShapeTool.GetReferredShape_s(label, product) else label


def _components(assembly: TDF_Label) -> list[TDF_Label]:
    out = TDF_LabelSequence()
    XCAFDoc_ShapeTool.GetComponents_s(assembly, out)
    return _labels(out)


def _occurrences(label: TDF_Label, known: dict[str, int]) -> int:
    """How often parts occur in an assembly, without going through all of them. ``known`` has the numbers found so far."""
    product = _product(label)
    entry = _entry(product)
    if entry not in known:
        known[entry] = sum(_occurrences(c, known) for c in _components(product)) if XCAFDoc_ShapeTool.IsAssembly_s(product) else 1
    return known[entry]


def _entry(label: TDF_Label) -> str:
    out = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, out)
    return out.ToCString()


def _name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    # FindAttribute crashes the interpreter when the attribute is missing, so ask first.
    if not label.IsAttribute(TDataStd_Name.GetID_s()) or not label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return ""
    text = attr.Get().ToExtString().strip()
    return "" if _MEANINGLESS.fullmatch(text) else text


def _matrix(location: TopLoc_Location) -> np.ndarray:
    t = location.Transformation()
    return np.array([[t.Value(i, j) for j in range(1, 5)] for i in range(1, 4)])


def _hex(color: Quantity_Color) -> str:
    return Quantity_Color.ColorToHex_s(color).ToCString()  # sRGB, "#RRGGBB"
