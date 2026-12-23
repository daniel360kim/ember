"""Rockets of known dimensions drawn with CadQuery, in millimetres, nose up along +z.

Nothing here uses the simulator: shapes are typed from their textbook equations and the mass
properties in the tests come from separate integrals.
"""

from __future__ import annotations

import math

import cadquery as cq
import numpy as np

XZ = ((0, 0, 0), (0, 1, 0))     # CadQuery revolves about the local y axis of the XZ plane, which is z


def _revolve(profile: cq.Workplane) -> cq.Workplane:
    return profile.close().revolve(360, *XZ)


def ogive(length: float, radius: float, wall: float) -> cq.Workplane:
    """Tangent ogive from exact arcs; the wall is concentric, so it is constant along the normal."""
    rho = (radius**2 + length**2) / (2 * radius)

    def solid(arc: float) -> cq.Workplane:
        r = lambda z: math.sqrt(arc**2 - z**2) + radius - rho  # noqa: E731
        top = math.sqrt(arc**2 - (rho - radius) ** 2)
        return _revolve(cq.Workplane("XZ").lineTo(r(0), 0).threePointArc((r(top / 2), top / 2), (0, top)))

    return solid(rho).cut(solid(rho - wall))


def cone(length: float, radius: float, wall: float) -> cq.Workplane:
    side = wall / math.cos(math.atan2(radius, length))      # wall measured along the base
    solid = lambda l, r: _revolve(cq.Workplane("XZ").lineTo(r, 0).lineTo(0, l))  # noqa: E731, E741
    return solid(length, radius).cut(solid(length * (radius - side) / radius, radius - side))


def ellipsoid(length: float, radius: float) -> cq.Workplane:
    arc = cq.Edge.makeEllipse(length, radius, cq.Vector(), cq.Vector(0, -1, 0), cq.Vector(0, 0, 1), 0, 90, 1)
    base, axis = cq.Edge.makeLine(cq.Vector(), cq.Vector(radius, 0, 0)), cq.Edge.makeLine(cq.Vector(), cq.Vector(0, 0, length))
    face = cq.Face.makeFromWires(cq.Wire.assembleEdges([base, arc, axis]))
    return cq.Workplane(obj=cq.Solid.revolve(face, 360, cq.Vector(), cq.Vector(0, 0, 1)))


def haack(length: float, radius: float, c: float = 0.0) -> cq.Workplane:
    """Haack series, y = R sqrt((t - sin(2t)/2 + C sin^3 t) / pi) with cos t = 1 - 2x/L, as a spline."""
    t = np.linspace(0, np.pi, 81)
    y = radius * np.sqrt((t - np.sin(2 * t) / 2 + c * np.sin(t) ** 3) / np.pi)
    points = list(zip(y.tolist(), (length - length * (1 - np.cos(t)) / 2).tolist()))[::-1]
    return _revolve(cq.Workplane("XZ").lineTo(radius, 0).spline(points[1:], includeCurrent=True))


def tube(diameter: float, wall: float, length: float, z: float = 0.0) -> cq.Workplane:
    return cq.Workplane("XY", origin=(0, 0, z)).circle(diameter / 2).circle(diameter / 2 - wall).extrude(length)


def disc(diameter: float, hole: float, thickness: float, z: float) -> cq.Workplane:
    w = cq.Workplane("XY", origin=(0, 0, z)).circle(diameter / 2)
    return (w.circle(hole / 2) if hole else w).extrude(thickness)


def frustum(d_aft: float, d_fore: float, length: float, wall: float, z: float = 0.0) -> cq.Workplane:
    """Conical transition with the wall measured across the axis."""
    def solid(cut: float) -> cq.Workplane:
        return cq.Workplane("XY", origin=(0, 0, z)).circle(d_aft / 2 - cut).workplane(offset=length).circle(d_fore / 2 - cut).loft(ruled=True)
    return solid(0.0).cut(solid(wall))


def fin(root: float, tip: float, span: float, sweep: float, thickness: float, body_radius: float, z_aft: float, embed: float = 0.05) -> cq.Workplane:
    """Flat trapezoidal fin at roll angle 0.

    ``embed`` buries the root a little, because a flat root on a round body leaves a gap at its edges.
    """
    r, z = body_radius, z_aft
    outline = [(r - embed, z + root), (r, z + root), (r + span, z + root - sweep), (r + span, z + root - sweep - tip), (r, z), (r - embed, z)]
    return cq.Workplane("XZ").polyline(outline).close().extrude(thickness / 2, both=True)


def around(count: int, first_deg: float = 0.0) -> list[cq.Location]:
    return [cq.Location(cq.Vector(), cq.Vector(0, 0, 1), first_deg + 360.0 * k / count) for k in range(count)]


POSE = cq.Location(cq.Vector(123.0, -456.0, 789.0), cq.Vector(0.3, -0.7, 0.2), 77.0)    # an orientation no one would choose


def assembly(parts: dict[str, cq.Workplane | tuple[cq.Workplane, list[cq.Location]]], pose: cq.Location = POSE) -> cq.Assembly:
    """Named parts, some of them repeated, placed in the file by ``pose``."""
    out = cq.Assembly(name="rocket")
    inner = cq.Assembly(name="airframe")
    for name, part in parts.items():
        shape, places = part if isinstance(part, tuple) else (part, [cq.Location()])
        for k, place in enumerate(places):
            inner.add(shape, name=name if k == 0 else f"{name} copy {k + 1}", loc=place)
    out.add(inner, name="airframe", loc=pose)
    return out


def pose_matrix(pose: cq.Location) -> np.ndarray:
    """(4, 4) design coordinates to file coordinates, mm."""
    t = pose.wrapped.Transformation()
    return np.array([[t.Value(i, j) for j in range(1, 5)] for i in range(1, 4)] + [[0, 0, 0, 1]])
