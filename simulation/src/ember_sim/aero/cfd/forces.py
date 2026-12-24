"""From pressures on the wall to coefficients, and the forces a solver of this kind cannot see.

Everything here is in solver axes: the body axes turned about z so that the crossflow blows
toward -x. There the convention of ``aero.database`` reads F = -q S (cn, cy, ca).

What the grid cannot carry comes from the engineering model, and ``ca_parts`` says so:

**Friction.** The Euler equations have none and the lattice Boltzmann grid cannot resolve the
boundary layer of a flight. It is added as that of a flat plate as long as the body, or as wide as
the fin, in the direction of the flow along the surface, with the dynamic pressure at the edge of
the boundary layer that belongs to the computed pressure.

**Edges of fins.** The pressure on a leading or trailing edge that is a cell or two thick belongs
to the grid rather than to the fin. This holds for fins thinner than ``RESOLVED`` cells.

**Base.** Its suction is set by the turbulent layer that leaves the edge of the body, which is
missing unless friction is resolved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from ...core.constants import GAMMA_AIR as GAMMA
from ...geometry.model import FinGeometry, TriMesh, VehicleGeometry
from ..drag import fin_parts, skin_friction
from ..fins import mean_chord

if TYPE_CHECKING:
    from .problem import CfdCase, Problem

NAMES = ("ca", "cn", "cm", "cy", "cl", "cs")
RESOLVED = 4.0                  # cells across a fin from which its edges are believed
HALF = np.array([2.0, 2.0, 2.0, 0.0, 0.0, 0.0])            # what each coefficient of one half gives for a symmetric whole


@dataclass
class Reference:
    """What the coefficients refer to, and the air."""

    area: float                 # m^2
    length: float               # m
    mach: float
    reynolds: float             # per metre
    flow: np.ndarray            # (3,) direction of the undisturbed air


def coefficients(point: np.ndarray, force: np.ndarray, reference: Reference) -> np.ndarray:
    """(6, N) contributions in the order of ``NAMES`` of N forces over dynamic pressure, m^2."""
    moment = np.cross(point, force) / (reference.area * reference.length)
    force = force / reference.area
    return np.stack([-force[:, 2], -force[:, 0], -moment[:, 1], -force[:, 1], moment[:, 2], moment[:, 0]])


class WallLoads:
    """Coefficients of a pressure distribution over pieces of wall.

    Args:
        point, area: (C, 3) their centres, m, and area vectors into the body, m^2.
        symmetric: the pieces cover y > 0 only and stand for both halves.
        parts: named groups of pieces, as masks (C,), whose axial force is wanted on its own.
        known: axial-force coefficients of parts that count instead of those of the pressure; NaN if nobody knows.
    """

    def __init__(self, point: np.ndarray, area: np.ndarray, reference: Reference, *, symmetric: bool, parts: dict[str, np.ndarray], known: dict[str, float]):
        self.point, self.area, self.parts, self.known = point, area, parts, known
        self._rows = coefficients(point, area, reference) * (HALF[:, None] if symmetric else 1.0)

    def __call__(self, cp: np.ndarray) -> np.ndarray:
        """The six coefficients of ``NAMES``. The axial force on a part that nobody knows is left out."""
        out = self._rows @ cp
        out[0] += sum(float(np.nan_to_num(value)) - self.computed(name, cp) for name, value in self.known.items())
        return out

    def computed(self, name: str, cp: np.ndarray) -> float:
        """Axial-force coefficient that the pressure gives on a part."""
        where = self.parts[name]
        return float(self._rows[0, where] @ cp[where])

    def axial(self, cp: np.ndarray) -> dict[str, float]:
        """Axial-force coefficient of every part, and of the "pressure" on the rest."""
        rest = float(self._rows[0] @ cp) - sum(self.computed(name, cp) for name in self.parts)
        return {"pressure": rest} | {name: self.known.get(name, self.computed(name, cp)) for name in self.parts}


# --- pressure on the triangles -------------------------------------------------------------------


def on_faces(mesh: TriMesh, point: np.ndarray, area: np.ndarray, cp: np.ndarray, spacing: float) -> np.ndarray:
    """Pressure coefficient of every triangle from the pieces of wall around it that face the same way."""
    corner = mesh.vertices[mesh.faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
    size = np.linalg.norm(area, axis=1)
    distance, near = cKDTree(point).query(corner.mean(1), k=min(12, len(point)))
    alike = np.maximum(-(area[near] * normal[:, None]).sum(-1) / size[near], 0.0) ** 4 + 1e-6
    weight = size[near] * alike / (distance**2 + (0.3 * spacing) ** 2)
    return (weight * cp[near]).sum(1) / weight.sum(1)


def refined(mesh: TriMesh, longest: float) -> TriMesh:
    """Halves the longest side of triangles until none is longer than ``longest`` (m).

    CAD files describe a tube by slivers running its whole length, which cannot show a pressure
    that changes along it. Neighbours are not kept conforming; the result is for display and for
    integrals over the surface.
    """
    vertices, faces, owner = mesh.vertices, mesh.faces, np.arange(len(mesh.faces))
    while True:
        side = np.linalg.norm(vertices[np.roll(faces, -1, axis=1)] - vertices[faces], axis=2)
        long_ = side.max(1) > longest
        if not long_.any():
            break
        first = side[long_].argmax(1)
        a, b, c = (faces[long_][np.arange(len(first)), (first + k) % 3] for k in range(3))
        middle = len(vertices) + np.arange(len(first))
        vertices = np.concatenate([vertices, 0.5 * (vertices[a] + vertices[b])])
        faces = np.concatenate([faces[~long_], np.stack([a, middle, c], axis=1), np.stack([middle, b, c], axis=1)])
        owner = np.concatenate([owner[~long_], owner[long_], owner[long_]])
    order = np.argsort(owner, kind="stable")
    start = np.searchsorted(owner[order], np.arange(len(mesh.faces) + 1))
    return TriMesh(vertices, faces[order], {name: (int(start[a]), int(start[b])) for name, (a, b) in mesh.groups.items()})


# --- friction and edges --------------------------------------------------------------------------


def _edge_pressure(cp: np.ndarray, mach: float) -> np.ndarray:
    """Dynamic pressure just outside the boundary layer over that of the free stream.

    From the surface pressure at constant entropy, so losses in shocks are neglected.
    """
    if mach < 0.05:
        return np.maximum(1.0 - cp, 0.0)
    ratio = np.maximum(1.0 + 0.5 * GAMMA * mach**2 * cp, 1e-3)
    total = (1.0 + 0.5 * (GAMMA - 1.0) * mach**2) ** (GAMMA / (GAMMA - 1.0))
    local = np.maximum((total / ratio) ** ((GAMMA - 1.0) / GAMMA) - 1.0, 0.0) * 2.0 / (GAMMA - 1.0)
    return ratio * local / mach**2


def _plates(g: VehicleGeometry | None, mesh: TriMesh) -> np.ndarray:
    """Length (m) of the flat plate and roughness (m) that stand for each triangle, (M, 2)."""
    length = float(np.ptp(mesh.vertices[:, 2]))
    out = np.tile([length, 0.0], (len(mesh.faces), 1))
    if g is None:
        return out
    out[:, 1] = max((s.roughness for s in g.segments), default=0.0)
    for name, (start, stop) in mesh.groups.items():
        for s in g.segments:
            if s.name == name:
                out[start:stop, 1] = s.roughness
        for f in g.fins:
            if f.name == name:
                out[start:stop] = mean_chord(f.outline)[0], f.roughness
    return out


def friction(g: VehicleGeometry | None, mesh: TriMesh, cp: np.ndarray, reference: Reference) -> np.ndarray:
    """The six coefficients of skin friction, from the pressure on the triangles of the whole body.

    Surfaces that face away from the flow, such as the base, lie in dead air and get none.
    """
    corner = mesh.vertices[mesh.faces]
    vector = 0.5 * np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    area = np.linalg.norm(vector, axis=1)
    normal = vector / np.maximum(area, 1e-300)[:, None]
    across = normal @ reference.flow
    along = reference.flow - across[:, None] * normal
    plates, which = np.unique(_plates(g, mesh), axis=0, return_inverse=True)
    coefficient = np.array([float(skin_friction(reference.reynolds * length, reference.mach, rough / length)) for length, rough in plates])
    strength = coefficient[which.ravel()] * _edge_pressure(cp, reference.mach) * area * (across < 0.7)
    return coefficients(corner.mean(1), strength[:, None] * along, reference).sum(1)


def on_base(problem: Problem, point: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Which pieces of wall (N, 3) are the base: they look aft at the aft end, and within its radius if that is known."""
    g, aft = problem.geometry, area[:, 2] > 0.9 * np.linalg.norm(area, axis=1)
    if g is None:
        return aft & (point[:, 2] < problem.mesh.vertices[:, 2].min() + 0.05 * problem.length)
    return aft & (point[:, 2] < problem.spacing) & (np.hypot(point[:, 0], point[:, 1]) < g.base_radius + 0.5 * problem.spacing)


def base_drag(g: VehicleGeometry, case: CfdCase) -> float:
    """Axial-force coefficient of the base by the engineering model, with the dynamic pressure of the flow along the axis."""
    from ..build import build_aero
    from ..coefficients import drag_breakdown

    parts = drag_breakdown(build_aero(g), case.mach, altitude=case.altitude).values()
    return float(sum(part["base"][0] for part in parts)) * float(np.cos(case.alpha)) ** 2


def thin_fins(g: VehicleGeometry | None, spacing: float) -> list[FinGeometry]:
    return [] if g is None else [f for f in g.fins if f.thickness < RESOLVED * spacing]


def on_fins(g: VehicleGeometry | None, fins: list[FinGeometry], point: np.ndarray, spacing: float) -> np.ndarray:
    """Which points (N, 3) lie on these fins, clear of the body."""
    out = np.zeros(len(point), bool)
    for f in fins:
        outside = np.hypot(point[:, 0], point[:, 1]) > g.radius(np.clip(point[:, 2], 0.0, g.length)) + 0.5 * spacing
        rear = f.z_root_le - f.outline[:, 0].max()
        out |= outside & (point[:, 2] > rear - spacing) & (point[:, 2] < f.z_root_le + spacing)
    return out


def edge_drag(fins: list[FinGeometry], reference: Reference) -> float:
    """Axial-force coefficient of edges and thickness of ``fins`` by the engineering model, likewise."""
    forward = -float(reference.flow[2])                             # cosine of the incidence
    parts = [p for f in fins for p in fin_parts(f, np.array([reference.mach]), np.array([reference.reynolds])) if p.kind == "pressure"]
    area = sum(float((p.forward if forward > 0.0 else p.reverse).ravel()[0]) for p in parts)
    return area / reference.area * forward * abs(forward)
