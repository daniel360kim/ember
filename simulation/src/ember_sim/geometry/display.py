"""Meshes of the single components, for the 3D viewer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np

from ..spec.vehicle import BodyComponent, GrainMotor, MotorMount, MotorRef, Stage, ThrustCurve
from .build import BuiltGeometry, component_names
from .fins import planform
from .massprops import inner_profile
from .mesh import Profile, Solid, fin_solids, hollow
from .model import TriMesh
from .parts import bore, cylinders, rail_side
from .shapes import component_profile, resample


def component_meshes(stages: Sequence[Stage], built: BuiltGeometry, *, n_theta: int = 48) -> dict[str, TriMesh]:
    """One closed surface per component, keyed like ``built.stations``.

    Hollow parts have their walls, and fins end on the body. Mass parts and packed recovery
    devices are drawn as their envelopes, or as small cylinders when they have none. Motors are
    their cases; one that cannot be found is left out. Parts of a CAD model keep the triangles of
    the file. ``stages`` are those ``built`` was made from.
    """
    g = built.geometry
    dot, step = 0.15 * g.ref_diameter, 2.0 * math.pi * g.ref_diameter / n_theta
    fins = {f.name: f for f in g.fins}
    meshes = dict(built.cad_parts)
    for stage, names, aft in zip(stages, component_names(stages), built.stage_offsets):
        for c in stage.body:
            meshes[names[c.name]] = _joined(_body_component(c, built.stations[names[c.name]][0], n_theta))
        for part in stage.parts:
            name = names[part.name]
            if part.type == "fin_set":
                solids = fin_solids(fins[name], planform(fins[name], g.radius), step)
            else:
                z, fore = built.stations[name]
                pieces = cylinders(part, z, float(g.radius(0.5 * (z + fore))), rail_side(stage))
                solids = [_cylinder(p.z, p.length or dot, p.diameter or dot, p.bore, p.xy, n_theta) for p in pieces]
            meshes[name] = _joined(solids)
        for mount in stage.motors:
            try:
                meshes[names[mount.name]] = _joined(_motors(mount, aft, built.base_dir, n_theta))
            except (LookupError, OSError, ValueError):
                pass  # building the motor bank reports it; the rest of the rocket can still be shown
    return meshes


def _joined(solids: list[Solid]) -> TriMesh:
    first = np.cumsum([0] + [len(s.vertices) for s in solids])
    return TriMesh(np.concatenate([s.vertices for s in solids]), np.concatenate([s.faces + k for s, k in zip(solids, first)]))


def _body_component(c: BodyComponent, z_aft: float, n_theta: int) -> list[Solid]:
    x, r = component_profile(c)
    z, r = (z_aft + c.length - x)[::-1], r[::-1]
    inner = _cavity(z, r, c.wall_thickness, n_theta) if c.wall_thickness is not None else (z[[0, -1]], np.zeros(2))
    solids = [hollow(_coarser((z, r), n_theta), inner, n_theta)]
    if c.type == "nose_cone" and c.shoulder_length * c.shoulder_diameter > 0.0:
        hole = bore(c.shoulder_diameter, c.shoulder_wall_thickness or c.wall_thickness)
        solids.append(_cylinder(z_aft - c.shoulder_length, c.shoulder_length, c.shoulder_diameter, hole, (0.0, 0.0), n_theta))
    return solids


def _cavity(z: np.ndarray, r: np.ndarray, wall: float, n: int) -> Profile:
    """Inside of a wall with about ``n`` points. Where the wall closes an end, the line goes on along the axis."""
    zi, ri = inner_profile(z, r, wall)
    inside = np.flatnonzero(ri > 0.0)
    if len(inside) == 0:
        return z[[0, -1]], np.zeros(2)
    a, b = max(inside[0] - 1, 0), inside[-1] + 2  # from tip to tip of the cavity
    zs, rs = _coarser((zi[a:b], ri[a:b]), n)
    return np.concatenate([zi[:a][:1], zs, zi[b:][-1:]]), np.concatenate([ri[:a][:1], rs, ri[b:][-1:]])


def _coarser(profile: Profile, n: int) -> Profile:
    return resample(*profile, n) if len(profile[0]) > n else profile


def _cylinder(z_aft: float, length: float, diameter: float, hole: float, xy: tuple[float, float], n_theta: int) -> Solid:
    ends = np.array([z_aft, z_aft + length])
    solid = hollow((ends, np.full(2, 0.5 * diameter)), (ends, np.full(2, 0.5 * hole)), n_theta)
    return solid._replace(vertices=solid.vertices + [*xy, 0.0])


def _motors(mount: MotorMount, stage_aft: float, base_dir: Path | None, n_theta: int) -> list[Solid]:
    """Motor cases. Cant tilts them about the nozzle so that they lean to the centreline, as in ``MotorBank``."""
    diameter, length = _motor_size(mount.motor, base_dir)
    lean = math.radians(mount.cant_deg)
    solids = []
    for x, y in mount.positions:
        case = _cylinder(0.0, length, diameter, 0.0, (0.0, 0.0), n_theta)
        offset = math.hypot(x, y)
        if offset > 0.0:
            out, side, up = np.array([x, y, 0.0]) / offset, np.array([-y, x, 0.0]) / offset, np.array([0.0, 0.0, 1.0])
            axis = math.cos(lean) * up - math.sin(lean) * out
            case = case._replace(vertices=case.vertices @ np.stack([np.cross(side, axis), side, axis]))
        solids.append(case._replace(vertices=case.vertices + [x, y, stage_aft + mount.station]))
    return solids


def _motor_size(ref: MotorRef, base_dir: Path | None) -> tuple[float, float]:
    """Case diameter and length, m."""
    if isinstance(ref, ThrustCurve):
        return ref.diameter, ref.length
    if isinstance(ref, GrainMotor):
        return ref.case_diameter, ref.case_length
    from ..propulsion import resolve_motor  # loads torch, which nothing else here needs

    motor = resolve_motor(ref, base_dir)
    return motor.diameter, motor.length
