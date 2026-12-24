"""Geometry handed from the builders (parametric or CAD) to aerodynamics, mass and display.

Everything is numpy, SI, in the body frame of one flight configuration: origin at the aft
end of the assembled vehicle on the centreline, +z toward the nose. Both the parametric
builder and the CAD importer produce these same types, so nothing downstream needs to know
where a rocket came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..spec.vehicle import FinControl, RecoveryTrigger


@dataclass
class MassItem:
    name: str
    mass: float                 # kg
    cg: np.ndarray              # (3,) m
    inertia: np.ndarray         # (3, 3) kg m^2 about its own CG, body axes
    kind: str = "component"


def combine_mass(items: list[MassItem], name: str = "total") -> MassItem:
    """Rigid sum of mass items by the parallel-axis theorem."""
    m = float(sum(i.mass for i in items))
    if m <= 0:
        return MassItem(name, 0.0, np.zeros(3), np.zeros((3, 3)))
    cg = sum(i.mass * np.asarray(i.cg, float) for i in items) / m
    inertia = np.zeros((3, 3))
    for i in items:
        d = np.asarray(i.cg, float) - cg
        inertia += i.inertia + i.mass * (d @ d * np.eye(3) - np.outer(d, d))
    return MassItem(name, m, cg, inertia)


@dataclass
class BodySegment:
    """One axisymmetric external piece, sampled tail to nose."""

    name: str
    kind: str                   # "nose" | "tube" | "transition"
    z: np.ndarray               # (N,) ascending stations, m
    r: np.ndarray               # (N,) outer radius, m
    roughness: float            # equivalent sand grain, m
    shape: str = "conical"
    shape_param: float = 1.0
    tip_radius: float = 0.0

    @property
    def length(self) -> float:
        return float(self.z[-1] - self.z[0])


@dataclass
class FinGeometry:
    """One set of identical fins. ``outline`` is (aft of root leading edge, outward), from there up the leading and down the
    trailing edge. One that runs the other way around is turned."""

    name: str
    count: int
    z_root_le: float            # station of the root leading edge, m
    root_chord: float
    tip_chord: float
    span: float                 # exposed semi-span
    sweep: float                # tip leading edge aft of root leading edge
    outline: np.ndarray         # (M, 2) closed polygon, m
    thickness: float
    section: str
    body_radius: float          # at the fin root
    cant: float = 0.0           # rad, positive spins about +z
    rotation: float = 0.0       # rad from body +x
    roughness: float = 60e-6
    control: FinControl | None = None

    def __post_init__(self) -> None:
        x, y = self.outline.T
        if x @ np.roll(y, -1) > y @ np.roll(x, -1):
            self.outline = np.roll(self.outline[::-1], 1, axis=0)


@dataclass
class DragItem:
    """Small external part known only by its drag."""

    name: str
    kind: str                   # "launch_lug" | "rail_button" | "protuberance"
    z: float
    frontal_area: float         # m^2, total
    cd: float | None            # on frontal_area; None lets the drag model estimate it
    length: float = 0.0
    lateral: tuple[float, float] = (0.0, 0.0)  # m, where the drag acts
    inner_diameter: float = 0.0
    outer_diameter: float = 0.0


@dataclass
class RecoveryItem:
    name: str
    kind: str                   # "parachute" | "streamer"
    cd_area: float              # m^2 fully open
    diameter: float             # nominal, m
    fill_constant: float
    z_attach: float             # m
    mass: float
    trigger: RecoveryTrigger


@dataclass
class TriMesh:
    """Indexed triangles, metres, outward normals. ``groups`` maps names to face ranges."""

    vertices: np.ndarray        # (N, 3) float
    faces: np.ndarray           # (M, 3) int
    groups: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass
class VehicleGeometry:
    """External shape of one flight configuration."""

    segments: list[BodySegment]         # tail to nose
    fins: list[FinGeometry]
    drag_items: list[DragItem]
    ref_diameter: float                 # largest body diameter
    length: float                       # base to nose tip
    base_radius: float
    mesh: TriMesh | None = None         # exact skin when it came from CAD

    @property
    def ref_area(self) -> float:
        return float(np.pi * self.ref_diameter**2 / 4)

    def radius(self, z: np.ndarray) -> np.ndarray:
        """Outer body radius at stations ``z`` (0 outside the vehicle)."""
        # Neighbours can overlap by rounding, and interpolating across that would make cones out of a step.
        zs = np.maximum.accumulate(np.concatenate([s.z for s in self.segments]))
        rs = np.concatenate([s.r for s in self.segments])
        z = np.asarray(z, float)
        out = np.interp(z, zs, rs)
        return np.where((z < -1e-9) | (z > self.length + 1e-9), 0.0, out)
