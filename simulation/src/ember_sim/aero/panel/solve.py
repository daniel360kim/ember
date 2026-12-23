"""One flow condition, with a picture of the flow around the vehicle on request."""

from __future__ import annotations

import numpy as np

from ...geometry.model import FinGeometry, VehicleGeometry
from ..solution import FieldSlice, FlowSolution
from .mesh import AXIS, chord_lines
from .skin import fin_azimuths
from .system import PanelSystem


def panel_solve(
    g: VehicleGeometry, mach: float, alpha: float, phi: float = 0.0, resolution: int = 2500, with_slice: bool = False,
) -> FlowSolution:
    """Attached subsonic flow around ``g`` (angles in rad) with about ``resolution`` panels.

    ``with_slice`` adds the velocity and pressure around the vehicle in the plane of the
    crossflow, which takes a few times longer than the solution itself. For several angles use
    :class:`PanelSystem` or :func:`panel_database`, which share the work between them.
    """
    system = PanelSystem(g, mach, resolution)
    solution = system.solve(alpha, phi)
    if with_slice:
        solution.slices.append(crossflow_slice(system, alpha, phi))
    return solution


def crossflow_slice(system: PanelSystem, alpha: float, phi: float = 0.0, points: int = 3000) -> FieldSlice:
    """Flow in the plane of the body axis and the crossflow, on a square grid of about ``points`` points.

    Fields are "velocity", over the free-stream speed, and "cp". They are NaN inside the body and
    the fins and in the dead air behind the base.
    """
    g = system.geometry
    reach = max([g.ref_diameter / 2] + [f.body_radius + f.span for f in g.fins]) + g.ref_diameter
    low, high = -4.0 * g.ref_diameter, g.length + 2.0 * g.ref_diameter
    step = np.sqrt((high - low) * 2.0 * reach / points)
    z = low + step * np.arange(int((high - low) / step) + 1)
    half = int(reach / step)
    z, s = np.meshgrid(z, step * np.arange(-half, half + 1))
    side = np.array([np.cos(phi), np.sin(phi), 0.0])

    skin = np.where(s >= 0, _skin_radius(system, phi, z), _skin_radius(system, phi + np.pi, z))
    solid = np.abs(s) < skin
    for f in g.fins:
        solid |= _inside_fin(f, phi, z, s)
    # Closer to the skin than half a panel the single panels show; look from half a panel away.
    clear = skin * (1.0 + np.pi / system.grid.shape[1]) if system.grid else skin
    r = np.where(s >= 0, 1.0, -1.0) * np.maximum(np.abs(s), clear)
    velocity = np.full((*z.shape, 3), np.nan)
    velocity[~solid] = system.velocity((r[..., None] * side + z[..., None] * AXIS)[~solid], alpha, phi)
    return FieldSlice(
        "crossflow plane", origin=s[0, 0] * side + z[0, 0] * AXIS, du=step * AXIS, dv=step * side,
        fields={"velocity": velocity, "cp": system.pressure(velocity, alpha, phi)},
    )


def _skin_radius(system: PanelSystem, azimuth: float, z: np.ndarray) -> np.ndarray:
    """Radius of the body and of its wake along the nearest grid line, zero ahead of the nose."""
    if system.grid is None:
        return np.zeros_like(z)
    line = int(np.argmax(np.cos(system.grid.azimuth - azimuth)))
    return np.where(z <= system.geometry.length, system.grid.line_radius(line, z), 0.0)


def _inside_fin(f: FinGeometry, phi: float, z: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Points of the plane covered by fins that lie in it, within their own thickness."""
    inside = np.zeros(z.shape, bool)
    for a in fin_azimuths(f):
        if (f.body_radius + f.span) * abs(np.sin(a - phi)) < f.thickness:
            y = np.sign(np.cos(a - phi)) * s - f.body_radius
            le, te = (e.reshape(z.shape) for e in chord_lines(f, y.ravel()))
            behind = f.z_root_le - z
            inside |= (y >= 0) & (y <= f.span) & (behind >= le) & (behind <= te)
    return inside
