"""Body radius of a CAD skin, sampled for the structured panel grid.

A CAD tessellation is useless as a panel mesh (a cylinder comes as slivers running its full
length), so the grid only takes the shape from it: the distance from the axis to the skin at
every grid point. This needs cross sections that are star-shaped about the axis, which holds for
anything that would be called a fuselage.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import grey_opening

from ...geometry.model import FinGeometry, TriMesh, VehicleGeometry

_ROUND = 0.01       # rings this close to the axisymmetric contour, relative to the body radius, are taken as round


def fin_azimuths(f: FinGeometry) -> np.ndarray:
    return f.rotation + 2.0 * np.pi * np.arange(f.count) / f.count


def skin_radii(g: VehicleGeometry, z: np.ndarray, r: np.ndarray, azimuth: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Radius (len(z), len(azimuth)) of the body alone, and warnings.

    ``z`` descends from the nose tip to the base and ``r`` is the axisymmetric contour there. Fins
    are cut away, because they are modelled as lifting surfaces, and so is anything narrower than
    two grid cells (launch lugs, rail buttons), which the grid cannot carry.
    """
    # At a step or at the base a section exactly on the edge is ambiguous; move off it.
    nudge = 1e-4 * g.length
    before, after = np.r_[np.inf, z[:-1]], np.r_[z[1:], z[-1]]
    radii = section_radii(g.mesh, z + nudge * (np.isclose(z, after) * 1.0 - np.isclose(z, before)), azimuth)
    radii = np.where(np.isnan(radii), r[:, None], radii)
    _remove_fins(g, radii, z, r, azimuth)

    smooth = grey_opening(radii, size=(1, 3), mode="wrap")
    removed = radii - smooth
    warnings = []
    if removed.max() > 0.5 * g.ref_diameter:
        height, station = removed.max(), z[removed.max(1).argmax()]
        warnings.append(
            f"the CAD skin has a thin part {height * 1e3:.0f} mm high near station {station:.3f} m that is not a known fin; "
            "the panel method ignores it"
        )
    radii = np.where(removed > 0.05 * radii, smooth, radii)

    round_ = np.abs(radii - r[:, None]).max(1) < _ROUND * 0.5 * g.ref_diameter
    radii[round_] = r[round_, None]                             # no facets of the tessellation in the pressures
    return radii, warnings


def section_radii(mesh: TriMesh, z: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """Distance from the axis to the outermost point of the mesh, NaN where a ray meets nothing."""
    tri = np.asarray(mesh.vertices, float)[mesh.faces]
    low, high = tri[..., 2].min(1), tri[..., 2].max(1)
    dx, dy = np.cos(azimuth), np.sin(azimuth)
    out = np.full((len(z), len(azimuth)), np.nan)
    for i, zi in enumerate(z):
        p, q = _cut(tri[(low < zi) & (high > zi)], zi)
        ex, ey = (q - p).T[..., None]
        px, py = p.T[..., None]
        with np.errstate(divide="ignore", invalid="ignore"):
            along = (px * ey - py * ex) / (dx * ey - dy * ex)   # distance along the ray
            s = (px * dy - py * dx) / (dx * ey - dy * ex)       # position on the segment
        hit = np.where((s >= -1e-9) & (s <= 1 + 1e-9) & (along > 0), along, -np.inf).max(0, initial=-np.inf)
        out[i] = np.where(np.isfinite(hit), hit, np.nan)
    return out


def _cut(tri: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    """End points (M, 2) of the segments in which triangles (M, 3, 3) cross a plane of constant z."""
    above = tri[..., 2] > z
    alone = np.where(above.sum(1) == 1, above.argmax(1), above.argmin(1))   # the vertex on its own side
    m = np.arange(len(tri))
    a, ends = tri[m, alone], []
    for k in (1, 2):
        b = tri[m, (alone + k) % 3]
        t = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
        ends.append(a[:, :2] + t[:, None] * (b - a)[:, :2])
    return ends[0], ends[1]


def _remove_fins(g: VehicleGeometry, radii: np.ndarray, z: np.ndarray, r: np.ndarray, azimuth: np.ndarray) -> None:
    """Bridge the footprint of every fin, fillets included, from the skin on either side."""
    covered = np.zeros(radii.shape, bool)
    for f in g.fins:
        behind = f.z_root_le - z
        chord = (behind > -0.05 * f.root_chord) & (behind < 1.05 * f.root_chord)
        half_width = 1.5 * f.thickness + np.abs(behind - 0.5 * f.root_chord) * np.tan(abs(f.cant))
        for a in fin_azimuths(f):
            near = (np.abs(r[:, None] * np.sin(azimuth - a)) < half_width[:, None]) & (np.cos(azimuth - a) > 0)
            covered |= near & chord[:, None]
    for i in np.flatnonzero(covered.any(1) & ~covered.all(1)):
        free = ~covered[i]
        radii[i, covered[i]] = np.interp(azimuth[covered[i]], azimuth[free], radii[i, free], period=2 * np.pi)
