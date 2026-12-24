"""Simple vehicles for the SU2 tests, given nose to tail as outlines."""

from __future__ import annotations

import numpy as np

from ember_sim.geometry.model import BodySegment, FinGeometry, VehicleGeometry


def body(*outlines, names=None, roughness: float = 0.0, fins=()) -> VehicleGeometry:
    """Vehicle from (x, r) polylines, x aft of the nose tip in metres."""
    length = float(outlines[-1][0][-1])
    segments = []
    for i, (x, r) in enumerate(outlines):
        x, r = np.asarray(x, float), np.asarray(r, float)
        segments.append(BodySegment(names[i] if names else f"part {i}", "nose" if i == 0 else "tube", (length - x)[::-1], r[::-1], roughness))
    widest = max(float(s.r.max()) for s in segments)
    return VehicleGeometry(segments[::-1], list(fins), [], 2.0 * widest, length, float(segments[-1].r[0]))


def cone_cylinder(half_angle_deg: float, radius: float = 0.05, tube: float = 0.2, **kw) -> VehicleGeometry:
    nose = radius / np.tan(np.radians(half_angle_deg))
    return body(([0.0, nose], [0.0, radius]), ([nose, nose + tube], [radius, radius]), names=["nose", "tube"], **kw)


def ogive_cylinder(nose: float = 0.3, tube: float = 0.9, radius: float = 0.05, **kw) -> VehicleGeometry:
    """Tangent ogive on a tube."""
    rho = (radius**2 + nose**2) / (2.0 * radius)
    x = nose * np.linspace(0.0, 1.0, 121)
    r = np.sqrt(rho**2 - (nose - x) ** 2) + radius - rho
    return body((x, np.maximum(r, 0.0)), ([nose, nose + tube], [radius, radius]), names=["nose", "tube"], **kw)


def spheroid(length: float, diameter: float) -> VehicleGeometry:
    """Closed ellipsoid of revolution."""
    t = np.linspace(0.0, np.pi, 181)
    return body((0.5 * length * (1.0 - np.cos(t)), 0.5 * diameter * np.sin(t)))


def fin_set(count: int = 4, *, root: float = 0.1, tip: float = 0.05, span: float = 0.06, sweep: float = 0.04, thickness: float = 0.004,
            section: str = "square", radius: float = 0.05, z_le: float | None = None, cant: float = 0.0, rotation: float = 0.0) -> FinGeometry:
    outline = np.array([[0.0, 0.0], [sweep, span], [sweep + tip, span], [root, 0.0]])
    return FinGeometry("fins", count, root + 0.01 if z_le is None else z_le, root, tip, span, sweep, outline, thickness, section, radius, cant, rotation)


def barrowman(g: VehicleGeometry, mach: float) -> tuple[float, float]:
    """Normal-force slope per radian and centre of pressure (m from the aft end) of a nose, tube and fins.

    J. S. Barrowman, *The Practical Calculation of the Aerodynamic Characteristics of Slender Finned
    Vehicles*, 1967: 2 per rad on the nose at its volume centroid, and the fins with sweep and
    interference factors.
    """
    beta = np.sqrt(1.0 - mach**2)
    nose = g.segments[-1]
    slope = 2.0
    volume = np.trapezoid(np.pi * nose.r**2, nose.z)
    moment = slope * (volume / (np.pi * nose.r[0] ** 2) + nose.z[0])        # 2 / S times the integral of z dA
    for f in g.fins:
        middle = np.hypot(f.span, f.sweep + 0.5 * f.tip_chord - 0.5 * f.root_chord)
        fins = 4.0 * f.count * (f.span / g.ref_diameter) ** 2 / (1.0 + np.sqrt(1.0 + (2.0 * beta * middle / (f.root_chord + f.tip_chord)) ** 2))
        fins *= 1.0 + f.body_radius / (f.span + f.body_radius)
        a, b = f.root_chord, f.tip_chord
        station = f.sweep * (a + 2.0 * b) / (3.0 * (a + b)) + (a + b - a * b / (a + b)) / 6.0
        slope, moment = slope + fins, moment + fins * (f.z_root_le - station)
    return float(slope), float(moment / slope)
