"""Rockets shared by the aerodynamics tests, built the way the source reports describe them.

Reports marked "second-hand" in these tests could not be opened; their numbers were taken from
the reference files of the HPR Sim project (github.com/nrdptel/fusionspace-eridanus, MIT or
Apache-2.0), which reads them from the original plots and tables.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.interpolate import PchipInterpolator

from ember_sim.core.params import EpisodeParams
from ember_sim.core.types import AirState
from ember_sim.geometry.model import BodySegment, FinGeometry, VehicleGeometry

INCH = 0.0254


def nose_radius(shape: str, s: np.ndarray, fineness: float, parameter: float = 0.0) -> np.ndarray:
    """Radius over base radius at ``s`` of the length from the tip."""
    if shape == "conical":
        return s
    if shape == "power":
        return s**parameter
    if shape == "parabolic":
        return (2.0 * s - parameter * s * s) / (2.0 - parameter)
    if shape == "elliptical":
        return np.sqrt(1.0 - (1.0 - s) ** 2)
    if shape == "haack":
        t = np.arccos(1.0 - 2.0 * s)
        return np.sqrt(np.maximum(t - np.sin(2.0 * t) / 2.0 + parameter * np.sin(t) ** 3, 0.0) / np.pi)
    if shape == "ogive":  # tangent
        length = 2.0 * fineness
        rho = (1.0 + length**2) / 2.0
        return np.sqrt(rho**2 - length**2 * (1.0 - s) ** 2) - rho + 1.0
    raise ValueError(shape)


def fin_set(count: int, root: float, tip: float, span: float, sweep: float, radius: float, *, ahead: float = 0.0,
            thickness: float = 0.003, roughness: float = 20e-6, outline=None, **options) -> FinGeometry:
    """Fins whose root trailing edge sits ``ahead`` metres ahead of the aft end."""
    if outline is None:
        outline = [[0.0, 0.0], [root, 0.0], [sweep + tip, span], [sweep, span]]
    section = options.pop("section", "square")
    return FinGeometry("fins", count, root + ahead, root, tip, span, sweep, np.array(outline, float), thickness, section, radius,
                       roughness=roughness, **options)


def rocket(nose: float, diameter: float, tube: float, fins=(), *, shape: str = "ogive", parameter: float = 0.0, boattail=None,
           items=(), roughness: float = 20e-6) -> VehicleGeometry:
    """Nose, tube and an optional conical ``boattail`` (length, aft diameter)."""
    radius = 0.5 * diameter
    tail = boattail[0] if boattail else 0.0
    length = tail + tube + nose
    s = np.linspace(1.0, 0.0, 81)
    segments = [
        BodySegment("tube", "tube", np.array([tail, tail + tube]), np.array([radius, radius]), roughness),
        BodySegment("nose", "nose", length - s * nose, radius * nose_radius(shape, s, nose / diameter, parameter), roughness),
    ]
    if boattail:
        segments.insert(0, BodySegment("boattail", "transition", np.array([0.0, tail]), np.array([0.5 * boattail[1], radius]), roughness))
    return VehicleGeometry(segments, list(fins), list(items), diameter, length, float(segments[0].r[0]))


def model_rocket(**options) -> VehicleGeometry:
    """25 mm model rocket with three swept fins, 0.4 m long."""
    return rocket(0.1, 0.025, 0.3, [fin_set(options.pop("count", 3), 0.05, 0.03, 0.03, 0.025, 0.0125, **options)])


def basic_finner(diameter: float = 0.03, roughness: float = 2e-6) -> VehicleGeometry:
    """Army-Navy Basic Finner: 10 deg half-angle cone, 10 diameters long, four square fins of one
    diameter flush with the base. The real fins are 8 percent thick single wedges, a section this
    package does not have."""
    d = diameter
    nose = 0.5 * d / np.tan(np.radians(10.0))
    return rocket(nose, d, 10.0 * d - nose, [fin_set(4, d, d, d, 0.0, 0.5 * d, thickness=0.08 * d, roughness=roughness)],
                  shape="conical", roughness=roughness)


def arcas_robin(*, long: bool = False, fins: bool = True, cant: float = 0.0) -> VehicleGeometry:
    """NASA's half-scale Arcas Robin tunnel models (TN D-4013, TN D-4014; second-hand).

    The real boattail narrows at 15 deg to a diameter of 1.308 in and flares to 1.47 in over its last
    0.053 in. No flow follows such a lip: it is drawn as the edge of a straight cone of 12 deg."""
    x = np.array([0.0, 2.375, 3.375, 4.375, 5.375, 6.375, 7.375, 8.375, 9.375])
    r = np.array([0.0, 0.414, 0.554, 0.688, 0.804, 0.908, 0.988, 1.062, 1.125])
    fine = np.linspace(9.375, 0.0, 60)
    length = (51.69 if long else 39.14) + 1.81
    smooth = 2e-6
    segments = [
        BodySegment("boattail", "transition", INCH * np.array([0.0, 1.81]), INCH * np.array([0.735, 1.125]), smooth),
        BodySegment("tube", "tube", INCH * np.array([1.81, length - 9.375]), INCH * np.array([1.125, 1.125]), smooth),
        BodySegment("nose", "nose", INCH * (length - fine), INCH * PchipInterpolator(x, r)(fine), smooth),
    ]
    sets = [fin_set(4, 3.38 * INCH, 2.165 * INCH, 2.103 * INCH, 1.215 * INCH, 1.125 * INCH, ahead=0.27 * INCH, thickness=0.13 * INCH,
                    section="double_wedge", roughness=smooth, cant=cant)] if fins else []
    return VehicleGeometry(segments, sets, [], 2.25 * INCH, length * INCH, 0.735 * INCH)


ARCAS_REYNOLDS = 9.8e6 * 2.25 * INCH  # on the diameter


def air(rows: int = 1, *, density: float = 1.2, sound_speed: float = 340.0, viscosity: float = 1.8e-5, dtype=torch.float64) -> AirState:
    one = torch.ones(rows, 1, dtype=dtype)
    zero = torch.zeros(rows, 3, dtype=dtype)
    return AirState(density * one, 101325.0 * one, 288.0 * one, sound_speed * one, viscosity * one, zero, zero)


def loads(model, velocity, omega=(0.0, 0.0, 0.0), cg=(0.0, 0.0, 0.0), *, params=None, state=None, exhaust_area: float = 0.0, **controls):
    """``model.loads`` for plain lists; ``velocity`` is (3,) or (B, 3)."""
    v = torch.as_tensor(velocity, dtype=torch.float64).reshape(-1, 3)
    rows = len(v)
    wide = lambda x: torch.as_tensor(x, dtype=torch.float64).reshape(-1, 3).expand(rows, 3)  # noqa: E731
    ep = EpisodeParams.nominal(rows, dtype=torch.float64)
    controls = {k: torch.as_tensor(c, dtype=torch.float64).reshape(1, -1).expand(rows, -1) for k, c in controls.items()}
    return model.loads(state or air(rows), v, wide(omega), wide(cg), ep.replace(**params) if params else ep,
                       exhaust_area=torch.full((rows, 1), exhaust_area, dtype=torch.float64), **controls)


def test_shapes_match_their_reports():
    g = arcas_robin()
    nose = g.segments[-1]
    fraction = np.trapezoid(nose.r**2, nose.z) / (nose.r[0] ** 2 * nose.length)
    assert fraction == pytest.approx(0.4398, abs=1e-3), "volume of the Arcas nose over its cylinder"
    assert np.trapezoid(nose.r, nose.z) / (nose.r[0] * nose.length) == pytest.approx(0.5968, abs=1e-3)
    g = basic_finner()
    assert g.length == pytest.approx(10.0 * g.ref_diameter)
    assert g.segments[-1].length / g.ref_diameter == pytest.approx(2.836, abs=1e-3)
    ogive = nose_radius("ogive", np.linspace(0.0, 1.0, 200001), 3.0)
    assert np.trapezoid(ogive**2, dx=1.0 / 200000) == pytest.approx(1.0 - 0.466, abs=4e-3), "a tangent ogive's CP is at 0.466 of its length"
