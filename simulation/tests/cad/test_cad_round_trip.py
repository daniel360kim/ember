"""Rockets drawn with CadQuery, tilted and shifted, saved as STEP and as STL, and read back.

Every recovered dimension, mass, centre of gravity and inertia is compared with the numbers
the rocket was drawn from. Exact surfaces give them back to rounding. An STL holds chords of
the same surfaces, here 0.07 rad long, so its volumes are up to 0.5 percent small.
"""

from dataclasses import dataclass

import numpy as np
import pytest

cq = pytest.importorskip("cadquery")

import cad_rockets as draw  # noqa: E402
import textbook_solids as book  # noqa: E402
import trimesh  # noqa: E402

from ember_sim.cad import cad_geometry  # noqa: E402
from ember_sim.geometry.model import combine_mass  # noqa: E402
from ember_sim.spec.vehicle import CadModel  # noqa: E402

PLA = 1240.0        # kg/m^3, the default material


@dataclass
class Design:
    """Lengths in mm, angles in degrees."""

    drawn: dict                             # for cad_rockets.assembly
    solids: dict[str, list[book.Solid]]     # the same parts, every copy, by the name of the product
    pieces: list[tuple]                     # tail to nose: kind, shape, shape parameter, length, aft and fore diameter
    fins: tuple = ()                        # count, first roll angle, root, tip, span, sweep, thickness, station of the aft end
    outer_volume: float = 0.0               # of the body without fins, as if solid


def ogive_rocket() -> Design:
    fin = (120, 60, 70, 50, 3, 40, 10)
    return Design(
        {"nose cone": draw.ogive(250, 40, 2).translate((0, 0, 750)), "body tube": draw.tube(80, 1.5, 750), "fin": (draw.fin(*fin), draw.around(4, 20))},
        {"nose cone": [book.ogive(250, 40, 2).moved(z=750)], "body tube": [book.cylinder(80, 77, 750)], "fin": [book.fin(*fin).rolled(20 + 90 * k) for k in range(4)]},
        [("tube", None, None, 750, 80, 80), ("nose", "ogive", 1.0, 250, 80, 0)],
        (4, 20, 120, 60, 70, 50, 3, 10),
        book.cylinder(80, 0, 750).volume + book.ogive(250, 40, 39.999).volume,
    )


def boat_tailed_rocket() -> Design:
    fin = (90, 40, 60, 70, 2.4, 30, 65)
    return Design(
        {
            "nose cone": draw.cone(200, 30, 2).translate((0, 0, 560)), "body tube": draw.tube(60, 1.2, 500, 60),
            "boat tail": draw.frustum(44, 60, 60, 1.2), "fin": (draw.fin(*fin), draw.around(3)),
        },
        {
            "nose cone": [book.cone(200, 30, 2).moved(z=560)], "body tube": [book.cylinder(60, 57.6, 500).moved(z=60)],
            "boat tail": [book.frustum(44, 60, 60, 1.2)], "fin": [book.fin(*fin).rolled(120 * k) for k in range(3)],
        },
        [("transition", "conical", 1.0, 60, 44, 60), ("tube", None, None, 500, 60, 60), ("nose", "conical", 1.0, 200, 60, 0)],
        (3, 0, 90, 40, 60, 70, 2.4, 65),
        book.cylinder(60, 0, 500).volume + np.pi * 30**2 * 200 / 3 + np.pi * 60 / 3 * (22**2 + 22 * 30 + 30**2),
    )


def finless_rocket() -> Design:
    return Design(
        {"nose cone": draw.ellipsoid(100, 25).translate((0, 0, 400)), "body tube": draw.tube(50, 1, 400)},
        {"nose cone": [book.half_ellipsoid(100, 25).moved(z=400)], "body tube": [book.cylinder(50, 48, 400)]},
        [("tube", None, None, 400, 50, 50), ("nose", "elliptical", 1.0, 100, 50, 0)],
        outer_volume=book.cylinder(50, 0, 400).volume + book.half_ellipsoid(100, 25).volume,
    )


def equipped_rocket() -> Design:
    d = ogive_rocket()
    d.drawn |= {
        "motor tube": draw.tube(29, 1, 120), "ring": (draw.disc(77, 29, 5, 0), [cq.Location(cq.Vector(0, 0, z)) for z in (10, 100)]),
        "bulkhead": draw.disc(77, 0, 6, 500), "avionics": cq.Workplane().box(40, 30, 120).translate((8, -5, 600)),
    }
    d.solids |= {
        "motor tube": [book.cylinder(29, 27, 120)], "ring": [book.cylinder(77, 29, 5).moved(z=z) for z in (10, 100)],
        "bulkhead": [book.cylinder(77, 0, 6).moved(z=500)], "avionics": [book.box(40, 30, 120).moved(8, -5, 600)],
    }
    return d


DESIGNS = {"ogive": ogive_rocket, "boat tail": boat_tailed_rocket, "finless": finless_rocket, "equipped": equipped_rocket}
FILES = [("boat tail", "step"), ("finless", "step"), ("equipped", "step"), ("boat tail", "stl")]
SLOW = [pytest.param(p, marks=pytest.mark.slow) for p in (("ogive", "step"), ("ogive", "stl"), ("finless", "stl"), ("equipped", "stl"))]


@dataclass
class Case:
    design: Design
    exact: bool                 # surfaces, not triangles
    result: object              # CadResult
    placed: np.ndarray          # (4, 4) design coordinates to the recovered body frame, both in mm

    @property
    def roll(self) -> float:
        """Turn from the design's x axis to the body's, degrees; the axis alone does not define it."""
        return float(np.degrees(np.arctan2(self.placed[1, 0], self.placed[0, 0])))


@pytest.fixture(scope="module", params=FILES + SLOW, ids=lambda p: f"{p[0]}-{p[1]}")
def case(request, tmp_path_factory) -> Case:
    name, suffix = request.param
    design = DESIGNS[name]()
    path = tmp_path_factory.mktemp("cad") / f"rocket.{suffix}"
    drawing = draw.assembly(design.drawn)
    if suffix == "step":
        drawing.export(str(path))
    else:
        cq.exporters.export(cq.Workplane(obj=drawing.toCompound()), str(path), tolerance=0.02, angularTolerance=0.07)
    result = cad_geometry(CadModel(file=path.name), base_dir=path.parent)
    to_mm = np.diag([1e3, 1e3, 1e3, 1.0])
    return Case(design, suffix == "step", result, to_mm @ result.transform @ draw.pose_matrix(draw.POSE))


def test_body_frame_starts_at_the_tail_and_points_to_the_nose(case):
    np.testing.assert_allclose(case.placed[:3, 2], [0, 0, 1], atol=1e-12 if case.exact else 2e-8)
    np.testing.assert_allclose(case.placed[:3, 3], 0, atol=1e-9 if case.exact else 5e-5)
    assert np.linalg.det(case.placed[:3, :3]) == pytest.approx(1.0)


def test_body_pieces(case):
    pieces, scale = case.result.geometry.segments, 1e-7 if case.exact else 1e-4
    assert [s.kind for s in pieces] == [p[0] for p in case.design.pieces]
    for found, (kind, shape, parameter, length, aft, fore) in zip(pieces, case.design.pieces):
        sizes = [1e3 * found.length, 2e3 * found.r[0], 2e3 * found.r[-1]]
        np.testing.assert_allclose(sizes, [length, aft, fore], atol=scale * 100)
        if kind != "tube":
            assert (found.shape, found.shape_param, found.tip_radius) == (shape, parameter, 0.0)
    g = case.result.geometry
    assert g.length * 1e3 == pytest.approx(sum(p[3] for p in case.design.pieces), abs=scale * 100)
    assert g.ref_diameter * 1e3 == pytest.approx(max(p[4] for p in case.design.pieces), abs=scale * 100)


def test_fins(case):
    if not case.design.fins:
        assert case.result.geometry.fins == []
        return
    [f] = case.result.geometry.fins
    count, first, root, tip, span, sweep, thickness, aft = case.design.fins
    near = 1e-5 if case.exact else 1e-3
    assert (f.count, f.section, f.cant) == (count, "square", 0.0)
    np.testing.assert_allclose(1e3 * np.array([f.root_chord, f.tip_chord, f.span, f.sweep, f.thickness]), [root, tip, span, sweep, thickness], atol=near)
    assert 1e3 * f.z_root_le == pytest.approx(aft + root, abs=near)
    np.testing.assert_allclose(1e3 * f.outline, [(0, 0), (sweep, span), (sweep + tip, span), (root, 0)], atol=near)
    off = np.degrees(f.rotation) - (first + case.roll)
    assert (off + 180 / count) % (360 / count) - 180 / count == pytest.approx(0, abs=1e-4)


def test_mass_properties(case):
    truth = book.total([s.rolled(case.roll) for copies in case.design.solids.values() for s in copies])
    found, density = combine_mass(case.result.items), PLA * 1e-9
    near = 1e-10 if case.exact else 4e-3
    assert found.mass == pytest.approx(truth.volume * density, rel=near)
    np.testing.assert_allclose(1e3 * found.cg, truth.centroid, atol=1e-7 if case.exact else 0.5)
    np.testing.assert_allclose(1e6 * found.inertia / density, truth.inertia, atol=near * np.abs(truth.inertia).max())


def test_every_part_is_found_with_its_own_mass(case):
    truth = sorted(s.volume * 1e-9 for copies in case.design.solids.values() for s in copies)
    np.testing.assert_allclose(sorted(p.volume for p in case.result.parts), truth, rtol=1e-10 if case.exact else 6e-3)
    if case.exact:
        names = [f"{name} {k}" if k > 1 else name for name, copies in case.design.solids.items() for k in range(1, len(copies) + 1)]
        assert sorted(p.name for p in case.result.parts) == sorted(names)
        assert {p.inside for p in case.result.parts} == {("airframe", "rocket")}


def test_only_the_outside_is_external(case):
    outside = {"nose cone", "body tube", "boat tail", "fin"}
    expected = sum(len(copies) for name, copies in case.design.solids.items() if name in outside)
    assert sum(p.external for p in case.result.parts) == expected
    if case.exact:
        # The motor tube and rings do not reach the outer surface, though they end flush with the tail.
        assert {p.name.rstrip(" 234") for p in case.result.parts if p.external} == outside & case.design.solids.keys()


def test_skin_is_the_closed_outer_surface(case):
    g = case.result.geometry
    skin = trimesh.Trimesh(g.mesh.vertices, g.mesh.faces, process=False)
    assert skin.is_watertight and skin.is_winding_consistent and skin.body_count == 1
    truth = case.design.outer_volume
    if case.design.fins:
        count, _, root, tip, span, _, thickness, _ = case.design.fins
        # A flat plate on a round tube also fills the sliver between its root and the tube.
        truth += count * thickness * (0.5 * (root + tip) * span + root * thickness**2 / (12 * g.ref_diameter * 1e3))
    assert skin.volume * 1e9 == pytest.approx(truth, rel=4e-3)
    np.testing.assert_allclose(skin.bounds[:, 2], [0, g.length], atol=1e-7)
    assert skin.area_faces[slice(*g.mesh.groups["base"])].sum() == pytest.approx(np.pi * g.base_radius**2, rel=3e-3)
    assert set(g.mesh.groups) - {"base"} == {p.name for p in case.result.parts if p.external}


def test_report_is_confident(case):
    report = case.result.report
    assert all(f.confidence > 0.9 for f in report.findings if f.topic not in ("units", "mass"))
    expected = [] if case.exact else ["rocket.stl does not state its length unit; millimetres were assumed (set unit_scale to the metres per file unit if that is wrong)"]
    assert report.warnings == expected


@pytest.mark.parametrize("name", ["finless", pytest.param("equipped", marks=pytest.mark.slow)])
def test_loose_surfaces_in_an_iges_file_become_solids(tmp_path, name):
    """IGES files hold faces without saying which belong together. Parts that touch may come back as one."""
    from OCP.IGESControl import IGESControl_Writer

    design = DESIGNS[name]()
    writer = IGESControl_Writer("INCH", 0)
    writer.AddShape(draw.assembly(design.drawn).toCompound().wrapped)
    writer.Write(str(tmp_path / "rocket.igs"))
    result = cad_geometry(CadModel(file="rocket.igs"), base_dir=tmp_path)
    assert result.report.warnings == [] and [s.shape for s in result.geometry.segments][1:] == [design.pieces[-1][1]]
    truth, found = book.total([s for copies in design.solids.values() for s in copies]), combine_mass(result.items)
    assert found.mass == pytest.approx(truth.volume * PLA * 1e-9, rel=1e-5)
    assert 1e3 * found.cg[2] == pytest.approx(truth.centroid[2], abs=1e-2)
    assert 1e6 * found.inertia[2, 2] / (PLA * 1e-9) == pytest.approx(truth.inertia[2, 2], rel=1e-5)
