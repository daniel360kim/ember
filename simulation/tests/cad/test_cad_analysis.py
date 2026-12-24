"""What the importer makes of a rocket: fins, things on the outside, masses, and doubtful models.

The rockets are plain triangles with named parts, written as OBJ files.
"""

import numpy as np
import pytest
import trimesh

import plain_meshes as pm
from ember_sim.cad import cad_geometry, skin
from ember_sim.geometry.model import combine_mass
from ember_sim.spec.materials import MaterialSpec
from ember_sim.spec.vehicle import CadModel

R, TUBE, NOSE = 30.0, 500.0, 150.0
LENGTH = TUBE + NOSE


def tube(outer: float, inner: float, z0: float, z1: float, facets: int = 48) -> pm.Mesh:
    """Open-ended wall, made as one closed profile around the axis."""
    a = 2 * np.pi * np.arange(facets) / facets
    ring = lambda r, z: np.column_stack([r * np.cos(a), r * np.sin(a), np.full(facets, z)])  # noqa: E731
    v = np.vstack([ring(outer, z0), ring(outer, z1), ring(inner, z1), ring(inner, z0)])
    i, j = np.arange(facets), np.roll(np.arange(facets), -1)
    f = [np.vstack([np.column_stack([i + p, j + p, j + q]), np.column_stack([i + p, j + q, i + q])]) for p, q in ((0, facets), (facets, 2 * facets), (2 * facets, 3 * facets), (3 * facets, 0))]
    return v, np.vstack(f)


def turned(mesh: pm.Mesh, degrees: float, axis=(0, 0, 1), point=(0, 0, 0)) -> pm.Mesh:
    m = trimesh.transformations.rotation_matrix(np.radians(degrees), axis, point)
    return trimesh.transform_points(mesh[0], m), mesh[1]


def moved(mesh: pm.Mesh, x: float, y: float, z: float) -> pm.Mesh:
    return mesh[0] + [x, y, z], mesh[1]


def airframe() -> dict[str, pm.Mesh]:
    x = np.linspace(0, NOSE, 24)[::-1]
    rho = (R**2 + NOSE**2) / (2 * R)
    return {"nose": pm.lathe(LENGTH - x, np.sqrt(rho**2 - (NOSE - x) ** 2) + R - rho, 48), "tube": tube(R, R - 1.5, 0, TUBE)}


def fins(count: int = 3, cant: float = 0.0, first: float = 0.0, **k) -> dict[str, pm.Mesh]:
    size = {"root": 100, "tip": 50, "span": 60, "sweep": 40, "thickness": 3, "z_aft": 10, "embed": 0.3 if cant else 0.05} | k
    middle = (0, 0, size["z_aft"] + size["root"] / 2)
    one = turned(pm.fin(**size, body_radius=R, roll_deg=0), -cant, (1, 0, 0), middle)       # leading edge toward +y
    return {f"fin {i}": turned(one, first + 360 * i / count) for i in range(1, count + 1)}


@pytest.fixture(autouse=True)
def coarse_wrapping(monkeypatch):
    """Only one test looks at how a wrapped skin turns out."""
    monkeypatch.setattr(skin, "_CELLS", 100_000)


@pytest.fixture
def read(tmp_path):
    def read(parts: dict[str, pm.Mesh], **options):
        text, start = "", 1
        for name, (v, f) in parts.items():
            text += f"o {name.replace(' ', '_')}\n" + "".join("v {} {} {}\n".format(*p) for p in v) + "".join("f {} {} {}\n".format(*t) for t in f + start)
            start += len(v)
        (tmp_path / "rocket.obj").write_text(text)
        return cad_geometry(CadModel(**{"file": "rocket.obj", "unit_scale": 0.001} | options), base_dir=tmp_path)
    return read


def text(result, topic: str) -> str:
    return "\n".join(f.text for f in result.report.findings if f.topic == topic)


# --- fins ---------------------------------------------------------------------------------------


def test_cant_is_positive_when_the_leading_edge_leads_the_roll(read):
    [f] = read(airframe() | fins(4, cant=2.5, first=15)).geometry.fins
    assert np.degrees(f.cant) == pytest.approx(2.5, abs=0.01) and np.degrees(f.rotation) == pytest.approx(15, abs=0.01)
    sizes = 1e3 * np.array([f.root_chord, f.tip_chord, f.span, f.sweep, f.thickness, f.z_root_le])
    np.testing.assert_allclose(sizes, [100, 50, 60, 40, 3, 110], atol=0.02)


@pytest.mark.parametrize("count", [6, 8, 12])
def test_the_corners_of_many_fins_are_not_the_facets_of_a_body(read, count):
    """Equal corners of eight fins lie on a circle, like the vertices of a tube with eight sides, and further out than all others."""
    g = read(airframe() | fins(count, cant=8, span=90, embed=0.6)).geometry
    assert [s.kind for s in g.segments] == ["tube", "nose"] and g.drag_items == []
    assert (g.ref_diameter, g.length) == (pytest.approx(2e-3 * R, rel=1e-6), pytest.approx(1e-3 * LENGTH, abs=1e-6))
    [f] = g.fins
    assert (f.count, f.span) == (count, pytest.approx(0.09, abs=1e-4)) and np.degrees(f.cant) == pytest.approx(8, abs=0.05)


def test_unevenly_spaced_fins_become_single_ones(read):
    angles = {"fin 1": 0, "fin 2": 100, "fin 3": 240}
    result = read(airframe() | {n: turned(fins(1, first=-360)["fin 1"], a) for n, a in angles.items()})
    assert [f.count for f in result.geometry.fins] == [1, 1, 1]
    np.testing.assert_allclose([np.degrees(f.rotation) for f in result.geometry.fins], [0, 100, 240], atol=1e-3)
    assert "3 fins like 'fins' are not evenly spaced (up to" in result.report.warnings[0]


def test_two_sets_of_fins(read):
    canards = {f"canard {k}": m for k, m in enumerate(fins(2, root=30, tip=20, span=25, sweep=8, thickness=2, z_aft=420).values())}
    main, front = sorted(read(airframe() | fins(4) | canards).geometry.fins, key=lambda f: f.z_root_le)
    assert (main.count, front.count) == (4, 2)
    assert (front.root_chord, front.span, front.z_root_le) == (pytest.approx(0.03, abs=1e-6), pytest.approx(0.025, abs=1e-6), pytest.approx(0.45, abs=1e-6))


@pytest.mark.parametrize("booster", [20.0, 45.0], ids=["thinner", "wider"])
def test_fins_beside_a_step_in_diameter(read, booster):
    """The fins of the upper stage end where the booster begins, and strakes on the booster begin there."""
    size = {"tip": 50, "sweep": 40, "thickness": 3, "body_radius": booster, "roll_deg": 0}
    lower = {"fin": pm.fin(100, span=80, z_aft=-300, **size), "strake": pm.fin(90, span=30, z_aft=-90, **size)}
    parts = airframe() | {"upper " + n: m for n, m in fins(3, z_aft=0).items()} | {"booster": moved(tube(booster, booster - 1.5, 0, 300), 0, 0, -300)}
    parts |= {f"booster {n} {k}": turned(m, 90 * k + 45 * (n == "strake")) for n, m in lower.items() for k in range(4)}
    found = sorted(read(parts).geometry.fins, key=lambda f: f.z_root_le)
    truth = [(4, 100, 50, 80, 40, 100, booster), (4, 90, 50, 30, 40, 300, booster), (3, 100, 50, 60, 40, 400, R)]
    assert [f.count for f in found] == [t[0] for t in truth]
    sizes = [1e3 * np.array([f.root_chord, f.tip_chord, f.span, f.sweep, f.z_root_le, f.body_radius]) for f in found]
    np.testing.assert_allclose(sizes, [t[1:] for t in truth], atol=0.1)


def test_fins_that_only_touch_the_tube_are_joined_and_floating_ones_are_reported(read):
    result = read(airframe() | fins(3, first=7, embed=0.0))
    mesh = trimesh.Trimesh(result.geometry.mesh.vertices, result.geometry.mesh.faces, process=False)
    assert mesh.is_watertight and mesh.body_count == 1 and result.report.warnings == []
    assert result.geometry.fins[0].root_chord == pytest.approx(0.1, abs=1e-6)
    result = read(airframe() | fins(3, first=7, embed=-0.05 * R))
    assert result.geometry.fins[0].count == 3
    assert "3 pieces of the outside do not touch the body; close the gaps in the CAD model if they should" in result.report.warnings


# --- things on the outside --------------------------------------------------------------------------


def test_lug_rail_buttons_and_a_camera_become_drag_items(read):
    stud = turned(pm.lathe(np.array([-0.5, 9.0]), np.array([5.0, 5.0])), 90, (0, 1, 0))     # along +x
    outside = {
        "lug": turned(moved(tube(3.5, 3.0, 0, 50), R + 3.4, 0, 300), 65),
        "button a": turned(moved(stud, R, 0, 150), -30), "button b": turned(moved(stud, R, 0, 350), -30),
        "camera": moved(pm.box(20, 14, 45), -R - 5, 0, 400),
    }
    items = {i.kind: i for i in read(airframe() | outside).geometry.drag_items}
    assert set(items) == {"launch_lug", "rail_button", "protuberance"}
    lug, buttons, camera = items["launch_lug"], items["rail_button"], items["protuberance"]
    assert (lug.z, lug.length, lug.outer_diameter, lug.inner_diameter) == tuple(pytest.approx(v, abs=3e-5) for v in (0.325, 0.05, 0.007, 0.006))
    assert lug.frontal_area == pytest.approx(np.pi / 4 * 0.007**2, rel=5e-3)                # the hole counts, as in the parametric builder
    np.testing.assert_allclose(lug.lateral, 0.0334 * np.array([np.cos(np.radians(65)), np.sin(np.radians(65))]), atol=1e-4)
    assert (buttons.z, buttons.length) == (pytest.approx(0.25, abs=1e-5), pytest.approx(0.01, abs=5e-5))
    assert buttons.frontal_area == pytest.approx(2 * 0.01 * 0.009, rel=0.03)
    assert (camera.z, camera.length) == (pytest.approx(0.4, abs=1e-5), pytest.approx(0.045, abs=1e-5))
    assert camera.frontal_area == pytest.approx(14e-3 * 15e-3, rel=0.06)                    # its inner corners reach into the body


def test_tube_fins_are_drag_items_with_a_warning(read):
    ring = {f"tube fin {k}": turned(moved(tube(0.9 * R, 0.9 * R - 1, 0, 80), 1.9 * R - 0.2, 0, 20), 60 * k) for k in range(6)}
    result = read(airframe() | ring)
    assert [s.kind for s in result.geometry.segments] == ["tube", "nose"] and result.geometry.fins == []
    assert [i.kind for i in result.geometry.drag_items] == ["protuberance"] * 6
    assert "count their drag only" in result.report.warnings[-1]


# --- position ---------------------------------------------------------------------------------------


def test_nose_direction_overrides_the_guess(read):
    parts = {n: turned(m, 90, (0, 1, 0)) for n, m in (airframe() | fins()).items()}             # the nose points to +x
    result = read(parts, nose_direction="-x")
    assert "along -x in the file" in text(result, "axis") and text(result, "nose end") == "set by nose_direction"
    assert [s.kind for s in result.geometry.segments] == ["transition", "tube"]
    assert result.report.warnings[0].startswith("the front end is a flat face 60.0 mm across")
    np.testing.assert_allclose(result.to_body([[0, 0, 0], [LENGTH, 0, 0]]), [[0, 0, LENGTH / 1e3], [0, 0, 0]], atol=1e-9)
    assert "but the model is roundest about +x; +y is used" in read(parts, nose_direction="+y").report.warnings[0]


def test_a_plain_tube_asks_for_the_nose(read):
    result = read({"body": tube(R, R - 2, 0, TUBE)})
    assert "it is not clear which end is the nose; set nose_direction to the file axis that points at it" in result.report.warnings
    assert text(result, "nose end") == "nothing tells the two ends apart"
    assert min(f.confidence for f in result.report.findings if f.topic == "nose end") == 0.5


def test_a_wrong_unit_is_noticed(read):
    parts = {n: (v / 1000, f) for n, (v, f) in airframe().items()}                              # drawn in metres
    assert any(w == "the rocket would be 0.00065 m long; check the unit, perhaps the file is in metres (unit_scale 1)" for w in read(parts, unit_scale=None).report.warnings)
    assert read(parts, unit_scale=1.0).geometry.length == pytest.approx(0.65)


# --- masses -------------------------------------------------------------------------------------------


def test_materials_and_weighed_masses_by_part(read):
    aluminium = MaterialSpec(name="my alloy", density=2700.0)
    parts = airframe() | fins(3)
    result = read(parts, default_material="cardboard", part_materials={"nose": aluminium, "tube": "fiberglass"}, part_masses={"fin_1": 0.02, "fin_2": 0.03})
    mass = {p.name: (p.mass, p.material) for p in result.parts}
    volume = {p.name: p.volume for p in result.parts}
    assert mass["nose"] == (pytest.approx(2700 * volume["nose"]), "my alloy")
    assert mass["tube"][0] == pytest.approx(1850 * volume["tube"], rel=1e-9)
    assert mass["fin_1"] == (0.02, "") and mass["fin_2"] == (0.03, "") and mass["fin_3"][1] == "cardboard"
    assert combine_mass(result.items).mass == pytest.approx(sum(m for m, _ in mass.values()))
    fin = next(i for i in result.items if i.name == "fin_1")
    assert np.trace(fin.inertia) / 2 == pytest.approx(0.02 * (0.1**2 + 0.06**2) / 12, rel=0.3)  # about that of a plate


def test_the_mass_of_an_assembly_is_shared_by_its_parts(read):
    parts = airframe() | fins(2)
    result = read(parts, part_masses={"rocket": 1.0, "nose": 0.4})
    mass, volume = {p.name: p.mass for p in result.parts}, {p.name: p.volume for p in result.parts}
    assert mass["nose"] == 0.4 and sum(mass.values()) == pytest.approx(1.0)
    assert mass["tube"] / mass["fin_1"] == pytest.approx(volume["tube"] / volume["fin_1"])
    with pytest.raises(ValueError, match="part_masses gives 'rocket' 0.3 kg, but the parts inside it that have a mass of their own come to 0.4 kg"):
        read(parts, part_masses={"rocket": 0.3, "nose": 0.4})


def test_ignored_parts_leave_no_trace(read):
    parts = airframe() | {"stand": moved(pm.box(200, 200, 20), 0, 0, -10)}
    result = read(parts, ignore_parts=["stand"])
    assert result.geometry.length == pytest.approx(LENGTH / 1e3) and [p.name for p in result.parts] == ["nose", "tube"]
    np.testing.assert_allclose(result.to_body([0, 0, 0]), 0, atol=1e-9)
    with pytest.raises(ValueError, match="ignore_parts leaves nothing"):
        read(parts, ignore_parts=["rocket"])


@pytest.mark.parametrize("field, value", [("ignore_parts", ["nos"]), ("part_materials", {"nos": "pla"}), ("part_masses", {"nos": 1.0})])
def test_a_misspelt_part_is_an_error(read, field, value):
    with pytest.raises(ValueError, match=rf"{field} names 'nos', but rocket.obj has no such part; did you mean 'nose'"):
        read(airframe(), **{field: value})


def test_suspicious_masses_are_pointed_out(read):
    parts = airframe() | {"tube": pm.lathe(np.array([0.0, TUBE]), np.array([R, R])), "motor": moved(pm.box(20, 20, 100), 0, 0, 60)}
    warnings = "\n".join(read(parts).report.warnings)
    assert "tube is one solid block that fills the rocket" in warnings
    assert "motor sounds like the motor, whose mass the motor mount already adds" in warnings
    assert "parts run through each other: 40.0 cm^3" in warnings


# --- models that are not clean -----------------------------------------------------------------------------


def test_a_torn_mesh_is_wrapped(read, monkeypatch):
    monkeypatch.setattr(skin, "_CELLS", 500_000)
    parts = airframe() | fins(3)
    v, f = pm.joined(list(parts.values()))
    rng = np.random.default_rng(5)
    f = f[rng.random(len(f)) > 0.03]
    f[::11] = f[::11, ::-1]
    result = read({"scan": (v, f)})
    g = result.geometry
    mesh = trimesh.Trimesh(g.mesh.vertices, g.mesh.faces, process=False)
    whole = trimesh.boolean.union([trimesh.Trimesh(*pm.lathe(np.array([0.0, TUBE]), np.array([R - 0.1, R - 0.1])))] + [trimesh.Trimesh(*m) for m in parts.values()], engine="manifold")
    assert mesh.is_watertight and mesh.body_count == 1
    assert mesh.volume * 1e9 == pytest.approx(whole.volume, rel=0.02)
    assert (g.length, g.ref_diameter) == (pytest.approx(0.65, abs=2e-4), pytest.approx(0.06, abs=2e-4))
    assert [s.kind for s in g.segments] == ["tube", "nose"]
    assert any("cannot be joined into a solid, so the outer mesh is wrapped around them" in w for w in result.report.warnings)
    assert any("no mass, because the surface encloses no volume" in w for w in result.report.warnings)


@pytest.mark.parametrize("facets", [10, 12, 14])
def test_a_body_of_few_facets_needs_no_wrapping(read, facets):
    """Its volume is well below that of the circles through its corners, but nothing is missing."""
    x = np.linspace(0, NOSE, 8)[::-1]
    result = read({"nose": pm.lathe(LENGTH - x, R * np.sqrt(x / NOSE), facets), "tube": tube(R, R - 1.5, 0, TUBE, facets)})
    assert result.report.warnings == [] and result.geometry.ref_diameter == pytest.approx(2e-3 * R)


@pytest.mark.parametrize("whole", [True, False], ids=["closed body", "open body"])
def test_fins_without_thickness_are_missed_aloud(read, whole):
    """Flat sheets have no place in a closed mesh, but a rocket must not lose its fins in silence."""
    sheet = np.array([[R, 0, 10], [R, 0, 110], [R + 60, 0, 70], [R + 60, 0, 20]], float), np.array([[0, 1, 2], [0, 2, 3]])
    parts = airframe() | {f"fin {k}": turned(sheet, 120 * k + 7) for k in range(3)}
    if not whole:
        v, f = parts["tube"]
        parts["tube"] = v, np.delete(f, np.arange(0, len(f), 9), axis=0)
    result = read(parts)
    assert result.geometry.fins == [] and [s.kind for s in result.geometry.segments] == ["tube", "nose"]
    assert "fin_0, fin_1, fin_2: missing from the outer mesh, because the surface has no thickness; give it one in the CAD model or add the fins to the stage" in result.report.warnings


@pytest.mark.parametrize("far", [1e12, -1e34])
def test_a_corner_that_is_out_of_this_world_is_no_crash(read, far):
    """One damaged number in the file. There is no telling what was meant, but the unit check points at it."""
    v, f = pm.joined(list(airframe().values()))
    v[60, 2] = far
    try:
        result = read({"scan": (v, f)})
    except ValueError as e:
        assert "rocket.obj: " in str(e)
    else:
        assert any("check the unit" in w for w in result.report.warnings) and np.isfinite(result.geometry.length)


def test_the_grid_for_wrapping_fits_into_memory(monkeypatch):
    """Cells that fill the little volume around a flat lid or a wire would be so small that marks on its surface take all memory."""
    monkeypatch.setattr(skin, "_CELLS", 8_000_000)
    area = lambda v, f: skin.face_normals(v, f)[1].sum()  # noqa: E731
    rocket, lid, wire = pm.joined(list((airframe() | fins(3)).values())), pm.box(1.0, 1.0, 1e-5), pm.box(1e-4, 1e-4, 100.0)
    assert skin._grid_spacing(*rocket) == pytest.approx((np.prod(np.ptp(rocket[0], axis=0)) / 8e6) ** (1 / 3))
    for mesh in (rocket, lid, wire):
        h = skin._grid_spacing(*mesh)
        assert area(*mesh) / (0.5 * h) ** 2 < 1.1e6 and np.ptp(mesh[0], axis=0).max() / h < 20_001


def test_a_square_hull_keeps_its_mesh_and_says_that_the_profile_is_approximate(read):
    hull = {"hull": moved(pm.box(60, 60, 400), 0, 0, 200), "nose": pm.lathe(np.array([400.0, 500.0]), np.array([30.0, 0.0]))}
    result = read(hull)
    g = result.geometry
    assert trimesh.Trimesh(g.mesh.vertices, g.mesh.faces, process=False).volume == pytest.approx(1e-9 * (60 * 60 * 400 + np.pi * 30**2 * 100 / 3), rel=1e-3)
    assert g.ref_diameter == pytest.approx(0.06 * np.sqrt(4 / np.pi), rel=5e-3) and g.drag_items == []
    assert any("much of the body is not round; the engineering aerodynamics use the circle of equal area" in w for w in result.report.warnings)


def test_something_that_is_no_rocket_is_refused_or_kept_as_a_mesh(read):
    plate = read({"plate": pm.box(100, 5, 80)})
    assert plate.geometry.mesh is not None and min(f.confidence for f in plate.report.findings) < 0.2
    assert not any("do not touch the body" in w for w in plate.report.warnings), "the only piece is the body"
    v, f = pm.box(100, 100, 100)
    with pytest.raises(ValueError, match="rocket.obj: no closed outline around any axis, so this does not look like a rocket"):
        read({"corner": (v, f[:2])})
    with pytest.raises(ValueError, match="rocket.obj: its surfaces have no area"):
        read({"line": (np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float), np.array([[0, 1, 2]]))})
