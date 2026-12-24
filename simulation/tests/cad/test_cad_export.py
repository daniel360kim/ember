"""Designs written as STEP and STL, read back, and compared with the parametric builder."""

import numpy as np
import pytest
import trimesh

pytest.importorskip("OCP")

from ember_sim.cad import cad_geometry, export_step, export_stl, load_cad  # noqa: E402
from ember_sim.geometry import build_geometry, skin_mesh  # noqa: E402
from ember_sim.spec.vehicle import (  # noqa: E402
    BodyTube, Bulkhead, CadModel, FinSet, InnerTube, LaunchLug, MassPart, MotorMount, NoseCone, Placement, RailButtons, Stage, Transition, VehicleSpec,
)


def fins(name: str, at: float, **k) -> FinSet:
    size = dict(root_chord=0.08, tip_chord=0.04, span=0.05, sweep=0.03, thickness=0.004, material="pla", placement=Placement(offset=at))
    return FinSet(name=name, parent="tube", **size | k)


ROCKET = VehicleSpec(name="two stages", stages=[
    Stage(
        name="upper",
        body=[
            NoseCone(name="nose", shape="haack", shape_param=0.0, length=0.2, diameter=0.066, wall_thickness=0.002, material="pla", shoulder_length=0.04, shoulder_diameter=0.0635, color="#D02020"),
            BodyTube(name="tube", length=0.45, diameter=0.066, wall_thickness=0.0012, material="cardboard"),
        ],
        parts=[
            fins("wedges", 0.02, section="double_wedge", count=3), fins("rounded", 0.12, section="rounded", count=4, rotation_deg=20),
            fins("notched", 0.22, section="airfoil", count=2, shape="freeform", points=[(0, 0), (0.03, 0.05), (0.05, 0.05), (0.05, 0.02), (0.07, 0.02), (0.07, 0.05), (0.08, 0.05), (0.08, 0)]),
        ],
    ),
    Stage(
        name="booster",
        body=[
            BodyTube(name="tube", length=0.3, diameter=0.066, wall_thickness=0.0012, material="cardboard"),
            Transition(name="tail", length=0.06, fore_diameter=0.066, aft_diameter=0.045, wall_thickness=0.002, material="pla"),
        ],
        parts=[
            fins("wings", 0.01, section="airfoil", count=4, cant_deg=3.0, rotation_deg=10, material="plywood_birch"),
            InnerTube(name="mount", parent="tail", length=0.12, diameter=0.03, wall_thickness=0.001, material="cardboard"),
            Bulkhead(name="ring", parent="tail", thickness=0.004, diameter=0.04, inner_diameter=0.03, count=2, spacing=0.03, placement=Placement(offset=0.01)),
            LaunchLug(name="lug", parent="tube", placement=Placement(offset=0.15)), RailButtons(name="buttons", parent="tube", spacing=0.1, angle_deg=250.0, placement=Placement(offset=0.02)),
            MassPart(name="battery", parent="tube", mass=0.12, length=0.08, diameter=0.05, placement=Placement(anchor="middle")), MassPart(name="ballast", parent="tube", mass=0.05),
        ],
        motors=[MotorMount(name="motor", motor="Estes C6")],
    ),
])


@pytest.fixture(scope="module")
def drawn():
    return build_geometry(ROCKET.stages)


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    path = tmp_path_factory.mktemp("export") / "rocket.step"
    return path, export_step(ROCKET, path)


@pytest.fixture(scope="module")
def read(step):
    """The file read with the materials of the design."""
    materials = {"tube": "cardboard", "booster/tube": "cardboard", "mount": "cardboard", "lug": "cardboard", "wings": "plywood_birch", "ring": "plywood_birch"}
    return cad_geometry(CadModel(file=str(step[0]), part_materials=materials, default_material="pla"))


def test_what_the_file_cannot_hold_is_listed(step):
    assert step[1] == [
        "notched: written as flat plates without their airfoil section, because of their outline",
        "ballast: left out, because it has no dimensions",
        "motor: left out, because it is a motor",
    ]


def test_the_body_comes_back(read, drawn):
    assert [(s.kind, s.shape if s.kind != "tube" else "") for s in read.geometry.segments] == [("transition", "conical"), ("tube", ""), ("nose", "haack")]
    assert read.geometry.segments[-1].shape_param == 0.0
    assert read.geometry.length == pytest.approx(drawn.geometry.length, abs=1e-8)
    z = np.linspace(0.001, 1.009, 300)
    np.testing.assert_allclose(read.geometry.radius(z), drawn.geometry.radius(z), atol=2e-6)
    np.testing.assert_allclose(read.transform, np.diag([1e-3, 1e-3, 1e-3, 1]), atol=1e-9), "the axes of the file are those of the body frame"


def test_fins_come_back_with_their_sections(read, drawn):
    found, truth = ({f.name.split("/")[-1]: f for f in g.fins} for g in (read.geometry, drawn.geometry))
    assert found.keys() == truth.keys()
    for name, f in found.items():
        t = truth[name]
        assert (f.count, f.section) == (t.count, "square" if name == "notched" else t.section), name
        lengths = [(a.z_root_le, a.root_chord, a.span, a.thickness) for a in (f, t)]
        np.testing.assert_allclose(*lengths, atol=6e-5, err_msg=name)
        assert (f.cant, f.rotation % (2 * np.pi / f.count)) == (pytest.approx(t.cant, abs=3e-4), pytest.approx(t.rotation, abs=3e-4)), name
        aft_of_edge = f.outline[:, 0] - np.interp(f.outline[:, 1], [0, t.span], [0, t.sweep])
        assert np.abs(aft_of_edge[f.outline[:, 0] < t.sweep]).max() < 1.5e-4, f"{name}: the leading edge is straight"


@pytest.mark.parametrize("name, mass_error, shift", [
    ("nose", 2e-5, 1e-7), ("tube", 1e-9, 1e-9), ("booster/tube", 1e-9, 1e-9), ("tail", 1e-6, 1e-7), ("mount", 1e-9, 1e-9), ("ring", 1e-9, 1e-9),
    ("lug", 1e-9, 1e-4),                                                    # sunk into the body by 0.2 percent of its radius
    ("wedges", 0.01, 2e-4), ("rounded", 0.01, 2e-4), ("wings", 0.01, 2e-4),     # so are the roots of the fins
])
def test_masses_come_back(read, drawn, name, mass_error, shift):
    truth = next(i for i in drawn.items if i.name == name)
    copies = [i for i in read.items if i.name.rstrip(" 0123456789") == name]
    mass = sum(i.mass for i in copies)
    assert mass == pytest.approx(truth.mass, rel=mass_error)
    np.testing.assert_allclose(sum(i.mass * i.cg for i in copies) / mass, truth.cg, atol=shift)


def test_names_and_colours_in_the_file(read):
    parts = {p.name: p for p in read.parts}
    assert parts["nose"].color == "#D02020" and parts["nose"].inside == ("upper", "two stages")
    assert parts["wings 4"].inside == parts["ring 2"].inside == ("booster", "two stages")
    assert {n for n, p in parts.items() if not p.external} == {"mount", "ring", "ring 2", "battery"}


def test_outside_parts_come_back(read, drawn):
    for kind in ("launch_lug", "rail_button"):
        f, t = ([i for i in g.drag_items if i.kind == kind] for g in (read.geometry, drawn.geometry))
        assert len(f) == len(t) == 1
        assert (f[0].z, f[0].outer_diameter, f[0].inner_diameter) == tuple(pytest.approx(v, abs=5e-5) for v in (t[0].z, t[0].outer_diameter, t[0].inner_diameter))
        assert f[0].frontal_area == pytest.approx(t[0].frontal_area, rel=0.05)
        np.testing.assert_allclose(f[0].lateral, t[0].lateral, atol=4e-4)


@pytest.mark.parametrize("offset", [-0.05, -0.1, 0.35, 0.45], ids=["past the tail", "behind the tail", "past the front", "ahead of the front"])
def test_a_fin_that_reaches_past_the_end_of_the_body_is_whole(tmp_path, offset):
    tube = BodyTube(name="tube", length=0.4, diameter=0.06, wall_thickness=0.001, material="pla")
    stage = Stage(body=[tube], parts=[fins("fins", offset, count=3)])
    drawn = build_geometry([stage])
    export_step([stage], tmp_path / "a.step")
    result = cad_geometry(CadModel(file="a.step", nose_direction="+z"), base_dir=tmp_path)
    mass = sum(i.mass for i in result.items if i.name.startswith("fins"))
    assert mass == pytest.approx(next(i.mass for i in drawn.items if i.name == "fins"), rel=5e-3)
    [f], [t] = result.geometry.fins, drawn.geometry.fins
    np.testing.assert_allclose([f.root_chord, f.tip_chord, f.span, f.sweep, f.z_root_le, f.body_radius], [t.root_chord, t.tip_chord, t.span, t.sweep, t.z_root_le, 0.03], atol=1e-4)


def test_stl_is_a_closed_binary_file_in_millimetres(drawn, tmp_path):
    skin = skin_mesh(drawn.geometry)
    export_stl(skin, tmp_path / "skin.stl")
    m = trimesh.load(tmp_path / "skin.stl")
    assert m.is_watertight and m.volume > 0
    np.testing.assert_allclose(m.bounds, 1e3 * np.array([skin.vertices.min(0), skin.vertices.max(0)]), rtol=1e-6)
    assert (tmp_path / "skin.stl").stat().st_size == 84 + 50 * len(skin.faces)


def test_stages_of_the_same_name_are_all_written(tmp_path):
    tube = lambda name: BodyTube(name=name, length=0.1, diameter=0.05)  # noqa: E731
    export_step([Stage(body=[NoseCone(name="nose", length=0.1, diameter=0.05), tube("a")]), Stage(body=[tube("b"), tube("c")])], tmp_path / "a.step")
    a = load_cad(tmp_path / "a.step")
    assert [[n.name for n in a.lineage(p.name)] for p in a.parts] == [[n, s, "rocket"] for n, s in (("nose", "sustainer"), ("a", "sustainer"), ("b", "sustainer 2"), ("c", "sustainer 2"))]


def test_names_in_any_language_come_back(tmp_path):
    body = [BodyTube(name=name, length=0.1, diameter=0.05) for name in ("Röhre (weiß)", "胴体")]
    export_step(VehicleSpec(name="Höhenrakete", stages=[Stage(name="étage", body=body)]), tmp_path / "größe.step")
    a = load_cad(tmp_path / "größe.step")
    assert [[n.name for n in a.lineage(p.name)] for p in a.parts] == [[c.name, "étage", "Höhenrakete"] for c in body]


def test_a_cad_stage_cannot_be_exported(tmp_path):
    with pytest.raises(ValueError, match="stage 'imported' is a CAD model already \\(hull.stl\\)"):
        export_step([Stage(name="imported", cad=CadModel(file="hull.stl"))], tmp_path / "a.step")
