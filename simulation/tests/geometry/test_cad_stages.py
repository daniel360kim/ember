"""Stages whose body comes from a CAD file, combined with parts and stages of the spec."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
import trimesh

from ember_sim.core.memo import Memo
from ember_sim.geometry import TriMesh, build, build_geometry, component_meshes, skin_mesh
from ember_sim.spec.vehicle import BodyTube, CadModel, FinSet, MassPart, MeasuredMass, NoseCone, Placement, Stage

cad = pytest.importorskip("ember_sim.cad")

MODEL = CadModel(file="rocket.stl", unit_scale=0.001)
DRAWN = Stage(
    body=[NoseCone(name="nose", length=0.15, diameter=0.06), BodyTube(name="tube", length=0.4, diameter=0.06)],
    parts=[FinSet(name="fins", count=3, thickness=0.004)],
)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Holds rocket.stl, the skin of ``DRAWN`` in millimetres."""
    path = tmp_path_factory.mktemp("cad")
    skin = skin_mesh(build_geometry([DRAWN]).geometry)
    trimesh.Trimesh(skin.vertices * 1000.0, skin.faces, process=False).export(path / "rocket.stl")
    return path


@pytest.fixture(scope="module")
def imported(folder):
    return cad.cad_geometry(MODEL, base_dir=folder)


@pytest.fixture(autouse=True)
def read_once(monkeypatch, imported):
    """Importing takes most of a second; every test here uses the same file."""
    monkeypatch.setattr(build, "_cad_files", Memo(4))
    monkeypatch.setattr(cad, "cad_geometry", lambda model, base_dir: imported)


def as_solid(m) -> trimesh.Trimesh:
    return trimesh.Trimesh(m.vertices, m.faces, process=False)


def test_cad_body_stands_in_for_the_drawn_one(folder):
    drawn, read = build_geometry([DRAWN]), build_geometry([Stage(cad=MODEL)], base_dir=folder)
    g = read.geometry
    assert (g.length, g.ref_diameter) == (pytest.approx(0.55, abs=1e-5), pytest.approx(0.06, rel=5e-3))
    z = np.linspace(0.005, 0.54, 40)
    np.testing.assert_allclose(g.radius(z), drawn.geometry.radius(z), atol=2e-4)
    assert [(f.count, f.root_chord, f.span) for f in g.fins] == [(3, pytest.approx(0.1, abs=5e-4), pytest.approx(0.05, abs=5e-4))]
    assert skin_mesh(g) is g.mesh and as_solid(g.mesh).is_watertight
    assert read.airframe.mass == pytest.approx(as_solid(g.mesh).volume * 1240.0, rel=1e-3), "solid PLA by default"
    assert set(component_meshes([Stage(cad=MODEL)], read)) == {"rocket"} == set(read.stations)


def test_parts_of_the_spec_attach_to_a_cad_body(folder):
    parts = [
        MassPart(name="fc", mass=0.1, length=0.05, placement=Placement(offset=0.3)),
        MassPart(name="ballast", mass=0.2, parent="rocket", placement=Placement(anchor="fore", offset=-0.1)),
        FinSet(name="canards", count=2, root_chord=0.03, tip_chord=0.02, span=0.02, sweep=0.01, thickness=0.002, placement=Placement(offset=0.35)),
    ]
    stage = Stage(cad=MODEL, parts=parts)
    bare, b = build_geometry([Stage(cad=MODEL)], base_dir=folder), build_geometry([stage], base_dir=folder)
    assert b.stations["fc"] == pytest.approx((0.3, 0.35)) and b.stations["ballast"][1] == pytest.approx(b.geometry.length - 0.1)
    assert [i.name for i in b.items] == ["rocket", "fc", "ballast", "canards"]
    assert b.airframe.mass == pytest.approx(bare.airframe.mass + sum(i.mass for i in b.items[1:]))
    skin = as_solid(b.geometry.mesh)
    assert skin.is_watertight and skin.body_count == 1 and "canards" in b.geometry.mesh.groups
    assert skin.volume - as_solid(bare.geometry.mesh).volume == pytest.approx(2 * 0.002 * 0.025 * 0.02, rel=0.03)
    assert set(component_meshes([stage], b)) == {"rocket", "fc", "ballast", "canards"}
    with pytest.raises(ValueError, match="'fc' is attached to 'wing', which the CAD model does not have; it has rocket"):
        build_geometry([Stage(cad=MODEL, parts=[MassPart(name="fc", mass=0.1, parent="wing")])], base_dir=folder)


def test_cad_stage_on_top_of_a_drawn_booster(folder):
    booster = Stage(name="booster", body=[BodyTube(name="tube", length=0.3, diameter=0.06)], parts=[FinSet(name="fins", count=4)])
    upper = Stage(name="upper", cad=MODEL, measured=MeasuredMass(mass=0.5, cg=(0, 0, 0.3)))
    alone, b = build_geometry([upper], base_dir=folder), build_geometry([upper, booster], base_dir=folder)
    assert b.stage_offsets == [pytest.approx(0.3), 0.0] and b.geometry.length == pytest.approx(0.85, abs=1e-5)
    assert b.stations["rocket"] == pytest.approx((0.3, 0.85), abs=1e-5) and b.stations["fins"] == pytest.approx((0.0, 0.1))
    names = [s.name for s in b.geometry.segments] + [f.name for f in b.geometry.fins]
    assert len(set(names)) == len(names) and names[0] == "tube"
    booster_mass = sum(i.mass for i in b.items if i.name in ("tube", "fins"))
    assert b.airframe.mass == pytest.approx(0.5 + booster_mass) and alone.airframe.cg[2] == pytest.approx(0.3)
    np.testing.assert_allclose(alone.airframe.inertia, alone.items[0].inertia * 0.5 / alone.items[0].mass, rtol=1e-9, atol=1e-12)
    skin = as_solid(b.geometry.mesh)
    assert skin.is_watertight and skin.body_count == 1
    np.testing.assert_allclose(skin.bounds[:, 2], [0.0, b.geometry.length], atol=1e-9)
    start, stop = b.geometry.mesh.groups["base"]
    assert np.abs(b.geometry.mesh.vertices[b.geometry.mesh.faces[start:stop]][..., 2]).max() < 1e-12


def test_unusable_cad_skin_falls_back_to_the_simplified_shape(folder, monkeypatch, imported):
    m = imported.geometry.mesh
    torn = replace(imported, geometry=replace(imported.geometry, mesh=TriMesh(m.vertices, m.faces[:-5], {"rocket": (0, len(m.faces) - 5)})))
    monkeypatch.setattr(cad, "cad_geometry", lambda model, base_dir: torn)
    fins = FinSet(name="canards", count=2, root_chord=0.03, tip_chord=0.02, span=0.02, placement=Placement(offset=0.35))
    b = build_geometry([Stage(cad=MODEL, parts=[fins])], base_dir=folder)
    assert b.geometry.mesh is None and any("could not be joined" in w for w in b.warnings)
    assert as_solid(skin_mesh(b.geometry)).is_watertight


def test_a_cad_file_is_read_again_only_when_it_or_its_settings_change(folder, monkeypatch, imported):
    read = []
    monkeypatch.setattr(cad, "cad_geometry", lambda model, base_dir: read.append(model.finish) or imported)
    for finish in ("rough", "rough", "polished", "rough"):
        build_geometry([Stage(cad=MODEL.model_copy(update={"finish": finish}), parts=[MassPart(mass=0.1)])], base_dir=folder)
    assert read == ["rough", "polished"]
    rough = MODEL.model_copy(update={"finish": "rough"})
    copy = folder / "copy" / MODEL.file
    copy.parent.mkdir()
    copy.write_bytes((folder / MODEL.file).read_bytes())
    build.read_cad(rough, copy.parent)
    assert read == ["rough", "polished"], "the content counts, not the place"
    copy.write_bytes(copy.read_bytes() + b" ")
    build.read_cad(rough, copy.parent)
    assert read == ["rough", "polished", "rough"]


def test_threads_that_want_the_same_cad_file_share_one_reading(folder, monkeypatch, imported):
    read = []

    def slowly(model, base_dir):
        read.append(model.file)
        time.sleep(0.05)
        return imported

    monkeypatch.setattr(cad, "cad_geometry", slowly)
    with ThreadPoolExecutor(3) as pool:
        assert all(r is imported for r in pool.map(lambda _: build.read_cad(MODEL, folder), range(3)))
    assert len(read) == 1
