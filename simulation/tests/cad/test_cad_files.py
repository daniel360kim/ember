"""Reading CAD files: units, names, colours, the assembly tree, and mending bad meshes."""

import importlib
import zipfile

import numpy as np
import pytest
import trimesh

import plain_meshes as pm
from ember_sim.cad import load_cad, model, threemf
from ember_sim.cad.triangles import solid_properties


def save(path, *meshes, **options):
    v, f = pm.joined(list(meshes))
    trimesh.Trimesh(v, f, process=False).export(path, **options)
    return path


# --- exact surfaces ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cq():
    return pytest.importorskip("cadquery")


@pytest.fixture(scope="module")
def nested(cq, tmp_path_factory):
    """A box in a sub-assembly and three copies of a pin beside it."""
    inner = cq.Assembly(name="airframe")
    inner.add(cq.Workplane().box(10, 20, 30), name="hull", color=cq.Color("#CC3300"), loc=cq.Location(cq.Vector(100, 0, 0)))
    pin = cq.Workplane().circle(2).extrude(5)
    for k in range(3):
        inner.add(pin, name=f"pin-{k}", loc=cq.Location(cq.Vector(0, 50 * k, 0), cq.Vector(1, 0, 0), 90 * k))
    outer = cq.Assembly(name="rocket")
    outer.add(inner, name="airframe", loc=cq.Location(cq.Vector(0, 0, 1000)))
    outer.add(cq.Workplane().sphere(3), name="tip", color=cq.Color("#0000FF"))
    return outer


def test_step_keeps_names_colours_places_and_the_tree(nested, tmp_path):
    nested.export(str(tmp_path / "a.step"))
    a = load_cad(tmp_path / "a.step")
    assert (a.format, a.unit_scale, a.unit_source, a.warnings) == ("step", 0.001, "file", [])
    parts = {p.name: p for p in a.parts}
    assert set(parts) == {"hull", "pin-0", "pin-0 2", "pin-0 3", "tip"}
    assert a.nodes["pin-0 3"].aliases == ("pin-0", "pin-2")             # product, then instance
    assert [n.name for n in a.lineage("pin-0 2")] == ["pin-0 2", "airframe", "rocket"]
    assert (parts["hull"].color, parts["tip"].color, parts["pin-0"].color) == ("#CC3300", "#0000FF", None)
    np.testing.assert_allclose(parts["hull"].bounds, [[0.095, -0.01, 0.985], [0.105, 0.01, 1.015]], atol=1e-9)
    np.testing.assert_allclose(parts["pin-0 2"].centroid, [0.0, 0.0475, 1.0], atol=1e-9)
    assert parts["pin-0"].volume == pytest.approx(np.pi * 4 * 5e-9, rel=1e-12) and parts["pin-0"].closed
    np.testing.assert_allclose(parts["pin-0 2"].inertia_per_mass, 1e-6 * np.diag([1 + 25 / 12, 2, 1 + 25 / 12]), atol=1e-15)


@pytest.mark.parametrize("unit, scale", [("INCH", 0.0254), ("CM", 0.01), ("M", 1.0)])
def test_step_units(cq, nested, tmp_path, unit, scale):
    path = str(tmp_path / "a.step")
    cq.exporters.assembly.exportAssembly(nested, path, unit="MM", outputUnit=unit)
    a = load_cad(path)
    assert (a.unit_scale, a.unit_source) == (scale, "file")
    np.testing.assert_allclose(a.bounds[1, 2], 1.015, rtol=1e-9)
    b = load_cad(path, unit_scale=0.002)
    assert (b.unit_scale, b.unit_source, b.warnings) == (0.002, "given", [])
    k = 0.002 / scale
    np.testing.assert_allclose(b.bounds, a.bounds * k)
    for p, q in zip(a.parts, b.parts):
        assert q.volume == pytest.approx(p.volume * k**3)
        np.testing.assert_allclose(q.inertia_per_mass, p.inertia_per_mass * k**2, atol=1e-15)


def test_iges_and_brep(cq, tmp_path):
    from OCP.IGESControl import IGESControl_Writer

    solid = cq.Workplane().circle(10).circle(6).extrude(40)
    writer = IGESControl_Writer("INCH", 0)          # trimmed surfaces only, as most IGES files have
    writer.AddShape(solid.val().wrapped)
    writer.Write(str(tmp_path / "a.igs"))
    solid.val().exportBrep(str(tmp_path / "a.brep"))
    for name, scale, source in (("a.igs", 0.0254, "file"), ("a.brep", 0.001, "assumed")):
        a = load_cad(tmp_path / name)
        assert (a.unit_scale, a.unit_source, len(a.parts)) == (pytest.approx(scale), source, 1)
        assert a.parts[0].volume == pytest.approx(np.pi * 64 * 40e-9, rel=1e-6) and a.parts[0].closed


def test_volume_of_a_spline_surface(cq, tmp_path):
    """A von Karman nose fills half of its cylinder."""
    import cad_rockets as draw

    draw.haack(120, 40).val().exportStep(str(tmp_path / "nose.step"))
    [nose] = load_cad(tmp_path / "nose.step").parts
    assert nose.volume == pytest.approx(0.5 * np.pi * 0.04**2 * 0.12, rel=2e-5)


def test_open_surfaces_in_a_step_file_are_reported(cq, tmp_path):
    tray = cq.Shell.makeShell(cq.Workplane().box(10, 10, 10).faces("not >Z").vals())
    tray.exportStep(str(tmp_path / "tray.step"))
    a = load_cad(tmp_path / "tray.step")
    assert [(p.closed, p.volume) for p in a.parts] == [(False, 0.0)]
    assert a.warnings == ["tray: there are surfaces that do not enclose a solid, so they have no volume"]


# --- triangles ---------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix, assumed", [("stl", True), ("obj", True), ("ply", True), ("glb", False)])
def test_mesh_formats_split_into_solids(tmp_path, suffix, assumed):
    box, ball = pm.box(10, 20, 30), trimesh.creation.icosphere(radius=5)
    scale = 1.0 if assumed else 1e-3                # glTF is in metres
    path = save(tmp_path / f"a.{suffix}", (box[0] * scale, box[1]), ((ball.vertices + [50, 0, 0]) * scale, ball.faces))
    a = load_cad(path)
    assert (a.unit_scale, a.unit_source) == ((0.001, "assumed") if assumed else (1.0, "file"))
    assert [w for w in a.warnings if "does not state its length unit; millimetres were assumed" in w] == a.warnings and bool(a.warnings) == assumed
    mesh = "a" if assumed else "geometry_0"         # the name trimesh wrote
    assert [p.name for p in a.parts] == [f"{mesh} body 1", f"{mesh} body 2"] and all(p.closed for p in a.parts)
    assert a.parts[0].volume == pytest.approx(6e-6, rel=1e-6) and a.parts[1].volume == pytest.approx(ball.volume * 1e-9, rel=1e-5)
    np.testing.assert_allclose(a.parts[1].centroid, [0.05, 0, 0], atol=1e-8)
    np.testing.assert_allclose(a.parts[0].inertia_per_mass, 1e-6 * np.diag([400 + 900, 100 + 900, 100 + 400]) / 12, atol=1e-13)


def test_names_in_obj_groups_and_ascii_stl_solids(tmp_path):
    boxes = {"hull": pm.box(1, 1, 5), "fin": (pm.box(1, 1, 1)[0] + [4, 0, 0], pm.box(1, 1, 1)[1])}
    text, start = "", 1
    for name, (v, f) in boxes.items():
        text += f"o {name}\n" + "".join("v {} {} {}\n".format(*p) for p in v) + "".join("f {} {} {}\n".format(*(t + start)) for t in f)
        start += len(v)
    (tmp_path / "a.obj").write_text(text)
    solids = [trimesh.exchange.stl.export_stl_ascii(trimesh.Trimesh(*m, process=False)).split("\n", 1)[1].rsplit("endsolid", 1)[0] for m in boxes.values()]
    (tmp_path / "a.stl").write_text("".join(f"solid {name}\n{body}endsolid {name}\n" for name, body in zip(boxes, solids)))
    for file in ("a.obj", "a.stl"):
        a = load_cad(tmp_path / file, unit_scale=1.0)
        assert {p.name: round(p.volume, 6) for p in a.parts} == {"hull": 5.0, "fin": 1.0}, file
        assert a.nodes["fin"].parent == "a"


def _3mf_mesh(x, y, z):
    v, f = pm.box(x, y, z)
    points = "".join('<vertex x="{}" y="{}" z="{}"/>'.format(*(p + [x / 2, y / 2, z / 2])) for p in v)
    return f"<mesh><vertices>{points}</vertices><triangles>" + "".join('<triangle v1="{}" v2="{}" v3="{}"/>'.format(*t) for t in f) + "</triangles></mesh>"


def test_3mf_with_components_colours_and_a_second_model_file(tmp_path):
    """Written by hand from the 3MF core and production specifications."""
    core = 'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"'
    main = f"""<model unit="inch" {core} xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"><resources>
        <basematerials id="5"><base name="red" displaycolor="#FF0000FF"/><base name="blue" displaycolor="#0000FF"/></basematerials>
        <object id="1" name="hull" pid="5" pindex="1">{_3mf_mesh(1, 1, 10)}</object>
        <object id="2" name="stage"><components>
            <component objectid="1"/>
            <component objectid="1" transform="0 1 0 -1 0 0 0 0 1 5 0 0"/>
            <component p:path="/3D/Objects/fin.model" objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 20"/>
        </components></object>
        <object id="9" type="support">{_3mf_mesh(3, 3, 3)}</object>
        </resources><build><item objectid="2" transform="2 0 0 0 2 0 0 0 2 0 0 0"/></build></model>"""
    relation = '<Relationships><Relationship Target="/3D/main.model" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'
    with zipfile.ZipFile(tmp_path / "a.3mf", "w") as archive:
        archive.writestr("_rels/.rels", relation)
        archive.writestr("3D/main.model", main)
        archive.writestr("3D/Objects/fin.model", f'<model unit="inch" {core}><resources><object id="1" name="fin">{_3mf_mesh(1, 2, 3)}</object></resources><build/></model>')
    a = load_cad(tmp_path / "a.3mf")
    assert (a.unit_scale, a.unit_source, a.warnings) == (0.0254, "file", [])
    assert [(p.name, p.color, p.closed) for p in a.parts] == [("hull", "#0000FF", True), ("hull 2", "#0000FF", True), ("fin", None, True)]
    inches = [(p.bounds / 0.0254).round(6).tolist() for p in a.parts]
    assert inches == [[[0, 0, 0], [2, 2, 20]], [[8, 0, 0], [10, 2, 20]], [[0, 0, 40], [2, 4, 46]]]


# --- repairs ------------------------------------------------------------------------------------


def test_defects_are_repaired_and_reported(tmp_path):
    ball = trimesh.creation.icosphere(subdivisions=3, radius=10)
    v, f = np.asarray(ball.vertices), np.asarray(ball.faces)
    truth = ball.volume * 1e-9

    def one(faces):
        a = load_cad(save(tmp_path / "a.stl", (v, faces)))
        [part] = a.parts
        assert part.closed and part.volume == pytest.approx(truth, rel=1e-3)
        assert solid_properties(part.mesh.vertices, part.mesh.faces)[0] == pytest.approx(part.volume)
        return [w for w in a.warnings if "unit" not in w]

    assert one(f) == []
    assert one(f[:, ::-1]) == ["a: the normals pointed inward and were flipped"]
    assert one(np.delete(f, [3, 700], axis=0)) == ["a: small holes in the mesh were closed"]
    assert one(np.vstack([f, f[:50]])) == []                                    # repeated faces
    mixed = f.copy()
    mixed[::7] = mixed[::7, ::-1]
    assert one(mixed) == []


@pytest.mark.parametrize("wound_like_a_solid", [False, True])
def test_a_closed_surface_inside_another_is_a_cavity(tmp_path, wound_like_a_solid):
    (v, f), (w, g) = pm.box(10, 10, 10), pm.box(6, 6, 6)
    a = load_cad(save(tmp_path / "a.stl", (v, f), (w, g if wound_like_a_solid else g[:, ::-1])))
    assert [(p.closed, round(p.volume * 1e9, 6)) for p in a.parts] == [(True, 784.0)]
    assert ("walls of cavities" in a.warnings[0]) == wound_like_a_solid


def test_a_solid_inside_a_cavity_and_parts_that_overlap_stay_solids(tmp_path):
    (v, f), hole, pebble = pm.box(10, 10, 10), pm.box(6, 6, 6), pm.box(2, 2, 2)
    a = load_cad(save(tmp_path / "a.stl", (v, f), (hole[0], hole[1][:, ::-1]), pebble))
    assert sorted(round(p.volume * 1e9, 6) for p in a.parts) == [8.0, 784.0]
    stud = pm.box(1, 1, 4)
    a = load_cad(save(tmp_path / "b.stl", (v, f), (stud[0] + [0, 0, 6], stud[1])))              # half of it in the block
    assert sorted(round(p.volume * 1e9, 6) for p in a.parts) == [4.0, 1000.0]


@pytest.mark.parametrize("facets", [48, 24])
def test_a_solid_that_fills_the_bore_of_a_tube_is_not_a_cavity(tmp_path, facets):
    """All corners of a bulkhead or a motor can lie between those of the bore, just inside the material of the tube."""
    tube = trimesh.creation.annulus(r_min=10.0, r_max=12.0, height=100.0, sections=48)
    angle = 2 * np.pi * np.arange(facets) / facets + np.pi / 48
    rim = list(zip(10.0 * np.cos(angle), 10.0 * np.sin(angle)))                                     # x and z of the corners, so the axis is y
    disc, motor = ((v[:, [2, 0, 1]] + [0.0, 0.0, z], f) for z, (v, f) in ((20.0, pm.prism(rim, 3.0)), (-20.0, pm.prism(rim, 50.0))))
    a = load_cad(save(tmp_path / "a.stl", (np.asarray(tube.vertices), np.asarray(tube.faces)), disc, motor))
    area = 0.5 * facets * np.sin(2 * np.pi / facets) * 100.0
    assert [p.volume * 1e9 for p in a.parts] == pytest.approx(sorted([tube.volume, 3 * area, 50 * area], reverse=True), rel=1e-5)
    assert not any("cavities" in w for w in a.warnings)


def test_an_open_surface_has_no_volume_but_keeps_its_shape(tmp_path):
    v, f = pm.lathe(np.array([0.0, 40.0]), np.array([10.0, 10.0]))
    wall = f[np.ptp(v[f][:, :, 2], axis=1) > 0]
    a = load_cad(save(tmp_path / "a.stl", (v, wall)))
    [part] = a.parts
    assert (part.closed, part.volume) == (False, 0.0) and "a: the surface is open, so there is no volume" in a.warnings
    np.testing.assert_allclose(part.centroid, [0, 0, 0.02], atol=1e-9)
    assert part.inertia_per_mass[2, 2] == pytest.approx(1e-4, rel=3e-3)         # a thin tube, r^2


# --- errors -------------------------------------------------------------------------------------


def test_errors_say_what_to_do(tmp_path):
    with pytest.raises(ValueError, match=r"rocket.sldprt: unsupported CAD format; use one of .*\.step"):
        load_cad(tmp_path / "rocket.sldprt")
    with pytest.raises(FileNotFoundError, match="CAD file not found"):
        load_cad(tmp_path / "rocket.step")
    with zipfile.ZipFile(tmp_path / "packed.step", "w") as archive:
        archive.writestr("rocket.step", "")
    with pytest.raises(ValueError, match="packed.step is a zip archive; unpack it"):
        load_cad(tmp_path / "packed.step")
    with pytest.raises(ValueError, match="unit_scale has to be positive"):
        load_cad(save(tmp_path / "a.stl", pm.box(1, 1, 1)), unit_scale=0.0)
    (tmp_path / "empty.obj").write_text("# nothing\n")
    with pytest.raises(ValueError, match="empty.obj"):
        load_cad(tmp_path / "empty.obj")


# --- untrusted files ----------------------------------------------------------------------------


def write_3mf(path, resources: str, build: str = '<item objectid="1"/>', head: str = "", unit: str = "millimeter"):
    model = f'{head}<model unit="{unit}" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>{resources}</resources><build>{build}</build></model>'
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("3D/3dmodel.model", model)
    return path


BOX = f'<object id="1">{_3mf_mesh(1, 1, 1)}</object>'
SHORT = '<object id="1"><mesh><vertices><vertex x="0" y="0" z="0"/></vertices><triangles><triangle {}/></triangles></mesh></object>'


@pytest.mark.parametrize("resources, build, reason", [
    ('<object id="1"><components><component objectid="1"/></components></object>', '<item objectid="1"/>', "contain each other"),
    (BOX + "".join(f'<object id="{k}"><components>{f"<component objectid='{k - 1}'/>" * 10}</components></object>' for k in range(2, 11)),
     '<item objectid="10"/>', "more than"),
    (SHORT.format('v1="0" v2="0"'), '<item objectid="1"/>', "<triangle> .* 'v3'"),
    (SHORT.format('v1="0" v2="0" v3="first"'), '<item objectid="1"/>', "<triangle> .*'first'"),
    (BOX, '<item objectid="1" transform="1 0 0"/>', "transform"),
    (BOX, '<item objectid="7"/>', "object '7'"),
], ids=["cycle", "ten to the ninth", "missing number", "no number", "transform", "no object"])
def test_malformed_3mf_models_are_refused_in_words(tmp_path, resources, build, reason):
    with pytest.raises(ValueError, match=f"a.3mf cannot be read as 3MF: .*{reason}"):
        load_cad(write_3mf(tmp_path / "a.3mf", resources, build))


def test_triangles_have_to_use_corners_of_the_file(tmp_path):
    write_3mf(tmp_path / "a.3mf", SHORT.format('v1="0" v2="1" v3="2"'))
    write_3mf(tmp_path / "b.3mf", SHORT.format('v1="0" v2="-1" v3="0"'))
    v, f = pm.box(1, 1, 1)
    data = trimesh.Trimesh(v, f, process=False).export(file_type="glb")
    last = np.array([f.max()], np.uint32).tobytes()
    (tmp_path / "c.glb").write_bytes(data.replace(last, np.array([900], np.uint32).tobytes()))
    for name in ("a.3mf", "b.3mf", "c.glb"):
        with pytest.raises(ValueError, match=f"{name} is damaged: a triangle has a corner that is not in the file"):
            load_cad(tmp_path / name)


def test_3mf_document_types_and_units_nobody_knows_are_refused(tmp_path):
    """Entities can multiply ("billion laughs") or name other files; 3MF does not allow them."""
    for entity in ('"&b;&b;"><!ENTITY b "ha"', 'SYSTEM "file:///etc/passwd"'):
        with pytest.raises(ValueError, match="document type"):
            load_cad(write_3mf(tmp_path / "a.3mf", BOX, head=f"<!DOCTYPE model [<!ENTITY a {entity}>]>"))
    with pytest.raises(ValueError, match="unit 'parsec'"):
        load_cad(write_3mf(tmp_path / "a.3mf", BOX, unit="parsec"))


def test_a_zip_bomb_is_not_unpacked(tmp_path, monkeypatch):
    monkeypatch.setattr(threemf, "MAX_BYTES", 1_000_000)
    path = write_3mf(tmp_path / "a.3mf", BOX + " " * 5_000_000)
    assert path.stat().st_size < 10_000
    with pytest.raises(ValueError, match="unpacks to more than 1 MB"):
        load_cad(path)


def test_models_that_would_not_fit_in_memory_are_refused(cq, tmp_path, monkeypatch):
    """Few bytes describe many parts when an assembly holds ten of another one."""
    level = cq.Assembly(cq.Workplane().box(1, 1, 1), name="box")
    for k in range(3):
        outer = cq.Assembly(name=f"level {k}")
        for j in range(10):
            outer.add(level, name=f"{k}-{j}", loc=cq.Location(cq.Vector(2 * j * 10**k, 0, 0)))
        level = outer
    level.export(str(tmp_path / "a.step"))
    ball = trimesh.creation.icosphere(subdivisions=4)
    save(tmp_path / "a.stl", (np.asarray(ball.vertices), np.asarray(ball.faces)))
    assert len(load_cad(tmp_path / "a.step").parts) == 1000
    monkeypatch.setattr(model, "MAX_PARTS", 500)
    monkeypatch.setattr(model, "MAX_TRIANGLES", 5000)
    with pytest.raises(ValueError, match="a.step has more than 500 parts"):
        load_cad(tmp_path / "a.step")
    with pytest.raises(ValueError, match="a.stl has more than 5000 triangles; simplify the mesh"):
        load_cad(tmp_path / "a.stl")


def test_corners_that_are_nowhere_are_left_out(tmp_path):
    """One broken triangle must not turn every mass and position into NaN."""
    ball = trimesh.creation.icosphere(subdivisions=3, radius=10)
    v, f = np.asarray(ball.vertices), np.asarray(ball.faces)
    corners = v[f]
    corners[7, 1] = np.nan, 0.0, 0.0
    points, triples = corners.reshape(-1, 3), np.arange(3 * len(f)).reshape(-1, 3)
    mesh = "".join('<vertex x="{}" y="{}" z="{}"/>'.format(*p) for p in points) + "</vertices><triangles>"
    mesh += "".join('<triangle v1="{}" v2="{}" v3="{}"/>'.format(*t) for t in triples)
    write_3mf(tmp_path / "a.3mf", f'<object id="1"><mesh><vertices>{mesh}</triangles></mesh></object>')
    for path in (tmp_path / "a.3mf", save(tmp_path / "a.stl", (points, triples))):
        a = load_cad(path)
        [part] = a.parts
        assert part.closed and part.volume == pytest.approx(ball.volume * 1e-9, rel=1e-3) and np.isfinite(part.mesh.vertices).all()
        assert "a: small holes in the mesh were closed" in a.warnings
    with pytest.raises(ValueError, match="a.ply contains no triangles"):
        load_cad(save(tmp_path / "a.ply", (np.full_like(v, np.nan), f)))


@pytest.mark.parametrize("suffix", ["step", "iges", "brep", "stl", "obj", "ply", "glb", "3mf"])
def test_garbage_is_not_a_cad_file(tmp_path, suffix, capfd):
    if suffix in ("step", "iges", "brep"):
        pytest.importorskip("OCP")
    path = tmp_path / f"garbage.{suffix}"
    path.write_bytes(bytes(range(256)) * 20)
    with pytest.raises(ValueError, match=f"garbage.{suffix}"):
        load_cad(path)
    assert capfd.readouterr().out == "", "the geometry kernel must not print"


def test_a_missing_kernel_names_the_extra_to_install(tmp_path, monkeypatch):
    def missing(name, package=None):
        raise ModuleNotFoundError("No module named 'OCP'", name="OCP")

    monkeypatch.setattr(importlib, "import_module", missing)
    (tmp_path / "rocket.step").write_text("ISO-10303-21;")
    with pytest.raises(ImportError, match=r"needs 'OCP'.*pip install 'ember-sim\[cad\]'"):
        load_cad(tmp_path / "rocket.step")
