"""The closed skin handed to flow solvers, and the meshes for the viewer."""

from dataclasses import replace

import numpy as np
import pytest
import trimesh

from ember_sim.aero import geometry_key
from ember_sim.geometry import build_geometry, combine_mass, component_meshes, skin_mesh
from ember_sim.geometry.fins import fin_set_mass
from ember_sim.geometry.massprops import revolved
from ember_sim.spec.materials import resolve_material
from ember_sim.spec.vehicle import (
    BodyTube, Bulkhead, FinSet, LaunchLug, MassPart, MotorMount, NoseCone, Parachute, Placement, Protuberance, RailButtons, Stage, Streamer,
    Transition,
)

SECTIONS = ["square", "rounded", "airfoil", "double_wedge"]
FINS = {
    "trapezoid": dict(tip_chord=0.05, sweep=0.04),
    "canted": dict(tip_chord=0.05, sweep=0.04, cant_deg=8.0, count=4),
    "strongly canted": dict(tip_chord=0.05, sweep=0.04, cant_deg=-20.0),
    "triangle": dict(tip_chord=0.0, sweep=0.1),
    "elliptical": dict(shape="elliptical", rotation_deg=17.0),
    "swept freeform": dict(shape="freeform", points=[(0, 0), (0.06, 0.04), (0.12, 0.06), (0.14, 0.055), (0.1, 0)]),
    "notched freeform": dict(shape="freeform", points=[(0, 0), (0.02, 0.05), (0.05, 0.02), (0.08, 0.05), (0.1, 0)], count=2),
    "on the boat-tail": dict(parent="tail", root_chord=0.05, tip_chord=0.02, sweep=0.02, span=0.03, count=4),
    "swept over the boat-tail": dict(parent="tail", root_chord=0.05, tip_chord=0.04, sweep=0.04, span=0.03),
    "over the joint": dict(parent="tail", root_chord=0.09, tip_chord=0.04, sweep=0.03, count=3),
    "on the nose": dict(parent="nose", root_chord=0.05, tip_chord=0.02, sweep=0.02, span=0.02, count=2),
}


def rocket(*parts, **nose):
    cone = NoseCone(**{**dict(name="nose", shape="haack", length=0.15, diameter=0.06, tip_radius=0.002), **nose})
    body = [cone, BodyTube(name="tube", length=0.4, diameter=0.06), Transition(name="tail", length=0.06, fore_diameter=0.06, aft_diameter=0.04)]
    return Stage(body=body, parts=list(parts))


def as_solid(m) -> trimesh.Trimesh:
    return trimesh.Trimesh(m.vertices, m.faces, process=False)


def assert_closed(solid, *, one_piece=True):
    assert solid.is_watertight and solid.is_winding_consistent and solid.volume > 0
    assert np.isfinite(solid.vertices).all() and len(np.unique(solid.faces)) == len(solid.vertices)
    assert solid.euler_number % 2 == 0, "two surfaces share a vertex"
    if one_piece:
        assert solid.body_count == 1 and solid.euler_number == 2


@pytest.mark.parametrize("section", SECTIONS)
@pytest.mark.parametrize("fins", FINS)
def test_skin_is_one_closed_solid_of_the_right_volume(fins, section):
    plain = dict(name="fins", parent="tube", root_chord=0.1, span=0.05, thickness=0.003, section=section)
    g = build_geometry([rocket(FinSet(**{**plain, **FINS[fins]}))]).geometry
    skin = as_solid(skin_mesh(g, n_theta=64))
    assert_closed(skin)
    # Body and fins separately by quadrature; the body loses what facets cut off its circles.
    body = combine_mass([revolved("", 1.0, s.z, s.r) for s in g.segments]).mass * np.sinc(2 / 64)
    fin = fin_set_mass(g.fins[0], 1.0, g.radius).mass
    assert skin.volume == pytest.approx(body + fin, rel=3e-4)
    assert skin.volume - body == pytest.approx(fin, rel=0.03)


@pytest.mark.parametrize("fins", ["trapezoid", "notched freeform", "on the boat-tail"])
def test_an_outline_may_run_either_way_around(fins):
    """Up the leading and down the trailing edge, or the other way."""
    g = build_geometry([rocket(FinSet(**{**dict(name="fins", parent="tube", root_chord=0.1, span=0.05, thickness=0.003), **FINS[fins]}))]).geometry
    turned = replace(g, fins=[replace(f, outline=np.roll(f.outline[::-1], 1, axis=0)) for f in g.fins])
    assert not np.allclose(np.roll(g.fins[0].outline[::-1], 1, axis=0), g.fins[0].outline)
    np.testing.assert_allclose(turned.fins[0].outline, g.fins[0].outline)
    assert as_solid(skin_mesh(turned)).volume == pytest.approx(as_solid(skin_mesh(g)).volume, rel=1e-9)
    assert geometry_key(turned) == geometry_key(g)


@pytest.mark.parametrize("section", SECTIONS)
@pytest.mark.parametrize("fins", FINS)
def test_drawn_fins_are_closed_solids_that_end_on_the_body(fins, section):
    stage = rocket(FinSet(**{**dict(name="fins", parent="tube", root_chord=0.1, span=0.05, thickness=0.003, section=section), **FINS[fins]}))
    b = build_geometry([stage])
    solid = as_solid(component_meshes([stage], b)["fins"])
    assert_closed(solid, one_piece=False)
    rel = 1e-9 if section == "square" else 0.02                 # flat facets make round edges slimmer
    assert solid.volume == pytest.approx(fin_set_mass(b.geometry.fins[0], 1.0, b.geometry.radius).mass, rel=rel)


@pytest.mark.parametrize("shape, param", [
    ("conical", None), ("ogive", 1.0), ("ogive", 0.4), ("elliptical", None), ("power", 0.1), ("power", 0.5), ("parabolic", 0.5), ("haack", 0.0), ("haack", 1.0),
])
def test_skin_and_components_of_every_profile_family(shape, param):
    stage = Stage(body=[
        NoseCone(name="nose", shape=shape, shape_param=param, length=0.12, diameter=0.06),
        BodyTube(name="tube", length=0.2, diameter=0.06),
        Transition(name="tail", shape=shape, shape_param=param, length=0.05, fore_diameter=0.06, aft_diameter=0.035, wall_thickness=None),
    ])
    b = build_geometry([stage])
    exact = combine_mass([revolved("", 1.0, s.z, s.r) for s in b.geometry.segments])
    skin = as_solid(skin_mesh(b.geometry))
    assert_closed(skin)
    assert skin.volume == pytest.approx(exact.mass * np.sinc(2 / 48), rel=8e-4)
    assert skin.center_mass[2] == pytest.approx(exact.cg[2], abs=2e-5)
    for name, m in component_meshes([stage], b).items():
        assert_closed(as_solid(m), one_piece=name != "tube")
        density = resolve_material(next(c.material for c in stage.body if c.name == name)).density
        assert as_solid(m).volume * density == pytest.approx(next(i.mass for i in b.items if i.name == name), rel=8e-3)


@pytest.mark.parametrize("fore, aft", [(0.06, 0.01), (0.01, 0.06)], ids=["boat-tail", "flare"])
def test_wall_that_closes_the_narrow_end(fore, aft):
    stage = Stage(body=[Transition(name="cone", length=0.1, fore_diameter=fore, aft_diameter=aft, wall_thickness=0.008)])
    b = build_geometry([stage])
    solid = as_solid(component_meshes([stage], b, n_theta=96)["cone"])
    assert_closed(solid, one_piece=False)
    assert solid.volume * resolve_material("cardboard").density == pytest.approx(b.items[0].mass, rel=2e-3)
    np.testing.assert_allclose(solid.center_mass, b.items[0].cg, atol=2e-5)


def test_skin_converges_to_the_quadrature():
    g = build_geometry([rocket(FinSet(name="fins", parent="tube", root_chord=0.1, span=0.05, count=4))]).geometry
    parts = [revolved("", 1.0, s.z, s.r) for s in g.segments] + [fin_set_mass(g.fins[0], 1.0, g.radius)]
    exact = combine_mass(parts)
    errors = []
    for n in (48, 96, 192):
        solid = as_solid(skin_mesh(g, n_theta=n))
        errors.append((1 - solid.volume / exact.mass, np.abs(solid.moment_inertia / exact.inertia[0, 0] - exact.inertia / exact.inertia[0, 0]).max()))
        np.testing.assert_allclose(solid.center_mass, exact.cg, atol=1e-4)
    ratio = np.divide(errors[:-1], errors[1:])
    assert errors[0][0] == pytest.approx(2.9e-3, rel=0.1), "1 - sin(x) / x with x = 2 pi / 48"
    assert np.all((ratio > 3.5) & (ratio < 4.5)), "second order in the facet angle"


def test_groups_name_every_face():
    canards = FinSet(name="canards", parent="tube", root_chord=0.04, tip_chord=0.02, span=0.03, placement=Placement(anchor="fore"))
    g = build_geometry([rocket(FinSet(name="fins", parent="tube", count=3), canards)]).geometry
    m = skin_mesh(g, n_theta=60)
    assert set(m.groups) == {"nose", "tube", "tail", "fins", "canards", "base"}
    ranges = sorted(m.groups.values())
    assert ranges[0][0] == 0 and ranges[-1][1] == len(m.faces) and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    centre = m.vertices[m.faces].mean(axis=1)
    where = {name: centre[a:b] for name, (a, b) in m.groups.items()}
    assert np.abs(where["base"][:, 2]).max() < 1e-12
    assert where["nose"][:, 2].min() > 0.46 and where["tail"][:, 2].max() < 0.06
    assert np.hypot(*where["fins"][:, :2].T).min() > 0.0298 and np.hypot(*where["tube"][:, :2].T).max() < 0.0301
    solid = as_solid(m)
    a, b = m.groups["base"]
    assert solid.area_faces[a:b].sum() == pytest.approx(np.pi * 0.02**2 * np.sinc(2 / 60))


def test_positive_cant_spins_the_rocket_about_plus_z():
    """Impact pressure of air streaming toward -z, on the side of each face that it hits."""
    roll = {}
    for cant in (-5.0, 0.0, 5.0):
        g = build_geometry([rocket(FinSet(name="fins", parent="tube", count=4, cant_deg=cant))]).geometry
        solid = as_solid(skin_mesh(g))
        n, a = solid.face_normals, solid.area_faces
        force = -n * (np.maximum(n[:, 2], 0.0) ** 2 * a)[:, None]
        roll[cant] = np.cross(solid.triangles_center, force)[:, 2].sum()
    assert roll[5.0] > 0 and roll[-5.0] == pytest.approx(-roll[5.0], rel=1e-3) and abs(roll[0.0]) < 1e-6 * roll[5.0]


def test_first_fin_is_at_the_given_roll_angle():
    g = build_geometry([rocket(FinSet(name="fins", parent="tube", count=1, rotation_deg=70.0, span=0.05))]).geometry
    m = skin_mesh(g)
    tip = m.vertices[np.argmax(np.hypot(m.vertices[:, 0], m.vertices[:, 1]))]
    assert np.degrees(np.arctan2(tip[1], tip[0])) == pytest.approx(70.0, abs=2.0) and np.hypot(tip[0], tip[1]) == pytest.approx(0.08, rel=1e-3)


def test_bodies_with_steps_and_flat_fronts():
    stages = [Stage(body=[NoseCone(name="nose", length=0.1, diameter=0.05), BodyTube(name="thin", length=0.2, diameter=0.04)]),
              Stage(name="booster", body=[BodyTube(name="thick", length=0.2, diameter=0.06)])]
    m = skin_mesh(build_geometry(stages).geometry)
    solid = as_solid(m)
    assert_closed(solid)
    exact = np.pi * np.sinc(2 / 48) * (0.02**2 * 0.2 + 0.03**2 * 0.2)
    assert solid.volume - as_solid(skin_mesh(build_geometry([Stage(body=stages[0].body[:1])]).geometry)).volume == pytest.approx(exact, rel=2e-3)
    flat = as_solid(skin_mesh(build_geometry(stages[1:]).geometry))
    assert_closed(flat)
    assert flat.volume == pytest.approx(np.pi * 0.03**2 * 0.2 * np.sinc(2 / 48))


def test_a_length_in_the_wrong_unit_does_not_fill_the_memory():
    """Fins of 40 m on a tube of 60 mm would be a billion triangles as large as those of the tube, and a tube of 4 km has too many rings."""
    stage = rocket(FinSet(name="fins", parent="tube", root_chord=40.0, tip_chord=20.0, span=30.0, sweep=10.0))
    fins = component_meshes([stage], build_geometry([stage]))["fins"]
    skin = skin_mesh(build_geometry([Stage(body=[BodyTube(name="tube", length=4000.0, diameter=0.06)])]).geometry)
    assert max(len(fins.faces), len(skin.faces)) < 1_000_000
    assert as_solid(fins).is_watertight and as_solid(skin).is_watertight


def test_skin_survives_single_precision_stl(tmp_path):
    g = build_geometry([rocket(FinSet(name="fins", parent="tube", section="airfoil", cant_deg=1.0))]).geometry
    solid = as_solid(skin_mesh(g))
    solid.export(tmp_path / "skin.stl")
    again = trimesh.load(tmp_path / "skin.stl")
    assert again.is_watertight and again.volume == pytest.approx(solid.volume, rel=1e-5)


def test_component_meshes_cover_everything():
    stage = rocket(
        FinSet(name="fins", parent="tube", section="rounded", cant_deg=3.0),
        LaunchLug(name="lug", parent="tube"),
        RailButtons(name="buttons", parent="tube", spacing=0.2),
        Protuberance(name="camera", parent="tube", frontal_area=3e-4),
        Bulkhead(name="ring", parent="tube", thickness=0.003, diameter=0.058, inner_diameter=0.03),
        Parachute(name="chute", parent="tube"),
        Streamer(name="streamer", parent="tube"),
        MassPart(name="battery", kind="battery", parent="tube", mass=0.05, length=0.05, diameter=0.02, offset_xy=(0.01, -0.005)),
        MassPart(name="point", parent="nose", mass=0.01),
        shoulder_length=0.03, shoulder_diameter=0.057,
    )
    cluster = MotorMount(name="main", motor="Estes F15", station=-0.01, positions=[(0.015, 0.0), (-0.015, 0.0)], cant_deg=4.0)
    stage = stage.model_copy(update={"motors": [cluster, MotorMount(name="unknown", motor="No such motor")]})
    b = build_geometry([stage])
    meshes = component_meshes([stage], b)
    assert set(meshes) == {*b.stations, "main"}
    for name, m in meshes.items():
        solid = as_solid(m)
        assert_closed(solid, one_piece=False)
        if name in b.stations and name not in ("point", "streamer", "fins", "nose"):
            assert solid.bounds[:, 2] == pytest.approx(b.stations[name], abs=1e-9)
    battery = as_solid(meshes["battery"])
    np.testing.assert_allclose(battery.center_mass, next(i.cg for i in b.items if i.name == "battery"), atol=1e-12)
    motor = as_solid(meshes["main"])
    assert motor.body_count == 2 and motor.volume == pytest.approx(2 * np.pi / 4 * 0.029**2 * 0.114 * np.sinc(2 / 48))
    # Outward cant splays the nozzles: the forward ends lean to the centreline.
    v = meshes["main"].vertices
    front, back = v[v[:, 2] > 0.09], v[v[:, 2] < 0.0]
    assert np.abs(front[:, 0]).max() < np.abs(back[:, 0]).max() - 0.005


@pytest.mark.slow
def test_volumes_agree_with_opencascade():
    """The same rocket as an exact solid: a revolved arc united with four canted plates."""
    cq = pytest.importorskip("cadquery")
    length, radius, tube, cant = 0.15, 0.03, 0.4, 5.0
    fins = FinSet(count=4, root_chord=0.1, tip_chord=0.05, span=0.05, sweep=0.04, thickness=0.003, cant_deg=cant, placement=Placement(offset=0.02))
    b = build_geometry([Stage(body=[NoseCone(length=length, diameter=2 * radius), BodyTube(length=tube, diameter=2 * radius)], parts=[fins])])
    rho = (radius**2 + length**2) / (2 * radius)
    halfway = np.sqrt(rho**2 - (length / 2) ** 2) - (rho - radius)
    mm = lambda *p: tuple(1000.0 * c for c in p)  # noqa: E731
    outline = cq.Workplane("XZ").lineTo(*mm(radius, 0)).lineTo(*mm(radius, tube)).threePointArc(mm(halfway, tube + length / 2), mm(0, tube + length)).close()
    body = outline.revolve(360, (0, 0, 0), (0, 1, 0))
    corners = [(0.01, 0.12), (0.03, 0.12), (0.08, 0.08), (0.08, 0.03), (0.03, 0.02), (0.01, 0.02)]
    fin = cq.Workplane("XZ").polyline([mm(*c) for c in corners]).close().extrude(1.5, both=True).rotate((0, 0, 70), (1, 0, 70), -cant)
    whole = body
    for k in range(4):
        whole = whole.union(fin.rotate((0, 0, 0), (0, 0, 1), 90 * k))
    exact, exact_body = whole.val().Volume() * 1e-9, body.val().Volume() * 1e-9
    g = b.geometry
    assert sum(revolved("", 1.0, s.z, s.r).mass for s in g.segments) == pytest.approx(exact_body, rel=1e-5)
    # The quadrature ends the plates on the body line at mid-thickness, which is 0.05 percent short.
    assert fin_set_mass(g.fins[0], 1.0, g.radius).mass == pytest.approx(exact - exact_body, rel=8e-4)
    skin = as_solid(skin_mesh(g, n_theta=192))
    assert skin.volume / np.sinc(2 / 192) == pytest.approx(exact, rel=5e-5)
    assert skin.center_mass[2] == pytest.approx(whole.val().Center().z * 1e-3, abs=1e-5)
