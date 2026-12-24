"""Assembly of stages: positions, overrides, records for drag and recovery, warnings."""

import re

import numpy as np
import pytest
import trimesh
from pydantic import ValidationError

from ember_sim.aero.database import geometry_key
from ember_sim.geometry import build_geometry, combine_mass, component_meshes, component_names
from ember_sim.geometry.parts import streamer_cd
from ember_sim.spec.materials import FINISHES, resolve_material
from ember_sim.spec.vehicle import (
    BodyTube, Bulkhead, FinSet, InnerTube, LaunchLug, MassPart, MeasuredMass, NoseCone, Parachute, Placement, Protuberance, RailButtons, Stage,
    Streamer, Transition,
)


def body(**tube):
    return [
        NoseCone(name="nose", length=0.2, diameter=0.06, shoulder_length=0.04, shoulder_diameter=0.057, tip_radius=0.004, material="pla"),
        BodyTube(name="tube", length=0.6, diameter=0.06, wall_thickness=0.0015, material="fiberglass", **tube),
        Transition(name="tail", length=0.08, fore_diameter=0.06, aft_diameter=0.04, shape="ogive", material="pla"),
    ]


def build(*parts, **stage):
    return build_geometry([Stage(**{"body": body(), "parts": list(parts), **stage})])


def test_body_is_stacked_from_the_tail():
    b = build()
    assert b.stations == {"tail": (0.0, 0.08), "tube": (0.08, pytest.approx(0.68)), "nose": (pytest.approx(0.68), pytest.approx(0.88))}
    g = b.geometry
    assert [(s.name, s.kind) for s in g.segments] == [("tail", "transition"), ("tube", "tube"), ("nose", "nose")]
    assert (g.length, g.ref_diameter, g.base_radius) == (pytest.approx(0.88), pytest.approx(0.06), pytest.approx(0.02))
    np.testing.assert_allclose(g.radius([0.0, 0.08, 0.5, 0.88, 0.9]), [0.02, 0.03, 0.03, 0.0, 0.0], atol=1e-12)
    for s in g.segments:
        assert np.all(np.diff(s.z) > 0) and s.roughness == FINISHES["regular_paint"]
    assert (g.segments[2].shape, g.segments[2].shape_param, g.segments[2].tip_radius) == ("ogive", 1.0, 0.004)
    assert [i.name for i in b.items] == ["nose", "tube", "tail"] and b.warnings == [] and b.stage_offsets == [0.0]


@pytest.mark.parametrize("anchor, z", [("aft", 0.08), ("middle", 0.33), ("fore", 0.58)])
def test_placement_aligns_the_same_edges_and_shifts_toward_the_nose(anchor, z):
    part = MassPart(name="box", parent="tube", mass=0.1, length=0.1, diameter=0.04, placement=Placement(anchor=anchor, offset=0.02))
    b = build(part)
    assert b.stations["box"] == pytest.approx((z + 0.02, z + 0.12))
    assert b.items[-1].cg[2] == pytest.approx(z + 0.07)


def test_parts_without_a_parent_sit_on_the_aft_most_component():
    assert build(MassPart(name="box", mass=0.1, length=0.02)).stations["box"] == pytest.approx((0.0, 0.02))


def test_whole_rocket_matches_an_independent_integration_of_its_parts():
    parts = [
        FinSet(name="fins", parent="tube", count=3, cant_deg=2.0, section="airfoil", placement=Placement(offset=0.01)),
        LaunchLug(name="lug", parent="tube", count=2),
        InnerTube(name="motor tube", length=0.2, diameter=0.031),
        Bulkhead(name="rings", parent="tube", thickness=0.004, diameter=0.057, inner_diameter=0.031, count=2, spacing=0.1),
    ]
    b = build(*parts)
    solids = []
    for name, m in component_meshes([Stage(body=body(), parts=parts)], b, n_theta=240).items():
        solid = trimesh.Trimesh(m.vertices, m.faces, process=False)
        material = next(c for c in [*body(), *parts] if c.name == name).material
        solid.density = resolve_material(material).density
        solids.append(type(b.airframe)(name, solid.mass, solid.center_mass, solid.moment_inertia))
    total = combine_mass(solids)
    assert total.mass == pytest.approx(b.airframe.mass, rel=4e-4)
    np.testing.assert_allclose(total.cg, b.airframe.cg, atol=2e-5)
    np.testing.assert_allclose(total.inertia, b.airframe.inertia, rtol=4e-4, atol=1e-9)


def test_fins_under_a_step_stand_on_their_own_tube():
    body = [BodyTube(name="wide", length=0.3, diameter=0.08), BodyTube(name="thin", length=0.1, diameter=0.05)]
    b = build(FinSet(name="fins", root_chord=0.1), body=body)
    assert b.geometry.fins[0].body_radius == pytest.approx(0.025)
    single = build(FinSet(name="fins", root_chord=0.1), body=body[1:])
    np.testing.assert_allclose(b.items[-1].inertia, single.items[-1].inertia, rtol=1e-6, atol=1e-15)


@pytest.mark.parametrize("thin, wide", [(0.05, 0.4), (0.1, 0.7), (0.3, 0.6), (0.7, 0.1)])
def test_a_step_in_diameter_is_sharp_whatever_the_rounding_of_its_station(thin, wide):
    """0.05 + 0.4 - 0.4 is less than 0.05: the tubes overlap by rounding."""
    b = build(FinSet(name="fins", root_chord=0.02), body=[BodyTube(name="wide", length=wide, diameter=0.08), BodyTube(name="thin", length=thin, diameter=0.05)])
    z = np.array([0.01, 0.5, 0.99])
    np.testing.assert_allclose(b.geometry.radius(z * thin), 0.025, rtol=1e-12)
    np.testing.assert_allclose(b.geometry.radius(thin + z * wide), 0.04, rtol=1e-12)
    assert b.geometry.fins[0].body_radius == pytest.approx(0.025)


@pytest.mark.parametrize("offset", [-0.05, -0.2, 0.33, 0.4], ids=["partly behind", "all behind", "partly ahead", "all ahead"])
def test_fins_past_the_end_of_a_tube_stand_at_its_radius(offset):
    tube = [BodyTube(name="tube", length=0.3, diameter=0.06)]
    fins = FinSet(name="fins", count=4, placement=Placement(offset=offset))
    b, inside = build(fins, body=tube), build(fins.model_copy(update={"placement": Placement(offset=0.1)}), body=tube)
    f = b.geometry.fins[0]
    assert (f.body_radius, f.outline.tolist()) == (pytest.approx(0.03), inside.geometry.fins[0].outline.tolist())
    np.testing.assert_allclose(b.items[-1].inertia, inside.items[-1].inertia, rtol=1e-9, atol=1e-15)
    assert any("past the end of 'tube'" in w for w in b.warnings)


def test_a_motor_tube_may_stick_out_of_the_tail():
    tube = InnerTube(name="motor tube", length=0.1, diameter=0.031, placement=Placement(offset=-0.01))
    b = build(tube)
    assert b.warnings == [] and b.stations["motor tube"] == pytest.approx((-0.01, 0.09))


# --- overrides ----------------------------------------------------------------------------


def test_component_overrides():
    plain, weighed = build().items[1], build_geometry([Stage(body=body(mass_override=0.5, cg_override=0.25))]).items[1]
    assert weighed.mass == 0.5 and weighed.cg[2] == pytest.approx(0.08 + 0.25)
    np.testing.assert_allclose(weighed.inertia, plain.inertia * 0.5 / plain.mass)


def test_measured_airframe_replaces_the_sum():
    computed = build()
    m = MeasuredMass(mass=2.0, cg=(0.001, -0.002, 0.4), inertia=(0.1, 0.11, 0.002), products=(1e-4, 2e-4, 3e-4))
    b = build(measured=m)
    assert b.airframe.mass == 2.0 and b.airframe.cg.tolist() == [0.001, -0.002, 0.4]
    np.testing.assert_array_equal(b.airframe.inertia, [[0.1, 1e-4, 2e-4], [1e-4, 0.11, 3e-4], [2e-4, 3e-4, 0.002]])
    assert [i.mass for i in b.items] == [i.mass for i in computed.items], "the breakdown stays as computed"
    scaled = build(measured=MeasuredMass(mass=2.0, cg=(0, 0, 0.4))).airframe
    np.testing.assert_allclose(scaled.inertia, computed.airframe.inertia * 2.0 / computed.airframe.mass)


def test_impossible_measurements():
    with pytest.raises(ValueError, match="'sustainer'.*not positive definite"):
        build(measured=MeasuredMass(mass=1.0, cg=(0, 0, 0.4), inertia=(0.1, 0.1, 0.002), products=(0.0, 0.05, 0.0)))
    warnings = build(measured=MeasuredMass(mass=0.1, cg=(0, 0, 1.4), inertia=(0.0001, 0.0001, 0.002))).warnings
    for text in ("no rigid body", "times smaller than the components suggest", "components weigh", "CG lies outside"):
        assert any(text in w for w in warnings), text
    weightless = [BodyTube(name="tube", length=0.3, diameter=0.06, mass_override=0.0)]
    with pytest.raises(ValueError, match="'sustainer': give 'inertia'"):
        build(body=weightless, measured=MeasuredMass(mass=1.0, cg=(0, 0, 0.1)))


# --- several stages -----------------------------------------------------------------------


def two_stages():
    fins = FinSet(name="fins", count=4)
    chute = Parachute(name="chute", parent="tube")
    return [
        Stage(name="upper", body=body(), parts=[fins, chute]),
        Stage(name="booster", body=[BodyTube(name="tube", length=0.3, diameter=0.04)], parts=[fins, MassPart(name="ballast", mass=0.2)],
              measured=MeasuredMass(mass=0.4, cg=(0, 0, 0.1), inertia=(0.002, 0.002, 0.0002))),
    ]


def test_stages_stand_on_each_other():
    stages = two_stages()
    b, upper = build_geometry(stages), build_geometry(stages[:1])
    assert b.stage_offsets == [pytest.approx(0.3), 0.0] and b.geometry.length == pytest.approx(1.18)
    upper_names, booster_names = component_names(stages)
    assert upper_names == {n: n for n in ("nose", "tube", "tail", "fins", "chute")}
    assert booster_names == {"tube": "booster/tube", "fins": "booster/fins", "ballast": "ballast"}
    assert b.stations["booster/tube"] == (0.0, pytest.approx(0.3)) and b.stations["tail"] == pytest.approx((0.3, 0.38))
    assert [f.name for f in b.geometry.fins] == ["fins", "booster/fins"]
    m = upper.airframe.mass
    assert b.airframe.mass == pytest.approx(m + 0.4)
    assert b.airframe.cg[2] == pytest.approx((m * (upper.airframe.cg[2] + 0.3) + 0.4 * 0.1) / (m + 0.4))
    assert set(upper.stations) < set(b.stations), "dropping the booster must not rename anything"
    assert geometry_key(b.geometry) == geometry_key(build_geometry(two_stages()).geometry) != geometry_key(upper.geometry)


# --- records for other models -------------------------------------------------------------


def test_parts_on_the_outside():
    b = build(
        FinSet(name="fins", parent="tube", count=4, rotation_deg=10.0),
        LaunchLug(name="lug", parent="tube", diameter=0.006, wall_thickness=0.0005, length=0.03, count=2),
        RailButtons(name="buttons", parent="tube", diameter=0.01, height=0.008, spacing=0.3, mass=0.004, placement=Placement(offset=0.05)),
        Protuberance(name="camera", parent="tube", frontal_area=4e-4, length=0.03, cd=0.7, angle_deg=200.0, mass=0.03),
    )
    lug, buttons, camera = b.geometry.drag_items
    between_fins = np.radians(10.0 + 45.0)
    assert (lug.kind, buttons.kind, camera.kind) == ("launch_lug", "rail_button", "protuberance")
    np.testing.assert_allclose(lug.lateral, 0.033 * np.array([np.cos(between_fins), np.sin(between_fins)]))
    assert lug.cd is None and lug.frontal_area == pytest.approx(2 * np.pi / 4 * 0.006**2)
    assert (lug.inner_diameter, lug.outer_diameter, lug.length) == pytest.approx((0.005, 0.006, 0.03))
    assert buttons.frontal_area == pytest.approx(2 * 0.01 * 0.008) and buttons.z == pytest.approx(0.08 + 0.05 + 0.155)
    assert np.hypot(*buttons.lateral) == pytest.approx(0.034)
    assert (camera.frontal_area, camera.cd) == (4e-4, 0.7) and np.arctan2(*camera.lateral[::-1]) == pytest.approx(np.radians(200.0 - 360.0))
    pair = next(i for i in b.items if i.name == "buttons")
    assert pair.mass == pytest.approx(0.004) and pair.cg[2] == pytest.approx(buttons.z)
    assert pair.inertia[0, 0] == pytest.approx(0.004 * 0.15**2, rel=1e-3)


def test_lugs_and_buttons_stand_where_they_are_told_to():
    side = dict(parent="tube", angle_deg=100.0)
    b = build(FinSet(name="fins", parent="tube", count=4), RailButtons(name="buttons", spacing=0.3, **side),
              LaunchLug(name="lug", diameter=0.006, length=0.03, count=3, spacing=0.2, placement=Placement(offset=0.05), **side))
    assert b.stations["lug"] == pytest.approx((0.13, 0.56))
    for item in b.geometry.drag_items:
        assert np.degrees(np.arctan2(*item.lateral[::-1])) == pytest.approx(100.0)
    lugs, joined = (next(i for i in c.items if i.name == "lug") for c in (b, build(LaunchLug(name="lug", parent="tube", diameter=0.006, length=0.03, count=3))))
    assert lugs.mass == pytest.approx(joined.mass) and lugs.cg[2] == pytest.approx(0.345)
    assert lugs.inertia[0, 0] - joined.inertia[0, 0] == pytest.approx(lugs.mass * 2 / 3 * (0.2**2 - 0.03**2))


def test_recovery_devices():
    b = build(
        Parachute(name="main", parent="tube", diameter=0.8, cd=1.5, spill_hole=0.1, mass=0.05, placement=Placement(anchor="fore", offset=-0.05)),
        Streamer(name="streamer", parent="tube", length=1.2, width=0.06, mass=0.008),
    )
    main, streamer = b.recovery
    assert main.cd_area == pytest.approx(1.5 * np.pi / 4 * (0.8**2 - 0.1**2))
    assert (main.diameter, main.z_attach, main.mass) == (0.8, pytest.approx(0.63), 0.05)
    assert streamer.cd_area == pytest.approx(streamer_cd(1.2, 0.008 / 0.072) * 0.072)
    assert streamer.fill_constant * streamer.diameter == pytest.approx(1.2), "open after travelling its own length"
    given = build(Streamer(name="s", parent="tube", length=1.2, width=0.06, cd=0.2)).recovery[0]
    assert given.cd_area == pytest.approx(0.2 * 0.072)


# Width, length (m), surface density (kg/m^2), measured and estimated C_D A in 1e-3 m^2: the validation table in the streamer
# appendix of S. Niskanen, OpenRocket technical documentation.
@pytest.mark.parametrize("width, length, density, measured, estimate", [
    (0.07, 0.21, 0.021, 0.99, 1.26), (0.07, 0.49, 0.041, 1.81, 2.23), (0.08, 0.24, 0.010, 0.89, 1.12),
    (0.06, 0.70, 0.020, 1.78, 1.49), (0.06, 0.50, 0.024, 1.27, 1.43),
])
def test_streamer_drag_matches_the_published_estimates(width, length, density, measured, estimate):
    area = streamer_cd(length, density) * width * length * 1e3
    assert area == pytest.approx(estimate, abs=0.006)
    assert area == pytest.approx(measured, rel=0.28)


# --- mistakes -----------------------------------------------------------------------------


@pytest.mark.parametrize("wrong", [float("nan"), float("inf")])
def test_numbers_that_are_not_finite_are_refused(wrong):
    """YAML has both (.nan, .inf), and one of them would turn the whole vehicle into NaN."""
    with pytest.raises(ValidationError, match="finite"):
        Placement(offset=wrong)
    with pytest.raises(ValidationError, match="finite"):
        MassPart(mass=0.1, cg_override=wrong)
    with pytest.raises(ValidationError, match="finite"):
        BodyTube(length=wrong if wrong > 0 else 0.1, diameter=wrong)


@pytest.mark.parametrize("color, valid", [("#F80A1b", True), ("red", False), ("#f80", False)])
def test_colours_are_given_as_six_digits(color, valid):
    """The writers of STEP and OpenRocket files take them apart."""
    if valid:
        assert BodyTube(length=0.1, diameter=0.1, color=color).color == color
    else:
        with pytest.raises(ValidationError, match="color"):
            BodyTube(length=0.1, diameter=0.1, color=color)


@pytest.mark.parametrize("part, text", [
    (dict(placement=Placement(offset=-3.0)), "reaches 3000.0 mm past the tail"),
    (dict(placement=Placement(offset=-0.031)), "reaches 31.0 mm past the tail"),
    (dict(placement=Placement(offset=-0.029)), None),
    (dict(parent="nose", placement=Placement(anchor="fore")), None),
    (dict(parent="nose", placement=Placement(anchor="fore", offset=0.01)), "reaches 10.0 mm past the front of the airframe"),
    (dict(length=0.9), "is longer (900.0 mm) than the whole airframe (880.0 mm)"),
    (dict(cg_override=250.0), "its CG is 249120.0 mm ahead of the nose; check its cg_override, which is in metres"),
])
def test_a_part_that_does_not_fit_into_the_rocket_is_pointed_out(part, text):
    """Only motor tubes and the like may stick out of the tail a little, up to half a calibre."""
    b = build(MassPart(**{"name": "box", "mass": 0.1, "length": 0.1, "parent": "tail", **part}))
    assert b.warnings == ([] if text is None else [f"'box': {text}"])


# --- warnings -----------------------------------------------------------------------------


def nose(**kw):
    return NoseCone(**{**dict(name="nose", length=0.1, diameter=0.06), **kw})


TUBE = BodyTube(name="tube", length=0.3, diameter=0.06)


@pytest.mark.parametrize("stage, text", [
    (dict(body=[nose(diameter=0.05), TUBE]), "diameter steps from 50.0 mm at 'nose' to 60.0 mm at 'tube'"),
    (dict(body=[nose(), BodyTube(name="rod", length=0.3, diameter=0.06, wall_thickness=0.04)]), "'rod': the wall .* thicker than the radius"),
    (dict(body=[TUBE]), "no nose cone; 'tube' ends in a flat face"),
    (dict(body=[TUBE, nose()]), "'nose': a nose cone has to be the foremost"),
    (dict(body=[nose(shoulder_length=0.03, shoulder_diameter=0.06), TUBE]), "'nose': the shoulder .* does not fit into 'tube'"),
    (dict(body=[nose(shoulder_length=0.03), TUBE]), "'nose': the shoulder has no diameter"),
    (dict(parts=[FinSet(name="fins", root_chord=0.1)]), r"'fins': the root chord \(100.0 mm\) is longer than 'tail' \(80.0 mm\)"),
    (dict(parts=[FinSet(name="fins", root_chord=0.05, placement=Placement(offset=-0.02))]), "'fins': the root chord reaches 20.0 mm past the end of 'tail'"),
    (dict(parts=[Bulkhead(name="ring", parent="tube", thickness=0.003, diameter=0.07)]), "'ring': reaches 35.0 mm from the axis, .* only 30.0 mm"),
    (dict(parts=[Bulkhead(name="rings", parent="tube", thickness=0.003, diameter=0.05, count=2)]), "'rings': its 2 rings are in the same place; set 'spacing'"),
])
def test_warnings(stage, text):
    warnings = build_geometry([Stage(**{"body": body(), **stage})]).warnings
    assert any(re.search(text, w) for w in warnings), warnings


@pytest.mark.parametrize("centre, diameter, fits", [
    (0.0305, 0.003, True), (0.042, 0.024, True), (0.02, 0.03, False), (0.1, 0.03, False),
], ids=["fin fillet", "tube fin", "through the wall", "clear of the rocket"])
def test_a_part_may_lie_against_the_outside(centre, diameter, fits):
    """Fillets and tube fins of an OpenRocket design become such parts."""
    b = build(MassPart(name="part", parent="tube", mass=0.01, length=0.1, diameter=diameter, offset_xy=(0.0, centre)))
    assert (not b.warnings) == fits, b.warnings
