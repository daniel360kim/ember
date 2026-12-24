"""Exported designs, read back by Ember's importer and by OpenRocket itself.

The tests that ask OpenRocket need EMBER_OPENROCKET_JAR.
"""

import copy
import hashlib
import math
import struct
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from ember_sim.environment.wind import mean_wind
from ember_sim.geometry.build import build_geometry
from ember_sim.io.ork import load_ork
from ember_sim.io.ork_write import save_ork
from ember_sim.propulsion import resolve_motor
from ember_sim.spec import EnvironmentSpec, LaunchSpec, VehicleSpec
from ember_sim.validation import openrocket as oracle

EXAMPLES = ("atlas", "calisto", "sparrow")
# Two stages with one of every component, most of them in a place or with a value that the file format has its own way of writing.
SUSTAINER = {
    "name": "sustainer",
    "body": [
        {"type": "nose_cone", "name": "nose", "shape": "ogive", "shape_param": 0.7, "length": 0.2, "diameter": 0.08, "shoulder_length": 0.05,
         "shoulder_diameter": 0.075, "material": "pla", "finish": "smooth_paint", "color": "#FF8000"},
        {"type": "body_tube", "name": "tube", "length": 0.6, "diameter": 0.08, "wall_thickness": 0.0015, "material": "fiberglass", "comment": "rolled <by hand> & sanded"},
        {"type": "transition", "name": "flare", "shape": "haack", "shape_param": 0.2, "length": 0.1, "fore_diameter": 0.08, "aft_diameter": 0.1,
         "wall_thickness": None, "material": "balsa"}],
    "parts": [
        {"type": "fin_set", "name": "canards", "parent": "tube", "count": 4, "root_chord": 0.05, "tip_chord": 0.02, "span": 0.03, "sweep": 0.02, "cant_deg": 1.5,
         "rotation_deg": 20, "section": "airfoil", "placement": {"anchor": "fore", "offset": -0.1}},
        {"type": "launch_lug", "name": "lugs", "parent": "tube", "count": 2, "length": 0.03, "placement": {"anchor": "middle", "offset": 0.05}},
        {"type": "inner_tube", "name": "motor tube", "parent": "tube", "length": 0.15, "diameter": 0.031, "wall_thickness": 0.0009,
         "placement": {"anchor": "aft", "offset": 0.02}},
        {"type": "bulkhead", "name": "rings", "parent": "tube", "thickness": 0.004, "diameter": 0.077, "inner_diameter": 0.031, "count": 2, "spacing": 0.1,
         "placement": {"anchor": "aft", "offset": 0.03}},
        {"type": "bulkhead", "name": "plate", "parent": "tube", "thickness": 0.005, "diameter": 0.077, "placement": {"anchor": "middle"}},
        {"type": "mass", "name": "computer", "parent": "nose", "kind": "avionics", "mass": 0.05, "length": 0.06, "diameter": 0.03, "offset_xy": [0.01, -0.005],
         "placement": {"anchor": "aft", "offset": 0.01}},
        {"type": "parachute", "name": "main", "parent": "tube", "diameter": 0.9, "cd": 1.5, "spill_hole": 0.1, "mass": 0.04, "placement": {"anchor": "fore", "offset": -0.02},
         "trigger": {"event": "altitude", "altitude": 120, "delay": 0.5}},
        {"type": "streamer", "name": "streamer", "parent": "tube", "length": 1.2, "width": 0.06, "mass": 0.01, "placement": {"anchor": "fore", "offset": -0.15},
         "trigger": {"event": "burnout", "delay": 6.0}},
        {"type": "parachute", "name": "drogue", "parent": "tube", "diameter": 0.3, "mass": 0.01, "placement": {"anchor": "fore", "offset": -0.25},
         "trigger": {"event": "burnout", "delay": 7.5}}],
    "motors": [{"name": "upper", "motor": "Estes F15", "station": 0.115, "ignition": {"event": "burnout", "delay": 1.0}}],
}
BOOSTER = {
    "name": "booster",
    "body": [
        {"type": "body_tube", "name": "booster tube", "length": 0.5, "diameter": 0.1, "wall_thickness": 0.002, "material": "cardboard"},
        {"type": "transition", "name": "tail", "shape": "conical", "length": 0.08, "fore_diameter": 0.1, "aft_diameter": 0.07, "material": "petg"}],
    "parts": [
        {"type": "fin_set", "name": "fins", "parent": "tail", "count": 3, "root_chord": 0.07, "tip_chord": 0.04, "span": 0.08, "sweep": 0.05, "thickness": 0.004,
         "placement": {"anchor": "aft", "offset": 0.005}},
        {"type": "fin_set", "name": "round fins", "parent": "booster tube", "count": 3, "shape": "elliptical", "root_chord": 0.1, "span": 0.05, "rotation_deg": 60,
         "placement": {"anchor": "aft", "offset": 0.05}},
        {"type": "fin_set", "name": "drawn fin", "parent": "booster tube", "count": 1, "shape": "freeform", "points": [[0, 0], [0.03, 0.05], [0.05, 0.02], [0.08, 0]],
         "rotation_deg": -45, "placement": {"anchor": "fore", "offset": -0.01}},
        {"type": "rail_buttons", "name": "buttons", "parent": "booster tube", "spacing": 0.2, "mass": 0.006, "placement": {"anchor": "aft", "offset": 0.1}},
        {"type": "protuberance", "name": "camera", "parent": "booster tube", "frontal_area": 0.0004, "cd": 0.8, "length": 0.04, "angle_deg": 100, "mass": 0.02,
         "placement": {"anchor": "middle", "offset": 0.1}},
        {"type": "mass", "name": "ballast", "parent": "booster tube", "mass": 0.1, "mass_override": 0.12, "length": 0.05, "diameter": 0.05, "cg_override": 0.01,
         "placement": {"anchor": "fore", "offset": -0.1}}],
    "motors": [{"name": "cluster", "motor": "Estes F15", "station": -0.01, "positions": [[0.025, 0.0], [-0.0125, 0.0216506], [-0.0125, -0.0216506]]}],
    "separation": {"event": "burnout", "delay": 0.3},
}
MEASURED = ({"mass": 1.1, "cg": [0, 0, 0.42], "inertia": [0.06, 0.06, 0.002]}, {"mass": 0.6, "cg": [0, 0, 0.25]})


def two_stages(measured: bool = False) -> VehicleSpec:
    stages = [s | ({"measured": m} if measured else {}) for s, m in zip((SUSTAINER, BOOSTER), MEASURED)]
    return VehicleSpec.model_validate({"name": "Two stages", "stages": stages})


def sparrow(root, **stage) -> dict:
    """The one-stage example as a dictionary, with values of its stage replaced."""
    spec = VehicleSpec.from_yaml(root / "configs/vehicles/sparrow.yaml").model_dump(by_alias=True)
    spec["stages"][0].update(stage)
    return spec


def written(spec: dict | VehicleSpec, folder, **launch):
    """The path of the exported design, and what was said to be lost."""
    path = folder / "rocket.ork"
    return path, save_ork(spec if isinstance(spec, VehicleSpec) else VehicleSpec.model_validate(spec), path, **launch)


# --- read back by the importer ------------------------------------------------------------


@pytest.mark.parametrize("name", [*EXAMPLES, "two stages"])
def test_the_importer_reads_the_same_rocket(name, root, tmp_path):
    spec = two_stages() if name == "two stages" else VehicleSpec.from_yaml(root / f"configs/vehicles/{name}.yaml")
    again = load_ork(written(spec, tmp_path)[0])
    ours, theirs = build_geometry(spec.stages), build_geometry(again.stages)

    a, b = ours.airframe, theirs.airframe
    assert b.mass == pytest.approx(a.mass, rel=1e-7) and b.cg[2] == pytest.approx(a.cg[2], abs=1e-7)
    if all(s.measured is None for s in spec.stages):
        np.testing.assert_allclose(np.diag(b.inertia), np.diag(a.inertia), rtol=1e-3)   # lugs may come back on another side
    for s, r in zip(ours.geometry.segments, theirs.geometry.segments, strict=True):
        assert (r.kind, r.roughness) == (s.kind, s.roughness)
        np.testing.assert_allclose([r.z, r.r], [s.z, s.r], atol=1e-8)

    fins = {f.name: f for f in theirs.geometry.fins}
    assert fins.keys() == {f.name for f in ours.geometry.fins}
    for f in ours.geometry.fins:
        g = fins[f.name]
        assert (g.count, g.section, g.roughness) == (f.count, f.section, f.roughness)
        np.testing.assert_allclose([g.z_root_le, g.thickness, g.cant, g.body_radius], [f.z_root_le, f.thickness, f.cant, f.body_radius], atol=1e-8)
        assert math.cos(g.rotation - f.rotation) == pytest.approx(1.0)
        np.testing.assert_allclose(g.outline, f.outline, atol=1e-8)

    assert {i.name: pytest.approx(i.cd_area) for i in theirs.recovery} == {i.name: i.cd_area for i in ours.recovery}


def test_a_rounded_fin_on_a_flare_comes_back(tmp_path):
    """Its trailing edge dips into the widening body, so the straight line between the ends of the root crosses it."""
    body = [{"type": "nose_cone", "name": "nose", "length": 0.1, "diameter": 0.04}, {"type": "transition", "name": "flare", "length": 0.12, "fore_diameter": 0.04, "aft_diameter": 0.08}]
    fins = {"type": "fin_set", "name": "fins", "shape": "elliptical", "root_chord": 0.1, "span": 0.05}
    spec = VehicleSpec.model_validate({"name": "x", "stages": [{"body": body, "parts": [fins]}]})
    ours, theirs = build_geometry(spec.stages), build_geometry(load_ork(written(spec, tmp_path)[0]).stages)
    assert theirs.airframe.mass == pytest.approx(ours.airframe.mass, rel=5e-3)


def test_a_rounded_nose_keeps_its_weight_and_balance(tmp_path):
    """OpenRocket draws it pointed, which would be 4 percent lighter for a tip of 4 mm."""
    nose = {"type": "nose_cone", "name": "nose", "length": 0.15, "diameter": 0.06, "tip_radius": 0.004, "shoulder_length": 0.03, "shoulder_diameter": 0.05}
    spec = VehicleSpec.model_validate({"name": "x", "stages": [{"body": [nose, {"type": "body_tube", "name": "tube", "length": 0.4, "diameter": 0.06}]}]})
    path, lost = written(spec, tmp_path)
    ours, theirs = build_geometry(spec.stages).items[0], build_geometry(load_ork(path).stages).items[0]
    assert theirs.mass == pytest.approx(ours.mass, rel=1e-6) and theirs.cg[2] == pytest.approx(ours.cg[2], abs=1e-8)
    assert lost == ["the tip of 'nose' is pointed instead of rounded; its mass and CG are those of the rounded one"]


def test_characters_that_xml_cannot_hold_are_left_out(tmp_path):
    """Text pasted from a PDF or a spreadsheet can bring some. A file with one of them opens nowhere."""
    body = [{"type": "nose_cone", "name": "Nase \x07 ß", "length": 0.1, "diameter": 0.05, "comment": "sand\x0b it\n\ttwice"}]
    path, _ = written(VehicleSpec.model_validate({"name": "x\x00y", "stages": [{"body": body}]}), tmp_path)
    back = load_ork(path)
    assert (back.name, back.stages[0].body[0].name, back.stages[0].body[0].comment) == ("xy", "Nase  ß", "sand it\n\ttwice")


def test_events_come_back(tmp_path):
    again = load_ork(written(two_stages(), tmp_path)[0])
    upper, booster = again.stages
    triggers = {p.name: (p.trigger.event, p.trigger.altitude, p.trigger.delay) for p in upper.parts if p.type in ("parachute", "streamer")}
    assert triggers["main"] == ("altitude", 120.0, 0.5)
    assert triggers["streamer"][::2] == ("burnout", 6.0) and triggers["drogue"][::2] == ("burnout", 7.5)
    assert (upper.motors[0].ignition.event, upper.motors[0].ignition.delay) == ("burnout", 1.0)
    assert (booster.separation.event, booster.separation.delay) == ("burnout", 0.3)
    assert upper.motors[0].station == pytest.approx(0.115)
    assert [(m.station, *m.positions[0]) for m in booster.motors] == [pytest.approx((-0.01, *xy)) for xy in BOOSTER["motors"][0]["positions"]]


@pytest.mark.parametrize("given, expected", [
    ({"event": "time", "time": 12.0, "delay": 1.0}, {"event": "time", "time": 13.0}),
    ({"event": "apogee", "delay": 2.0}, {"event": "apogee", "delay": 2.0}),
    ({"event": "never"}, {"event": "never"}),
])
def test_deployment_events(given, expected, root, tmp_path):
    spec = sparrow(root)
    chute = next(p for p in spec["stages"][0]["parts"] if p["type"] == "parachute")
    chute["trigger"] = given
    parts = load_ork(written(spec, tmp_path)[0]).stages[0].parts
    trigger = next(p.trigger for p in parts if p.type == "parachute")
    assert {k: getattr(trigger, k) for k in expected} == expected


# --- thrust curves ------------------------------------------------------------------------


#: Its samples fall between whole milliseconds, and its mass between tenths of a gram.
HOME_MADE = {"kind": "curve", "name": "sugar & rust <3>\x07", "time": [0.0, 0.0104, 0.0107, 0.51237, 0.9], "thrust": [0.0, 8.12345, 11.0, 14.7, 0.0], "propellant_mass": 0.012344,
             "total_mass": 0.0312345, "diameter": 0.018, "length": 0.0705, "case_cg": 0.03, "exit_diameter": 0.004}


def engines(path) -> dict[str, ET.Element]:
    """What the design has in its folder for thrust curves, by name."""
    with zipfile.ZipFile(path) as z:
        return {name.removeprefix("thrustcurves/"): ET.fromstring(z.read(name)) for name in z.namelist() if name.startswith("thrustcurves/")}


def checksum(engine: ET.Element) -> str:
    """As OpenRocket works it out from the file it reads (core/motor/MotorDigest.java)."""
    rows, digest = list(engine.iter("eng-data")), hashlib.md5()
    for kind, name, scale in ((0, "t", 1000), (2, "m", 10), (4, "cg", 1), (5, "f", 1000)):
        digest.update(struct.pack(f">{len(rows) + 2}i", kind, len(rows), *(round(float(row.get(name)) * scale) for row in rows)))
    return digest.hexdigest()


@pytest.mark.parametrize("motor", ["Estes F15", HOME_MADE], ids=["library", "own"])
def test_a_motor_brings_its_thrust_curve_along(motor, root, tmp_path):
    spec = VehicleSpec.model_validate(sparrow(root, motors=[{"name": "main", "motor": motor}]))
    path, lost = written(spec, tmp_path)
    (name, engine), = engines(path).items()
    assert name == checksum(engine) + ".rse"
    assert ["before 26.11" in sentence for sentence in lost] == ([] if motor == "Estes F15" else [True]), "older releases know the motors of the library by name"

    mount = load_ork(path).stages[0].motors[0]
    ours, theirs = resolve_motor(spec.stages[0].motors[0].motor), resolve_motor(mount.motor)
    assert theirs.designation == ours.designation.replace("\x07", "") and theirs.manufacturer == ours.manufacturer
    assert (theirs.total_impulse, theirs.burn_time) == pytest.approx((ours.total_impulse, ours.burn_time), rel=2e-3)
    assert (theirs.propellant_mass, theirs.total_mass) == pytest.approx((ours.propellant_mass, ours.total_mass), abs=1e-7)
    assert (theirs.case_cg, theirs.prop_cg[0]) == pytest.approx((ours.case_cg, ours.prop_cg[0]), abs=2e-3)
    assert mount.nozzle_exit_diameter == pytest.approx(ours.exit_diameter), "as Ember flies it, also where that is an estimate"


def test_a_step_in_the_thrust_stays_one(root, tmp_path):
    """Boost and sustain are a tenth of a millisecond apart, and OpenRocket counts in whole ones."""
    motor = {**HOME_MADE, "time": [0.0, 0.01, 1.0, 1.0001, 20.0], "thrust": [0.0, 100.0, 100.0, 1.0, 1.0]}
    path, _ = written(VehicleSpec.model_validate(sparrow(root, motors=[{"name": "main", "motor": motor}])), tmp_path)
    assert resolve_motor(load_ork(path).stages[0].motors[0].motor).total_impulse == pytest.approx(118.5, rel=1e-3)


def test_a_motor_without_a_name_gets_one(root, tmp_path):
    """Whoever reads these files takes a mount whose motor has no designation for an empty one."""
    path, _ = written(VehicleSpec.model_validate(sparrow(root, motors=[{"name": "main", "motor": {**HOME_MADE, "name": ""}}])), tmp_path)
    assert [m.motor.name for m in load_ork(path).stages[0].motors] == ["unnamed"]


def test_motors_of_a_kind_share_a_file(tmp_path):
    path, _ = written(two_stages(), tmp_path)
    assert len(engines(path)) == 1 and [m.motor.name for stage in load_ork(path).stages for m in stage.motors] == ["F15"] * 4


# --- read by OpenRocket -------------------------------------------------------------------


@pytest.fixture(scope="module")
def openrocket():
    try:
        return oracle.find_openrocket()
    except oracle.OpenRocketNotFound as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def designs(openrocket, tmp_path_factory, request) -> dict[str, tuple[VehicleSpec, oracle.Design]]:
    """Vehicles and OpenRocket's descriptions of their exports, all from one Java process."""
    folder, configs = tmp_path_factory.mktemp("ork"), request.config.rootpath / "configs/vehicles"
    specs = {name: VehicleSpec.from_yaml(configs / f"{name}.yaml") for name in EXAMPLES} | {"parts": two_stages(), "measured": two_stages(measured=True)}
    launches = {"atlas": CONSTANT_WIND, "sparrow": WARM_AIR, "calisto": ON_A_PAD}
    paths = [folder / f"{name}.ork" for name in specs]
    for path, spec in zip(paths, specs.values()):
        save_ork(spec, path, **launches.get(path.stem, {}))
    return dict(zip(specs, zip(specs.values(), oracle.describe_all(paths, openrocket=openrocket))))


SITE = {"name": "Field", "latitude_deg": 41.0, "longitude_deg": -75.5, "elevation": 300.0}
CONSTANT_WIND = {
    "environment": EnvironmentSpec.model_validate({"site": SITE, "wind": {"model": "constant", "speed": 4.0, "from_deg": 250.0},
                                                   "turbulence": {"model": "dryden", "intensity": 0.2}, "gravity": "constant", "earth_rotation": False}),
    "launch": LaunchSpec(rail_length=1.2, elevation_deg=85.0, azimuth_deg=30.0),
}
WARM_AIR = {"environment": EnvironmentSpec.model_validate({"site": SITE, "atmosphere": {"model": "offset", "ground_temperature": 303.0, "ground_pressure": 97500.0}})}
ON_A_PAD = {"launch": LaunchSpec(mode="pad")}


def test_openrocket_weighs_and_places_every_component_the_same(designs):
    spec, design = designs["parts"]
    built, theirs = build_geometry(spec.stages), {c.name: c for c in design.components}
    for item in built.items:
        c, (aft, fore) = theirs[item.name], built.stations[item.name]
        assert c.mass == pytest.approx(item.mass, rel=2e-3), item.name      # it cuts ogives and ellipses into fewer pieces
        # Of several copies the first is the foremost; buttons have their place at the centre.
        first = fore - built_button_radius(item.name) if c.type == "RailButton" else fore - c.length
        assert c.aft_z == pytest.approx(first, abs=2e-5), item.name         # canted fins turn about the middle of their root
    empty = design.configuration().mass["empty"]
    assert empty.mass == pytest.approx(built.airframe.mass, rel=1e-4)
    np.testing.assert_allclose(empty.cg, built.airframe.cg, atol=2e-4)
    np.testing.assert_allclose(np.diag(empty.inertia)[:2], np.diag(built.airframe.inertia)[:2], rtol=2e-3)


def built_button_radius(name: str) -> float:
    """Distance from the fore end of the part to the centre of the first button."""
    return {"buttons": 0.0097 / 2, "camera": 0.04 / 2}[name]


@pytest.mark.parametrize("name", [*EXAMPLES, "measured"])
def test_openrocket_finds_the_weighed_airframe(designs, name):
    spec, design = designs[name]
    ours, c = build_geometry(spec.stages), design.configuration()
    assert c.mass["empty"].mass == pytest.approx(ours.airframe.mass, rel=1e-4)
    assert c.mass["empty"].cg[2] == pytest.approx(ours.airframe.cg[2], abs=1e-4)
    assert (c.length, c.ref_diameter) == pytest.approx((ours.geometry.length, ours.geometry.ref_diameter))


@pytest.mark.parametrize("name", [*EXAMPLES, "parts"])
def test_openrocket_mounts_the_same_motors(designs, name):
    spec, design = designs[name]
    offsets = build_geometry(spec.stages).stage_offsets
    wanted = [(resolve_motor(m.motor), np.array([x, y, offset + m.station])) for s, offset in zip(spec.stages, offsets) for m in s.motors for x, y in m.positions]
    mounted = design.configuration().motors
    assert len(mounted) == len(wanted)
    for motor, place in wanted:
        theirs = min(mounted, key=lambda m: np.linalg.norm(m.aft_positions[0] - place))
        np.testing.assert_allclose(theirs.aft_positions[0], place, atol=1e-6)
        assert theirs.manufacturer.startswith(motor.manufacturer.split()[0]) and theirs.designation == motor.designation
        assert theirs.total_impulse == pytest.approx(motor.total_impulse, rel=1e-3)
        assert (theirs.launch_mass, theirs.burnout_mass) == pytest.approx((motor.total_mass, motor.case_mass), abs=5e-5)


def test_openrocket_lights_the_motors_at_the_same_events(designs):
    motors = {m.mount: m for m in designs["parts"][1].configuration().motors}
    upper = motors.pop("motor tube")            # the vehicle's own tube, not a new one
    assert (upper.ignition_event, upper.ignition_delay, upper.ejection_delay) == ("BURNOUT", 1.0, 6.0)
    assert {(m.ignition_event, m.ignition_delay, m.ejection_delay) for m in motors.values()} == {("LAUNCH", 0.0, math.inf)}


def test_launch_conditions(designs):
    windy, warm, pad = (designs[name][1].simulations[0]["conditions"] for name in ("atlas", "sparrow", "calisto"))
    assert (windy["rail_length"], windy["rail_angle"], windy["rail_direction"]) == pytest.approx((1.2, math.radians(5.0), math.radians(30.0)))
    assert (windy["wind_model"], windy["gravity_model"], windy["geodetic"], windy["isa"]) == ("AVERAGE", "CONSTANT", "FLAT", True)
    assert (windy["wind_speed"], windy["wind_from"], windy["wind_deviation"]) == pytest.approx((4.0, math.radians(250.0), 0.8))
    assert (windy["latitude"], windy["longitude"], windy["altitude"]) == (41.0, -75.5, 300.0)
    assert (warm["isa"], warm["wind_speed"], warm["gravity_model"], warm["geodetic"]) == (False, 0.0, "WGS", "WGS84")
    assert (warm["temperature"], warm["pressure"]) == pytest.approx((303.0, 97500.0))
    assert pad["rail_length"] == 0.0


@pytest.mark.slow
def test_a_protuberance_keeps_its_drag(openrocket, tmp_path):
    path, _ = written(two_stages(), tmp_path)
    sweep = oracle.aero_sweep(path, [0.3], [0.0], by_component=True, openrocket=openrocket)
    assert sweep.components["camera"]["cd"][0, 0] * sweep.ref_area == pytest.approx(0.8 * 0.0004, rel=1e-6)


@pytest.mark.slow
def test_rail_and_wind_in_an_openrocket_flight(openrocket, root, tmp_path):
    environment = EnvironmentSpec.model_validate({"site": SITE, "atmosphere": {"model": "profile", "profile": [
        {"altitude": 0, "pressure": 101325, "temperature": 288, "wind_east": 0, "wind_north": 3},
        {"altitude": 500, "pressure": 95460, "temperature": 285, "wind_east": 4, "wind_north": 3},
        {"altitude": 2000, "pressure": 79500, "temperature": 275, "wind_east": 6, "wind_north": 0}]}, "wind": {"model": "profile"}})
    path, _ = written(sparrow(root), tmp_path, environment=environment, launch=LaunchSpec(rail_length=1.2, elevation_deg=80.0, azimuth_deg=75.0))
    flight = oracle.simulate(path, simulation=0, openrocket=openrocket)
    h = flight.history

    assert (h["orientation_theta"][0], h["orientation_phi"][0]) == pytest.approx((math.radians(80.0), math.radians(75.0)))
    travelled = np.sqrt(h["position_x"] ** 2 + h["position_y"] ** 2 + h["altitude"] ** 2)
    released = int(np.searchsorted(h["time"], flight.branches[0].event("LAUNCHROD").time - 1e-6))
    assert travelled[released - 1] < 1.2 <= travelled[released]     # it looks once per step

    climb = slice(released, int(np.argmax(h["altitude"])))
    height, speed, direction = (h[k][climb] for k in ("altitude", "wind_velocity", "wind_direction"))
    theirs = -speed[:, None] * np.column_stack([np.sin(direction), np.cos(direction)])
    assert height[-1] > 400.0
    np.testing.assert_allclose(theirs, mean_wind(environment, height)[:, :2], atol=0.01)


# --- what is lost -------------------------------------------------------------------------


GIMBAL = {"motors": [{"name": "main", "motor": "Estes F15", "gimbal": {"pivot": 0.1}}]}
WAITING = {"motors": [{"name": "first", "motor": "AeroTech E18"}, {"name": "second", "motor": "Estes F15", "positions": [[0.01, 0]], "ignition": {"event": "apogee"}}]}


BULGING = {"body": [{"type": "nose_cone", "name": "nose", "shape": "haack", "shape_param": 0.6, "length": 0.14, "diameter": 0.0416}, {"type": "body_tube", "name": "tube", "length": 0.46, "diameter": 0.0416}]}


@pytest.mark.parametrize("change, said", [
    (BULGING, "the Haack parameter of 'nose' is 0.333 instead of 0.6"),
    (GIMBAL, "does not swing"),
    (WAITING, "the ignition of 'second' never comes"),
    ({"measured": {"mass": 0.1, "cg": [0.001, 0, 0.3], "inertia": [1e-3, 1e-3, 1e-4]}}, "off the centreline"),
    ({"measured": {"mass": 0.1, "cg": [0, 0, 0.3], "inertia": [1e-3, 1e-3, 1e-4]}}, "the measured inertia of 'sustainer'"),
])
def test_losses_of_a_stage_are_reported(change, said, root, tmp_path):
    lost = written(sparrow(root, **change), tmp_path)[1]
    assert any(said in sentence for sentence in lost), lost


def test_a_plain_rocket_loses_nothing(root, tmp_path):
    assert written(sparrow(root), tmp_path, environment=EnvironmentSpec(), launch=LaunchSpec())[1] == []


def test_losses_of_vehicle_and_launch_are_reported(root, tmp_path):
    spec = sparrow(root) | {"airbrakes": {"area": 1e-3, "station": 0.3}, "reaction_wheel": {}}
    environment = EnvironmentSpec.model_validate({"gusts": [{"altitude": 50.0}]})
    lost = written(spec, tmp_path, environment=environment, launch=LaunchSpec(elevation_deg=10.0, rail_friction=0.1))[1]
    for word in ("airbrakes", "reaction wheel", "gusts", "60 degrees", "friction"):
        assert any(word in sentence for sentence in lost), word
    assert "mid-air" in written(sparrow(root), tmp_path, launch=LaunchSpec(mode="free"))[1][0]


def test_a_burnout_that_openrocket_cannot_wait_for(tmp_path):
    spec = VehicleSpec.model_validate({"name": "x", "stages": [copy.deepcopy(SUSTAINER), copy.deepcopy(BOOSTER)]})
    assert not any("burnout" in s for s in written(spec, tmp_path)[1])
    late = copy.deepcopy(BOOSTER)
    late["motors"].append({"name": "sixth", "motor": "AeroTech E18", "positions": [[0.0, 0.04]]})       # burns out before the others
    spec = VehicleSpec.model_validate({"name": "x", "stages": [copy.deepcopy(SUSTAINER), late]})
    lost = written(spec, tmp_path)[1]
    assert any("the separation of 'booster' follows the first burnout" in s for s in lost)
    assert any("the ignition of 'upper' follows the first burnout in the stage below" in s for s in lost)


def test_a_cad_body_is_refused(tmp_path):
    spec = VehicleSpec.model_validate({"name": "x", "stages": [{"cad": {"file": "body.step"}}]})
    with pytest.raises(ValueError, match="CAD"):
        save_ork(spec, tmp_path / "x.ork")
