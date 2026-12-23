"""The vehicles in configs/vehicles, and Calisto against RocketPy, which it is copied from."""

import numpy as np
import pytest
import trimesh
import yaml

from ember_sim.geometry import MassItem, build_geometry, combine_mass, component_meshes, skin_mesh
from ember_sim.io.v1_yaml import load_vehicle
from ember_sim.spec.vehicle import VehicleSpec


@pytest.fixture
def vehicles(root):
    return root / "configs" / "vehicles"


@pytest.mark.parametrize("name", ["atlas", "sparrow", "calisto"])
def test_files_round_trip_and_build(vehicles, name, tmp_path):
    spec = load_vehicle(vehicles / f"{name}.yaml")
    spec.to_yaml(tmp_path / "copy.yaml")
    assert load_vehicle(tmp_path / "copy.yaml") == spec
    assert VehicleSpec.model_validate(yaml.safe_load(spec.to_yaml())) == spec
    built = build_geometry(spec.stages, base_dir=vehicles)
    skin = skin_mesh(built.geometry)
    assert trimesh.Trimesh(skin.vertices, skin.faces, process=False).is_volume
    assert set(component_meshes(spec.stages, built)) == {*built.stations, *(m.name for m in spec.stages[0].motors)}


def test_atlas_is_a_plausible_unstable_tvc_rocket(vehicles):
    """Its numbers are placeholders, so check what they are meant to represent, not their values."""
    spec = load_vehicle(vehicles / "atlas.yaml")
    built = build_geometry(spec.stages)
    a, g, gimbal = built.airframe, built.geometry, spec.stages[0].motors[0].gimbal
    assert built.warnings == [] and g.fins == []
    loaded = combine_mass([a, MassItem("motor", 0.103, np.array([0.0, 0.0, 0.057]), np.zeros((3, 3)))])
    z_cp = g.length - 0.466 * 0.15                      # slender tangent ogive; a cylinder adds nothing
    assert (loaded.cg[2] - z_cp) / g.ref_diameter < -4  # centre of pressure far ahead of the CG
    assert 1.5 < 14.35 / (loaded.mass * 9.80665) < 2.5  # average thrust to weight
    assert loaded.cg[2] - gimbal.pivot > 0.25           # lever arm for the gimbal
    # The moving mass is a real part of the airframe, sitting on the pivot.
    ring = next(i for i in built.items if i.name == "gimbal inner ring")
    assert ring.mass == gimbal.moving_mass and ring.cg[2] == pytest.approx(gimbal.pivot)


def test_sparrow_is_buildable_and_stable(vehicles):
    built = build_geometry(load_vehicle(vehicles / "sparrow.yaml").stages)
    assert built.warnings == [] and 0.09 < built.airframe.mass < 0.12
    # Barrowman: nose 2 at 0.466 L behind the tip, fins 4 N K (s/d)^2 / (1 + sqrt(1 + (2 l / (c_r + c_t))^2)).
    f, d = built.geometry.fins[0], built.geometry.ref_diameter
    middle = np.hypot(f.span, f.sweep + (f.tip_chord - f.root_chord) / 2)
    cn = (1 + d / 2 / (f.span + d / 2)) * 4 * f.count * (f.span / d) ** 2 / (1 + np.sqrt(1 + (2 * middle / (f.root_chord + f.tip_chord)) ** 2))
    chords = f.root_chord + f.tip_chord
    z_fin = f.z_root_le - f.sweep / 3 * (f.root_chord + 2 * f.tip_chord) / chords - (chords - f.root_chord * f.tip_chord / chords) / 6
    z_cp = (2 * (built.geometry.length - 0.466 * 0.14) + cn * z_fin) / (2 + cn)
    loaded = combine_mass([built.airframe, MassItem("motor", 0.103, np.array([0.0, 0.0, 0.051]), np.zeros((3, 3)))])
    assert 1.0 < (loaded.cg[2] - z_cp) / d < 1.5


@pytest.fixture(scope="module")
def rocketpy_calisto():
    """Assembled with the calls and numbers of RocketPy's own test fixtures (MIT License, see configs/vehicles/calisto.yaml)."""
    rocketpy = pytest.importorskip("rocketpy")
    curve = [[0.0, 0.0], [0.055, 100], [0.092, 1500], [0.1, 2000], [0.15, 2200], [0.2, 1800], [0.5, 1950], [1, 2034], [1.5, 2000], [2, 1900],
             [2.5, 1760], [2.9, 1700], [3, 1650], [3.3, 530], [3.4, 350], [3.9, 0]]
    motor = rocketpy.SolidMotor(
        thrust_source=curve, burn_time=3.9, dry_mass=1.815, dry_inertia=(0.125, 0.125, 0.002), center_of_dry_mass_position=0.317,
        nozzle_position=0, nozzle_radius=0.033, throat_radius=0.011, grain_number=5, grain_density=1815, grain_separation=0.005,
        grain_outer_radius=0.033, grain_initial_inner_radius=0.015, grain_initial_height=0.12, grains_center_of_mass_position=0.397,
        interpolation_method="linear", coordinate_system_orientation="nozzle_to_combustion_chamber",
    )
    rocket = rocketpy.Rocket(
        radius=0.0635, mass=14.426, inertia=(6.321, 6.321, 0.034), power_off_drag=0.5, power_on_drag=0.5, center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=-1.373)
    nose = rocket.add_nose(length=0.55829, kind="vonkarman", position=1.160)
    tail = rocket.add_tail(top_radius=0.0635, bottom_radius=0.0435, length=0.060, position=-1.313)
    fins = rocket.add_trapezoidal_fins(n=4, span=0.100, root_chord=0.120, tip_chord=0.040, position=-1.168)
    return rocket, motor, nose, tail, fins


def test_calisto_mass_properties_match_rocketpy(vehicles, rocketpy_calisto):
    rocket, motor, *_ = rocketpy_calisto
    airframe = build_geometry(load_vehicle(vehicles / "calisto.yaml").stages).airframe
    case = MassItem("case", 1.815, np.array([0.0, 0.0, 0.317]), np.diag([0.125, 0.125, 0.002]))
    dry = combine_mass([airframe, case])
    assert dry.mass == pytest.approx(rocket.dry_mass, rel=1e-12)
    assert dry.cg[2] - 1.373 == pytest.approx(rocket.center_of_dry_mass_position, abs=1e-12)
    np.testing.assert_allclose(np.diag(dry.inertia), [rocket.dry_I_11, rocket.dry_I_22, rocket.dry_I_33], rtol=1e-12)


def test_calisto_motor_matches_rocketpy(vehicles, rocketpy_calisto):
    from ember_sim.propulsion import resolve_motor

    rocket, theirs, *_ = rocketpy_calisto
    spec = load_vehicle(vehicles / "calisto.yaml")
    ours = resolve_motor(spec.stages[0].motors[0].motor)
    assert ours.propellant_mass == pytest.approx(theirs.propellant_initial_mass, rel=1e-6)
    assert ours.total_mass == pytest.approx(theirs.total_mass(0), rel=1e-6)
    assert ours.total_impulse == pytest.approx(theirs.total_impulse, rel=1e-4)
    assert ours.prop_cg[0] == pytest.approx(theirs.center_of_propellant_mass(0), abs=1e-9)
    assert (ours.case_cg, *ours.case_inertia) == (theirs.center_of_dry_mass_position, theirs.dry_I_11, theirs.dry_I_33)
    airframe = build_geometry(spec.stages).airframe
    m = airframe.mass + ours.total_mass
    cg = (airframe.mass * airframe.cg[2] + ours.case_mass * ours.case_cg + ours.propellant_mass * ours.prop_cg[0]) / m
    assert m == pytest.approx(rocket.total_mass(0), rel=1e-6)
    assert cg - 1.373 == pytest.approx(rocket.center_of_mass(0), abs=1e-6)


def test_calisto_shape_matches_rocketpy(vehicles, rocketpy_calisto):
    rocket, _, nose, tail, fins = rocketpy_calisto
    g = build_geometry(load_vehicle(vehicles / "calisto.yaml").stages).geometry
    assert g.length == pytest.approx(1.160 + 1.373) and g.ref_area == pytest.approx(rocket.area)
    z = 2.533 - np.array([0.01, 0.1, 0.3, 0.5])
    np.testing.assert_allclose(g.radius(z), [nose.y_nosecone.get_value_opt(2.533 - s) for s in z], atol=3e-5)
    np.testing.assert_allclose(g.radius([0.0, 0.03, 0.06]), [tail.bottom_radius, 0.0535, tail.top_radius], atol=1e-9)
    f = g.fins[0]
    x, y = f.outline.T
    assert abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2 == pytest.approx(fins.Af)
    assert (f.z_root_le, f.sweep, f.count) == (pytest.approx(1.373 - 1.168), pytest.approx(fins.sweep_length), 4)


def test_calisto_recovery(vehicles):
    main, drogue = build_geometry(load_vehicle(vehicles / "calisto.yaml").stages).recovery
    assert (main.cd_area, drogue.cd_area) == (pytest.approx(10.0, rel=1e-6), pytest.approx(1.0, rel=1e-6))
    assert (main.trigger.event, main.trigger.altitude, main.trigger.delay) == ("altitude", 800.0, 1.5)
    assert (drogue.trigger.event, drogue.trigger.delay) == ("apogee", 1.5)
