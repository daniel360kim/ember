"""The recorded flights: is the transcription right, and do the records make physical sense?

Reference values come from RocketPy's notebooks as executed by RocketPy, not from our files.
"""

import functools
import math

import numpy as np
import pytest
import torch

from ember_sim.aero import static_coefficients
from ember_sim.core.params import EpisodeParams
from ember_sim.geometry.build import build_geometry
from ember_sim.propulsion import resolve_motor
from ember_sim.sim.vehicle import Vehicle, compile_vehicle
from ember_sim.spec import EnvironmentSpec, LaunchSpec, VehicleSpec
from ember_sim.validation import dataset
from ember_sim.validation.dataset import altimeter_reading, load_case, load_dataset, true_height

CASES = {c.key: c for c in load_dataset()}
RECORDED = [k for k, c in CASES.items() if c.record is not None]
# Of the rocket object in each notebook: mass and CG station at liftoff, CG station at burnout, impulse; kg, m, N s.
NOTEBOOKS = {
    "andromeda": (25.323, 1.2559, 1.3998, 9866.7),
    "astra": (12.670, 0.6123, 0.6823, 4280.2),
    "bella_lui": (19.051, 1.0994, 1.1356, 2071.0),
    "camoes": (31.131, 1.1321, 1.3346, 11003.7),
    "cavour": (10.132, 1.0106, 1.1994, 3618.0),
    "defiance": (70.576, 2.4231, 2.6237, 38150.7),
    "erebus": (6.996, 0.8660, 0.9803, 2418.2),
    "genesis": (10.988, 0.7898, 0.8950, 3618.0),
    "hedy": (25.573, 1.6752, 1.7950, 10716.3),
    "juno3": (32.219, 1.1208, 1.2940, 8800.0),
    "lince": (13.768, 0.9161, 1.0830, 5199.6),
    "ndrt": (23.321, 1.7683, 1.9367, 4894.9),
    "prometheus": (20.648, 0.7334, 0.8349, 7579.1),
    "valetudo": (9.667, 0.9359, 1.0239, 1415.2),
    "valkyrie": (7.227, 0.8635, 0.9327, 1997.4),
}


# --- files --------------------------------------------------------------------------------


def test_the_data_are_small_and_documented():
    files = [p for p in dataset.DATA.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert sum(p.stat().st_size for p in files) < 3e6
    readme = (dataset.DATA / "README.md").read_text(encoding="utf-8")
    assert all(f"`{key}`" in readme for key in CASES) and len(CASES) == 16
    assert "Giovani Hidalgo Ceotto" in (dataset.DATA / "LICENSE").read_text(encoding="utf-8")
    for c in CASES.values():
        assert c.about.source.endswith("_flight_sim.ipynb") and c.about.team and c.about.environment.site.name


def test_an_unknown_flight_is_answered_with_the_known_ones():
    with pytest.raises(KeyError, match="andromeda.*valkyrie"):
        load_case("saturn")


# --- vehicles -----------------------------------------------------------------------------


@functools.cache
def compiled(key: str) -> Vehicle:
    """The vehicle as the notebook has it, with the drag of the team."""
    c = CASES[key].as_published()
    return compile_vehicle(c.vehicle, c.environment, c.launch, database=c.drag)


def mass_and_cg(key: str, time: float) -> tuple[float, float]:
    """Of the whole rocket, ``time`` seconds after ignition."""
    plant, double = compiled(key).plant, {"dtype": torch.float64}
    ctx = plant.context(EpisodeParams.nominal(1, **double), ignite=True)
    m = plant.evaluate(torch.tensor([[time]], **double), plant.layout.zeros(1, **double), torch.zeros(1, plant.controls.dim, **double), ctx).mass
    return m.mass.item(), m.cg[0, 2].item()


@pytest.mark.parametrize("key", NOTEBOOKS)
def test_mass_cg_and_impulse_are_those_of_the_notebook(key):
    mass, cg, cg_empty, impulse = NOTEBOOKS[key]
    motor = compiled(key).configurations[0].mounts[0].motor
    assert mass_and_cg(key, 0.0) == (pytest.approx(mass, abs=1e-3), pytest.approx(cg, abs=3e-4))
    assert mass_and_cg(key, motor.burn_time + 0.01)[1] == pytest.approx(cg_empty, abs=3e-4)
    assert motor.total_impulse == pytest.approx(impulse, rel=1e-3)


@pytest.mark.parametrize("key", CASES)
def test_measured_mass_properties_are_possible(key):
    """Several inertias in the notebooks are not, see README.md. Two axial ones were left: they matter only for rolling."""
    built, m = build_geometry(CASES[key].vehicle.stages), CASES[key].vehicle.stages[0].measured
    length, radius, z = built.geometry.length, built.geometry.ref_diameter / 2, m.cg[2]
    assert 0.2 * length < z < 0.75 * length
    transverse, axial = m.inertia[0], m.inertia[2]
    assert m.mass * length**2 / 40 < transverse < m.mass * z * (length - z)     # all mass at the two ends
    fins = sum(i.inertia[2, 2] for i in built.items if i.kind == "fin_set")
    assert 0.1 * m.mass * radius**2 < axial and (axial < m.mass * radius**2 + fins or key in ("astra", "genesis"))  # all mass in the skin


@pytest.mark.parametrize("key", CASES)
def test_rockets_are_stable_and_fly_the_drag_of_the_team(key):
    v, mach = compiled(key), np.linspace(0.055, 2.3, 60)
    ours = static_coefficients(v.plant.aero, mach, 0.0, altitude=CASES[key].environment.site.elevation)
    team = np.array([(p.mach, p.ca) for p in CASES[key].drag.points if not p.power_on]).T
    np.testing.assert_allclose(ours["ca"], np.interp(mach, *team), rtol=0.01)
    assert mass_and_cg(key, 0.0)[1] - ours["z_cp"][:20].max() > v.configurations[0].built.geometry.ref_diameter     # a calibre at liftoff


def test_published_values_are_put_back():
    ours, theirs = CASES["prometheus"], CASES["prometheus"].as_published()
    assert (ours.launch.elevation_deg, theirs.launch.elevation_deg, theirs.launch.azimuth_deg) == (86.0, 80.0, 75.0)
    assert theirs.environment.site.elevation == 1401.0
    assert theirs.launch.rail_length == ours.launch.rail_length and theirs.vehicle == ours.vehicle
    assert CASES["ndrt"].as_published().vehicle.stages[0].measured.inertia[0] == 73.316


# --- altimeters ---------------------------------------------------------------------------


def air(model: str, **atmosphere) -> EnvironmentSpec:
    return EnvironmentSpec.model_validate({"site": {"elevation": 0.0}, "atmosphere": {"model": model, **atmosphere}})


def test_an_altimeter_reads_true_in_standard_air():
    height = np.array([0.0, 100.0, 1000.0, 5000.0])
    # What is left is the difference between height and geopotential height.
    np.testing.assert_allclose(altimeter_reading(air("standard"), height), height * 6356766.0 / (6356766.0 + height), atol=0.05)


def test_an_altimeter_reads_low_in_warm_air():
    warm = air("offset", ground_temperature=288.15 * 1.1)
    # Layers of air are thicker in proportion to temperature.
    assert float(altimeter_reading(warm, 100.0)) == pytest.approx(100.0 / 1.1, rel=1e-3)
    assert float(true_height(warm, 100.0 / 1.1)) == pytest.approx(100.0, rel=1e-3)


@pytest.mark.parametrize("key", CASES)
def test_the_conversion_can_be_undone(key):
    height = np.linspace(0.0, 1.1 * CASES[key].apogee, 7)
    np.testing.assert_allclose(true_height(CASES[key].environment, altimeter_reading(CASES[key].environment, height)), height, atol=0.1)


def test_converted_reading_agrees_with_a_satellite_receiver():
    """Juno III: an altimeter, reanalysis and a receiver that know nothing of each other."""
    c = CASES["juno3"]
    assert abs(c.measured.apogee_reading / c.measured.gnss_apogee - 1) > 0.06
    assert float(true_height(c.environment, c.measured.apogee_reading)) == pytest.approx(c.measured.gnss_apogee, rel=0.02)
    assert c.apogee == c.measured.gnss_apogee


# --- records ------------------------------------------------------------------------------


@pytest.mark.parametrize("key", RECORDED)
def test_the_record_shows_the_apogee(key):
    r, m = CASES[key].record, CASES[key].measured
    assert np.all(np.diff(r.time) > 0) and r.time[0] < 1.0 and r.time[-1] > m.apogee_time + 3.0
    assert np.abs(np.interp([0.0, m.apogee_time], r.time, r.reading) - [0.0, m.apogee_reading]).max() < 5.0
    if m.gnss_apogee is None:
        assert np.interp(m.apogee_time, r.time, r.altitude) == pytest.approx(CASES[key].apogee, abs=5.0)


@pytest.mark.parametrize("key", [k for k in RECORDED if k != "astra"])
def test_the_rocket_coasts_through_apogee_in_free_fall(key):
    """Checks unit of height and clock together: altitude has to bend by g just before the top. Astra's clock shows only whole seconds."""
    c = CASES[key]
    top = c.measured.apogee_time
    t = c.record.time - top
    near = (t > -7.0) & (t < -1.0) & np.isfinite(c.record.altitude)
    bend = 2.0 * np.polyfit(t[near], c.record.altitude[near], 2)[0]
    assert -11.5 < bend < -8.8          # some drag adds to gravity


@pytest.mark.parametrize("key", [k for k in RECORDED if CASES[k].record.vertical_speed is not None])
def test_logged_speed_is_the_slope_of_altitude(key):
    r, top = CASES[key].record, CASES[key].measured.apogee_time
    climb = (r.time > 0.4 * top) & (r.time < 0.9 * top)
    risen = np.trapezoid(r.vertical_speed[climb], r.time[climb])
    assert risen == pytest.approx(np.ptp(r.reading[climb]), rel=0.06)


@pytest.mark.parametrize("key", [k for k in RECORDED if CASES[k].record.acceleration is not None])
def test_logged_acceleration_belongs_to_the_climb(key):
    r, top = CASES[key].record, CASES[key].measured.apogee_time
    a, known = r.acceleration, np.isfinite(r.acceleration)
    assert np.abs(a[known & (r.time < 0.0)]).max(initial=0.0) < 6.0             # at rest, up to the first of the thrust
    assert np.nanmax(a) > 20.0
    if r.time[known].max() > 0.8 * top:
        assert np.median(a[known & (np.abs(r.time - 0.8 * top) < 1.0)]) == pytest.approx(-10.5, abs=2.0)


# --- RocketPy -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def oracle():
    pytest.importorskip("rocketpy")
    from ember_sim.validation import rocketpy_oracle

    return rocketpy_oracle


def transcription_error(oracle, key: str) -> float:
    """Our copy flown by RocketPy, against the notebook run with the same version, or its stored output."""
    c = CASES[key].as_published()
    apogee = oracle.fly_case(c, altitude_thrust=False, stop="apogee").summary["apogee"]
    return apogee / (c.about.notebook.rerun or c.about.notebook.apogee) - 1


@pytest.mark.parametrize("key", ["bella_lui", "astra"])
def test_two_notebooks_are_reproduced(oracle, key):
    assert abs(transcription_error(oracle, key)) < 0.005


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore")   # RocketPy finds the fins of Hedy jagged and Valkyrie barely stable, as in their notebooks
def test_every_notebook_is_reproduced(oracle):
    errors = {key: round(100 * transcription_error(oracle, key), 2) for key in CASES}
    assert max(map(abs, errors.values())) < 0.8, errors


def finned(cant_deg: float = 0.0, **chute) -> VehicleSpec:
    """A stable rocket on an F15, of 0.4 kg."""
    return VehicleSpec.model_validate({"name": "finned", "stages": [{
        "body": [{"type": "nose_cone", "length": 0.15, "diameter": 0.05}, {"type": "body_tube", "name": "tube", "length": 0.6, "diameter": 0.05}],
        "parts": [{"type": "fin_set", "count": 4, "root_chord": 0.08, "tip_chord": 0.04, "span": 0.06, "sweep": 0.04, "cant_deg": cant_deg},
                  {"type": "rail_buttons", "spacing": 0.2, "placement": {"offset": 0.1}},
                  {"type": "parachute", "name": "chute", "diameter": 0.6, "cd": 0.8, **chute}],
        "measured": {"mass": 0.3, "cg": [0, 0, 0.42], "inertia": [0.012, 0.012, 1.5e-4]}, "motors": [{"motor": "Estes F15"}]}]})


def test_oracle_conventions(oracle):
    """The rail points east and the wind blows from the west: the rocket flies east and lands further east."""
    environment = EnvironmentSpec.model_validate({"site": {"elevation": 500.0}, "wind": {"model": "constant", "speed": 3.0, "from_deg": 270.0}})
    launch = LaunchSpec(rail_length=1.5, elevation_deg=80.0, azimuth_deg=90.0)
    f = oracle.fly(finned(cant_deg=1.0), environment, launch)
    s, d, rail = f.summary, f.data, f.event("rail_exit")
    assert np.linalg.norm(np.array([np.interp(rail.time, f.time, d["position"][:, i]) for i in range(3)]) - d["position"][0]) == pytest.approx(1.5, abs=0.02)
    assert np.degrees(d["tilt"][0]) == pytest.approx(10.0) and abs(d["position"][:, 1]).max() < 5.0
    motor = resolve_motor("Estes F15")
    cg = (0.3 * 0.42 + motor.case_mass * motor.case_cg + motor.propellant_mass * motor.prop_cg[0]) / (0.3 + motor.total_mass)
    assert d["position"][0, 2] == pytest.approx(cg * math.sin(math.radians(80.0)), abs=1e-3)    # it stands on its tail
    assert d["position"][np.argmax(d["altitude"]), 0] > 10.0 and s["landing_east"] > d["position"][np.argmax(d["altitude"]), 0] + 100.0
    assert d["omega"][np.searchsorted(f.time, 2.0), 2] > 1.0                    # positive cant spins about +z
    assert [e.name for e in f.events] == ["rail_exit", "burnout", "apogee", "deploy", "landing"]
    sinking = math.sqrt(2 * (0.3 + motor.case_mass) * 9.8 / (1.167 * 0.8 * math.pi * 0.3**2))      # density at 500 m
    assert s["landing_speed"] == pytest.approx(math.hypot(3.0, sinking), rel=0.02)
    np.testing.assert_allclose(np.gradient(d["altitude"], f.time)[60:300], d["vertical_speed"][60:300], atol=0.5)


@pytest.mark.parametrize("trigger, expected", [({"event": "burnout", "delay": 2.0}, 5.45), ({"event": "time", "time": 4.0, "delay": 0.5}, 4.5)])
def test_parachutes_open_when_asked_for(oracle, trigger, expected):
    f = oracle.fly(finned(trigger=trigger), EnvironmentSpec(), LaunchSpec())
    assert f.event("deploy").time == pytest.approx(expected, abs=0.05) and f.event("deploy").detail == "chute"


def test_open_parachutes_add_up(oracle):
    """As in Ember, while RocketPy by itself lets a parachute replace the one before."""
    spec = finned().model_dump(by_alias=True)
    spec["stages"][0]["parts"].append(spec["stages"][0]["parts"][-1] | {"name": "main", "trigger": {"event": "altitude", "altitude": 150.0}})
    one, both = (oracle.fly(v, EnvironmentSpec(), LaunchSpec()).summary["landing_speed"] for v in (finned(), VehicleSpec.model_validate(spec)))
    assert both == pytest.approx(one / math.sqrt(2.0), rel=0.02)


def test_either_drag_curve_can_be_flown(oracle):
    c = CASES["bella_lui"]
    team, own = (oracle.fly_case(c, own_drag=own, stop="apogee").summary["apogee"] for own in (False, True))
    assert team != own and own == pytest.approx(team, rel=0.1)
    assert oracle.fly_case(c, altitude_thrust=False, stop="apogee").summary["apogee"] < team


def test_what_rocketpy_cannot_fly_is_refused(oracle):
    spec = finned().model_dump(by_alias=True)
    spec["stages"][0]["motors"][0]["gimbal"] = {"pivot": 0.1}
    with pytest.raises(ValueError, match="one fixed motor"):
        oracle.fly(VehicleSpec.model_validate(spec), EnvironmentSpec(), LaunchSpec())
    with pytest.raises(ValueError, match="rail"):
        oracle.fly(finned(), EnvironmentSpec(), LaunchSpec(mode="pad"))
