"""The comparison with recorded flights: are its measures right, do the simulators fly the same rocket,
and does docs/validation.md say what the campaign finds?

A made-up flight, whose drag is known because scipy integrates it here, stands in for a recorded one.
"""

import math
import re
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from ember_sim.environment import build_environment, profile_table
from ember_sim.geometry.build import build_geometry
from ember_sim.io.ork import load_ork
from ember_sim.propulsion import resolve_motor
from ember_sim.sim.result import Flight, FlightEvent
from ember_sim.spec import PhysicsOptions
from ember_sim.validation import campaign
from ember_sim.validation.campaign import WAYS, Climb, Evaluation, differences
from ember_sim.validation.dataset import FlightCase, FlightRecord, load_case, load_dataset
from ember_sim.validation.openrocket import OpenRocketNotFound, describe_all, find_openrocket

LEAN = math.radians(8.0)        # of the made-up rocket, all the way up


@pytest.fixture(scope="module")
def genesis() -> FlightCase:
    return load_case("genesis")


@pytest.fixture(scope="module")
def flown(genesis) -> tuple[FlightCase, Flight]:
    """Genesis on a straight path 8 degrees off the vertical, with 1.25 times Ember's drag, recorded without error."""
    motor, built = resolve_motor(genesis.vehicle.stages[0].motors[0].motor), build_geometry(genesis.vehicle.stages)
    air = profile_table(build_environment(genesis.environment), np.linspace(0.0, 6000.0, 300))
    cd = 1.25 * campaign.ember_polar(genesis)
    mass = lambda t: built.airframe.mass + np.interp(t, motor.time, motor.prop_mass)  # noqa: E731

    def push(t, z, v):
        rho, sound = (np.interp(z, air["height"], air[k]) for k in ("density", "sound_speed"))
        drag = 0.5 * rho * v * np.abs(v) * built.geometry.ref_area * np.interp(np.abs(v) / sound, campaign.POLAR, cd)
        return (np.interp(t, motor.time, motor.thrust, right=0.0) - drag) / mass(t)

    def rates(t, state):
        climb = push(t, state[0], state[1] / math.cos(LEAN)) * math.cos(LEAN) - 9.80665
        return state[1], max(climb, 0.0) if t < 0.1 else climb      # it stands on its pad until the thrust is there

    top = lambda t, state: state[1] if t > 1.0 else 1.0  # noqa: E731
    top.terminal = True
    path = solve_ivp(rates, (0.0, 60.0), (0.0, 0.0), events=top, max_step=0.05, rtol=1e-9)
    t = np.append(np.arange(0.0, path.t[-1], 0.05), path.t[-1])
    z, w = (np.interp(t, path.t, y) for y in path.y)
    felt = push(t, z, w / math.cos(LEAN)) - 9.80665
    felt[w <= 0.0] = 0.0

    about = genesis.about.model_copy(update={"measured": genesis.measured.model_copy(update={"apogee_time": float(t[-1]), "gnss_apogee": float(z[-1]), "drift": (30.0, 40.0)})})
    case = replace(genesis, about=about, record=FlightRecord(t, z, z, None, felt))
    zero = np.zeros(len(t))
    flight = Flight(t, {"position": np.column_stack([zero, zero, z]), "acceleration": np.column_stack([zero, zero, np.gradient(w, t)]), "tilt": np.full(len(t), LEAN)},
                    [FlightEvent("liftoff", 0.0, 0.0, 0.0)], {})
    return case, flight


# --- measures -----------------------------------------------------------------------------


def test_a_perfect_simulation_has_no_errors(flown):
    case, flight = flown
    errors = differences(case, campaign.climb_of(flight), campaign.from_accelerometer(case, flight))
    assert errors["drift"] == pytest.approx(50.0)
    # The first centimetre takes the made-up rocket some hundredths of a second.
    assert {k: round(v, 1) for k, v in errors.items() if k != "drift"} == {"apogee": 0.0, "apogee_time": pytest.approx(0.0, abs=0.11), "height": pytest.approx(0.0, abs=0.7),
                                                                         "speed": pytest.approx(0.0, abs=0.2), "acceleration": pytest.approx(0.0, abs=2.0)}


def test_errors_have_the_right_sign_and_size(genesis):
    time = np.linspace(0.0, 10.0, 501)
    height = 5.0 * (100.0 - (10.0 - time) ** 2)         # thrown up at 100 m/s
    measured = genesis.measured.model_copy(update={"apogee_time": 10.0, "gnss_apogee": 500.0})
    case = replace(genesis, about=genesis.about.model_copy(update={"measured": measured}), record=FlightRecord(time, height, height, None, np.full(501, -10.0)))
    higher = differences(case, Climb(time * 1.1, height * 1.21, (11.0, 605.0), np.full(501, -10.0)))
    assert (higher["apogee"], higher["apogee_time"]) == pytest.approx((21.0, 1.0))
    share = np.where(time < 10.0, 1.0 - (1.0 - time / 11.0) ** 2, 1.0) * 605.0 - height
    assert higher["height"] == pytest.approx(100.0 * np.sqrt(np.mean(share**2)) / 500.0, rel=1e-3)
    assert math.isnan(higher["speed"]) and math.isnan(higher["drift"]), "neither an accelerometer that closes nor a satellite receiver"
    short = differences(case, Climb(time * 0.8, height * 0.64, (8.0, 320.0), np.full(501, -10.0)))
    late = time > 8.0
    assert short["apogee"] == pytest.approx(-36.0)
    assert short["height"] > 100.0 * np.sqrt(np.mean(((height - 320.0) * late) ** 2)) / 500.0, "it waits at its apogee for the record"


def test_an_apogee_is_all_that_some_flights_have():
    erebus = load_case("erebus")
    errors = differences(erebus, Climb(np.array([0.0, 1.0]), np.array([0.0, erebus.apogee]), (1.0, erebus.apogee)))
    assert errors["apogee"] == pytest.approx(0.0) and all(math.isnan(v) for k, v in errors.items() if k != "apogee")


def test_groups():
    kinds = {c.key: campaign.group(c) for c in load_dataset()}
    assert [k for k, v in kinds.items() if v == "tuned"] == ["camoes", "hedy", "juno3", "prometheus"]
    assert [k for k, v in kinds.items() if v == "doubtful"] == ["defiance", "valetudo"]


# --- accelerometer ------------------------------------------------------------------------


def test_speed_height_and_drag_come_back_from_the_accelerometer(flown):
    case, flight = flown
    felt = campaign.from_accelerometer(case, flight)
    assert felt.closes and abs(felt.speed[0]) < 0.7 and abs(felt.height[0]) < 5.0
    np.testing.assert_allclose(felt.height, flight.data["position"][:, 2], atol=5.0)
    coast, cd = campaign.coasting(case, felt), campaign.ember_polar(case)
    assert 0.3 < coast[0].min() < 0.31 and 0.6 < coast[0].max() < 0.75
    assert campaign.drag_factor(coast, cd) == pytest.approx(1.25, rel=0.01)
    assert campaign.drag_rise(coast, cd) == pytest.approx(1.0, abs=0.01)
    assert campaign.drag_rise(coast, cd * (1.0 - 0.3 * campaign.POLAR)) > 1.03, "a curve that falls with speed misses the rise"


def test_an_altimeter_that_reads_low_does_not_disturb_it(flown):
    """The vents of an altimeter are off by hundreds of metres at speed. Only its apogee is used."""
    case, flight = flown
    r = case.record
    wrong = replace(case, record=replace(r, altitude=r.altitude - 0.05 * np.gradient(r.altitude, r.time) ** 2 / 19.6))
    ours = differences(wrong, campaign.climb_of(flight), campaign.from_accelerometer(wrong, flight))
    assert ours["height"] < 0.7 < 2.0 < differences(wrong, campaign.climb_of(flight))["height"]


def test_an_accelerometer_that_stops_early_or_does_not_close_is_noticed(flown):
    case, flight = flown
    r = case.record
    assert campaign.from_accelerometer(replace(case, record=replace(r, acceleration=np.where(r.time < 4.5, r.acceleration, np.nan))), flight) is None
    assert campaign.from_accelerometer(replace(case, record=replace(r, acceleration=None)), flight) is None
    assert not campaign.from_accelerometer(replace(case, record=replace(r, acceleration=r.acceleration - 0.5)), flight).closes


# --- statistics ---------------------------------------------------------------------------


def test_averages():
    a = campaign.averages([1.0, -3.0, 5.0, math.nan])
    assert (a["mean"], a["size"], a["rms"], a["count"]) == pytest.approx((1.0, 3.0, math.sqrt(35 / 3), 3))
    assert a["standard_error"] == pytest.approx(4.0 / math.sqrt(3))
    assert math.isnan(campaign.averages([1.0])["mean"])


def test_rivalry_needs_more_than_a_lucky_flight():
    errors = np.array([3.0, -4.0, 5.0, -2.0, 6.0, -5.0, 4.0, 3.0])
    better = campaign.rivalry(errors, 1.5 * errors)
    assert better["high"] < 0.0 and (better["wins"], better["count"]) == (8, 8) and better["gap"] == pytest.approx(-2.0)
    lucky = campaign.rivalry(np.append(errors, 1.0), np.append(errors, 30.0))
    assert lucky["gap"] < 0.0 == lucky["high"] and lucky["wins"] == 1
    assert campaign.rivalry([1.0, 2.0, math.nan], [2.0, 1.0, 0.0])["count"] == 2


# --- inputs -------------------------------------------------------------------------------


def test_doubts_come_in_pairs(genesis):
    changes = campaign.doubts(genesis)
    half = len(changes) // 2
    for (name, up), (other, down) in zip(changes[:half], changes[half:]):
        assert name == other and up.keys() == down.keys()
        middle = [np.mean([up[k], down[k]], axis=0) for k in up]
        assert all(np.allclose(m, 1.0) or np.allclose(m, 0.0) for m in middle)
    assert dict(changes)["impulse"] == {"thrust_scale": 0.97} and dict(campaign.doubts(load_case("juno3")))["impulse"] == {"thrust_scale": 0.95}


def test_surfaces_enclose_the_assumed_one(genesis):
    smooth, assumed, rough = (campaign.ember_polar(c) for c in (campaign.with_surface(genesis, "smooth"), genesis, campaign.with_surface(genesis, "rough")))
    assert (smooth < assumed).all() and (assumed < rough).all()
    fins = [p for p in genesis.vehicle.stages[0].parts if p.type == "fin_set"]
    assert fins[0].thickness == 0.004, "the case itself is left alone"


# --- the same rocket in OpenRocket ----------------------------------------------------------


@pytest.mark.parametrize("key", ["genesis", "defiance"])
def test_a_design_brings_its_motor_along(key, tmp_path):
    case, path = load_case(key), tmp_path / "x.ork"
    lost = campaign.write_design(case, path)
    assert not any("thrust curve" in sentence for sentence in lost)
    mount = load_ork(path).stages[0].motors[0]
    ours, theirs = resolve_motor(case.vehicle.stages[0].motors[0].motor), resolve_motor(mount.motor)
    assert theirs.total_impulse == pytest.approx(ours.total_impulse, rel=2e-3)
    assert (theirs.propellant_mass, theirs.total_mass) == pytest.approx((ours.propellant_mass, ours.total_mass), abs=1e-3)
    assert mount.nozzle_exit_diameter == pytest.approx(ours.exit_diameter)


@pytest.fixture(scope="module")
def openrocket():
    try:
        return find_openrocket()
    except OpenRocketNotFound as e:
        pytest.skip(str(e))


@pytest.mark.slow
def test_openrocket_flies_the_rocket_of_the_dataset(openrocket, tmp_path):
    """Mass, balance and impulse at liftoff and burnout, for all sixteen."""
    cases = load_dataset()
    paths = [tmp_path / f"{c.key}.ork" for c in cases]
    for case, path in zip(cases, paths):
        campaign.write_design(case, path)
    for case, design in zip(cases, describe_all(paths, openrocket=openrocket)):
        mount, airframe = case.vehicle.stages[0].motors[0], build_geometry(case.vehicle.stages).airframe
        motor = resolve_motor(mount.motor)
        for state, left, cg in (("launch", motor.propellant_mass, motor.prop_cg[0]), ("burnout", 0.0, 0.0)):
            mass = airframe.mass + motor.case_mass + left
            z = (airframe.mass * airframe.cg[2] + motor.case_mass * (mount.station + motor.case_cg) + left * (mount.station + cg)) / mass
            theirs = design.configuration().mass[state]
            assert theirs.mass == pytest.approx(mass, abs=2e-3), (case.key, state)
            assert theirs.cg[2] == pytest.approx(z, abs=1e-3), (case.key, state)
        assert design.configuration().motors[0].total_impulse == pytest.approx(motor.total_impulse, rel=2e-3), case.key


@pytest.mark.slow
def test_ember_and_openrocket_share_their_mechanics(openrocket):
    """With one drag curve, and without what the nozzle exit does, which each models in its own way. Both flights are in standard air, which both have."""
    cases = [load_case("defiance"), load_case("valetudo")]
    for case, (theirs, cd) in zip(cases, campaign.ask_openrocket(cases, openrocket, bare=True)):
        bare = PhysicsOptions(power_on_base_drag=False, altitude_thrust=False)
        ours = campaign.climb_of(campaign.fly_ember(case, drag=campaign.drag_samples(case, cd), physics=bare)[0])
        assert ours.top == pytest.approx(theirs.top, rel=2.5e-3), case.key


# --- shapes from wind tunnels ---------------------------------------------------------------


def test_the_measured_shapes_are_drawn_right():
    """Lengths in calibres from the reports, and Ember close to the measurements as in tests/aero, where most shapes are drawn by hand."""
    drawn = {t.name: build_geometry(t.spec.stages).geometry for t in campaign.TUNNEL}
    calibres = {name: g.length / g.ref_diameter for name, g in drawn.items()}
    assert calibres["Basic Finner"] == pytest.approx(10.0, abs=1e-3) and calibres["Arcas Robin"] == pytest.approx(40.95 / 2.25)
    assert calibres["Hart's flight model"] == pytest.approx(55.06 / 5.0) and calibres["Aerobee 350"] == pytest.approx(450.45 / 22.0)
    assert calibres["AEDC missiles, 3 sets of fins"] == pytest.approx(35.625 / 3.75) and calibres["Cranfield rocket, 3 sets of fins"] == pytest.approx(19.81 / 2.35)
    drawn = {t.name: build_geometry(t.spec.stages).geometry for t in campaign.STEEP}
    assert drawn["Hobby rocket, 44 mm"].length == pytest.approx(28 * 0.0254) and drawn["Hobby rocket, 44 mm"].ref_diameter == pytest.approx(1.75 * 0.0254)
    allowed = {"slope": 0.13, "centre": 0.6, "drag": 0.09}
    for t in campaign.TUNNEL:
        ours = campaign._ember_coefficients(t)
        # Just above Mach 1 the AEDC missiles have less lift than linear theory; the fins of Stoney's models may have been laminar.
        for quantity, limit in (allowed | {"slope": 0.2} if t.name.startswith("AEDC") else allowed | {"drag": 0.22} if t.name.startswith("Stoney") else allowed).items():
            measured = np.array(getattr(t, quantity))
            if len(measured):
                assert len(measured) == len(t.mach)
                error = ours[quantity] - measured if quantity == "centre" else ours[quantity] / measured - 1.0
                assert np.sqrt(np.mean(error**2)) < limit, (t.name, quantity)


# --- report -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def made_up() -> list[Evaluation]:
    """Every case with "simulations" that are its own record made higher: Ember 1 percent, OpenRocket 3, the others 2."""
    names = [*WAYS, "borrowed", *(f"{w} bare" for w in ("ember_team", "rocketpy", "borrowed", "openrocket")), *(f"{w} {s}" for w in ("ember", "openrocket") for s in campaign.SURFACES)]
    scale = dict.fromkeys(names, 1.02) | {"ember": 1.01, "openrocket": 1.03}
    out = []
    for case in load_dataset():
        t = np.linspace(0.0, case.measured.apogee_time or 20.0, 200)
        rising = np.sin(0.5 * np.pi * t / t[-1])
        climbs = {way: Climb(t, k * case.apogee * rising, (t[-1], k * case.apogee), -9.8 * rising, (0.0, 0.0)) for way, k in scale.items()}
        polars = {name: np.full(len(campaign.POLAR), 0.5) for name in (*(w for w in scale if w.startswith(("ember", "open"))), "team")}
        leaning = Flight(t, {"tilt": np.zeros(200)}, [FlightEvent("liftoff", 0.0, 0.0, 0.0)], {})
        effect = {k: dict.fromkeys(("apogee", "apogee_time", "speed", "acceleration", "drift"), 1.0) for k in ("impulse", "mass", "wind", "rail", "all")}
        out.append(Evaluation(case, climbs, polars, campaign.from_accelerometer(case, leaning), effect))
    return out


def cells(table: str, row: str) -> list[str]:
    line = next(line for line in table.splitlines() if line.startswith(f"| {row} |"))
    return [c.strip() for c in line.strip("|").split("|")]


def test_tables_and_figures(made_up, tmp_path):
    three = ("ember", "openrocket", "rocketpy")
    predictions = [dict.fromkeys(three, campaign._ember_coefficients(t)) for t in campaign.TUNNEL]
    steep = [{who: {"force": k * np.array(t.force), "centre": np.array(t.centre) - 0.5 if t.centre else np.zeros(len(t.alpha))} for who, k in zip(three, (1.0, 1.1, 0.7))}
             for t in campaign.STEEP]
    tables, figures = campaign.report(made_up, predictions, steep)
    assert cells(tables["apogee"], "Genesis")[1:] == ["clean", "3051", "1.0", "+1.0", "+3.0", "+2.0", "+2.0"]
    assert cells(tables["apogee"], "**clean: mean size**")[-4:] == ["**1.0**", "**3.0**", "**2.0**", "**2.0**"]
    assert cells(tables["rivals"], "Apogee (%)")[1:] == ["Ember 1.0, OpenRocket 3.0", "10 of 10", "-2.0 (-2.0 to -2.0)", "yes"]
    assert cells(tables["surfaces"], "as assumed")[1:] == ["+1.0 ± 0.0", "+3.0 ± 0.0", "1.0", "3.0", "10 of 10"]
    assert cells(tables["mechanics"], "Astra")[1:] == ["+0.0", "+0.0", "-1.0", "+0.0", "-1.9"]
    assert "Camoes" not in tables["drag"] and "Hedy" in tables["drag"]
    assert cells(tables["steep"], "Arcas Robin, 2 lengths")[1:] == ["0.6", "5.6", "10 to 20", "12", "0 (+0)", "10 (+10)", "30 (-30)", *["0.50 (-0.50)"] * 3]
    assert cells(tables["steep"], "Cranfield body")[1:] == ["0.118", "1.6", "10 to 17.6", "3", "0 (+0)", "10 (+10)", "30 (-30)", "", "", ""]
    assert cells(tables["tunnel"], "Stoney's flight models, 3 lengths")[1:4] == ["axial force (%)", "0.8 to 0.9", "6"], "shapes of one name share a row"
    assert all(len({line.count("|") for line in table.splitlines()}) == 1 for table in tables.values()), "every row has all its columns"

    page = "text\n" + "".join(f"<!-- campaign: {name} -->\nstale\n<!-- end -->\nmore\n" for name in tables)
    (tmp_path / "validation.md").write_text(page)
    campaign.write_report(tmp_path, tables, figures)
    written = (tmp_path / "validation.md").read_text()
    assert "stale" not in written and written.count("more") == len(tables) and all(table in written for table in tables.values())
    assert {p.stem for p in (tmp_path / "figures").iterdir()} == {"apogee", "climb", "drag", "tunnel"}
    (tmp_path / "validation.md").write_text(written.replace("campaign: drift", "campaign: draft"))
    with pytest.raises(ValueError, match="has places for.* draft"):
        campaign.write_report(tmp_path, tables, {})
    with pytest.raises(ValueError, match="is missing"):
        campaign.read_page(tmp_path / "figures")


def test_the_command_explains_what_it_needs(monkeypatch):
    monkeypatch.delenv("EMBER_OPENROCKET_JAR", raising=False)
    with pytest.raises(SystemExit, match="no flight 'saturn'.*andromeda"):
        campaign.main(["saturn"])
    with pytest.raises(SystemExit, match="EMBER_OPENROCKET_JAR"):
        campaign.main(["astra"])
    monkeypatch.setattr(campaign, "find_openrocket", lambda: None)
    monkeypatch.setattr(campaign, "find_spec", lambda name: None)
    with pytest.raises(SystemExit, match="pip install rocketpy"):
        campaign.main(["astra"])


@pytest.fixture(scope="module")
def page() -> str:
    return campaign.read_page(campaign.DOCS)


def documented(page: str, table: str) -> str:
    return re.search(rf"<!-- campaign: {table} -->\n(.*?)\n<!-- end -->", page, re.DOTALL)[1]


def test_the_documentation_has_every_flight_and_figure(page):
    table = documented(page, "apogee")
    for case in load_dataset():
        assert cells(table, case.name)[1:3] == [campaign.group(case), f"{case.apogee:.0f}"]
    figures = re.findall(r"\(figures/(\w+)\.png\)", page)
    assert sorted(figures) == ["apogee", "climb", "drag", "tunnel"] and all((campaign.DOCS / "figures" / f"{f}.png").is_file() for f in figures)


def test_the_documentation_quotes_rocketpy(page):
    pytest.importorskip("rocketpy")
    case = load_case("bella_lui")
    error = differences(case, campaign.climb_of(campaign.fly_rocketpy(case)))
    assert float(cells(documented(page, "apogee"), case.name)[-1]) == pytest.approx(error["apogee"], abs=0.11)
    assert float(cells(documented(page, "time"), case.name)[-1]) == pytest.approx(error["apogee_time"], abs=0.11)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore")   # RocketPy's remarks on rail buttons and fins
def test_the_documentation_is_up_to_date(page, openrocket):
    """Two flights again. If this fails after a change to the physics, rerun the campaign and read the page."""
    for e in campaign.evaluate([load_case("bella_lui"), load_case("genesis")], openrocket):
        quoted = cells(documented(page, "apogee"), e.case.name)[-len(WAYS):]
        assert [float(q) for q in quoted] == pytest.approx([e.error(way, "apogee") for way in WAYS], abs=0.3), e.case.name


@pytest.mark.slow
def test_ember_stays_as_close_to_the_recorded_apogees():
    """Its own drag prediction, all clean flights: mean size of the error 4.6 percent, mean +1.5, when this was written."""
    errors = [differences(c, campaign.climb_of(campaign.fly_ember(c)[0]))["apogee"] for c in load_dataset() if campaign.group(c) == "clean"]
    found = campaign.averages(errors)
    assert found["count"] == 10 and found["size"] < 5.5 and abs(found["mean"]) < 3.0, errors
