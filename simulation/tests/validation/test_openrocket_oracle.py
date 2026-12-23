"""The OpenRocket harness against closed forms, and the ``.ork`` importer against OpenRocket.

Needs EMBER_OPENROCKET_JAR; without it only the test of the error messages runs. OpenRocket's
own example designs are read from inside the jar, so no copy of them is kept here.
"""

import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from ember_sim.geometry.build import build_geometry
from ember_sim.io.ork import load_ork
from ember_sim.validation import openrocket as oracle

CLUSTERS = ("double", "3-row", "4-row", "3-ring", "4-ring", "5-ring", "6-ring", "3-star", "4-star", "5-star", "6-star", "9-star", "9-grid")
SIMPLE = "A simple model rocket"
RHO, RADIUS, CONE, TUBE, WALL = 1000.0, 0.05, 0.2, 0.8, 0.002  # the hand-made design: kg/m^3, m
CANTED_FINS = """<trapezoidfinset><axialoffset method="bottom">0</axialoffset><fincount>4</fincount><thickness>0.002</thickness><cant>2</cant>
    <rootchord>0.08</rootchord><tipchord>0.04</tipchord><sweeplength>0.02</sweeplength><height>0.05</height></trapezoidfinset>"""

CONFIGURATION = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0"
MATERIAL = f'<material type="bulk" density="{RHO}">Testium</material>'
# One of everything whose mass or place follows a rule of its own: nested and offset clusters, automatic
# sizes, overrides that do and do not cover the contents, tabs, fillets, shoulders, caps and pods.
AWKWARD_PARTS = f"""
    <innertube><axialoffset method="bottom">-0.02</axialoffset>{MATERIAL}<length>0.15</length><outerradius>0.012</outerradius><thickness>0.001</thickness>
        <radialposition>0.005</radialposition><radialdirection>70</radialdirection><clusterconfiguration>3-ring</clusterconfiguration>
        <clusterscale>1.2</clusterscale><clusterrotation>-15</clusterrotation><subcomponents>
        <engineblock><axialoffset method="top">0.03</axialoffset>{MATERIAL}<length>0.01</length><outerradius>auto</outerradius><thickness>0.003</thickness></engineblock>
        </subcomponents></innertube>
    <tubecoupler><axialoffset method="top">-0.04</axialoffset>{MATERIAL}<length>0.1</length><outerradius>auto</outerradius><thickness>0.002</thickness>
        <overridemass>0.09</overridemass><overridesubcomponentsmass>true</overridesubcomponentsmass><subcomponents>
        <bulkhead><axialoffset method="bottom">0</axialoffset>{MATERIAL}<length>0.02</length><outerradius>auto</outerradius></bulkhead></subcomponents></tubecoupler>
    <bulkhead><axialoffset method="top">0.2</axialoffset>{MATERIAL}<length>0.004</length><outerradius>0.03</outerradius>
        <instancecount>3</instancecount><instanceseparation>0.05</instanceseparation></bulkhead>
    <masscomponent><axialoffset method="middle">0.05</axialoffset><packedlength>0.06</packedlength><packedradius>auto 0.048</packedradius><mass>0.2</mass></masscomponent>
    <parachute><axialoffset method="top">0.1</axialoffset><packedlength>0.08</packedlength><packedradius>0.02</packedradius><radialposition>0.02</radialposition>
        <radialdirection>-130</radialdirection><material type="surface" density="0.07">Cloth</material><diameter>1.2</diameter><linecount>8</linecount>
        <linelength>1.5</linelength><linematerial type="line" density="0.002">Cord</linematerial></parachute>
    <trapezoidfinset><axialoffset method="bottom">-0.05</axialoffset><rotation>25</rotation>{MATERIAL}<fincount>3</fincount><thickness>0.004</thickness>
        <crosssection>square</crosssection><rootchord>0.12</rootchord><tipchord>0.05</tipchord><sweeplength>0.06</sweeplength><height>0.08</height>
        <tabheight>0.02</tabheight><tablength>0.07</tablength><tabposition relativeto="front">0.02</tabposition><filletradius>0.008</filletradius>
        <filletmaterial type="bulk" density="1700">Epoxy</filletmaterial></trapezoidfinset>
    <podset><instancecount>3</instancecount><radiusoffset method="relative">0.004</radiusoffset><angleoffset method="relative">20</angleoffset>
        <axialoffset method="middle">0.1</axialoffset><subcomponents>
        <nosecone>{MATERIAL}<length>0.06</length><thickness>filled</thickness><shape>conical</shape><aftradius>0.015</aftradius></nosecone>
        <bodytube>{MATERIAL}<length>0.2</length><thickness>0.001</thickness><radius>0.015</radius><subcomponents>
        <ellipticalfinset><axialoffset method="bottom">0</axialoffset><rotation>40</rotation>{MATERIAL}<fincount>1</fincount><thickness>0.002</thickness>
        <crosssection>square</crosssection><rootchord>0.06</rootchord><height>0.05</height></ellipticalfinset></subcomponents></bodytube></subcomponents></podset>"""
AWKWARD_TAIL = f"""<transition>{MATERIAL}<length>0.1</length><thickness>filled</thickness><shape>ogive</shape><shapeparameter>1</shapeparameter>
    <foreradius>auto 0.9</foreradius><aftradius>0.03</aftradius><foreshoulderlength>0.05</foreshoulderlength><foreshoulderradius>0.045</foreshoulderradius>
    <foreshoulderthickness>0.004</foreshoulderthickness><foreshouldercapped>true</foreshouldercapped><overridemass>0.4</overridemass></transition>"""


def write_design(path: Path, inside: str = "", behind: str = "", configured: bool = True) -> Path:
    """A solid cone on a tube, with ``inside`` attached to the tube and ``behind`` after it."""
    configuration = f'<motorconfiguration configid="{CONFIGURATION}" default="true"/>' if configured else ""
    path.write_text(f"""<openrocket version="1.10" creator="test"><rocket><name>Test</name>{configuration}<subcomponents><stage><name>Main</name><subcomponents>
        <nosecone><name>Cone</name>{MATERIAL}<length>{CONE}</length><thickness>filled</thickness><shape>conical</shape><aftradius>{RADIUS}</aftradius></nosecone>
        <bodytube><name>Tube</name>{MATERIAL}<length>{TUBE}</length><thickness>{WALL}</thickness><radius>{RADIUS}</radius>
        <subcomponents>{inside}</subcomponents></bodytube>{behind}</subcomponents></stage></subcomponents></rocket></openrocket>""")
    return path


def motor_tube(motor: str, delay: str, *raw: str) -> str:
    """An inner tube, given further by ``raw``, with an Estes motor."""
    return f"""<innertube><name>{motor}</name><axialoffset method="bottom">0.01</axialoffset><length>0.1</length><thickness>0.0005</thickness>{"".join(raw)}
        <motormount><overhang>0.003</overhang><motor configid="{CONFIGURATION}"><manufacturer>Estes</manufacturer><designation>{motor}</designation>
        <delay>{delay}</delay></motor></motormount></innertube>"""


def cluster(pattern: str) -> str:
    """A turned and spread cluster of motor tubes, itself off the centreline."""
    return motor_tube("C6", "5", f"""<outerradius>0.0095</outerradius><radialposition>0.004</radialposition><radialdirection>30</radialdirection>
        <clusterconfiguration>{pattern}</clusterconfiguration><clusterscale>1.1</clusterscale><clusterrotation>20</clusterrotation>""")


def test_missing_openrocket_is_explained(monkeypatch, tmp_path):
    monkeypatch.delenv(oracle.ENV_VAR, raising=False)
    with pytest.raises(oracle.OpenRocketNotFound, match=oracle.ENV_VAR):
        oracle.find_openrocket()
    with pytest.raises(oracle.OpenRocketNotFound, match="no OpenRocket jar at"):
        oracle.find_openrocket(tmp_path / "nothing.jar")
    with zipfile.ZipFile(tmp_path / "core.jar", "w") as z:
        z.writestr("info/openrocket/core/Nothing.class", b"")
    monkeypatch.setenv("GRADLE_USER_HOME", str(tmp_path))
    with pytest.raises(oracle.OpenRocketNotFound, match="does not contain its dependencies"):
        oracle.find_openrocket(tmp_path / "core.jar")


@pytest.fixture(scope="module")
def openrocket():
    try:
        return oracle.find_openrocket()
    except oracle.OpenRocketNotFound as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def designs(openrocket, tmp_path_factory) -> dict[str, tuple[Path, oracle.Design]]:
    """Every design used here with OpenRocket's description of it, all from one Java process."""
    folder = tmp_path_factory.mktemp("ork")
    paths = [write_design(folder / "cone.ork"), write_design(folder / "motorless.ork", configured=False),
             write_design(folder / "awkward.ork", AWKWARD_PARTS, AWKWARD_TAIL), *(write_design(folder / f"{p}.ork", cluster(p)) for p in CLUSTERS)]
    with zipfile.ZipFile(openrocket.classpath[0]) as jar:
        for name in jar.namelist():
            if name.startswith("datafiles/examples/") and name.endswith(".ork"):
                paths.append(folder / Path(name).name)
                paths[-1].write_bytes(jar.read(name))
    return {p.stem: (p, d) for p, d in zip(paths, oracle.describe_all(paths, openrocket=openrocket))}


@pytest.mark.parametrize("name", ["cone", "motorless"])
def test_mass_properties_of_a_cone_on_a_tube(designs, name):
    empty = designs[name][1].configuration().mass["empty"]
    inner = RADIUS - WALL
    cone, tube = RHO * math.pi * RADIUS**2 * CONE / 3, RHO * math.pi * (RADIUS**2 - inner**2) * TUBE
    z = (cone * (TUBE + CONE / 4) + tube * TUBE / 2) / (cone + tube)
    axial = 0.3 * cone * RADIUS**2 + tube * (RADIUS**2 + inner**2) / 2
    transverse = (3 / 80 * cone * (4 * RADIUS**2 + CONE**2) + cone * (TUBE + CONE / 4 - z) ** 2
                  + tube * (3 * (RADIUS**2 + inner**2) + TUBE**2) / 12 + tube * (TUBE / 2 - z) ** 2)
    assert empty.mass == pytest.approx(cone + tube, rel=1e-3)
    np.testing.assert_allclose(empty.cg, [0, 0, z], atol=1e-3)
    np.testing.assert_allclose(np.diag(empty.inertia), [transverse, transverse, axial], rtol=2e-3)


def test_component_list_accounts_for_the_whole_airframe(designs):
    for name, (_, design) in designs.items():
        assert sum(c.mass for c in design.components) == pytest.approx(design.configurations[0].mass["empty"].mass, rel=1e-9), name


# --- the importer -------------------------------------------------------------------------


@pytest.mark.parametrize("pattern", CLUSTERS)
def test_imported_clusters_sit_where_openrocket_puts_them(designs, pattern):
    path, design = designs[pattern]
    mount = load_ork(path).stages[0].motors[0]
    ours = np.array([[x, y, mount.station] for x, y in mount.positions])
    theirs = design.configuration().motors[0].aft_positions
    order = lambda p: p[np.lexsort(np.round(p.T, 6))]  # noqa: E731
    np.testing.assert_allclose(order(ours), order(theirs), atol=1e-8)


def test_flight_configurations_have_the_same_names(designs):
    for name, (path, design) in designs.items():
        if name != "motorless":  # OpenRocket makes one up when a file has none
            spec = load_ork(path)
            assert spec.metadata["configurations"] == [c.name for c in design.configurations], name
            assert spec.metadata["configuration"] == design.configuration().name, name


def test_awkward_design_weighs_and_balances_the_same(designs):
    path, design = designs["awkward"]
    ours, theirs = build_geometry(load_ork(path).stages).airframe, design.configuration().mass["empty"]
    assert ours.mass == pytest.approx(theirs.mass, rel=2e-4)
    np.testing.assert_allclose(ours.cg, theirs.cg, atol=1e-4)
    # OpenRocket treats fins as rectangles and their tabs as fins in its inertia, hence the wide margin about the axis.
    np.testing.assert_allclose(np.diag(ours.inertia), np.diag(theirs.inertia), rtol=0.05)


def test_imported_examples_weigh_and_balance_the_same(designs):
    """All of OpenRocket's examples. What it ships unmeasured we compute ourselves, so 0.15 percent is the
    difference between two mass models; strap-on boosters are not imported and are compared without."""
    examples = [k for k in designs if k not in (*CLUSTERS, "cone", "motorless", "awkward")]
    assert len(examples) >= 10
    for name in examples:
        path, design = designs[name]
        c = design.configuration()
        built = build_geometry(load_ork(path).stages)
        mass, z = c.mass["empty"].mass, c.mass["empty"].cg[2]
        if "booster" in name.lower():
            core = [p for p in design.components if p.stage == 0]
            mass = sum(p.mass for p in core)
            z = sum(p.mass * p.cg_z for p in core) / mass
        assert built.airframe.mass == pytest.approx(mass, rel=1.5e-3), name
        assert built.airframe.cg[2] == pytest.approx(z, abs=5e-4 * c.length), name
        assert (built.geometry.length, built.geometry.ref_diameter) == pytest.approx((c.length, c.ref_diameter), abs=2e-4), name


def test_imported_motors_match_in_every_configuration(designs):
    """Position, mass and impulse of every motor of a cluster; embedded curves have their times rounded to 1 ms."""
    checked = 0
    for name, (path, design) in designs.items():
        for c in (c for c in design.configurations if c.motors):
            spec = load_ork(path, c.id)
            theirs = [(p, m) for m in c.motors for p in m.aft_positions]
            for stage, z in zip(spec.stages, build_geometry(spec.stages).stage_offsets):
                for mount in stage.motors:
                    for x, y in mount.positions:
                        distance, _, m = min((np.linalg.norm(p - [x, y, z + mount.station]), k, m) for k, (p, m) in enumerate(theirs))
                        assert distance < 1e-6, name
                        if not isinstance(mount.motor, str):
                            assert mount.motor.total_mass == pytest.approx(m.launch_mass), name
                            assert mount.motor.total_mass - mount.motor.propellant_mass == pytest.approx(m.burnout_mass), name
                            assert np.trapezoid(mount.motor.thrust, mount.motor.time) == pytest.approx(np.trapezoid(m.thrust, m.time), rel=2e-3), name
                        checked += 1
    assert checked > 100


# --- aerodynamics and flight --------------------------------------------------------------


def test_aerodynamic_conventions(openrocket, tmp_path):
    """Slender-body theory gives a cone CN_alpha = 2 with its centre of pressure two thirds back (Barrowman 1967)."""
    machs, alphas = [0.1, 0.3], np.radians([0.0, 3.0])
    path = write_design(tmp_path / "finned.ork", CANTED_FINS)
    a = oracle.aero_sweep(path, machs, alphas, roll_rate=3.0, by_component=True, openrocket=openrocket)
    cone = a.components["Cone"]
    assert cone["cn_alpha"][0, 0] == pytest.approx(2.0, rel=1e-6)
    assert cone["z_cp"][0, 0] == pytest.approx(TUBE + CONE / 3, abs=1e-4)
    assert (a.length, a.ref_diameter, a.ref_area) == pytest.approx((CONE + TUBE, 2 * RADIUS, math.pi * RADIUS**2))

    np.testing.assert_allclose(a["cm"][:, 1], a["cn"][:, 1] * a["z_cp"][:, 1] / a.ref_diameter, rtol=1e-9)
    np.testing.assert_allclose(a["cl"], a["cl_forcing"] - a["cl_damping"], atol=1e-12)
    assert (a["cl_forcing"] > 0).all() and (a["cl_damping"] > 0).all(), "positive cant and positive roll rate are both about +z"
    for key in ("cd", "cd_friction", "cd_pressure", "cd_base", "cn", "cm"):
        np.testing.assert_allclose(sum(c[key] for c in a.components.values()), a[key], rtol=1e-6, atol=1e-9, err_msg=key)

    point = a.database().points[3]
    assert (point.mach, point.alpha, point.cn) == (0.3, alphas[1], a["cn"][1, 1])
    assert point.reynolds == pytest.approx(0.3 * 340.3 * 0.1 / 1.46e-5, rel=0.03)


@pytest.mark.slow
def test_rerunning_a_stored_simulation_reproduces_its_result(openrocket, designs):
    path, design = designs[SIMPLE]
    stored = design.simulations[0]["stored_summary"]
    again = oracle.simulate(path, simulation=0, openrocket=openrocket).summary
    for key in ("apogee", "time_to_apogee", "max_velocity", "max_acceleration", "rail_exit_velocity"):
        assert again[key] == pytest.approx(stored[key], rel=0.01), key  # the wind in it is random


@pytest.mark.slow
def test_parachute_follows_the_same_motor_as_in_openrocket(openrocket, tmp_path):
    """Three motors: the first in the file is plugged, the second fires its ejection charge after the third."""
    motors = [motor_tube(m, delay, f"<outerradius>0.0125</outerradius><radialposition>0.03</radialposition><radialdirection>{turn}</radialdirection>")
              for m, delay, turn in (("D12", "none", 0), ("C6", "5", 120), ("A8", "3", 240))]
    path = write_design(tmp_path / "three.ork", "<parachute><name>Chute</name><diameter>1</diameter><deployevent>ejection</deployevent></parachute>" + "".join(motors))
    trigger = next(p.trigger for p in load_ork(path).stages[0].parts if p.type == "parachute")
    # Such motors lift this heavy body only in low gravity.
    events = oracle.simulate(path, gravity=1.0, wind_speed=0, openrocket=openrocket).branches[0].events
    burnout = {e.source: e.time for e in events if e.type == "BURNOUT"}
    opened = next(e.time for e in events if e.type == "RECOVERY_DEVICE_DEPLOYMENT")
    assert set(burnout) == {"D12", "C6", "A8"} and trigger.event == "burnout"
    assert opened == pytest.approx(burnout["A8"] + trigger.delay, abs=0.01)


@pytest.mark.slow
def test_flight_conventions(openrocket, designs):
    """A rail leaning east throws the rocket east; wind from the north carries it south under its parachute."""
    path, design = designs[SIMPLE]
    fly = lambda: oracle.simulate(path, configuration="[C6-5]", rail_length=1.5, rail_elevation_deg=80, rail_azimuth_deg=90, wind_speed=3,  # noqa: E731
                                  wind_from_deg=0, earth="FLAT", gravity=9.80665, time_step=0.02, openrocket=openrocket)
    flight = fly()
    h = flight.history
    top = int(np.argmax(h["altitude"]))
    assert h["position_x"][top] > 30 and h["position_y"][-1] < -100
    assert flight.summary["apogee"] == pytest.approx(h["altitude"].max())
    assert flight.branches[0].event("APOGEE").time == pytest.approx(flight.summary["time_to_apogee"], abs=0.05)

    c = design.configuration("[C6-5]")
    assert h["mass"][0] == pytest.approx(c.mass["launch"].mass)
    assert flight.body_aft_x - h["cg_location"][0] == pytest.approx(c.mass["launch"].cg[2])
    burn = np.isfinite(h["thrust_force"])
    assert np.trapezoid(h["thrust_force"][burn], h["time"][burn]) == pytest.approx(c.motors[0].total_impulse, rel=0.02)

    np.testing.assert_array_equal(fly().history["altitude"], h["altitude"], err_msg="the seed should make runs repeatable")
