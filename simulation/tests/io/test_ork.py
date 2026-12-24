"""OpenRocket import: geometry, mass, motors and events of small designs written out here.

``tests/validation/test_openrocket_oracle.py`` compares whole rockets with OpenRocket itself.
"""

import gzip
import math
import zipfile

import numpy as np
import pytest

from ember_sim.geometry.build import build_geometry
from ember_sim.io import ork
from ember_sim.io.ork import OrkError, load_ork
from ember_sim.spec import VehicleSpec
from ember_sim.spec.vehicle import ThrustCurve

RHO = 1000.0
MATERIAL = f'<material type="bulk" density="{RHO}">Testium</material>'
CONFIGURATIONS = """
    <motorconfiguration configid="aaa" default="true"><name>small</name></motorconfiguration>
    <motorconfiguration configid="bbb"><name>large</name></motorconfiguration>"""
# A triangular 100 N s curve; 50 g of propellant makes it a composite (204 s).
RSE = """<engine-database><engine-list><engine mfg="Acme" code="H100" dia="38" len="200" initWt="150" propWt="50">
    <data><eng-data t="0" f="0"/><eng-data t="1" f="100"/><eng-data t="1" f="100"/><eng-data t="2" f="0"/></data></engine></engine-list></engine-database>"""


def comp(kind: str, *raw: str, inside: str = "", material: str = MATERIAL, **values) -> str:
    """One component element; keyword arguments become child elements."""
    fields = "".join(f"<{k}>{v}</{k}>" for k, v in values.items())
    return f"<{kind}>{material}{fields}{''.join(raw)}<subcomponents>{inside}</subcomponents></{kind}>"


def at(method: str, offset: float) -> str:
    return f'<axialoffset method="{method}">{offset}</axialoffset>'


def motor(configuration: str = "aaa", delay: str = "5.0", digest: str = "0ab1", designation: str = "H100") -> str:
    return (f'<motor configid="{configuration}"><manufacturer>Acme</manufacturer><designation>{designation}</designation><digest>{digest}</digest>'
            f"<diameter>0.038</diameter><length>0.2</length><delay>{delay}</delay></motor>")


def mount(*raw: str, overhang: float = 0.0) -> str:
    return f"<motormount>{''.join(raw)}<overhang>{overhang}</overhang></motormount>"


def document(stages: str, head: str = CONFIGURATIONS, tail: str = "") -> str:
    return f'<openrocket version="1.10" creator="test"><rocket><name>Test</name>{head}<subcomponents>{stages}</subcomponents></rocket>{tail}</openrocket>'


def nose(**kw) -> str:
    return comp("nosecone", **{"name": "Nose", "shape": "conical", "length": 0.1, "aftradius": 0.05, "thickness": 0.002, **kw})


def tube(inside: str = "", *raw: str, **kw) -> str:
    return comp("bodytube", *raw, inside=inside, **{"name": "Tube", "length": 0.4, "radius": 0.05, "thickness": 0.002, **kw})


@pytest.fixture
def load(tmp_path):
    def _load(stage: str, *, configuration=None, curves=None, stages=None, **kw):
        path = tmp_path / "test.ork"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("rocket.ork", document(stages or comp("stage", name="Main", inside=stage), **kw))
            for digest, text in (curves or {}).items():
                z.writestr(f"thrustcurves/{digest}.rse", text)
        return load_ork(path, configuration)

    return _load


def warnings(spec: VehicleSpec) -> str:
    return "\n".join(spec.metadata["import_warnings"])


def ring_mass(outer: float, inner: float, length: float, density: float = RHO) -> float:
    return density * math.pi * (outer**2 - inner**2) * length


# --- shape and position -------------------------------------------------------------------


def test_reads_zip_gzip_and_plain_xml(tmp_path):
    xml = document(comp("stage", name="Main", inside=nose() + tube())).encode()
    with zipfile.ZipFile(tmp_path / "zip.ork", "w") as z:
        z.writestr("rocket.ork", xml)
    (tmp_path / "gzip.ork").write_bytes(gzip.compress(xml))
    (tmp_path / "plain.ork").write_bytes(xml)
    specs = [load_ork(tmp_path / f"{kind}.ork") for kind in ("zip", "gzip", "plain")]
    assert specs[0].stages == specs[1].stages == specs[2].stages
    assert [c.name for c in specs[0].stages[0].body] == ["Nose", "Tube"]


def test_every_position_method_puts_parts_at_the_same_station(load):
    """Nose 0 to 0.1 m and tube 0.1 to 0.5 m from the tip, so station = 0.5 - x."""
    ring = lambda name, *where: comp("bulkhead", *where, name=name, length=0.02, outerradius=0.02)  # noqa: E731
    inside = "".join([
        ring("top", at("top", 0.05)), ring("middle", at("middle", 0.01)), ring("bottom", at("bottom", -0.03)), ring("absolute", at("absolute", 0.25)),
        ring("old", '<position type="top">0.05</position>'),
        comp("innertube", at("bottom", 0.0), name="Inner", length=0.2, outerradius=0.03, thickness=0.001, inside=ring("nested", at("top", 0.01))),
    ])
    stations = build_geometry(load(nose() + tube(inside)).stages).stations
    expected = {"top": 0.33, "middle": 0.18, "bottom": 0.03, "absolute": 0.23, "old": 0.33, "Inner": 0.0, "nested": 0.17}
    assert {k: round(stations[k][0], 9) for k in expected} == pytest.approx(expected)


def test_automatic_radii_follow_the_neighbours_not_the_stored_number(load):
    stage = (nose(aftradius="auto 0.9") + tube(name="A", radius="auto 0.9") + tube(name="B", radius=0.03)
             + comp("transition", name="Tail", shape="conical", length=0.05, foreradius="auto", aftradius=0.02, thickness="filled"))
    n, a, b, tail = load(stage).stages[0].body
    assert n.diameter == a.diameter == b.diameter == tail.fore_diameter == pytest.approx(0.06)
    assert tail.wall_thickness is None


def test_automatic_ring_fits_its_surroundings(load):
    """A centring ring takes the tube's bore outside and the widest inner tube through it inside."""
    inner = comp("innertube", at("bottom", 0.0), name="Mount", length=0.2, outerradius=0.02, thickness=0.001)
    ring = comp("centeringring", at("bottom", 0.0), name="Ring", length=0.005, outerradius="auto", innerradius="auto")
    ahead = comp("centeringring", at("top", 0.0), name="Ahead", length=0.005, outerradius="auto", innerradius="auto")
    parts = {p.name: p for p in load(nose() + tube(inner + ring + ahead)).stages[0].parts}
    assert (parts["Ring"].diameter, parts["Ring"].inner_diameter) == pytest.approx((0.096, 0.04))
    assert parts["Ahead"].inner_diameter == 0.0


def test_shoulders_and_caps_keep_their_mass_and_place(load):
    shoulders = dict(foreshoulderlength=0.03, foreshoulderradius=0.02, foreshoulderthickness=0.002, foreshouldercapped="true",
                     aftshoulderlength=0.04, aftshoulderradius=0.015, aftshoulderthickness=0.001, aftshouldercapped="false")
    tail = comp("transition", name="Tail", shape="conical", length=0.05, foreradius=0.05, aftradius=0.03, thickness=0.001, **shoulders)
    built = build_geometry(load(nose() + tail).stages)
    masses = {i.name: i.mass for i in built.items}
    assert masses["Tail fore shoulder"] == pytest.approx(ring_mass(0.02, 0.018, 0.03))
    assert masses["Tail fore shoulder cap"] == pytest.approx(ring_mass(0.018, 0.0, 0.002))
    assert masses["Tail aft shoulder"] == pytest.approx(ring_mass(0.015, 0.014, 0.04))
    assert built.stations["Tail fore shoulder"] == pytest.approx((0.05, 0.08))
    assert built.stations["Tail fore shoulder cap"] == pytest.approx((0.078, 0.08))
    assert built.stations["Tail aft shoulder"] == pytest.approx((-0.04, 0.0))


def test_flipped_nose_cone_becomes_a_tail_cone(load):
    tail = nose(name="Tail", isflipped="true", shape="ogive", aftshoulderlength=0.02, aftshoulderradius=0.04, aftshoulderthickness=0.002)
    spec = load(nose() + tube() + tail)
    body = spec.stages[0].body[-1]
    assert (body.type, body.fore_diameter) == ("transition", 0.1) and body.aft_diameter < 1e-3
    built = build_geometry(spec.stages)
    assert built.stations["Tail fore shoulder"] == pytest.approx((0.1, 0.12))


def test_transition_from_a_point_becomes_a_nose_cone(load):
    tip = comp("transition", name="Tip", shape="ogive", shapeparameter=1.0, length=0.1, foreradius=0.0, aftradius=0.05, thickness=0.002)
    body = load(tip + tube()).stages[0].body[0]
    assert (body.type, body.shape, body.diameter) == ("nose_cone", "ogive", 0.1)


def test_a_nose_with_a_flat_face_is_rounded(load):
    """OpenRocket allows a power series with the exponent zero, which is a cylinder."""
    spec = load(nose(shape="power", shapeparameter=0.0) + tube())
    assert spec.stages[0].body[0].shape_param == 0.1
    assert any("flat face" in w for w in spec.metadata["import_warnings"])


def test_tube_without_length_still_holds_its_contents(load):
    """Designers use one to hang fins where there is no airframe."""
    fins = comp("ellipticalfinset", at("top", 0.0), name="Fins", fincount=3, rootchord=0.05, height=0.05, thickness=0.003)
    built = build_geometry(load(nose() + tube() + tube(fins, name="Phantom", length=0.0)).stages)
    assert built.geometry.length == pytest.approx(0.5, abs=1e-3)
    assert built.stations["Fins"] == pytest.approx((-0.05, 0.0), abs=1e-3)


# --- fins ---------------------------------------------------------------------------------


def test_fillet_cross_section():
    """Against direct integration between the body circle and the fillet circle, and the flat-wall limit."""
    r, body = 0.01, 0.03
    top = math.sqrt((body + r) ** 2 - r**2)
    y = np.linspace(top * body / (body + r), top, 200_001)  # from where the circles touch to the tangent point on the fin
    width = r - np.sqrt(r**2 - (top - y) ** 2) - np.sqrt(np.clip(body**2 - y**2, 0.0, None))
    area = np.trapezoid(width, y)
    assert ork._fillet(r, body) == pytest.approx((area, np.trapezoid(width * y, y) / area), rel=1e-6)
    area, radius = ork._fillet(1e-3, 1.0)
    assert (area, radius - 1.0) == pytest.approx((1e-6 * (1 - math.pi / 4), 1e-3 * (5 / 6 - math.pi / 4) / (1 - math.pi / 4)), rel=1e-2)


def test_fins_keep_planform_sense_of_rotation_tabs_and_fillets(load):
    epoxy = '<filletmaterial type="bulk" density="1200.0">Epoxy</filletmaterial><tabposition relativeto="front">0.01</tabposition>'
    fins = comp("trapezoidfinset", at("bottom", 0.0), epoxy, name="Fins", fincount=4, rootchord=0.1, tipchord=0.05, sweeplength=0.03, height=0.06,
                thickness=0.004, crosssection="rounded", cant=1.5, rotation=30.0, tabheight=0.02, tablength=0.06, filletradius=0.005)
    parts = load(nose() + tube(fins)).stages[0].parts
    fin, roots = parts[0], parts[1:]
    assert (fin.count, fin.root_chord, fin.tip_chord, fin.span, fin.sweep, fin.section) == (4, 0.1, 0.05, 0.06, 0.03, "rounded")
    assert fin.cant_deg == 1.5 and fin.rotation_deg == -30.0, "roll angles run the other way, spin does not"

    area, centroid = ork._fillet(0.005, 0.05)
    tab, fillets = RHO * 0.02 * 0.06 * 0.004, 1200 * 2 * area * 0.1
    assert len(roots) == 4 and roots[0].mass == pytest.approx(tab + fillets, abs=1e-8)
    # Root leading edge at 0.4 m from the tip: tab from 0.41 to 0.47 m, fillets centred at 0.45 m.
    built = build_geometry(load(nose() + tube(fins)).stages)
    item = next(i for i in built.items if i.name == roots[0].name)
    x = (tab * 0.44 + fillets * 0.45) / (tab + fillets)
    radius = (tab * 0.04 + fillets * centroid) / (tab + fillets)
    np.testing.assert_allclose(item.cg, [radius * math.cos(math.radians(30)), -radius * math.sin(math.radians(30)), 0.5 - x], atol=1e-6)


def test_lugs_and_buttons_keep_their_roll_position(load):
    """Turned like everything else, because roll angles run the other way; without one OpenRocket puts them opposite to the first fin."""
    turned = lambda angle: f'<angleoffset method="relative">{angle}</angleoffset>'  # noqa: E731
    lug = dict(length=0.03, radius=0.004, thickness=0.0005)
    button = dict(instancecount=2, instanceseparation=0.2, outerdiameter=0.01, innerdiameter=0.008, height=0.01)
    inside = comp("launchlug", turned(30.0), name="Lug", **lug) + comp("launchlug", "<radialdirection>-20</radialdirection>", name="Old lug", **lug)
    inside += comp("launchlug", name="Plain lug", **lug) + comp("railbutton", turned(-75.0), name="Buttons", **button)
    items = {i.name: i for i in build_geometry(load(nose() + tube(inside)).stages).geometry.drag_items}
    angles = {name: math.degrees(math.atan2(i.lateral[1], i.lateral[0])) for name, i in items.items()}
    assert {k: abs(v) if k == "Plain lug" else v for k, v in angles.items()} == pytest.approx({"Lug": -30.0, "Old lug": 20.0, "Plain lug": 180.0, "Buttons": 75.0})


def test_freeform_fins(load):
    points = "<finpoints>" + "".join(f'<point x="{x}" y="{y}"/>' for x, y in ((0, 0), (0.02, 0.05), (0.06, 0.05), (0.08, 0))) + "</finpoints>"
    fin = load(nose() + tube(comp("freeformfinset", points, name="Fins", fincount=3, thickness=0.003))).stages[0].parts[0]
    assert fin.shape == "freeform" and fin.points[1] == (0.02, 0.05)
    assert (fin.root_chord, fin.span) == (0.08, 0.05)


# --- mass ---------------------------------------------------------------------------------


@pytest.mark.parametrize("covers", [False, True])
def test_mass_override_with_and_without_the_contents(load, covers):
    ring = comp("bulkhead", at("top", 0.0), name="Ring", length=0.01, outerradius=0.03)
    built = build_geometry(load(nose(overridemass=0) + tube(ring, overridemass=0.7, overridesubcomponentsmass=str(covers).lower())).stages)
    assert built.airframe.mass == pytest.approx(0.7 + (0.0 if covers else ring_mass(0.03, 0.0, 0.01)), abs=1e-9)
    if covers:
        assert built.airframe.cg[2] == pytest.approx(0.2, abs=1e-6), "OpenRocket puts such a mass at the CG of the tube itself"


def test_cg_override_is_measured_from_the_other_end(load):
    """0.05 m aft of the fore end of a 0.4 m tube is 0.35 m from its aft end."""
    built = build_geometry(load(nose(overridemass=0) + tube(overridecg=0.05)).stages)
    assert built.airframe.cg[2] == pytest.approx(0.35, abs=1e-5)


@pytest.mark.parametrize("kind", ["transition", "fins"])
@pytest.mark.parametrize("override, mass, cg_from_fore", [("<overridemass>0.9</overridemass>", 0.9, None), ("<overridecg>0.02</overridecg>", None, 0.02)])
def test_override_speaks_for_shoulders_and_tabs_too(load, kind, override, mass, cg_from_fore):
    """They become separate parts, so an override on the component has to swallow them."""

    def airframe(raw: str = ""):
        """Only the component in question weighs anything. It is 0.05 m long and ends at station 0."""
        if kind == "transition":
            rest = comp("transition", raw, name="Tail", shape="conical", length=0.05, foreradius=0.05, aftradius=0.03, thickness=0.001,
                        aftshoulderlength=0.04, aftshoulderradius=0.02, aftshoulderthickness=0.002, aftshouldercapped="true")
        else:
            rest = tube(comp("ellipticalfinset", at("bottom", 0.0), raw, name="Fins", fincount=3, rootchord=0.05, height=0.05, thickness=0.004,
                             tabheight=0.02, tablength=0.03, filletradius=0.004), overridemass=0)
        return build_geometry(load(nose(overridemass=0) + rest).stages).airframe

    apart, whole = airframe(), airframe(override)
    assert whole.mass == pytest.approx(mass or apart.mass, rel=1e-6)
    assert whole.cg[2] == pytest.approx(0.05 - cg_from_fore if cg_from_fore else apart.cg[2], abs=1e-6)


def test_cg_override_covers_all_copies(load):
    """Three rings 0.1 m apart whose common CG is said to be 0.12 m behind the first one's fore end."""
    rings = comp("bulkhead", at("top", 0.05), name="Rings", length=0.01, outerradius=0.02, instancecount=3, instanceseparation=0.1, overridecg=0.12, overridemass=0.3)
    spec = load(nose(overridemass=0) + tube(rings, overridemass=0))
    built = build_geometry(spec.stages)
    assert (built.airframe.mass, built.airframe.cg[2]) == pytest.approx((0.3, 0.4 - 0.05 - 0.12))
    assert (spec.stages[0].parts[0].count, spec.stages[0].parts[0].spacing) == (3, 0.1)
    assert built.stations["Rings"] == pytest.approx((0.4 - 0.05 - 0.21, 0.35))


@pytest.mark.parametrize("flag, mass, cg", [("true", 2.0, 0.2), ("false", None, None)])
def test_stage_override_becomes_a_measurement(load, flag, mass, cg):
    override = f"<overridemass>2.0</overridemass><overridecg>0.3</overridecg><overridesubcomponents>{flag}</overridesubcomponents>"
    plain = build_geometry(load(nose() + tube()).stages).airframe
    built = build_geometry(load("", stages=comp("stage", override, name="Main", inside=nose() + tube())).stages).airframe
    if mass is None:  # it adds to the components instead of replacing them
        mass, cg = plain.mass + 2.0, (plain.mass * plain.cg[2] + 2.0 * 0.2) / (plain.mass + 2.0)
    assert (built.mass, built.cg[2]) == pytest.approx((mass, cg))


def test_stage_override_over_components_without_mass(load):
    """An outline that carries only a weighed total still needs an inertia: that of a cylinder 0.5 m long."""
    override = "<overridemass>2.0</overridemass><overridesubcomponentsmass>true</overridesubcomponentsmass>"
    spec = load("", stages=comp("stage", override, name="Main", inside=nose(overridemass=0) + tube(overridemass=0)))
    built = build_geometry(spec.stages).airframe
    assert built.mass == 2.0
    np.testing.assert_allclose(np.diag(built.inertia), 2.0 * np.array([0.05**2 / 4 + 0.5**2 / 12] * 2 + [0.05**2 / 2]))
    assert "uniform cylinder" in warnings(spec)


def test_packed_mass_with_automatic_radius_keeps_its_volume(load):
    chute = comp("masscomponent", at("top", 0.0), name="Load", packedlength=0.1, packedradius="auto 0.024", mass=0.1)
    part = load(nose() + tube(chute)).stages[0].parts[0]
    assert (part.diameter, part.length) == pytest.approx((0.096, 0.1 / 4))


def test_material_matches_ours_by_name_and_density(load):
    glass = '<material type="bulk" density="1850.0">Fiberglass</material>'
    odd = '<material type="bulk" density="2000.0">[material:G10 fiberglass]</material>'
    plastic = '<material type="bulk" density="900.0">Plastic</material>'
    parts = [comp("bulkhead", name=n, length=0.01, outerradius=0.02, material=m) for n, m in (("a", glass), ("b", odd), ("c", plastic))]
    a, b, c = load(nose() + tube("".join(parts))).stages[0].parts
    assert a.material == "fiberglass"
    assert (b.material.name, b.material.density, b.material.youngs_modulus) == ("G10 fiberglass", 2000.0, 18e9)
    assert c.material.youngs_modulus == 3e9, "'plastic' is not PLA"


# --- motors -------------------------------------------------------------------------------


def test_embedded_thrust_curve_and_library_name(load):
    inner = comp("innertube", at("bottom", 0.0), mount(motor(), motor("bbb", digest="ffff", designation="I200"), overhang=0.01), name="Mount",
                 length=0.2, outerradius=0.02, thickness=0.001)
    stage = nose() + tube(inner)
    m = load(stage, curves={"0ab1": RSE}).stages[0].motors[0]
    assert m.station == -0.01 and m.positions == [(0.0, 0.0)]
    assert isinstance(m.motor, ThrustCurve) and m.motor.burn == "core"
    assert (m.motor.manufacturer, m.motor.name, m.motor.time, m.motor.thrust) == ("Acme", "H100", [0.0, 1.0, 2.0], [0.0, 100.0, 0.0])
    assert (m.motor.total_mass, m.motor.propellant_mass, m.motor.diameter, m.motor.length) == pytest.approx((0.15, 0.05, 0.038, 0.2))
    other = load(stage, curves={"0ab1": RSE}, configuration="large")
    assert other.stages[0].motors[0].motor == "Acme I200" and "Mount needs the Acme I200 from the motor library" in warnings(other)
    assert other.metadata["motors"]["Mount motor"] | {"length": 0.2, "delay": "5.0"} == other.metadata["motors"]["Mount motor"]
    assert load(stage, configuration="bbb").stages == other.stages, "a configuration can be named or given by id"
    with pytest.raises(OrkError, match="it has small, large"):
        load(stage, configuration="medium")


@pytest.mark.parametrize("cg, found", [
    # mm from the front, of the loaded, the half burnt and the empty motor
    ((86.7, 84, 80), {"case_cg": 0.12, "propellant_offset": 0.1, "propellant_length": 0.2, "burn": "core"}),
    ((60, 64, 80), {"case_cg": 0.12, "propellant_offset": 0.18, "propellant_length": 0.04, "burn": "core"}),
    ((86.7, 70, 80), {"case_cg": 0.12, "propellant_offset": 0.1, "propellant_length": 0.2, "burn": "end"}),
    ((100, 100, 100), {"case_cg": None, "propellant_offset": None, "propellant_length": None, "burn": "core"}), (("", "", ""), {"case_cg": None, "burn": "core"}),
])
def test_the_balance_of_an_embedded_motor(load, cg, found):
    """A case of 100 g and 50 g of propellant."""
    rse = '<engine-database><engine-list><engine mfg="Acme" code="H100" dia="38" len="200" initWt="150" propWt="50" auto-calc-mass="0" auto-calc-cg="0"><data>'
    rse += "".join(f'<eng-data t="{t}" f="{f}" m="{m}" cg="{z}"/>' for t, f, m, z in zip((0, 1, 2), (0, 100, 0), (150, 125, 100), cg)) + "</data></engine></engine-list></engine-database>"
    inner = comp("innertube", at("bottom", 0.0), mount(motor()), name="Mount", length=0.2, outerradius=0.02, thickness=0.001)
    curve = load(nose() + tube(inner), curves={"0ab1": rse}).stages[0].motors[0].motor
    assert {name: getattr(curve, name) for name in found} == {name: value if value is None or isinstance(value, str) else pytest.approx(value, abs=5e-4) for name, value in found.items()}


def test_configurations_are_labelled_by_their_motors(load):
    """The label OpenRocket shows: stages by ";", counts of clusters and pods, P for plugged."""
    cluster = comp("innertube", mount(motor(delay="none"), motor("bbb", delay="3.5", designation="C6")), name="Cluster", length=0.1, outerradius=0.01,
                   thickness=0.001, clusterconfiguration="3-ring")
    pods = comp("podset", name="Pods", instancecount=2, inside=tube("", mount(motor(delay="0.0")), name="Pod", radius=0.01))
    stages = comp("stage", name="Top", inside=nose() + tube(cluster + pods)) + comp("stage", name="Bottom", inside=tube())
    head = '<motorconfiguration configid="aaa"/><motorconfiguration configid="bbb" default="true"><name>windy [{motors}]</name></motorconfiguration><motorconfiguration configid="ccc"/>'
    spec = load("", stages=stages, head=head)
    assert spec.metadata["configurations"] == ["[2× H100-0, 3× H100-P; None]", "windy [3× C6-3.5; None]", "[No motors]"]
    assert spec.metadata["configuration"] == "windy [3× C6-3.5; None]"
    assert load("", stages=stages, head=head, configuration="2x h100-0, 3x h100-p; none").metadata["configuration"].startswith("[2")


@pytest.mark.parametrize("whole, broken", [('propWt="50"', 'propWt="many"'), ('t="2"', 't="1e999"'), ('f="100"', 'f="-100"'), ('t="2"', 't="0.5"'),
                                           ("</engine-list>", "")])
def test_damaged_thrust_curve_falls_back_to_the_library(load, whole, broken):
    spec = load(nose() + tube("", mount(motor())), curves={"0ab1": RSE.replace(whole, broken)})
    assert spec.stages[0].motors[0].motor == "Acme H100"
    assert "damaged thrust curve" in warnings(spec) and "needs the Acme H100 from the motor library" in warnings(spec)


def test_thrust_curve_that_fails_its_checksum_is_not_used(tmp_path):
    path = tmp_path / "x.ork"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("rocket.ork", document(comp("stage", name="Main", inside=nose() + tube("", mount(motor())))))
        z.writestr("thrustcurves/0ab1.rse", RSE)
    path.write_bytes(path.read_bytes().replace(b'f="100"', b'f="900"'))
    spec = load_ork(path)
    assert spec.stages[0].motors[0].motor == "Acme H100"
    assert "Bad CRC-32" in warnings(spec)


def test_black_powder_burns_from_its_end(load):
    spec = load(nose() + tube("", mount(motor())), curves={"0ab1": RSE.replace('initWt="150" propWt="50"', 'initWt="200" propWt="125"')})
    assert spec.stages[0].motors[0].motor.burn == "end"


def test_cluster_of_touching_tubes(load):
    """Four tubes of 15 mm radius that touch have their centres at (+-15, +-15) mm."""
    block = comp("engineblock", at("top", 0.0), name="Block", length=0.005, outerradius=0.014, thickness=0.002)
    inner = comp("innertube", at("bottom", 0.0), mount(motor()), name="Mount", length=0.2, outerradius=0.015, thickness=0.001,
                 clusterconfiguration="4-ring", clusterscale=1.0, inside=block)
    spec = load(nose() + tube(inner))
    corners = {(x, y) for x in (-0.015, 0.015) for y in (-0.015, 0.015)}
    assert set(spec.stages[0].motors[0].positions) == corners
    tubes = [p for p in spec.stages[0].parts if p.name.startswith("Mount")]
    blocks = [p for p in spec.stages[0].parts if p.name.startswith("Block")]
    assert {p.offset_xy for p in tubes} == {p.offset_xy for p in blocks} == corners
    assert sum(p.mass for p in tubes) == pytest.approx(4 * ring_mass(0.015, 0.014, 0.2))
    assert "off the centreline" in warnings(spec)


def test_offset_tube_carries_its_contents_but_offset_coupler_does_not(load):
    """OpenRocket's rule for what is nested in a component with a radial position."""
    offset = dict(name="Outer", length=0.1, outerradius=0.02, thickness=0.001, radialposition=0.01, radialdirection=90.0)
    chute = comp("parachute", '<linematerial type="line" density="0">None</linematerial>', name="Chute", material='<material type="surface" density="0.1">Cloth</material>',
                 diameter=0.5, packedlength=0.05, packedradius=0.01)
    for kind, x in (("innertube", (0.0, -0.01)), ("tubecoupler", (0.0, 0.0))):
        built = build_geometry(load(nose() + tube(comp(kind, inside=chute, **offset))).stages)
        packed = [i for i in built.items if i.name.startswith("Chute") and i.mass > 0]
        assert [i.mass for i in packed] == pytest.approx([0.1 * math.pi / 4 * 0.25])
        np.testing.assert_allclose(packed[0].cg[:2], x, atol=1e-9)
        assert len(built.recovery) == 1


def test_parachutes_packed_in_a_cluster_all_open(load):
    chute = comp("parachute", name="Chute", material='<material type="surface" density="0.1">Cloth</material>', diameter=0.5, packedlength=0.05, packedradius=0.01)
    pods = comp("innertube", name="Pod", length=0.1, outerradius=0.02, thickness=0.001, clusterconfiguration="3-ring", inside=chute)
    built = build_geometry(load(nose(overridemass=0) + tube(pods, overridemass=0)).stages)
    assert len(built.recovery) == 3
    cloth = [i for i in built.items if i.name.startswith("Chute")]
    assert sum(i.mass for i in cloth) == pytest.approx(3 * 0.1 * math.pi / 4 * 0.25)
    np.testing.assert_allclose(built.airframe.cg[:2], 0.0, atol=1e-9)


@pytest.mark.parametrize("pattern, count", [("double", 2), ("3-row", 3), ("4-row", 4), ("3-ring", 3), ("4-ring", 4), ("5-ring", 5), ("6-ring", 6),
                                            ("3-star", 4), ("4-star", 5), ("5-star", 6), ("6-star", 7)])
def test_cluster_patterns_are_centred_with_unit_spacing(pattern, count):
    p = np.array(ork._cluster(pattern))
    apart = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(count) * 9
    np.testing.assert_allclose(p.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(apart.min(axis=1), 1.0, atol=1e-12)


# --- events -------------------------------------------------------------------------------


def two_stages(upper: str, lower: str, lower_delay: str = "2.0") -> str:
    """Both stages with a motor; the arguments are event settings."""
    top = comp("stage", name="Top", inside=nose() + tube("", mount(motor(), upper), name="Upper"))
    return top + comp("stage", lower, name="Bottom", inside=tube("", mount(motor(delay=lower_delay)), name="Lower"))


@pytest.mark.parametrize("event, own_delay, lower_delay, expected", [
    ("automatic", 0.5, "2.0", ("burnout", 2.5)),       # the ejection charge below
    ("burnout", 0.5, "2.0", ("burnout", 0.5)),
    ("launch", 3.0, "2.0", ("launch", 3.0)),
    ("automatic", 0.0, "none", ("never", 0.0)),        # plugged: there is no charge
])
def test_upper_stage_ignition(load, event, own_delay, lower_delay, expected):
    spec = load("", stages=two_stages(f"<ignitionevent>{event}</ignitionevent><ignitiondelay>{own_delay}</ignitiondelay>", "", lower_delay))
    lit = spec.stages[0].motors[0].ignition
    assert (lit.event, lit.delay) == expected
    assert lit.after == ("Lower motor" if lit.event == "burnout" else None)
    assert spec.stages[1].motors[0].ignition.event == "launch"
    assert ("plugged" in warnings(spec)) == (lower_delay == "none")


@pytest.mark.parametrize("event, expected", [
    ("ejection", ("burnout", 2.1)), ("burnout", ("burnout", 0.1)), ("upperignition", ("burnout", 0.6)), ("ignition", ("launch", 0.1)),
    ("apogee", ("apogee", 0.1)), ("altitudedescending", ("altitude", 0.1)), ("never", ("never", 0.1)), ("altitudeascending", ("never", 0.0)),
])
def test_stage_separation(load, event, expected):
    upper = "<ignitionevent>burnout</ignitionevent><ignitiondelay>0.5</ignitiondelay>"
    settings = f"<separationevent>{event}</separationevent><separationdelay>0.1</separationdelay><separationaltitude>90</separationaltitude>"
    spec = load("", stages=two_stages(upper, settings))
    s = spec.stages[1].separation
    assert (s.event, pytest.approx(s.delay)) == expected
    if event == "altitudedescending":
        assert s.altitude == 90
    assert ("never separates" in warnings(spec)) == (event == "altitudeascending")


@pytest.mark.parametrize("settings, expected", [
    ({"deployevent": "ejection", "deploydelay": 1.0}, dict(event="burnout", delay=6.0)),
    ({"deployevent": "altitude", "deployaltitude": 120.0}, dict(event="altitude", altitude=120.0)),
    ({"deployevent": "apogee", "deploydelay": 1.0}, dict(event="apogee", delay=1.0)),
    ({"deployevent": "launch", "deploydelay": 4.0}, dict(event="time", time=4.0)),
    ({"deployevent": "lowerstageseparation"}, dict(event="apogee")),
])
def test_recovery(load, settings, expected):
    cloth, line = '<material type="surface" density="0.05">Nylon</material>', '<linematerial type="line" density="3e-4">Thread</linematerial>'
    chute = comp("parachute", at("top", 0.05), line, name="Chute", material=cloth, diameter=0.5, cd="auto", linecount=8, linelength=0.6, packedlength=0.08,
                 packedradius=0.02, **settings)
    spec = load(nose() + tube(chute, mount(motor())))
    p = spec.stages[0].parts[0]
    assert (p.diameter, p.cd, p.line_length, p.packed_length, p.packed_diameter) == (0.5, 0.8, 0.6, 0.08, 0.04)
    assert p.mass == pytest.approx(0.05 * math.pi / 4 * 0.25 + 8 * 0.6 * 3e-4, abs=1e-9)
    assert {k: getattr(p.trigger, k) for k in expected} == expected
    assert ("opens at apogee instead" in warnings(spec)) == (settings["deployevent"] == "lowerstageseparation")


@pytest.mark.parametrize("centre, outer, delay", [
    (dict(delay="none"), dict(delay="3.0"), 3.0),                     # a plugged motor has no charge
    (dict(delay="5.0"), dict(delay="3.0"), 3.0),                      # both burn for 2 s
    (dict(delay="5.0"), dict(delay="3.0", digest="0ab2"), 5.0),       # 2 + 5 s come before 10 + 3 s
    (dict(delay="10.0"), dict(delay="1.0", digest="0ab2"), 1.0),      # 10 + 1 s come before 2 + 10 s
])
def test_first_ejection_charge_of_a_stage_opens_the_parachute(load, centre, outer, delay):
    """OpenRocket's rule for several motors, whatever their order in the file. The motor has to be named: another one may burn out before."""
    for motors in ((centre, outer), (outer, centre)):
        tubes = "".join(comp("innertube", mount(motor(**m)), name=f"Mount {i}", length=0.2, outerradius=0.02, thickness=0.001) for i, m in enumerate(motors))
        spec = load(nose() + tube(comp("parachute", name="Chute", diameter=0.5) + tubes), curves={"0ab1": RSE, "0ab2": RSE.replace('t="2"', 't="10"')})
        trigger = spec.stages[0].parts[0].trigger
        first = next(i for i, m in enumerate(motors) if m["delay"] == f"{delay}")
        assert (trigger.event, trigger.after, trigger.delay) == ("burnout", f"Mount {first} motor", delay)
        assert ("2 different motors" in warnings(spec)) == ("none" not in centre.values())


def test_motors_in_pods_set_off_stages_but_not_parachutes(load):
    """OpenRocket: a charge in a pod reaches nothing in the airframe, but lights the stage above."""
    pods = comp("podset", name="Pods", instancecount=2, inside=tube("", mount(motor(delay="1.0")), name="Pod", radius=0.01))
    top = comp("stage", name="Top", inside=nose() + tube("", mount(motor()), name="Upper"))
    spec = load("", stages=top + comp("stage", name="Bottom", inside=tube(comp("parachute", name="Chute", diameter=0.5) + pods, name="Lower")))
    lit = spec.stages[0].motors[0].ignition
    assert (lit.event, lit.after, lit.delay) == ("burnout", "Pod motor", 1.0)
    chute = next(p for p in spec.stages[1].parts if p.type == "parachute")
    assert chute.trigger.event == "never" and "its stage has no motor" in warnings(spec)


def test_equal_motors_need_no_warning(load):
    """Separate tubes with the same motor: burnout is common to both, only the ejection charges differ."""
    tubes = "".join(comp("innertube", mount(motor(delay=d)), name=f"Mount {d}", length=0.2, outerradius=0.02, thickness=0.001) for d in ("4.0", "2.0"))
    for event, expected, ambiguous in (("burnout", ("Mount 4.0 motor", 0.0), False), ("ejectioncharge", ("Mount 2.0 motor", 2.0), True)):
        top = comp("stage", name="Top", inside=nose() + tube("", mount(motor(), f"<ignitionevent>{event}</ignitionevent>"), name="Upper"))
        spec = load("", stages=top + comp("stage", "<separationevent>never</separationevent>", name="Bottom", inside=tube(tubes, name="Lower")))
        lit = spec.stages[0].motors[0].ignition
        assert (lit.after, lit.delay) == expected
        assert ("different motors" in warnings(spec)) == ambiguous


def test_settings_of_the_chosen_configuration_win(load):
    special = '<deploymentconfiguration configid="bbb"><deployevent>altitude</deployevent><deployaltitude>77</deployaltitude></deploymentconfiguration>'
    chute = comp("parachute", special, name="Chute", deployevent="apogee")
    stage = nose() + tube(chute)
    assert load(stage).stages[0].parts[0].trigger.event == "apogee"
    assert load(stage, configuration="large").stages[0].parts[0].trigger.altitude == 77


def test_equal_names_are_told_apart(load):
    booster = comp("stage", name="Booster", inside=tube("", mount(motor()), name="Body"))
    spec = load("", stages=comp("stage", name="Top", inside=nose() + tube("", mount(motor()), name="Body")) + booster + booster)
    assert [s.name for s in spec.stages] == ["Top", "Booster", "Booster 2"]
    assert [s.body[-1].name for s in spec.stages] == ["Body", "Body 2", "Body 3"]
    assert [s.motors[0].ignition.after for s in spec.stages] == ["Body motor 2", "Body motor 3", None]


def test_stage_switched_off_in_a_configuration(load):
    head = '<motorconfiguration configid="aaa" default="true"><stage number="0" active="true"/><stage number="1" active="false"/></motorconfiguration>'
    spec = load("", stages=two_stages("", ""), head=head)
    assert [s.name for s in spec.stages] == ["Top"]
    assert spec.stages[0].motors[0].ignition.event == "launch", "it is the lowest stage now"
    assert "Bottom is switched off" in warnings(spec)


# --- things without a counterpart ---------------------------------------------------------


def test_pods_keep_mass_inertia_and_motors(load):
    """Two tubes of 10 mm radius whose axes are 50 + 10 + 5 mm from the vehicle's."""
    pod = comp("podset", at("bottom", 0.0), '<radiusoffset method="relative">0.005</radiusoffset><angleoffset method="relative">90.0</angleoffset>',
               name="Pods", instancecount=2, inside=tube("", mount(motor()), name="Pod tube", radius=0.01, length=0.2, thickness=0.001))
    spec = load(nose() + tube(pod))
    # 90 degrees from +y toward +z in the file is -y in our body axes.
    assert spec.stages[0].motors[0].positions == [pytest.approx((0.0, -0.065)), pytest.approx((0.0, 0.065))]
    assert "lift and drag of the pods" in warnings(spec)
    built = build_geometry(spec.stages)
    pods = [i for i in built.items if i.name.startswith("Pods")]
    m = ring_mass(0.01, 0.009, 0.2)
    assert [i.mass for i in pods] == pytest.approx([m, m], abs=1e-8)
    assert pods[0].inertia[2, 2] == pytest.approx(m * (0.01**2 + 0.009**2) / 2, rel=1e-3)
    assert pods[0].inertia[0, 0] == pytest.approx(m * (3 * (0.01**2 + 0.009**2) + 0.2**2) / 12, rel=1e-3)
    np.testing.assert_allclose(pods[0].cg, [0.0, -0.065, 0.1], atol=1e-6)


def test_what_cannot_be_represented_is_reported(load):
    booster = comp("parallelstage", name="Boosters", instancecount=2, inside=tube(name="Strap-on"))
    tubes = comp("tubefinset", at("bottom", 0.0), name="Tube fins", fincount=6, radius="auto", length=0.08, thickness=0.001)
    lug = comp("launchlug", at("middle", 0.0), name="Lug", overridecd=0.1, length=0.03, radius=0.004, thickness=0.0005, instancecount=2, instanceseparation=0.1)
    spec = load(nose(finish="finishpolished") + tube(booster + tubes + lug + comp("warpdrive", name="Engine")),
                tail="<simulations><simulation><flightdata><databranch/></flightdata></simulation></simulations>")
    text = warnings(spec)
    for expected in ("Boosters is a set of strap-on boosters", "Tube fins is a tube fin set", "Lug has a drag coefficient override",
                     "Engine is a component of unknown type <warpdrive>", "Nose has the finish 'finishpolished'", "1 stored simulation "):
        assert expected in text
    fins = [p for p in spec.stages[0].parts if p.name.startswith("Tube fins")]
    r = fins[0].diameter / 2  # six touching tubes round a tube: 2 r = 2 (R + r) sin 30, so r = R
    assert len(fins) == 6 and r == pytest.approx(0.05) and math.hypot(*fins[0].offset_xy) == pytest.approx(0.1)
    lugs = [p.placement.offset for p in spec.stages[0].parts if p.type == "launch_lug"]
    assert lugs[0] == 0.0 and len(lugs) == 2


def test_import_survives_a_yaml_round_trip(load, tmp_path):
    spec = load("", stages=two_stages("", ""), curves={"0ab1": RSE})
    spec.to_yaml(tmp_path / "vehicle.yaml")
    assert VehicleSpec.from_yaml(tmp_path / "vehicle.yaml") == spec


# --- untrusted files ----------------------------------------------------------------------


def test_document_types_are_refused(tmp_path):
    """Entity expansion ("billion laughs") and external entities both need one."""
    bomb = '<!DOCTYPE x [<!ENTITY a "ha"><!ENTITY b "&a;&a;&a;">]><openrocket><rocket><name>&b;</name></rocket></openrocket>'
    theft = '<!DOCTYPE x [<!ENTITY a SYSTEM "file:///etc/passwd">]><openrocket><rocket><name>&a;</name></rocket></openrocket>'
    for xml in (bomb, theft):
        (tmp_path / "x.ork").write_text(xml)
        with pytest.raises(OrkError, match="document type"):
            load_ork(tmp_path / "x.ork")


@pytest.mark.parametrize("pack", ["zip", "gzip"])
def test_decompression_bombs_are_refused(tmp_path, monkeypatch, pack):
    monkeypatch.setattr(ork, "MAX_BYTES", 1_000_000)
    path, zeros = tmp_path / "x.ork", b" " * 5_000_000
    if pack == "zip":
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("rocket.ork", zeros)
    else:
        path.write_bytes(gzip.compress(zeros))
    assert path.stat().st_size < 10_000
    with pytest.raises(OrkError, match="unpacks to more than 1 MB"):
        load_ork(path)


def test_designs_that_multiply_are_refused(load):
    with pytest.raises(OrkError, match="copies"):
        load(nose() + tube(comp("launchlug", name="Lug", length=0.01, radius=0.001, instancecount=10**5)))
    nested = ""
    for i in range(8):
        nested = comp("innertube", name=f"T{i}", length=0.01, outerradius=0.001, thickness=0.0001, clusterconfiguration="6-star", inside=nested)
    with pytest.raises(OrkError, match="parts"):
        load(nose() + tube(nested))
    tag = lambda attributes: "<x " + " ".join(f'a{k}=""' for k in range(attributes)) + "/>"  # noqa: E731
    for xml in ("<x>" * 1000 + "</x>" * 1000, "<x/>" * 100_000, tag(100_000), tag(600_000)):
        with pytest.raises(OrkError, match="more elements or deeper nesting"):
            load(xml)


@pytest.mark.parametrize("content, message", [
    (b"PK\x03\x04 truncated", "cannot be unpacked"), (b"\x1f\x8b\x08\x00 nonsense", "cannot be unpacked"), (b"<openrocket><rocket>", "not valid XML"),
    (b"<RockSimDocument/>", "root element is <RockSimDocument>"), (b"<openrocket/>", "holds no rocket"), (b"", "not valid XML"),
    (b'<?xml version="1.0" encoding="nonsense"?><openrocket/>', "not valid XML"), (b'<?xml version="1.0" encoding="shift_jis"?><openrocket/>', "not valid XML"),
])
def test_damaged_and_foreign_files_are_explained(tmp_path, content, message):
    (tmp_path / "x.ork").write_bytes(content)
    with pytest.raises(OrkError, match=message):
        load_ork(tmp_path / "x.ork")


def test_nonsense_values_are_reported_and_survived(load):
    spec = load(nose(color="") + tube(comp("bulkhead", name="Ring", length="wide", outerradius=0.02) + comp("bulkhead", name="Disc", length=0.01, outerradius="inf")))
    text = warnings(spec)
    assert "Ring has an unusable length ('wide')" in text and "Disc has an unusable outerradius ('inf')" in text
    with pytest.raises(OrkError, match="Nose in test.ork cannot be built: diameter"):
        load(nose(aftradius=0.0))


def test_sizes_that_openrocket_tolerates_still_build(load):
    """No wall, a hole as wide as the ring, and an override below zero, which counts as zero."""
    parts = "".join([
        comp("engineblock", name="Block", length=0.01, outerradius=0.02, thickness=0.0),
        comp("centeringring", name="Ring", length=0.01, outerradius=0.02, innerradius=0.03),
        comp("innertube", name="Inner", length=0.1, outerradius=0.02, thickness=0.0),
        comp("bulkhead", name="Disc", length=0.01, outerradius=0.02, overridemass=-1.0),
    ])
    built = build_geometry(load(nose(overridemass=0) + tube(parts, overridemass=-1.0)).stages)
    assert {"Block", "Ring", "Inner", "Disc"} <= set(built.stations)
    assert built.airframe.mass == pytest.approx(0.0, abs=1e-5)
