"""Motor files: against RocketPy's readers, and against the mess found in real files."""

import re
import warnings

import numpy as np
import pytest

from ember_sim.propulsion.files import load_motor_file, parse_csv, parse_eng, parse_rse
from ember_sim.propulsion.library import BUNDLED_MOTORS

ENG = """\
; Two motors, the way catalogues have them.
; Second comment line
A10 13 45 3-T .0038 0.0085 ES
0.1 5.0
0.2\t13.0 ; inline comment
0.8 0.0
B4T 18 70 P 0.006 0.0195 Maker With Spaces
   0.05 12.0
   1.0 3.0

   1.1 0
this is not data
0 0
; trailing comment
"""


@pytest.mark.parametrize("path", sorted(BUNDLED_MOTORS.glob("*.eng")), ids=lambda p: p.stem)
def test_bundled_eng_files_agree_with_rocketpy(path):
    rocketpy_motor = pytest.importorskip("rocketpy.motors.motor").Motor
    _, header, points = rocketpy_motor.import_eng(str(path))
    header = [h for h in header if h]
    time, thrust = np.array(points).T
    (m,) = load_motor_file(path)
    np.testing.assert_allclose(np.interp(time, m.time, m.thrust), thrust, rtol=1e-9, atol=1e-9)
    assert m.total_impulse == pytest.approx(np.trapezoid(thrust, time), rel=1e-12)
    assert m.designation == header[0]
    assert (m.diameter, m.length) == pytest.approx((float(header[1]) / 1e3, float(header[2]) / 1e3))
    assert (m.propellant_mass, m.total_mass) == pytest.approx((float(header[4]), float(header[5])))


def test_eng_with_several_motors_and_clutter():
    a, b = parse_eng(ENG)
    assert (a.designation, a.manufacturer, a.delays) == ("A10", "Estes", "3-T")
    assert a.comment == "Two motors, the way catalogues have them.\nSecond comment line"
    np.testing.assert_allclose(np.interp([0, 0.05, 0.1, 0.2, 0.8], a.time, a.thrust), [0, 2.5, 5, 13, 0])
    assert (b.designation, b.manufacturer, b.burn_time) == ("B4T", "Maker With Spaces", 1.1)
    assert b.total_impulse == pytest.approx(0.5 * 0.05 * 12 + 0.5 * 0.95 * 15 + 0.5 * 0.1 * 3)


def test_one_bad_entry_does_not_hide_the_others():
    typo = ENG.replace(".0038 0.0085", ".0085 0.0038")
    with pytest.warns(UserWarning, match="skipped A10: propellant mass"):
        assert [m.designation for m in parse_eng(typo)] == ["B4T"]
    broken = ENG.replace("0.2\t13.0", "0.2 abc")
    with pytest.warns(UserWarning, match="line 5 should be a time and a thrust"):
        assert [m.designation for m in parse_eng(broken)] == ["B4T"]


@pytest.mark.parametrize("text, message", [
    ("0 0\n0.1 5\n0.2 0\n", "line 1: expected a motor header"),
    ("; only a comment\n", "contains no motor"),
    ("A10 13 45 3 .0038 0.0085 ES\n", "fewer than two points"),
])
def test_eng_without_a_usable_motor_is_an_error(text, message):
    with pytest.raises(ValueError, match=message):
        parse_eng(text)


def test_rse_agrees_with_rocketpy_and_with_rocksim_masses():
    path = BUNDLED_MOTORS / "AeroTech_E18.rse"
    rocketpy_motor = pytest.importorskip("rocketpy.motors.motor").Motor
    data, curve = rocketpy_motor.import_rse(str(path))
    time, thrust = np.array(curve).T
    (m,) = load_motor_file(path)
    np.testing.assert_allclose(np.interp(time, m.time, m.thrust), thrust, rtol=1e-12)
    d = data["description"]
    assert (m.diameter, m.length, m.total_mass, m.propellant_mass) == pytest.approx((d["diameter"], d["length"], d["total_mass"], d["propellant_mass"]))
    assert m.total_impulse == pytest.approx(d["total_impulse"], rel=1e-3)
    # The file's mass column was calculated by RockSim, from sea-level instead of vacuum thrust.
    rocksim = np.array([p["mass"] for p in data["data_points"]]) / 1e3
    np.testing.assert_allclose(np.interp(time, m.time, m.prop_mass), rocksim, atol=0.02 * m.propellant_mass)


RSE = """\
<?xml version="1.0" encoding="UTF-8"?>
<engine-database><engine-list>
<engine mfg="Test" code="H240" dia="40." len="200." initWt="500." propWt="200." exitDia="16." delays="6" auto-calc-mass="{am}" auto-calc-cg="{ac}">
<comments>entered by hand</comments><data>{rows}</data></engine>
</engine-list></engine-database>"""
RSE_ROWS = [(0.0, 0.0, 200.0, 110.0), (0.1, 300.0, 190.0, 109.0), (1.0, 250.0, 80.0, 102.0), (1.9, 200.0, 8.0, 96.0), (2.0, 0.0, 0.0, 95.0)]


def rse(am="0", ac="0", offset=0.0):
    rows = "".join(f'<eng-data t="{t}" f="{f}" m="{m + offset}" cg="{c}"/>' for t, f, m, c in RSE_ROWS)
    return RSE.format(am=am, ac=ac, rows=rows)


@pytest.mark.parametrize("offset", [0.0, 300.0], ids=["propellant mass column", "whole-motor mass column"])
def test_rse_entered_mass_and_cg_are_used(offset):
    (m,) = parse_rse(rse(offset=offset))
    time, _, mass, cg = np.array(RSE_ROWS).T
    left = np.interp(time, m.time, m.prop_mass)
    np.testing.assert_allclose(left, mass / 1e3, atol=1e-6)
    # The file's CG is that of case and propellant together, from the front of the motor.
    whole = (m.case_mass * m.case_cg + left * np.interp(time, m.time, m.prop_cg)) / (m.case_mass + left)
    np.testing.assert_allclose(whole[mass > 10], 0.2 - cg[mass > 10] / 1e3, atol=1e-6)
    assert whole[-1] == pytest.approx(0.2 - 0.095)
    assert (m.exit_diameter, m.delays, m.comment) == (0.016, "6", "entered by hand")
    assert np.trapezoid(m.mass_flow, m.time) == pytest.approx(0.2, rel=5e-3)


def test_rse_samples_may_come_in_any_order():
    ordered = parse_rse(rse())[0]
    shuffled = re.sub(r"(<eng-data[^>]*>)(<eng-data[^>]*>)", r"\2\1", rse())
    assert shuffled != rse()
    for name in ("time", "thrust", "prop_mass", "prop_cg"):
        np.testing.assert_allclose(getattr(parse_rse(shuffled)[0], name), getattr(ordered, name))


def test_rse_calculated_columns_are_ignored():
    (m,) = parse_rse(rse(am="1", ac="1"))
    np.testing.assert_allclose(m.prop_cg, 0.1)
    assert abs(np.interp(1.0, m.time, m.prop_mass) - 0.080) > 0.01


def test_rse_rejects_entities_and_reports_missing_attributes():
    bomb = '<!DOCTYPE x [<!ENTITY a SYSTEM "file:///etc/passwd">]>' + rse().split("\n", 1)[1]
    with pytest.raises(ValueError, match="entity declarations are not accepted"):
        parse_rse(bomb)
    with pytest.raises(ValueError, match="H240: attribute 'propWt' is missing"):
        parse_rse(rse().replace("propWt", "prop"))
    with pytest.raises(ValueError, match="not valid XML"):
        parse_rse("<engine")


def test_csv_describes_a_whole_motor():
    text = """\
# measured on the bench
# name: G40
# propellant_mass: 0.05
# total_mass: 0.12
# diameter: 0.029
# length: 0.15
# propellant_length: 0.10
# burn: end
# exit_diameter: 0.011
time (s); thrust (N)
0; 0
0.1; 50
2.0; 0
"""
    (m,) = parse_csv(text, "bench.csv")
    assert (m.designation, m.exit_diameter, m.comment, m.source) == ("G40", 0.011, "measured on the bench", "bench.csv")
    assert m.prop_cg[-1] == pytest.approx(0.075 + 0.05)
    with pytest.raises(ValueError, match=r"'# propellant_mass: 0.060' \(SI units\) for propellant_mass, total_mass"):
        parse_csv(re.sub("# (propellant|total)_mass.*\n", "", text))
    with pytest.raises(ValueError, match="exit_diameter must be a number in metres, not '11 mm'"):
        parse_csv(text.replace("0.011", "11 mm"))
    with pytest.raises(ValueError, match="line 13: expected a time and a thrust"):
        parse_csv(text.replace("2.0; 0", "2.0; zero"))


def test_encodings_and_unknown_types(tmp_path):
    for name, raw in {"bom.eng": b"\xef\xbb\xbf" + ENG.encode(), "latin.eng": "; Maker Mü\n".encode("latin-1") + ENG.encode(),
                      "dos.ENG": ENG.replace("\n", "\r\n").encode()}.items():
        (tmp_path / name).write_bytes(raw)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert len(load_motor_file(tmp_path / name)) == 2
    (tmp_path / "motor.txt").write_text(ENG)
    with pytest.raises(ValueError, match="unknown motor file type"):
        load_motor_file(tmp_path / "motor.txt")
