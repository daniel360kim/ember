"""Finding motors by loosely written names and resolving every kind of reference."""

import numpy as np
import pytest

from ember_sim.propulsion import MotorLibrary, MotorLookupError, resolve_motor
from ember_sim.propulsion.library import BUNDLED_MOTORS
from ember_sim.spec.vehicle import Grain, GrainMotor, MotorFile, MotorMount, NozzleSpec, ThrustCurve

LIBRARY = MotorLibrary()
ENG = "{name} 24 70 {delays} 0.02 0.04 {maker}\n0.1 20\n1.0 10\n1.1 0\n"


@pytest.mark.parametrize("query, designation", [
    ("Estes F15", "F15"), ("F15", "F15"), ("estes f15-4", "F15"), ("F15-P", "F15"),
    ("Cesaroni M1670", "M1670-BS"), ("M1670", "M1670-BS"), ("CTI M1670-BS", "M1670-BS"), ("Cesaroni_M1670", "M1670-BS"),
    ("Cesaroni Technology Inc. M1670", "M1670-BS"), ("K360", "1281-K360-WH-13A"), ("1281-K360-WH-13A", "1281-K360-WH-13A"),
    ("AT K1000T", "K1000T-P"), ("aerotech k1000", "K1000T-P"), ("Animal Motor Works K475", "K475"),
])
def test_tolerant_names(query, designation):
    assert LIBRARY.find(query).designation == designation


@pytest.mark.parametrize("query, message", [
    ("M1700", r"no motor named 'M1700'; close matches are .*Cesaroni M1670-BS"),
    ("AeroTech M1670", "close matches are Cesaroni M1670-BS"),
    ("K1000W", "close matches are AeroTech K1000T-P"),  # another propellant is another motor
    ("Estes", "no motor named 'Estes'"),
    ("", "nothing similar"),
    ("warp drive", "EMBER_MOTOR_PATH"),
])
def test_unknown_names_get_suggestions(query, message):
    with pytest.raises(MotorLookupError, match=message):
        LIBRARY.find(query)


def test_every_bundled_motor_can_be_found_and_is_plausible():
    assert (BUNDLED_MOTORS / "NOTICE").is_file()
    assert len(LIBRARY.motors) == len([p for p in BUNDLED_MOTORS.iterdir() if p.name != "NOTICE"])
    for m in LIBRARY.motors:
        assert LIBRARY.find(m.name) is m and LIBRARY.find(m.common_name) is m
        assert m.impulse_class == m.common_name[0]
        # The number in the name is the average thrust of the maker's own tests.
        assert m.average_thrust == pytest.approx(float(m.common_name[1:]), rel=0.18)
        assert 80 < m.specific_impulse < 250


def test_search():
    assert LIBRARY.search("loki m") == [m for m in LIBRARY.motors if m.manufacturer == "Loki" and "m" in m.designation.lower()]
    assert {m.impulse_class for m in LIBRARY.search(impulse_class="l", diameter=0.075)} == {"L"}
    assert all(abs(m.diameter - 0.075) < 2e-3 for m in LIBRARY.search(diameter=0.075))
    assert [m.common_name for m in LIBRARY.search(manufacturer="ES")] == ["F15"]
    assert LIBRARY.search("f15", impulse_class="M") == []
    impulses = [m.total_impulse for m in LIBRARY.search()]
    assert impulses == sorted(impulses) and len(impulses) == len(LIBRARY.motors)


def test_user_directories_come_first(tmp_path, monkeypatch):
    (tmp_path / "club" / "deep").mkdir(parents=True)
    (tmp_path / "club" / "deep" / "mine.eng").write_text(ENG.format(name="F15", delays="4", maker="ES") + ENG.format(name="E20-SF", delays="7", maker="AT"))
    (tmp_path / "club" / "other.eng").write_text(ENG.format(name="E20-BT", delays="7", maker="AT"))
    (tmp_path / "club" / "broken.eng").write_text("nonsense\n")
    with pytest.warns(UserWarning, match="broken.eng, line 1: expected a motor header"):
        library = MotorLibrary([tmp_path / "club"])
    assert library.find("F15").propellant_mass == 0.02
    assert library.find("E20-BT").manufacturer == "AeroTech"
    with pytest.raises(MotorLookupError, match="could be any of AeroTech E20-SF, AeroTech E20-BT|could be any of AeroTech E20-BT, AeroTech E20-SF"):
        library.find("E20")
    # K360 is unique among the user's motors, whatever the bundle calls its own, and a second
    # entry for the same motor does not count.
    (tmp_path / "club" / "other.eng").write_text(ENG.format(name="K360-RL", delays="P", maker="CTI") + ENG.format(name="K360-RL", delays="0", maker="CTI"))
    (tmp_path / "club" / "broken.eng").unlink()
    k360 = MotorLibrary([tmp_path / "club"]).find("K360")
    assert (k360.designation, k360.delays) == ("K360-RL", "P")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("EMBER_MOTOR_PATH", str(tmp_path / "club"))
    assert resolve_motor("Aerotech E20-SF").source == "mine.eng"
    monkeypatch.setenv("EMBER_MOTOR_PATH", str(tmp_path / "nowhere"))
    with pytest.raises(NotADirectoryError, match="nowhere does not exist"):
        resolve_motor("F15")


def test_every_kind_of_reference_resolves(tmp_path):
    (tmp_path / "two.eng").write_text(ENG.format(name="E20", delays="7", maker="AT") + ENG.format(name="E30", delays="4", maker="AT"))
    curve = ThrustCurve(name="mine", time=[0, 0.1, 1], thrust=[0, 20, 0], propellant_mass=0.01, total_mass=0.03, diameter=0.024, length=0.07)
    grains = GrainMotor(name="home", grains=[Grain(outer_diameter=0.024, core_diameter=0.01, length=0.05, count=2)], case_mass=0.05,
                        nozzle=NozzleSpec(throat_diameter=0.0058, exit_diameter=0.012), case_diameter=0.029, case_length=0.124)
    picked = MotorFile(path="two.eng", designation="AT E30")
    refs = {"F15": "F15", "mine": curve, "home": grains, "E30": picked, "M1670-BS": MotorFile(path="Cesaroni_M1670.eng")}
    for designation, ref in refs.items():
        # Through the vehicle schema, as a file would deliver it.
        mount = MotorMount.model_validate({"motor": ref if isinstance(ref, str) else ref.model_dump()})
        m = resolve_motor(mount.motor, base_dir=tmp_path, library=LIBRARY)
        assert m.designation == designation
        assert m.prop_mass[-1] == 0 and np.isfinite(m.prop_inertia).all()
    with pytest.raises(MotorLookupError, match="two.eng holds 2 motors; set 'designation' to one of AeroTech E20, AeroTech E30"):
        resolve_motor(MotorFile(path="two.eng"), tmp_path, LIBRARY)
    with pytest.raises(FileNotFoundError, match="'gone.eng' is not in"):
        resolve_motor(MotorFile(path="gone.eng"), tmp_path, LIBRARY)
