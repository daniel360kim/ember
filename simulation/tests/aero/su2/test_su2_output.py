"""Files written by SU2 8.5.0, read back. ``data`` holds the output of a small run of our own."""

from pathlib import Path

import numpy as np
import pytest

from ember_sim.aero.su2.case import FreeStream, Su2Case
from ember_sim.aero.su2.output import failure, read_breakdown, read_history, read_solution, read_version, write_solution
from ember_sim.aero.su2.restart import start_fields

DATA = Path(__file__).parent / "data"


def test_solution_file(tmp_path):
    fields = read_solution(DATA / "restart.dat")
    assert list(fields)[:8] == ["x", "y", "Density", "Momentum_x", "Momentum_y", "Energy", "Turb_Kin_Energy", "Omega"]
    assert {"Pressure_Coefficient", "Mach", "Velocity_x", "Y_Plus", "Skin_Friction_Coefficient_x"} <= set(fields)
    np.testing.assert_allclose(fields["Momentum_x"], fields["Density"] * fields["Velocity_x"], rtol=1e-12)
    write_solution(tmp_path / "copy.dat", fields)
    assert (tmp_path / "copy.dat").read_bytes() == (DATA / "restart.dat").read_bytes()


def test_damaged_solution_files_are_noticed(tmp_path):
    whole = (DATA / "restart.dat").read_bytes()
    (tmp_path / "cut.dat").write_bytes(whole[:-100])
    with pytest.raises(ValueError, match="interrupted"):
        read_solution(tmp_path / "cut.dat")
    (tmp_path / "other.dat").write_text("x, y\n1, 2\n")
    with pytest.raises(ValueError, match="not a binary SU2"):
        read_solution(tmp_path / "other.dat")


def test_history(tmp_path):
    h = read_history(DATA / "history-1.csv")
    assert {"rms[Rho]", "CFx", "CFy", "CFz", "CMx", "CMy"} <= set(h)
    n = len(h["CFx"])
    assert n > 5 and h["Inner_Iter"].tolist() == list(range(n))
    text = (DATA / "history-1.csv").read_text()
    (tmp_path / "h.csv").write_text(text[:-40])
    assert len(read_history(tmp_path / "h.csv")["CFx"]) in (n - 1, n), "a line that is still being written does no harm"
    assert read_history(tmp_path / "absent.csv") == {}


def test_forces_by_surface_agree_with_the_history():
    parts = read_breakdown(DATA / "forces_breakdown.dat")
    total = sum(p["pressure"] + p["friction"] for p in parts.values())
    assert total == pytest.approx(read_history(DATA / "history-1.csv")["CFx"][-1], abs=1e-5)
    assert parts["base"]["friction"] == pytest.approx(0.0, abs=1e-3) and parts["wall1"]["pressure"] == pytest.approx(0.0, abs=1e-6)


def test_log():
    assert read_version(DATA / "log-1.txt") == "8.5.0"
    assert failure(DATA / "diverged.txt") == "SU2 has diverged (NaN detected)."


@pytest.mark.parametrize("mach", [0.1, 0.5, 2.0])
def test_undisturbed_stream_stays_undisturbed_at_another_mach_number(mach):
    n = 4
    stream = {"x": np.arange(n) * 1.0, "y": np.zeros(n), "Velocity_x": np.ones(n), "Velocity_y": np.zeros(n),
              "Pressure_Coefficient": np.zeros(n), "Turb_Kin_Energy": np.full(n, 6e-6), "Omega": np.full(n, 20.0)}
    case = Su2Case(mach)
    out = start_fields(stream, case)
    if case.incompressible:
        assert list(out) == ["x", "y", "Pressure", "Velocity_x", "Velocity_y", "Turb_Kin_Energy", "Omega"]
        np.testing.assert_array_equal(out["Pressure"], 0.0)
        return
    assert list(out) == ["x", "y", "Density", "Momentum_x", "Momentum_y", "Energy", "Turb_Kin_Energy", "Omega"]
    np.testing.assert_allclose(out["Density"], 1.0, rtol=1e-12)
    pressure = 0.4 * (out["Energy"] - 0.5)
    np.testing.assert_allclose(pressure, 1.0 / (1.4 * mach**2), rtol=1e-12)
    assert FreeStream.of(case).pressure == pytest.approx(1.0 / (1.4 * mach**2))


def test_a_solution_is_its_own_start():
    """Converted for the same Mach number, the fields must be those SU2 stored.

    Total temperature is not quite constant in a boundary layer, nor at the tip on this coarse mesh.
    """
    solved = read_solution(DATA / "restart.dat")
    out = start_fields(solved, Su2Case(0.5))
    for name in ("Density", "Momentum_x", "Energy"):
        difference = np.abs(out[name] - solved[name]) / np.abs(solved[name]).max()
        assert np.quantile(difference, 0.97) < 0.02
    np.testing.assert_array_equal(out["Omega"], solved["Omega"])
