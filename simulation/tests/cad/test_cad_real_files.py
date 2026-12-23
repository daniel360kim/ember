"""STEP files of real products from the hardware folder: many exporters, up to 460 parts."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("OCP")

from ember_sim.cad import cad_geometry, load_cad  # noqa: E402
from ember_sim.cad.triangles import solid_properties  # noqa: E402
from ember_sim.spec.vehicle import CadModel  # noqa: E402

HARDWARE = Path(__file__).resolve().parents[3] / "hardware"
LIBRARY = HARDWARE / "pcb" / "flight_computer" / "lib" / "3d"


def triangle_volume(part) -> float:
    return solid_properties(part.mesh.vertices, part.mesh.faces)[0]


@pytest.mark.parametrize("name, parts, size_mm", [
    ("SOT-23_3L_ONS.step", 5, (3.05, 2.64, 1.12)), ("2N7002.step", 4, (2.6, 1.3, 3.04)), ("LSM6DSRXTR.step", 16, (3.0, 0.86, 2.5)), ("sod-123f.stp", 3, (3.8, 1.6, 1.0)),
])
def test_component_libraries(name, parts, size_mm):
    if not (LIBRARY / name).is_file():
        pytest.skip("the hardware folder is not here")
    a = load_cad(LIBRARY / name)
    assert (len(a.parts), a.unit_scale, a.warnings) == (parts, 0.001, []) and all(p.closed for p in a.parts)
    np.testing.assert_allclose(np.ptp(a.bounds, axis=0) * 1e3, size_mm, atol=0.006)
    assert sum(map(triangle_volume, a.parts)) == pytest.approx(sum(p.volume for p in a.parts), rel=1e-3)


@pytest.fixture(scope="module")
def board() -> Path:
    path = HARDWARE / "CAD" / "pcb" / "pcb.step"
    if not path.is_file():
        pytest.skip("the hardware folder is not here")
    return path


@pytest.mark.slow
def test_mass_properties_of_the_flight_computer(board):
    """12 MB, 457 solids. The volume is that of OpenCASCADE's own sum over the solids."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    a = load_cad(board)
    solids = [p for p in a.parts if p.closed]
    assert (len(a.parts), len(solids), a.unit_scale) == (459, 457, 0.001)
    np.testing.assert_allclose(np.ptp(a.bounds, axis=0)[:2] * 1e3, [64, 64], atol=1e-6)

    reader = STEPControl_Reader()
    reader.ReadFile(str(board))
    reader.TransferRoots()
    explorer, volume, moment = TopExp_Explorer(reader.OneShape(), TopAbs_SOLID), 0.0, np.zeros(3)
    while explorer.More():
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(explorer.Current(), props)
        volume += props.Mass()
        moment += props.Mass() * np.array(props.CentreOfMass().Coord())
        explorer.Next()
    total = sum(p.volume for p in solids)
    assert total * 1e9 == pytest.approx(volume, rel=1e-5)
    np.testing.assert_allclose(1e3 * sum(p.volume * p.centroid for p in solids) / total, moment / volume, atol=1e-3)
    assert sum(map(triangle_volume, solids)) == pytest.approx(total, rel=1e-3)
    assert {a.lineage(p.name)[-1].name for p in a.parts} == {"pcb 1"}


@pytest.mark.slow
def test_a_board_is_analysed_without_pretending_that_it_is_a_rocket(board):
    result = cad_geometry(CadModel(file=str(board), default_material="fiberglass"))
    assert result.geometry.mesh is not None and result.geometry.fins == []
    assert min(f.confidence for f in result.report.findings if f.topic == "axis") < 0.2
    assert any("much of the body is not round" in w for w in result.report.warnings)
