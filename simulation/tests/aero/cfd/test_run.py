"""The public interface: conventions, bookkeeping, refusals, and loads of a finned rocket."""

from dataclasses import replace

import numpy as np
import pytest
from cfd_shapes import basic_finner, cone, finned_rocket

from ember_sim.aero.cfd import CfdCase, cfd_database, problem, run_cfd
from ember_sim.aero.cfd import run as run_module
from ember_sim.aero.cfd.forces import Reference, coefficients, friction, refined
from ember_sim.aero.solution import FlowSolution
from ember_sim.geometry.mesh import skin_mesh
from ember_sim.geometry.model import TriMesh

FAST = CfdCase(mach=2.0, alpha=np.radians(4.0), cells_per_diameter=8, solver="euler", far=5.0, max_steps=15)


@pytest.fixture(scope="module")
def solution() -> FlowSolution:
    return run_cfd(finned_rocket(body=3.0), FAST)


def test_loads_of_a_finned_rocket_have_the_right_sign_and_size(solution):
    """Linear theory for this rocket at Mach 2 gives a slope near 9.5 per rad, most of it from the fins."""
    slope, centre = solution.cn / solution.alpha, solution.cm / solution.cn
    assert 7.5 < slope < 11.5
    assert 1.0 < centre < 2.5, "between the fins and the nose, close to the fins"
    assert abs(solution.cy) + abs(solution.cl) + abs(solution.cs) < 1e-5
    assert set(solution.ca_parts) == {"pressure", "base", "friction", "edges"}
    assert sum(solution.ca_parts.values()) == pytest.approx(solution.ca, abs=1e-9)
    assert all(v > 0 for v in solution.ca_parts.values())


def test_pressure_is_higher_on_the_windward_side(solution):
    corner = solution.mesh.vertices[solution.mesh.faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    size = np.linalg.norm(normal, axis=1)
    on_nose = corner[..., 2].mean(1) > 3.2
    side = normal[:, 0] / size
    front, back = (np.average(solution.cp[on_nose & (s > 0.5)], weights=size[on_nose & (s > 0.5)]) for s in (side, -side))
    assert front > back > 0, "the air comes from +x and compresses all around the nose"


def test_slices_show_the_flow_in_body_axes(solution):
    plane, *sections = solution.slices
    assert len(sections) >= 3
    for s in solution.slices:
        shape = s.fields["cp"].shape
        assert s.fields["mach"].shape == shape
        assert s.fields["velocity"].shape == s.fields["vorticity"].shape == (*shape, 3)
    ahead = plane.fields["velocity"][:, 0]                          # first column, ahead of the nose
    np.testing.assert_allclose(ahead, np.tile([-np.sin(FAST.alpha), 0, -np.cos(FAST.alpha)], (len(ahead), 1)), atol=0.01)
    inside = np.isnan(plane.fields["cp"])
    points = plane.origin + np.argwhere(inside)[:, 1:] * plane.du + np.argwhere(inside)[:, :1] * plane.dv
    points = points[points[:, 2] > 0]                               # behind the base stands the cylinder of the solver
    assert len(points) and np.hypot(points[:, 0], points[:, 1]).max() < 0.6, "only the body is blank, fins are thinner than a cell"


def test_history_and_info(solution, tmp_path):
    assert {len(v) for v in solution.history.values()} == {solution.info["steps"]}
    assert set(solution.history) == {"step", "residual", "ca", "cn", "cm"}
    assert any("qualitative" in w for w in solution.info["warnings"])
    assert any("edges of the thin fins" in n for n in solution.info["notes"]) and solution.info["estimated"] == ["edges", "base", "friction"]
    solution.save(tmp_path / "s.npz")
    again = FlowSolution.load(tmp_path / "s.npz")
    assert again.ca == solution.ca and again.info["cells"] == solution.info["cells"]
    assert again.point().meta["friction_resolved"] is False, "a database can tell what a sample knows of viscosity"
    np.testing.assert_allclose(again.slices[0].fields["velocity"], solution.slices[0].fields["velocity"])


def test_turning_the_crossflow_turns_the_picture():
    """The rocket looks the same every 90 degrees, so only the axes of the output may change."""
    case = replace(FAST, cells_per_diameter=6, max_steps=3)
    a, b = run_cfd(finned_rocket(body=1.0), case), run_cfd(finned_rocket(body=1.0), replace(case, phi=np.pi / 2))
    for name in ("ca", "cn", "cm"):
        assert getattr(b, name) == pytest.approx(getattr(a, name), rel=1e-4)
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    np.testing.assert_allclose(b.slices[0].dv, turn @ a.slices[0].dv, atol=1e-9)
    np.testing.assert_allclose(b.slices[0].fields["velocity"], a.slices[0].fields["velocity"] @ turn.T, atol=2e-3)


def test_half_the_body_gives_the_loads_of_the_whole():
    case = replace(FAST, cells_per_diameter=6, max_steps=3)
    half, whole = run_cfd(finned_rocket(body=1.0), case), run_cfd(finned_rocket(body=1.0), replace(case, symmetric=False))
    assert half.info["symmetric"] and not whole.info["symmetric"]
    assert 1.8 < whole.info["cells"] / half.info["cells"] < 2.2
    for name in ("ca", "cn", "cm"):
        assert getattr(half, name) == pytest.approx(getattr(whole, name), rel=0.03), "the coarser grids differ, which shows until the flow has settled"
    assert abs(whole.cy) < 0.01 * whole.cn


@pytest.mark.parametrize("decay", [0.1, 0.5, 0.8])
def test_forces_have_settled_when_little_is_to_come(decay):
    """What each window of ten steps still changes shrinks by the same factor. The slower that is, the more a small change leaves to come."""
    windows, k = run_module._Windows(10, 0.02), 0
    while not windows.add(np.zeros((1, 1)), 1.0 + 0.5 * decay ** (k * np.ones(3) / 10)):
        k += 1
        assert k < 400
    assert 0.5 * decay ** (k / 10) < 0.02


def test_forces_that_only_tremble_have_settled():
    windows, noise = run_module._Windows(10, 0.02), np.random.default_rng(3).normal(size=(200, 3))
    assert next(k for k in range(200) if windows.add(np.zeros((1, 1)), 1.0 + 0.01 * noise[k])) < 60


def test_a_run_can_be_watched_and_stopped():
    seen = []
    s = run_cfd(finned_rocket(body=1.0), replace(FAST, cells_per_diameter=6), seen.append, lambda: len(seen) >= 2)
    assert s.info["stopped"] and not s.info["converged"]
    assert [p.steps for p in seen] == [1, 2]
    assert seen[-1].cn == s.history["cn"][-1]
    assert np.isfinite([seen[-1].residual, seen[-1].ca, seen[-1].fraction]).all()


def test_a_grid_that_does_not_fit_is_refused_before_it_is_built(monkeypatch):
    monkeypatch.setattr(problem, "available_memory", lambda device: 5 * 2**20)
    for case in (FAST, CfdCase(mach=0.1, cells_per_diameter=16, solver="lbm")):
        with pytest.raises(MemoryError, match=r"million cells need about .* GB .* cells per diameter"):
            run_cfd(finned_rocket(), case)


@pytest.mark.parametrize("change, message", [
    (dict(alpha=-0.1), "phi instead of a negative angle"), (dict(mach=0.0), "outside the range"), (dict(solver="lbm", mach=0.5), "lattice Boltzmann"),
    (dict(solver="auto", mach=9.0), "outside the range"), (dict(cells_per_diameter=2), "at least 12"), (dict(reynolds=0.0), "reynolds must be positive"),
])
def test_impossible_cases_say_what_to_change(change, message):
    with pytest.raises(ValueError, match=message):
        replace(FAST, **change)


def test_symmetry_cannot_be_forced_on_a_shape_without_it():
    with pytest.raises(ValueError, match="not symmetric"):
        run_cfd(finned_rocket(rotation=0.3), replace(FAST, symmetric=True))


def test_a_slow_flow_is_that_at_a_moderate_speed():
    """The Euler solver would take ever longer to settle. Coefficients and pictures are those of the speed asked for."""
    slow, moderate = (run_cfd(finned_rocket(body=1.0), replace(FAST, mach=m)) for m in (0.05, 0.17))
    assert slow.mach == 0.05 and slow.cn == pytest.approx(moderate.cn, rel=0.01) and slow.reynolds < 0.5 * moderate.reynolds
    np.testing.assert_allclose(slow.cp, moderate.cp, rtol=1e-6)
    a, b = (s.slices[0].fields["mach"] for s in (slow, moderate))
    np.testing.assert_allclose(a, b * 0.05 / 0.17, rtol=1e-6)
    assert np.nanmedian(a) == pytest.approx(0.05, rel=0.1)


def test_bare_mesh_has_no_base_drag_to_offer():
    s = run_cfd(cone(np.radians(12), 2.0), CfdCase(mach=2.0, cells_per_diameter=8, far=4.0, max_steps=4))
    assert np.isnan(s.ca) and np.isnan(s.ca_parts["base"])
    assert s.ca_parts["pressure"] > 0 and s.ca_parts["friction"] > 0
    assert any("axial force is unknown" in w for w in s.info["warnings"])


def test_wind_from_behind_pushes_on_the_base():
    """The mean pressure on a flat disc across a subsonic stream is some three quarters of that at its centre."""
    s = run_cfd(finned_rocket(body=1.0), replace(FAST, mach=0.5, alpha=np.pi, cells_per_diameter=6, max_steps=9))
    assert -0.95 < s.ca_parts["base"] < -0.55
    assert s.ca_parts["friction"] < 0 and s.ca_parts["edges"] < 0


def test_database_keeps_converged_cases_only(monkeypatch):
    g = finned_rocket()
    cases = [CfdCase(mach=m, alpha=0.05, altitude=500.0) for m in (0.8, 1.2, 1.6, 2.0)]

    def solved(g, case, progress=None, should_stop=None):
        if case.mach == 1.6:
            raise ArithmeticError("the solution diverged")
        return FlowSolution("euler", case.mach, case.alpha, 0.5, 0.4, 1.0, info={"converged": case.mach != 1.2, "stopped": False, "warnings": ["forces still changed"]})

    monkeypatch.setattr(run_module, "run_cfd", solved)
    seen = []
    db = cfd_database(g, cases, on_solution=seen.append)
    assert [p.mach for p in db.points] == [0.8, 2.0] and len(seen) == 3
    assert db.points[0].altitude == 500.0 and db.matches(g)
    assert "Mach 1.2, 2.86479 deg left out: forces still changed" in db.description
    assert "Mach 1.6, 2.86479 deg left out: the solution diverged" in db.description
    assert len(cfd_database(g, cases, include_unconverged=True).points) == 3


def test_friction_of_a_cylinder_is_that_of_a_plate():
    """With undisturbed pressure all around, friction is the plate's coefficient on the wetted area."""
    from ember_sim.aero.drag import skin_friction

    g = finned_rocket(fins=0)
    mesh = skin_mesh(g)
    tube = TriMesh(mesh.vertices, mesh.faces[slice(*mesh.groups["tube"])], {"tube": (0, mesh.groups["tube"][1] - mesh.groups["tube"][0])})
    air = Reference(area=g.ref_area, length=1.0, mach=0.5, reynolds=1e7, flow=np.array([0.0, 0.0, -1.0]))
    out = friction(g, tube, np.zeros(len(tube.faces)), air)
    expected = float(skin_friction(1e7 * 10.0, 0.5, 20e-6 / 10.0)) * np.pi * 7.0 / g.ref_area    # the plate is as long as the rocket
    assert out[0] == pytest.approx(expected, rel=0.01)
    np.testing.assert_allclose(out[1:], 0.0, atol=1e-6)


def test_coefficients_follow_the_database_convention():
    """A force toward -x at height z is a normal force with its centre of pressure there."""
    air = Reference(area=2.0, length=0.5, mach=0.1, reynolds=1.0, flow=np.array([0.0, 0.0, -1.0]))
    ca, cn, cm, cy, cl, cs = coefficients(np.array([[0.0, 0.0, 3.0]]), np.array([[-4.0, -2.0, -1.0]]), air)[:, 0]
    assert (ca, cn, cy) == pytest.approx((0.5, 2.0, 1.0))
    assert air.length * cm / cn == pytest.approx(3.0) and air.length * cs / cy == pytest.approx(3.0)
    assert cl == 0.0
    spin = coefficients(np.array([[0.25, 0.0, 0.0]]), np.array([[0.0, 4.0, 0.0]]), air)[4, 0]
    assert spin == pytest.approx(1.0), "a push along +y at +x turns the body about +z"


def test_long_triangles_are_cut_up_for_display():
    mesh = TriMesh(np.array([[0, 0, 0], [0.1, 0, 0], [0, 0, 5.0], [0.1, 0, 5.0]]), np.array([[0, 1, 2], [1, 3, 2]]), {"a": (0, 1), "b": (1, 2)})
    fine = refined(mesh, 0.3)
    corner = fine.vertices[fine.faces]
    assert np.linalg.norm(corner - np.roll(corner, 1, axis=1), axis=2).max() <= 0.3
    area = 0.5 * np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1)
    for name in "ab":
        assert area[slice(*fine.groups[name])].sum() == pytest.approx(0.25)


@pytest.mark.slow
def test_canted_fins_spin_the_rocket_forward():
    """Positive cant spins about +z (``FinGeometry.cant``); there is no plane of symmetry to exploit."""
    s = run_cfd(finned_rocket(body=1.0, cant=np.radians(4.0)), replace(FAST, alpha=0.0, cells_per_diameter=8, max_steps=20))
    assert not s.info["symmetric"]
    assert s.cl > 0.05


@pytest.mark.slow
@pytest.mark.parametrize("mach, slope, centre", [(0.5, 15.0, 8.14), (1.293, 18.27, 8.29), (1.832, 11.78, 7.87), (2.375, 10.52, 7.30), (3.147, 8.69, 6.93)])
def test_basic_finner_flies_as_measured(mach, slope, centre):
    """Normal-force slope and centre of pressure (diameters from the tip) of the Basic Finner, in a wind tunnel at
    Mach 0.5 and in the DREV free-flight range above (second-hand, see ``test_model_validation.py``)."""
    s = run_cfd(basic_finner(), CfdCase(mach=mach, alpha=np.radians(2.0), cells_per_diameter=12, solver="euler", reference_diameter=1.0))
    assert s.info["converged"]
    assert s.cn / s.alpha == pytest.approx(slope, rel=0.06)
    assert 10.0 - s.cm / s.cn == pytest.approx(centre, abs=0.15)


@pytest.mark.slow
@pytest.mark.parametrize("solver, mach, cells", [("lbm", 0.2, 8), ("euler", 0.3, 12)])
def test_slow_finned_rocket_against_the_engineering_model(solver, mach, cells):
    """Both solvers where they meet, at 4 degrees, against the build-up of the package, which was tested
    against wind tunnels. On its own Barrowman's method gives a slope of 7.6 and slender-body theory with
    the lift that fins and body induce on each other 9.9 per rad."""
    from ember_sim.aero import build_aero, static_coefficients

    g = finned_rocket()
    s = run_cfd(g, CfdCase(mach=mach, alpha=np.radians(4.0), cells_per_diameter=cells, solver=solver))
    model = static_coefficients(build_aero(g), mach, s.alpha)
    assert s.info["converged"]
    assert s.cn == pytest.approx(float(model["cn"]), rel=0.15)
    assert s.cm / s.cn == pytest.approx(float(model["z_cp"]), abs=0.3)
    assert s.ca == pytest.approx(float(model["ca"]), rel=0.25)
