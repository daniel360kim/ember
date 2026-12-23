"""Whole rockets: Barrowman's equations, symmetry, sign conventions, wakes and the public functions."""

import numpy as np
import pytest
from panel_shapes import fin_set, ogive, revolved_mesh, rocket, segment

from ember_sim.aero.database import AeroDatabase
from ember_sim.aero.panel import PanelSystem, database, panel_database, panel_solve
from ember_sim.aero.solution import FlowSolution
from ember_sim.geometry.model import TriMesh, VehicleGeometry

RADIUS, NOSE, TUBE = 0.027, 0.2, 0.8
ROOT, TIP, SPAN, SWEEP = 0.1, 0.05, 0.05, 0.04


def finned(count: int, **options):
    return rocket(RADIUS, NOSE, TUBE, [fin_set(count, ROOT, TIP, SPAN, SWEEP, RADIUS, **options)])


@pytest.fixture(scope="module")
def three_fins() -> PanelSystem:
    return PanelSystem(finned(3), 0.0, 1000)


def barrowman(count: int, factor: float) -> tuple[float, float]:
    """Normal-force slope and centre of pressure (m from the base), low speed.

    J. S. Barrowman's equations as given in most model-rocket texts; ``factor`` multiplies the
    fins for interference with the body.
    """
    chords, d = ROOT + TIP, 2 * RADIUS
    middle = np.hypot(SPAN, SWEEP + TIP / 2 - ROOT / 2)
    fins = factor * 4 * count * (SPAN / d) ** 2 / (1 + np.sqrt(1 + (2 * middle / chords) ** 2))
    behind = SWEEP / 3 * (ROOT + 2 * TIP) / chords + (chords - ROOT * TIP / chords) / 6
    nose_cp = NOSE + TUBE - 0.466 * NOSE
    return 2 + fins, (2 * nose_cp + fins * (ROOT - behind)) / (2 + fins)


@pytest.mark.parametrize("count, rocketpy, openrocket_fins", [(3, (8.264, 0.2671), 8.46), (4, (10.352, 0.2259), 11.28)])
def test_against_barrowman(count, rocketpy, openrocket_fins):
    """The panel result lies between two versions of Barrowman's equations, for reasons it can name.

    The usual one, as in RocketPy, multiplies the fins by ``1 + tau``, tau the body radius over
    the tip radius. That is the extra load on the fins. The lift they induce on the body, nearly
    40 percent more, is left out, so the real normal force is higher and its centre further aft.
    ``(1 + tau)^2`` includes it but assumes an endless body behind the fins. Here they end at the
    base, and part of that lift has no surface to act on.

    OpenRocket (26.11 snapshot, run on this rocket at Mach 0.05) takes both factors from NACA
    Report 1307, and its fins agree to a few percent.
    """
    f = PanelSystem(finned(count), 0.0, 1200).solve(np.radians(1.0))
    slope, station = f.cn / np.radians(1.0), f.cm / f.cn * 2 * RADIUS
    tau = RADIUS / (RADIUS + SPAN)
    usual, complete = barrowman(count, 1 + tau), barrowman(count, (1 + tau) ** 2)
    assert usual == pytest.approx(rocketpy, rel=1e-3), "the equations above are the ones RocketPy uses"
    assert 1.2 * usual[0] < slope < complete[0]
    assert slope == pytest.approx(complete[0], rel=0.06)
    assert complete[1] < station < usual[1]
    assert slope - 2 == pytest.approx(openrocket_fins, rel=0.06)
    isolated = barrowman(count, 1.0)[0] - 2
    assert 1.24 < f.info["cn_fins"] / np.radians(1.0) / isolated < 1.32, "slender-body theory has 1.30 for the fins themselves"


@pytest.mark.parametrize("degrees", [1.0, 12.0])
def test_three_fins_do_not_care_about_roll_angle(three_fins, degrees):
    """Not even at large incidence, provided the suction on the fin edges is included."""
    flows = [three_fins.solve(np.radians(degrees), phi) for phi in np.radians([0, 20, 60, 90, 200])]
    cn = np.array([f.cn for f in flows])
    assert np.ptp(cn) < 0.004 * cn.mean()
    assert max(abs(f.cy) for f in flows) < 0.004 * cn.mean()
    assert max(abs(f.cl) for f in flows) < 1e-9


def test_force_and_moment_directions():
    """Moving sideways through the air pushes the rocket back, and the fins put that force aft."""
    g = finned(2, rotation=np.radians(30))                       # one plane of fins: phi matters
    s = PanelSystem(g, 0.0, 600)
    alpha = np.radians(3.0)
    across, along = s.solve(alpha, np.radians(120)), s.solve(alpha, np.radians(30))
    assert across.cn > 2 * along.cn > 0
    assert 0 < across.cm / across.cn * g.ref_diameter < 0.5 * g.length
    # Flow at 45 degrees to the fins: they push along their own normal, 120 degrees, so on top of
    # the normal force there is a side force along (sin phi, -cos phi), phi = 75 degrees.
    skew = s.solve(alpha, np.radians(75))
    assert skew.cy == pytest.approx(0.5 * (across.cn - along.cn), rel=0.02)
    assert skew.cs / skew.cy * g.ref_diameter == pytest.approx(0.07, abs=0.02)


def test_turning_rocket_and_flow_together_changes_nothing():
    a, b = (PanelSystem(finned(3, cant=0.05, rotation=turn), 0.4, 600).solve(0.1, 0.2 + turn) for turn in (0.0, 0.7))
    np.testing.assert_allclose([a.cn, a.cy, a.cm, a.cl], [b.cn, b.cy, b.cm, b.cl], atol=1e-9)


def test_canted_fins_spin_the_rocket(three_fins):
    """Positive cant rolls about +z. Strip theory (every fin loaded as if alone, in the body-free
    stream) overestimates the moment: the fins work in each other's wash."""
    cant = np.radians(2.0)
    f = PanelSystem(finned(3, cant=cant), 0.0, 1000).solve(0.0)
    arm = RADIUS + SPAN / 3 * (ROOT + 2 * TIP) / (ROOT + TIP)
    one_fin = (barrowman(3, 1.0)[0] - 2) / 1.5
    strip = 3 * one_fin * cant * arm / (2 * RADIUS)
    assert 0.6 * strip < f.cl < 0.8 * strip
    assert abs(f.cn) < 1e-9 and abs(f.cy) < 1e-9
    single = PanelSystem(finned(1, cant=cant), 0.0, 1000).solve(0.0)
    assert single.cl > 1.1 * f.cl / 3, "a fin without neighbours works better"


def test_compressibility_raises_the_fin_load():
    """Between no effect (slender) and 1 / beta (two-dimensional), more so on the fins than on the nose."""
    alpha = np.radians(1.0)
    slow, fast = (PanelSystem(finned(4), m, 1000).solve(alpha) for m in (0.0, 0.7))
    assert 1.05 < fast.info["cn_fins"] / slow.info["cn_fins"] < 1 / np.sqrt(1 - 0.7**2)
    assert fast.cn > slow.cn


def test_wake_of_forward_fins():
    """Fins ahead take a good part of the load off those behind. The effect must vary smoothly with
    where their trailing vortices pass, also when that is right through the fins behind."""
    alpha = np.radians(1.0)
    tail = fin_set(4, ROOT, TIP, SPAN, SWEEP, RADIUS)

    def slope(*sets) -> float:
        return PanelSystem(rocket(RADIUS, NOSE, TUBE, sets), 0.0, 800).solve(alpha).cn / alpha

    def canards(span: float, turn: float = 0.0):
        return fin_set(4, 0.05, 0.03, span, 0.02, RADIUS, z_le=0.75, rotation=np.radians(turn))

    without_wake = slope(tail) + slope(canards(0.05)) - 2
    narrower, same, wider = (slope(tail, canards(span)) for span in (0.048, 0.05, 0.052))
    assert 0.6 * without_wake < same < 0.8 * without_wake
    assert abs(narrower - 2 * same + wider) < 0.01 * same
    assert slope(tail, canards(0.05, turn=0.5)) == pytest.approx(same, rel=0.02)
    assert slope(tail, canards(0.05, turn=45)) > 1.1 * same, "between the fins the wake does less harm"


def test_fins_on_a_boat_tail_stand_on_the_skin():
    """Root and wake follow the taper, vertex on vertex. The fins gain a little from the extra span
    toward the axis, the body loses the lift that its base no longer has the area for."""
    contour = [segment([0.0, 0.12], [0.019, RADIUS], kind="transition"), segment([0.12, TUBE], [RADIUS, RADIUS])]
    fins = fin_set(3, ROOT, TIP, SPAN, SWEEP, RADIUS - 0.008 * 20 / 120, z_le=ROOT)
    g = VehicleGeometry([*contour, rocket(RADIUS, NOSE, TUBE).segments[1]], [fins], [], 2 * RADIUS, TUBE + NOSE, 0.019)
    s = PanelSystem(g, 0.0, 1000)
    for f in s.fins:
        for edge in (f.rings[:, 0], f.wake[:-1, 0]):
            assert np.abs(s.grid.points[:, f.line] - edge[:, None]).max(2).min(1).max() < 1e-9
    alpha = np.radians(1.0)
    straight, tapered = (x.solve(alpha) for x in (PanelSystem(finned(3), 0.0, 1000), s))
    assert 1.0 < tapered.info["cn_fins"] / straight.info["cn_fins"] < 1.15
    assert (straight.info["cn_body"] - tapered.info["cn_body"]) / alpha == pytest.approx(2 * (1 - (0.019 / RADIUS) ** 2), abs=0.4)


# --- results ----------------------------------------------------------------------


def test_displayed_pressures_add_up_to_the_loads(three_fins):
    """Integrating cp over the mesh gives the normal force, up to the edge suction of the fins."""
    alpha = np.radians(4.0)
    f = three_fins.solve(alpha, 0.0)
    a, b, c = f.mesh.vertices[f.mesh.faces].transpose(1, 0, 2)
    area = 0.5 * np.cross(b - a, c - a)
    force = -f.cp[:, None] * area / three_fins.geometry.ref_area
    body, fins = (slice(*f.mesh.groups[k]) for k in ("body", "fins"))
    assert -force[body, 0].sum() == pytest.approx(f.info["cn_body"], rel=0.02)
    assert -force[fins, 0].sum() == pytest.approx(f.info["cn_fins"], rel=0.05)
    centre = (a + b + c)[body] / 3
    assert (centre[:, :2] * area[body, :2]).sum(1).min() > 0, "the skin faces outward"
    assert np.isfinite(f.cp).all() and len(f.cp) == len(f.mesh.faces)


def test_slice_shows_the_flow_around_the_rocket():
    """Free stream far away, tangential flow along the skin, nothing inside."""
    alpha = np.radians(6.0)
    f = panel_solve(finned(3), 0.3, alpha, 0.0, resolution=500, with_slice=True)
    (s,) = f.slices
    nj, ni = s.fields["cp"].shape
    p = s.origin + np.arange(ni)[None, :, None] * s.du + np.arange(nj)[:, None, None] * s.dv
    v, cp = s.fields["velocity"], s.fields["cp"]
    inside = (np.abs(p[..., 0]) < 0.9 * RADIUS) & (p[..., 2] > 0) & (p[..., 2] < TUBE)
    assert np.isnan(cp[inside]).all() and np.isnan(v[inside]).all()
    np.testing.assert_allclose(v[:, -1], np.tile([-np.sin(alpha), 0, -np.cos(alpha)], (nj, 1)), atol=0.03)
    skin = (np.abs(np.abs(p[..., 0]) - RADIUS) < 0.3 * RADIUS) & (p[..., 2] > 0.3) & (p[..., 2] < 0.6) & np.isfinite(cp)
    assert skin.any() and np.abs(v[skin, 0]).max() < 0.4 * np.sin(alpha), "the cross-flow dies out toward the skin"
    in_fin = (np.abs(p[..., 2] - 0.03) < 0.02) & (p[..., 0] > RADIUS) & (p[..., 0] < RADIUS + SPAN)
    assert np.isnan(cp[in_fin]).all(), "the first fin lies in this plane"


def test_database(tmp_path, monkeypatch):
    built = []

    class Counting(PanelSystem):
        def __init__(self, *args):
            built.append(args)
            super().__init__(*args)

    monkeypatch.setattr(database, "PanelSystem", Counting)
    g, seen = finned(3), []
    alphas = np.radians([0.0, 2.0, 4.0])
    db = panel_database(g, [0.1, 0.5], alphas, phis=(0.0, 0.5), resolution=400, on_solution=seen.append)
    assert len(built) == 2, "one matrix per Mach number"
    assert len(db.points) == len(seen) == 12
    assert db.matches(g) and set(db.array("mach")) == {0.1, 0.5}
    p = db.points[1]
    assert (p.source, p.alpha, p.cn) == ("panel", alphas[1], seen[1].cn)
    assert np.isnan(db.array("ca")).all(), "potential flow must never be used for drag"
    db.save(tmp_path / "db.json")
    again = AeroDatabase.load(tmp_path / "db.json")
    np.testing.assert_array_equal(again.array("cm"), db.array("cm"))
    assert np.isnan(again.points[0].ca)
    seen[1].save(tmp_path / "flow.npz")
    flow = FlowSolution.load(tmp_path / "flow.npz")
    assert flow.cn == seen[1].cn and flow.mesh.groups == seen[1].mesh.groups


def test_conditions_outside_the_method_are_refused(three_fins):
    with pytest.raises(ValueError, match="Mach"):
        PanelSystem(finned(3), 1.2, 400)
    with pytest.raises(ValueError, match="angles of attack"):
        three_fins.solve(np.radians(45))
    assert "stalling" in three_fins.solve(np.radians(15)).info["warnings"][0]


def test_unknown_fins_in_a_cad_skin_are_reported():
    """Known fins are cut out of the mesh and replaced by lattices; anything else that is thin is dropped loudly."""
    x, r = ogive(NOSE, RADIUS, 40)
    skin = revolved_mesh(np.r_[0.0, TUBE + x], np.r_[RADIUS, r])
    t, r0, r1 = 0.0015, 0.5 * RADIUS, RADIUS + SPAN
    corner = np.array([[rr, tt, zz] for rr in (r0, r1) for tt in (-t, t) for zz in (0.001, ROOT)])
    sides = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    box = np.array(sides)[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    mesh = TriMesh(np.vstack([skin.vertices, corner]), np.vstack([skin.faces, box + len(skin.vertices)]))
    with_fin, without = finned(1), rocket(RADIUS, NOSE, TUBE)
    with_fin.mesh = without.mesh = mesh
    known, plain = PanelSystem(with_fin, 0.0, 500), PanelSystem(finned(1), 0.0, 500)
    np.testing.assert_array_equal(known.grid.points, plain.grid.points)
    assert not known.solve(0.0).info["warnings"]
    assert "not a known fin" in PanelSystem(without, 0.0, 500).solve(0.0).info["warnings"][0]
