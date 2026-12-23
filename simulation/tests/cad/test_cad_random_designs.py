"""Random designs, exported and read back, must come out as the parametric builder draws them."""

import numpy as np
import pytest

pytest.importorskip("OCP")

from ember_sim.cad import cad_geometry, export_step, export_stl  # noqa: E402
from ember_sim.geometry import build_geometry, skin_mesh  # noqa: E402
from ember_sim.spec.vehicle import BodyTube, CadModel, FinSet, NoseCone, Placement, Stage, Transition  # noqa: E402

pytestmark = pytest.mark.slow

NOSES = [("conical", None), ("ogive", 1.0), ("ogive", 0.5), ("elliptical", None), ("power", 0.5), ("power", 0.75), ("parabolic", 0.5), ("parabolic", 1.0), ("haack", 0.0), ("haack", 1 / 3)]


def random_stage(seed: int) -> Stage:
    rng = np.random.default_rng(seed)
    between = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    d, (shape, param) = between(0.02, 0.16), NOSES[seed % len(NOSES)]
    tip = between(0.05, 0.15) * d if shape in ("conical", "ogive") and seed % 2 else 0.0
    body = [
        NoseCone(name="nose", shape=shape, shape_param=param, length=between(1.5, 6) * d, diameter=d, wall_thickness=0.03 * d, tip_radius=tip, material="pla"),
        BodyTube(name="payload", length=between(3, 14) * d, diameter=d, wall_thickness=between(0.015, 0.04) * d, material="pla"),
    ]
    below = d
    if seed % 3 == 0:
        below = d * (between(0.5, 0.9) if seed % 2 else between(1.1, 1.6))
        body.append(Transition(name="step", length=between(0.4, 2) * d, fore_diameter=d, aft_diameter=below, wall_thickness=0.02 * d, material="pla"))
    tube = BodyTube(name="tube", length=between(3, 10) * below, diameter=below, wall_thickness=between(0.015, 0.04) * below, material="pla")
    body.append(tube)
    if seed % 4 == 1:
        body.append(Transition(name="tail", length=between(0.4, 1.5) * below, fore_diameter=below, aft_diameter=0.7 * below, wall_thickness=0.02 * below, material="pla"))
    count, root = int(rng.integers(2, 7)), min(between(0.8, 3) * below, 0.9 * tube.length)
    fins = FinSet(
        name="fins", parent="tube", count=count, root_chord=root, tip_chord=root * between(0.2, 1), span=between(0.5, 1.6) * below, sweep=root * between(0, 1),
        thickness=between(0.02, 0.06) * below, section=["square", "rounded", "airfoil", "double_wedge"][seed % 4], material="pla",
        rotation_deg=between(0, 360 / count), cant_deg=between(-4, 4) if seed % 2 else 0.0, placement=Placement(offset=between(0, 0.05) * below),
    )
    return Stage(body=body, parts=[fins])


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("suffix", ["step", "stl"])
def test_random_design(tmp_path, seed, suffix):
    stage = random_stage(seed)
    drawn = build_geometry([stage])
    if suffix == "step":
        assert export_step([stage], tmp_path / "a.step") == []
    else:                                                       # one closed body with everything fused
        export_stl(skin_mesh(drawn.geometry, n_theta=72), tmp_path / "a.stl")
    result = cad_geometry(CadModel(file=str(tmp_path / f"a.{suffix}")))
    found, truth = result.geometry, drawn.geometry

    radius = 0.5 * truth.ref_diameter
    assert found.length == pytest.approx(truth.length, abs=1e-6)
    z = np.linspace(0.002, 0.998, 500) * truth.length
    ends = np.array([s.z[[0, -1]] for s in truth.segments])
    z = z[np.abs(z[:, None] - ends.ravel()).min(1) > 0.004 * truth.length]
    np.testing.assert_allclose(found.radius(z), truth.radius(z), atol=2e-3 * radius)
    shapes = lambda g: [s.shape for s in g.segments if s.kind != "tube"]  # noqa: E731
    assert shapes(found) == shapes(truth)

    [f], [t] = found.fins, truth.fins
    size = max(t.root_chord, t.span)
    assert (f.count, f.section) == (t.count, t.section)
    for name in ("root_chord", "tip_chord", "span", "sweep", "thickness", "z_root_le"):
        assert getattr(f, name) == pytest.approx(getattr(t, name), abs=2e-3 * size), name
    turn = 2 * np.pi / t.count
    assert f.cant == pytest.approx(t.cant, abs=1e-3) and (f.rotation - t.rotation + turn / 2) % turn == pytest.approx(turn / 2, abs=1e-3)
    if suffix == "step":
        mass = lambda items, name: sum(i.mass for i in items if i.name.rstrip(" 0123456789") == name)  # noqa: E731
        for item in drawn.items:                                # the roots of the fins are sunk into the body
            assert mass(result.items, item.name) == pytest.approx(item.mass, rel=0.02 if item.name == "fins" else 1e-3), item.name
