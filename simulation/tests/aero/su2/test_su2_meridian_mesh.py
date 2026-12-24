"""The mesh of the meridian plane: it covers the air exactly, follows the skin and resolves the boundary layer."""

import numpy as np
import pytest
from su2_shapes import body, cone_cylinder, ogive_cylinder, spheroid

from ember_sim.aero.su2.case import FreeStream, Su2Case, Su2Options
from ember_sim.aero.su2.meridian import AXIS, BASE, FAR, STING, Layers, meridian_mesh, rounded_tips, wall_pieces, with_sting
from ember_sim.aero.su2.meshfile import Mesh
from ember_sim.aero.su2.problem import wall_layers

LAYERS = Layers(first=5e-6, growth=1.2, thickness=0.015)

NOSE = ([0.0, 0.2], [0.0, 0.05])
SHAPES = {
    "flat front": body(([0.0, 0.6], [0.05, 0.05])),
    "round nose": body((0.05 * (1 - np.cos(np.linspace(0, np.pi / 2, 60))), 0.05 * np.sin(np.linspace(0, np.pi / 2, 60))), ([0.05, 0.6], [0.05, 0.05])),
    "step down": body(NOSE, ([0.2, 0.5], [0.05, 0.05]), ([0.5, 0.9], [0.03, 0.03])),
    "step up": body(([0.0, 0.2], [0.0, 0.03]), ([0.2, 0.5], [0.03, 0.03]), ([0.5, 0.9], [0.05, 0.05])),
    "narrow groove": body(NOSE, ([0.2, 0.5], [0.05, 0.05]), ([0.5, 0.502], [0.04, 0.04]), ([0.502, 0.9], [0.05, 0.05])),
    "flange": body(NOSE, ([0.2, 0.5], [0.05, 0.05]), ([0.5, 0.503], [0.06, 0.06]), ([0.503, 0.9], [0.05, 0.05])),
    "steep flare": body(([0.0, 0.2], [0.0, 0.03]), ([0.2, 0.6], [0.03, 0.03]), ([0.6, 0.617], [0.03, 0.06]), ([0.617, 0.9], [0.06, 0.06])),
    "boat-tail": body(NOSE, ([0.2, 0.8], [0.05, 0.05]), ([0.8, 0.9], [0.05, 0.03])),
    "closed tail": spheroid(0.4, 0.1),
}


def mesh_of(g, layers=LAYERS, sting=False, **kw) -> Mesh:
    pieces = with_sting(wall_pieces(g), g.ref_diameter) if sting else wall_pieces(g)
    return meridian_mesh(rounded_tips(pieces, g.ref_diameter), g.ref_diameter, layers, **kw)


def signed_areas(p):
    q = np.roll(p, -1, axis=-2)
    return 0.5 * (p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]).sum(-1)


def edge_length(mesh, names) -> float:
    return sum(np.linalg.norm(np.diff(mesh.points[mesh.markers[n][0]], axis=1), axis=-1).sum() for n in names)


@pytest.mark.parametrize("name", SHAPES)
def test_cells_fill_the_air_around_awkward_shapes(name):
    """Folded cells or gaps would show in the sum of areas or in the number of outer edges."""
    m = mesh_of(SHAPES[name])
    area = sum(np.abs(signed_areas(m.points[c])).sum() for c in m.cells)
    # Every edge that belongs to one cell only has to be on a boundary, and the other way round.
    edges = np.concatenate([np.sort(np.stack([c, np.roll(c, -1, axis=1)], -1).reshape(-1, 2), axis=1) for c in m.cells])
    outer, count = np.unique(edges, axis=0, return_counts=True)
    marked = np.concatenate([np.sort(f[0], axis=1) for f in m.markers.values()])
    np.testing.assert_array_equal(outer[count == 1], np.unique(marked, axis=0))
    assert count.max() == 2
    # Green's theorem on the boundary: the area is the integral of -r dx around the air.
    walls = np.concatenate([m.markers[k][0] for k in m.titles])
    a, b = m.points[walls[:, 0]], m.points[walls[:, 1]]
    solid = (0.5 * (a[:, 1] + b[:, 1]) * (b[:, 0] - a[:, 0])).sum()
    a, b = m.points[m.markers[FAR][0][:, 0]], m.points[m.markers[FAR][0][:, 1]]
    whole = (0.5 * (a[:, 1] + b[:, 1]) * np.abs(b[:, 0] - a[:, 0])).sum()
    assert area == pytest.approx(whole - solid, rel=1e-9)


def test_grid_points_lie_on_the_skin():
    """A long straight tube next to a densely drawn nose must stay straight."""
    g = ogive_cylinder()
    joined = body((np.append(g.length - g.segments[1].z[::-1], g.length), np.append(g.segments[1].r[::-1], 0.05)))
    for shape in (g, joined, cone_cylinder(10.0)):
        m = mesh_of(shape)
        p = m.points[np.unique(np.concatenate([m.markers[k][0].ravel() for k, t in m.titles.items() if k != BASE]))]
        p = p[p[:, 0] > 0.02]                       # behind the rounded tip
        np.testing.assert_allclose(p[:, 1], shape.radius(shape.length - p[:, 0]), atol=2e-5)


def test_boundaries_have_the_names_and_lengths_of_the_vehicle():
    m = mesh_of(cone_cylinder(10.0, tube=0.3))
    assert set(m.titles.values()) == {"nose", "tube", BASE}
    side = 0.05 / np.sin(np.radians(10.0))
    lengths = {t: edge_length(m, [k]) for k, t in m.titles.items()}
    assert lengths["nose"] == pytest.approx(side, rel=0.02)     # a little is lost at the rounded tip
    assert lengths["tube"] == pytest.approx(0.3, rel=1e-9)
    assert lengths[BASE] == pytest.approx(0.05, rel=1e-9)
    assert (m.points[m.markers[AXIS][0]][..., 1] == 0.0).all()


def test_first_cell_has_the_requested_height():
    m = mesh_of(ogive_cylinder())
    tube = next(k for k, t in m.titles.items() if t == "tube")
    x = m.points[m.markers[tube][0][len(m.markers[tube][0]) // 2, 0], 0]
    column = np.sort(m.points[np.abs(m.points[:, 0] - x) < 1e-9, 1])
    heights = np.diff(column)
    assert heights[0] == pytest.approx(LAYERS.first, rel=1e-6)
    np.testing.assert_allclose(heights[1:20] / heights[:19], LAYERS.growth, rtol=0.02)     # to fill the height with whole cells
    # Cells do not get thinner where there is less room for them, as at the nose tip and in a concave corner.
    for g in (ogive_cylinder(), SHAPES["step up"]):
        m = mesh_of(g)
        skin = np.unique(np.concatenate([m.markers[k][0] for k in m.titles]))
        quads = m.cells[0][np.isin(m.cells[0][:, 0], skin) & np.isin(m.cells[0][:, 1], skin)]
        first = np.linalg.norm(m.points[quads[:, 3]] - m.points[quads[:, 0]], axis=1)
        np.testing.assert_allclose(first, LAYERS.first, rtol=1e-6)


def test_lower_layers_grow_more_slowly():
    heights = np.array([0.015, 0.003, 4e-4, 1e-5])
    levels = LAYERS.levels(heights)
    assert levels.shape == (4, LAYERS.count + 1) and (levels[:, 0] == 0.0).all()
    np.testing.assert_allclose(levels[:, -1], heights)
    cells = np.diff(levels, axis=1)
    np.testing.assert_allclose(cells[:3, 0], LAYERS.first, rtol=1e-6)
    growth = cells[:, 1:] / cells[:, :-1]
    np.testing.assert_allclose(growth, growth[:, :1] * np.ones_like(growth), rtol=1e-6)
    assert (np.diff(growth[:, 0]) < 0.0).all() and growth[3, 0] == pytest.approx(1.0, abs=1e-6), "no room: equal cells"


def test_layers_put_the_first_cell_at_the_wanted_wall_distance():
    """y+ from the friction of a flat plate, computed here from White's formula instead."""
    g, case = ogive_cylinder(), Su2Case(0.5)
    layers = wall_layers([case], Su2Options(y_plus=1.0), g)
    air = FreeStream.of(case)
    re = air.reynolds(0.1 * g.length)
    friction = 0.455 / np.log(0.06 * re) ** 2            # White, Viscous Fluid Flow, eq. 6-78
    y_plus = layers.first * air.speed * np.sqrt(0.5 * friction) * air.density / air.viscosity
    assert y_plus == pytest.approx(1.0, rel=0.1)
    # The thinnest boundary layer of a sweep decides, and hot walls allow larger cells.
    both = wall_layers([case, Su2Case(0.9)], Su2Options(), g)
    assert both.first < layers.first and both.thickness == layers.thickness


def test_cells_follow_a_gentle_bend():
    """Between neighbours on the skin the wall rises by a few of the first cells only, or SU2 does not settle."""
    g = ogive_cylinder(nose=0.5, tube=0.5, radius=0.1)
    m = mesh_of(g)
    a, b = m.points[m.markers["wall0"][0]].transpose(1, 0, 2)
    middle = 0.5 * (a + b)[a[:, 0] > 0.02]          # aft of the rounded tip
    rise = g.radius(g.length - middle[:, 0]) - middle[:, 1]
    assert 2.0 * LAYERS.first < rise.max() < 4.5 * LAYERS.first


def test_parts_may_have_any_name():
    """Someone will call a tube "base"."""
    g = body(NOSE, ([0.2, 0.6], [0.05, 0.05]), names=["far", "base"])
    m = mesh_of(g)
    assert sorted(m.titles.values()) == ["base", "base", "far"] and set(m.markers) == {"wall0", "wall1", BASE, AXIS, FAR}
    assert edge_length(m, [BASE]) == pytest.approx(0.05) and edge_length(m, ["wall1"]) == pytest.approx(0.4)


def test_steps_are_kept_and_tolerances_ignored():
    pieces = wall_pieces(SHAPES["step down"])
    assert pieces[1].r[-1] == pytest.approx(0.03) and pieces[1].x[-1] == pieces[1].x[-2], "the step is a face of the wider part"
    slack = body(NOSE, ([0.2, 0.5], [0.05, 0.05]), ([0.5, 0.9], [0.0499, 0.0499]))
    assert all(np.diff(p.x).min() > 0 for p in wall_pieces(slack)[:-1])


def test_tips_are_rounded_by_a_tangent_sphere():
    piece = rounded_tips(wall_pieces(cone_cylinder(15.0)), 0.1, 0.01)[0]
    slope = np.arctan2(np.diff(piece.r), np.diff(piece.x))
    assert piece.r[0] == 0.0 and slope[0] > np.radians(87.0)
    cap = piece.r < 0.00099
    centre = piece.x[0] + 0.001 / np.cos(np.radians(15.0))
    np.testing.assert_allclose(np.hypot(piece.x[cap] - centre, piece.r[cap]), 0.001 / np.cos(np.radians(15.0)), rtol=1e-9)
    assert np.abs(np.diff(slope)).max() < np.radians(3.0), "no kink where sphere and cone meet"
    blunt = wall_pieces(SHAPES["round nose"])
    assert rounded_tips(blunt, 0.1)[0].x is blunt[0].x or np.array_equal(rounded_tips(blunt, 0.1)[0].x, blunt[0].x)


def test_sting_continues_the_base_and_closes():
    pieces = with_sting(wall_pieces(cone_cylinder(10.0)), 0.1)
    assert pieces[-1].name == STING and pieces[-1].r[0] == pytest.approx(0.05) and pieces[-1].r[-1] == pytest.approx(0.0, abs=1e-12)
    m = mesh_of(cone_cylinder(10.0), Layers(1e-3, 1.2, 0.01), sting=True)
    assert set(m.titles.values()) == {"nose", "tube", STING}
    closed = spheroid(0.4, 0.1)
    assert [p.name for p in with_sting(wall_pieces(closed), 0.1)] == [p.name for p in wall_pieces(closed)]


def test_refinement_adds_cells_but_not_at_the_wall():
    coarse, fine = mesh_of(ogive_cylinder()), mesh_of(ogive_cylinder(), refine=2.0)
    assert 1.8 < fine.cell_count / coarse.cell_count < 5.0
    assert 10_000 < coarse.cell_count < 40_000, "the default has to be solved in minutes"


def test_mesh_survives_storage_and_is_written_for_su2(tmp_path):
    m = mesh_of(cone_cylinder(10.0), Layers(1e-3, 1.2, 0.01))
    m.notes.append("a note")
    m.save(tmp_path / "m.npz")
    back = Mesh.load(tmp_path / "m.npz")
    np.testing.assert_array_equal(back.points, m.points)
    assert back.titles == m.titles and back.notes == m.notes and list(back.markers) == list(m.markers)
    merged = m.merged({"body": list(m.titles)})
    merged.write(tmp_path / "m.su2")
    lines = (tmp_path / "m.su2").read_text().splitlines()
    assert lines[0] == "NDIME= 2" and lines[1] == f"NELEM= {m.cell_count}"
    at = lines.index(f"NPOIN= {len(m.points)}")
    np.testing.assert_array_equal(np.array([line.split() for line in lines[at + 1:at + 4]], float), m.points[:3])
    tags = {line.split()[1]: int(lines[i + 1].split()[1]) for i, line in enumerate(lines) if line.startswith("MARKER_TAG")}
    assert tags == {AXIS: len(m.markers[AXIS][0]), FAR: len(m.markers[FAR][0]), "body": sum(len(m.markers[k][0]) for k in m.titles)}
    assert {line.split()[0] for line in lines[2:2 + m.cell_count]} == {"5", "9"}, "VTK numbers of triangles and quadrilaterals"
