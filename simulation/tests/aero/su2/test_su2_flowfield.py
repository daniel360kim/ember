"""Pictures of the flow: interpolation, slices and skins in body axes."""

import numpy as np
import pytest
from su2_shapes import cone_cylinder, fin_set

from ember_sim.aero.su2.case import flow_axes, to_body, to_flow
from ember_sim.aero.su2.flowfield import body_skin, cut_at_plane, plane_slice, revolved_skin

LENGTH = 1.5


def grid_points(s):
    """Body-frame position of every sample of a slice."""
    nj, ni = s.fields["cp"].shape
    return s.origin + np.arange(ni)[None, :, None] * s.du + np.arange(nj)[:, None, None] * s.dv


def test_slices_reproduce_linear_fields():
    rng = np.random.default_rng(1)
    phi = 0.6
    square = np.array([[0.0, -1.0], [2.0, -1.0], [2.0, 1.0], [0.0, 1.0]])
    p = np.concatenate([square, rng.uniform([0, -1], [2, 1], (60, 2))])
    from scipy.spatial import Delaunay

    velocity = np.column_stack([1.0 + 0.3 * p[:, 0], 0.1 * p[:, 1], 0.2 * p[:, 0] - 0.4 * p[:, 1]])
    s = plane_slice(p, Delaunay(p).simplices, {"velocity": velocity, "cp": p[:, 0] - 2.0 * p[:, 1]}, (-0.5, 2.5, -1.5, 1.5), 0.05, LENGTH, phi)
    at = to_flow(grid_points(s).reshape(-1, 3), LENGTH, phi).reshape(*s.fields["cp"].shape, 3)
    np.testing.assert_allclose(at[..., 1], 0.0, atol=1e-12, err_msg="the slice lies in the plane of the crossflow")
    inside = (at[..., 0] > 1e-6) & (at[..., 0] < 2 - 1e-6) & (np.abs(at[..., 2]) < 1 - 1e-6)
    np.testing.assert_allclose(s.fields["cp"][inside], (at[..., 0] - 2.0 * at[..., 2])[inside], atol=1e-10)
    outside = (at[..., 0] < -1e-6) | (at[..., 0] > 2 + 1e-6) | (np.abs(at[..., 2]) > 1 + 1e-6)
    assert np.isnan(s.fields["cp"][outside]).all() and outside.any()
    expected = np.stack([1.0 + 0.3 * at[..., 0], 0.1 * at[..., 2], 0.2 * at[..., 0] - 0.4 * at[..., 2]], -1) @ flow_axes(phi).T
    np.testing.assert_allclose(s.fields["velocity"][inside], expected[inside], atol=1e-10)


def test_half_planes_are_completed_by_reflection():
    p = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    velocity = np.column_stack([np.ones(4), np.zeros(4), p[:, 1]])      # flows away from the axis on both sides
    s = plane_slice(p, np.array([[0, 1, 2], [0, 2, 3]]), {"velocity": velocity, "cp": p[:, 1]}, (0.0, 1.0, -0.9, 0.9), 0.1, LENGTH, 0.0, mirrored=True)
    np.testing.assert_allclose(s.fields["cp"], s.fields["cp"][::-1], atol=1e-12)
    in_flow = s.fields["velocity"] @ flow_axes(0.0)
    z = to_flow(grid_points(s).reshape(-1, 3), LENGTH, 0.0)[:, 2].reshape(s.fields["cp"].shape)
    np.testing.assert_allclose(in_flow[..., 2], z, atol=1e-12)
    # The free stream runs from the nose to the tail, which is -z in body axes.
    np.testing.assert_allclose(s.fields["velocity"][..., 2], -1.0, atol=1e-12)


def test_cut_through_tetrahedra():
    rng = np.random.default_rng(2)
    from scipy.spatial import Delaunay

    p = np.concatenate([np.array(np.meshgrid([0, 1], [-1, 1], [0, 1])).reshape(3, -1).T, rng.uniform([0, -1, 0], [1, 1, 1], (40, 3))])
    value = 2.0 * p[:, 0] + 5.0 * p[:, 1] - p[:, 2]
    q, t, v = cut_at_plane(p, Delaunay(p).simplices, value[:, None])
    a, b, c = q[t].transpose(1, 0, 2)
    area = 0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum()
    assert area == pytest.approx(1.0, rel=1e-12), "the cut covers the unit square once"
    np.testing.assert_allclose(v[:, 0], 2.0 * q[:, 0] - q[:, 1], atol=1e-12)


def test_revolved_skin_is_closed_and_faces_outward():
    x = np.array([0.0, 0.3, 1.5, 1.5])
    r = np.array([0.0, 0.1, 0.1, 0.0])
    lines = {"nose": np.array([[0, 1]]), "tube": np.array([[1, 2]]), "base": np.array([[2, 3]])}
    skin, cp = revolved_skin(np.column_stack([x, r]), lines, np.array([1.0, 0.0, -0.2, -0.4]), LENGTH)
    a, b, c = skin.vertices[skin.faces].transpose(1, 0, 2)
    volume = np.einsum("ij,ij->i", np.cross(a, b), c).sum() / 6.0
    facets = 48 * np.sin(2 * np.pi / 48) / (2 * np.pi)       # area of the polygon over that of the circle
    assert volume == pytest.approx(np.pi * 0.01 * (0.1 + 1.2) * facets, rel=1e-9)
    assert skin.vertices[:, 2].max() == LENGTH and list(skin.groups) == ["nose", "tube", "base"]
    for name, value in (("nose", 0.5), ("tube", -0.1), ("base", -0.3)):
        start, stop = skin.groups[name]
        np.testing.assert_allclose(cp[start:stop], value)
    assert skin.groups["base"][1] == len(skin.faces) == len(cp)


def test_half_skin_is_mirrored_across_the_plane_of_the_crossflow():
    phi = 0.4
    p = np.array([[0.2, 0.0, 0.1], [0.4, 0.0, 0.1], [0.3, 0.1, 0.1], [0.2, 0.0, -0.1], [0.4, 0.0, -0.1], [0.3, 0.1, -0.1]])
    skin, cp = body_skin(p, {"top": np.array([[0, 1, 2]]), "bottom": np.array([[3, 5, 4]])}, np.arange(6.0), LENGTH, phi, half=True)
    assert skin.groups == {"top": (0, 2), "bottom": (2, 4)}
    np.testing.assert_allclose(cp, [1.0, 1.0, 4.0, 4.0])
    a, b, c = skin.vertices[skin.faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    np.testing.assert_allclose(normal[0], normal[1], atol=1e-12, err_msg="the image of a face looks the same way out")
    side = np.array([np.sin(phi), -np.cos(phi), 0.0])
    offsets = ((a + b + c) / 3) @ side
    assert offsets[0] == pytest.approx(-offsets[1]) and offsets[0] > 0


def test_flow_frame_puts_fins_on_the_right_side():
    """The fin at body +x is on the lee side for phi = 180 degrees: the crossflow then comes from -x."""
    g = cone_cylinder(12.0, fins=[fin_set(4)])
    tip = np.array([[g.fins[0].body_radius + g.fins[0].span, 0.0, 0.05]])
    assert to_flow(tip, g.length, np.pi)[0, 2] == pytest.approx(0.11)
    np.testing.assert_allclose(to_body(to_flow(tip, g.length, np.pi), g.length, np.pi), tip, atol=1e-14)
