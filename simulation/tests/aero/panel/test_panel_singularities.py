"""The influence functions against quadrature, finite differences and Gauss's theorem."""

import numpy as np
import pytest

from ember_sim.aero.panel.singularities import Quads, doublet_normal_velocity, doublet_potential, doublet_velocity, potentials, source_velocity


@pytest.fixture
def panels() -> Quads:
    """A trapezoid and a triangle in one tilted plane."""
    rng = np.random.default_rng(0)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    flat = np.array([[0, 0, 0], [1.0, 0, 0], [0.8, 0.6, 0], [0.1, 0.5, 0]])
    return Quads(flat @ rotation.T + [0.3, -0.2, 0.5], np.array([[0, 1, 2, 3], [0, 0, 1, 2]]))


@pytest.fixture
def points(panels) -> np.ndarray:
    return panels.centroid[0] + 0.8 * np.random.default_rng(1).normal(size=(6, 3))


def unit(q: Quads, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    doublet = np.empty((len(points), len(q)))
    return potentials(points, q, np.eye(len(q)), doublet), doublet


def quadrature(corners: np.ndarray, p: np.ndarray, n: int = 40) -> tuple[float, float]:
    """Source and doublet potential by Gauss-Legendre integration over a bilinear patch."""
    x, w = np.polynomial.legendre.leggauss(n)
    s, t = np.meshgrid(0.5 * (x + 1), 0.5 * (x + 1), indexing="ij")
    s, t = s[..., None], t[..., None]
    a, b, c, d = corners
    q = (1 - s) * (1 - t) * a + s * (1 - t) * b + s * t * c + (1 - s) * t * d
    normal = np.cross((1 - t) * (b - a) + t * (c - d), (1 - s) * (d - a) + s * (c - b))
    r = p - q
    dist = np.linalg.norm(r, axis=2)
    weight = 0.25 * np.outer(w, w) / (4 * np.pi)
    return (weight * np.linalg.norm(normal, axis=2) / dist).sum(), (weight * (normal * r).sum(2) / dist**3).sum()


def test_potentials_match_quadrature(panels, points):
    source, doublet = unit(panels, points)
    for j in range(2):
        exact = np.array([quadrature(panels.vertices[panels.corners[j]], p) for p in points])
        np.testing.assert_allclose(source[:, j], exact[:, 0], rtol=1e-12)
        np.testing.assert_allclose(doublet[:, j], exact[:, 1], rtol=1e-11, atol=1e-15)
    np.testing.assert_array_equal(doublet, doublet_potential(points, panels))


def test_velocities_are_the_gradients(panels, points):
    h = 1e-5
    v_source, v_doublet = source_velocity(points, panels, np.eye(2)), doublet_velocity(points, panels, np.eye(2))
    for axis in range(3):
        step = h * np.eye(3)[axis]
        ahead, behind = unit(panels, points + step), unit(panels, points - step)
        np.testing.assert_allclose(v_source[:, axis], (ahead[0] - behind[0]) / (2 * h), atol=1e-9)
        np.testing.assert_allclose(v_doublet[:, axis], (ahead[1] - behind[1]) / (2 * h), atol=1e-9)
    normals = np.random.default_rng(2).normal(size=points.shape)
    np.testing.assert_allclose(doublet_normal_velocity(points, normals, panels), np.einsum("tc,tcn->tn", normals, v_doublet), atol=1e-14)


def test_closed_surface_obeys_gauss():
    """Unit doublets over a closed box give potential -1 inside and 0 outside, even close to it."""
    v = np.array([[x, y, z] for x in (0, 1.0) for y in (0, 2.0) for z in (0, 0.5)])
    box = Quads(v, np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]))
    assert ((box.centroid - v.mean(0)) * box.normal).sum(1).min() > 0, "normals must point outward"
    inside = np.array([[0.5, 1.0, 0.25], [1e-6, 0.3, 0.1], [0.99999, 1.99999, 0.49999]])
    outside = np.array([[-1e-6, 0.3, 0.1], [0.5, 1.0, 0.51], [3.0, 5.0, -2.0], [1.0, 2.0, 0.7]])
    np.testing.assert_allclose(doublet_potential(inside, box).sum(1), -1.0, atol=1e-9)
    np.testing.assert_allclose(doublet_potential(outside, box).sum(1), 0.0, atol=1e-9)


def test_points_on_an_edge_feel_nothing_from_it():
    long = Quads(np.array([[0, 0, -500.0], [0, 0, 500.0], [900.0, 0, 500.0], [900.0, 0, -500.0]]), np.array([[0, 1, 2, 3]]))
    on_edge = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 500.0]])
    for core in (0.0, 0.2):
        assert np.abs(doublet_velocity(on_edge, long, np.eye(1), core)).max() < 1e-3
    near = np.array([[-0.2, 0.0, 0.0]])
    assert np.abs(doublet_velocity(near, long, np.eye(1))[0, 1, 0]) == pytest.approx(1 / (2 * np.pi * 0.2), rel=1e-3)


def test_core_turns_trailing_vortices_into_a_smooth_sheet():
    """Strips of circulation cos^4(pi y / 2) on |y| < 1 induce ``integral G'(s) / (s - y) ds / (2 pi)``
    in their own plane, wherever a point lies relative to the vortices between the strips."""
    n = 20
    edges = np.linspace(-1, 1, n + 1)
    corners = np.concatenate([np.column_stack([edges, 0 * edges, 0 * edges + z]) for z in (-500.0, 500.0)])
    k = np.arange(n)
    strips = Quads(corners, np.stack([k, k + 1, n + 2 + k, n + 1 + k], axis=1))
    strength = np.cos(0.25 * np.pi * (edges[1:] + edges[:-1]))[:, None] ** 4

    def slope(y):
        return -2 * np.pi * np.cos(0.5 * np.pi * y) ** 3 * np.sin(0.5 * np.pi * y)

    y = np.random.default_rng(3).uniform(-0.95, 0.95, 60)
    s = -1 + (2 * np.arange(100000) + 1) / 100000
    exact = np.array([((slope(s) - slope(a)) / (s - a)).mean() / np.pi + slope(a) * np.log((1 - a) / (1 + a)) / (2 * np.pi) for a in y])
    exact *= strips.normal[0, 1]
    points = np.column_stack([y, 0 * y, 0 * y])
    smooth, single = (doublet_velocity(points, strips, strength, core)[:, 1, 0] for core in (2 / n, 0.0))
    assert np.abs(smooth - exact).max() < 0.02 * np.abs(exact).max()
    assert np.abs(single - exact).max() > 0.5 * np.abs(exact).max(), "without the core the single vortices show"
