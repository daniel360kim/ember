"""The search on problems whose optimum is known."""

import numpy as np
import pytest

from ember_sim.optimize.search import Search, best_of, optimum_of_model


def solve(cost, excess=lambda x: (), *, n=2, start=0.35, population=16, generations=25, seed=0, whole=None):
    """Runs until the search settles. ``whole`` rounds the last coordinate to so many steps."""
    search = Search(np.full(n, start), population, seed=seed)
    while search.generation < generations and not search.settled:
        x = search.ask()
        assert x.shape == (population, n) and (x >= 0.0).all() and (x <= 1.0).all()
        if whole:
            x[:, -1] = np.round(x[:, -1] * whole) / whole
        search.tell(x, np.array([cost(p) for p in x]), np.array([excess(p) for p in x]))
    return search


@pytest.mark.parametrize("seed", range(4))
def test_an_optimum_on_a_limit(seed):
    """The nearest point to (0.9, 0.7, 0.8) on a sphere around a corner: along the straight line to it."""
    wanted, radius = np.array([0.9, 0.7, 0.8]), 0.8
    s = solve(lambda x: ((x - wanted) ** 2).sum(), lambda x: [np.linalg.norm(x) - radius], n=3, seed=seed)
    exact = wanted * radius / np.linalg.norm(wanted)
    np.testing.assert_allclose(s.points[s.best], exact, atol=0.01)
    assert s.excesses[s.best] <= 0.0 and s.costs[s.best] - ((exact - wanted) ** 2).sum() < 1e-3
    assert s.settled and s.generation < 20, "it stops when there is nothing left to find"


def test_several_limits_and_an_edge_of_the_box():
    """A linear program: maximise x + 2y + z with two limits in very different units."""
    s = solve(lambda x: -(x[0] + 2 * x[1] + x[2]), lambda x: [1e4 * (x[0] + 3 * x[1] - 1.5), 1e-4 * (x[1] + x[2] - 0.9)], n=3)
    np.testing.assert_allclose(s.points[s.best], [1.0, 1 / 6, 0.9 - 1 / 6], atol=0.01)


def test_the_units_of_the_cost_do_not_matter():
    found = [solve(lambda x: unit * ((x - 0.6) ** 2).sum(), lambda x: [unit * (x[0] - 0.4)]) for unit in (1e-6, 1.0, 1e6)]
    np.testing.assert_allclose(found[0].points, found[1].points, atol=1e-6)
    np.testing.assert_allclose(found[2].points, found[1].points, atol=1e-6)


def test_the_deeper_of_two_valleys():
    """The start lies in the other one."""
    s = solve(lambda x: min(((x - 0.25) ** 2).sum(), ((x - 0.85) ** 2).sum() - 0.1))
    np.testing.assert_allclose(s.points[s.best], 0.85, atol=0.01)


def test_points_that_cannot_be_evaluated():
    """The optimum lies right beside the wall behind which nothing works."""
    s = solve(lambda x: ((x - 0.9) ** 2).sum() if x.sum() < 1.2 else np.nan)
    assert s.points[s.best].sum() < 1.2 and s.costs[s.best] < 2 * 0.3**2 + 0.01
    nothing = solve(lambda x: np.nan, generations=3)
    assert nothing.generation == 3 and len(np.unique(nothing.points, axis=0)) == 1 + 3 * 15, "it goes on looking elsewhere"


def test_whole_numbers():
    s = solve(lambda x: (x[0] - 0.5 * x[1]) ** 2 + (x[1] - 0.7) ** 2, whole=4)
    assert s.points[s.best][1] == 0.75 and s.points[s.best][0] == pytest.approx(0.375, abs=0.01)


def test_limits_that_nothing_can_keep():
    """The least violation counts then, each in units of what its values usually differ."""
    s = solve(lambda x: x[0], lambda x: [1.2 - x[0], 0.1 - x[1]])
    assert s.points[s.best][0] == pytest.approx(1.0, abs=0.02) and s.points[s.best][1] >= 0.1


def test_things_that_do_not_change():
    """A limit that has nothing to do with the variables, kept or not, and a cost that is the same everywhere."""
    for excess in (-1.0, 1.0):
        s = solve(lambda x: ((x - 0.6) ** 2).sum(), lambda x: [excess])
        np.testing.assert_allclose(s.points[s.best], 0.6, atol=0.02 if excess < 0 else 0.6)
        assert np.isfinite(s.costs).all() and s.generation < 25 or excess > 0
    s = solve(lambda x: 3.0, lambda x: [x[0] - 0.2])
    assert s.excesses[s.best] <= 0.0 and s.costs[s.best] == 3.0


def test_the_model_finds_a_quadratic_optimum_in_one_step():
    rng = np.random.default_rng(0)
    x = rng.random((12, 2))
    cost, excess = (x[:, 0] - 0.8) ** 2 + 2 * (x[:, 1] - 0.9) ** 2 + x[:, 0] * x[:, 1], (x[:, 0] ** 2 + x[:, 1] - 0.8)[:, None]
    point, expected = optimum_of_model(x, cost, excess, best_of(cost, excess))
    # Along the limit y = 0.8 - x^2 the cost is (x - 0.8)^2 + 2 (0.1 + x^2)^2 + x (0.8 - x^2).
    line = np.linspace(0, 1, 100001)
    exact = line[np.argmin((line - 0.8) ** 2 + 2 * (0.1 + line**2) ** 2 + line * (0.8 - line**2))]
    np.testing.assert_allclose(point, [exact, 0.8 - exact**2], atol=2e-3)
    assert -1e-3 < expected[0] < 0.0
    assert optimum_of_model(x[:5], cost[:5], excess[:5], 0) is None, "a parabola in two variables has six coefficients"


def test_the_best_point():
    excess = np.array([[0.0, 0.0], [0.1, 0.0], [-1.0, -0.2], [np.nan, np.nan]])
    assert best_of(np.array([2.0, 1.0, 1.5, np.nan]), excess) == 2
    assert best_of(np.array([2.0, 1.0, 1.5, np.nan]), excess + 1.0) == 2
    assert best_of(np.array([np.nan, 1.0, 1.5, np.nan]), np.empty((4, 0))) == 1
