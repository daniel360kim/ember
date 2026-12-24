r"""Finding the best point of a box under limits when every look at a point costs a flight.

::

    search = Search(start, population=16)
    while not search.settled:
        x = search.ask()                        # (16, n) points between 0 and 1
        search.tell(x, cost, excess)            # (16,) and (16, m): lower is better, above zero is forbidden
    search.best                                 # index among all points told so far

Two ways of searching share the work.

*A population* (CMA-ES, :class:`~ember_sim.learn.algorithms.es.CmaEs`) finds the right region. It only looks at which
points are better than which, so it does not mind kinks, and points that cannot be evaluated at all just come last.

*A model* finishes the job. Near the optimum cost and limits are smooth, and a parabola through the points seen
there tells where the optimum is far more exactly than any draw at random can. The first point of every generation is the
optimum of that model. If the model is wrong, one point is wasted. The optimum usually lies on a limit, where the least error
of the model would make a point forbidden, so the model keeps away from the limits by as much as it was wrong the last time.

*Limits.* The population needs a single number to rank points by. It is the augmented Lagrangian: for every limit ``g <= 0``

    cost  +  price g + stiffness g^2 / 2        as long as  price + stiffness g > 0,

and a constant below that. With the right price this has its minimum exactly at the constrained optimum. The price starts
at zero and rises while the population exceeds the limit.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import minimize

from ..learn.algorithms.es import CmaEs

_WIDTH = 0.2                    # standard deviation of the first population, as a fraction of the box
_OUTSIDE = 10.0                 # cost of being a whole box width outside, squared, in units of the usual cost difference
_SETTLED = (5, 0.01, 1e-3)      # generations without news; how close the model's optimum is then; what counts as news, in units of the usual cost difference


class Search:
    """Minimises ``cost`` over the unit box subject to ``excess <= 0``.

    Attributes:
        points: (N, n) all points told so far, ``costs`` (N,) and ``excesses`` (N, m); not finite where a point could not be evaluated.
        generation: how many times :meth:`tell` was called.
    """

    def __init__(self, start: np.ndarray, population: int, *, seed: int = 0):
        self.start = np.clip(np.asarray(start, float), 0.0, 1.0)
        self.evolution = CmaEs(torch.as_tensor(self.start), _WIDTH, population, generator=torch.Generator().manual_seed(seed))
        self.points, self.costs, self.excesses = np.empty((0, len(self.start))), np.empty(0), None
        self.generation = 0
        self._drawn: torch.Tensor | None = None
        self._proposed: np.ndarray | None = None    # by the model
        self._expected: np.ndarray | None = None    # (m,) excess there
        self._margin: np.ndarray | float = 0.0      # (m,) by which the model was wrong
        self._bests: list[int] = []                 # after every generation

    def ask(self) -> np.ndarray:
        """(population, n) points to look at next. The first one is where the search starts, later where the model has its optimum."""
        self._drawn, self._proposed, self._expected = self.evolution.ask(), None, None
        if self.generation == 0:
            self._drawn[0] = torch.as_tensor(self.start)
        elif (found := optimum_of_model(self.points, self.costs, self.excesses, self.best, self._margin)) is not None:
            self._proposed, self._expected = found
            self._drawn[0] = torch.as_tensor(self._proposed)
        return self._drawn.clamp(0.0, 1.0).numpy()

    def tell(self, points: np.ndarray, cost: np.ndarray, excess: np.ndarray) -> None:
        """What was found at the points of the last :meth:`ask`, or right beside them. NaN means that there is nothing to be found."""
        cost, excess = np.asarray(cost, float), np.asarray(excess, float).reshape(len(points), -1)
        good = np.isfinite(cost) & np.isfinite(excess).all(axis=1)
        if self.excesses is None:
            self.excesses = np.empty((0, excess.shape[1]))
            self._price, self._stiffness, self._before = np.zeros(excess.shape[1]), None, np.full(excess.shape[1], np.inf)
        self.points, self.costs, self.excesses = np.vstack([self.points, points]), np.append(self.costs, np.where(good, cost, np.nan)), np.vstack([self.excesses, excess])
        self.generation += 1
        self._bests.append(self.best)
        if self._expected is not None and good[0]:
            self._margin = np.abs(excess[0] - self._expected)
        if good.any():
            self._evolve(cost, excess, good)

    def _evolve(self, cost: np.ndarray, excess: np.ndarray, good: np.ndarray) -> None:
        usual = max(self._usual_difference, 1e-300)
        if self._stiffness is None:         # a limit exceeded by as much as the population varies weighs as much as the cost varies
            self._stiffness = np.ptp(cost[good]) / np.maximum(np.ptp(excess[good], axis=0), 1e-300) ** 2
        price, stiffness = self._price, self._stiffness
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            penalty = np.where(price + stiffness * excess >= 0.0, price * excess + 0.5 * stiffness * excess**2, -0.5 * price**2 / stiffness).sum(axis=1)
        outside = ((self._drawn - self._drawn.clamp(0.0, 1.0)) ** 2).sum(dim=1).numpy()
        total = np.where(good, cost + penalty + _OUTSIDE * usual * outside, np.inf)
        self.evolution.tell(self._drawn, torch.as_tensor(total))
        # Prices follow how far the better half, where the population moves to, is above or below each limit. The stiffness grows
        # while that comes to nothing compared with the differences in cost, or does not get smaller.
        weights = self.evolution.weights.numpy()
        better = np.argsort(total)[:len(weights)]
        weights, better = weights[good[better]], better[good[better]]
        here = weights @ excess[better] / weights.sum()
        self._price = np.maximum(0.0, price + stiffness * here)
        weak = stiffness * here**2 < 3.0 * np.ptp(cost[better]) / len(self.start)
        self._stiffness = stiffness * np.where(weak | (np.abs(here) > 0.5 * np.abs(self._before)), 1.2, 0.8)
        self._before = here

    @property
    def _usual_difference(self) -> float:
        """Standard deviation of the cost in the first population that had any."""
        size = self.evolution.population
        for first in range(0, len(self.costs), size):
            costs = self.costs[first:first + size]
            if np.isfinite(costs).sum() > 1:
                return float(np.nanstd(costs))
        return 0.0

    @property
    def best(self) -> int:
        """Index of the cheapest point within all limits. As long as there is none, of the one that exceeds them least."""
        return best_of(self.costs, self.excesses)

    @property
    def settled(self) -> bool:
        """Whether going on is pointless: the best point has not become better for some generations, and the model has its optimum there, too."""
        generations, close, news = _SETTLED
        if len(self._bests) <= generations or self._proposed is None:
            return False
        then, now = self._bests[-1 - generations], self._bests[-1]
        if not self._allowed(then) or np.abs(self._proposed - self.points[now]).max() > close:
            return False
        return self.costs[then] - self.costs[now] <= news * self._usual_difference

    def _allowed(self, k: int) -> bool:
        return bool(np.isfinite(self.costs[k]) and (self.excesses[k] <= 0.0).all())


def best_of(costs: np.ndarray, excesses: np.ndarray) -> int:
    """Index of the lowest of the ``costs`` (N,) with no ``excesses`` (N, m) above zero. If there is none, of the smallest excess, each
    limit in units of how much its values vary. Points that are not finite come last."""
    good = np.isfinite(costs)
    if not good.any():
        return 0
    allowed = good & (excesses <= 0.0).all(axis=1)
    if allowed.any():
        return int(np.argmin(np.where(allowed, costs, np.inf)))
    usual = np.maximum(np.std(excesses[good], axis=0), 1e-300)
    return int(np.argmin(np.where(good, (np.maximum(excesses, 0.0) / usual).sum(axis=1), np.inf)))


# --- the model ------------------------------------------------------------------------------------


def optimum_of_model(points: np.ndarray, costs: np.ndarray, excesses: np.ndarray, best: int, margin: np.ndarray | float = 0.0) -> tuple[np.ndarray, np.ndarray] | None:
    """Where the cost is lowest with every excess ``margin`` below zero, by parabolas through the points around the ``best`` one.

    Returns the point (n,) in the unit box and the excesses (m,) expected there, or None as long as there are not enough
    points for a parabola. The model is trusted as far as its points reach.
    """
    good = np.isfinite(costs)
    n, terms = points.shape[1], _terms(points.shape[1])
    if good.sum() < terms:
        return None
    centre, points = points[best], points[good]
    distance = np.linalg.norm(points - centre, axis=1)
    near = np.argsort(distance)[:3 * terms]
    reach = distance[near].max()
    if reach < 1e-9:
        return None
    values = np.column_stack([costs[good], excesses[good]])[near]
    units = np.maximum(np.std(values, axis=0), 1e-300)
    weights = np.sqrt(np.maximum(1.0 - (distance[near] / reach) ** 2, 0.02))[:, None]       # the nearer, the more it counts
    model = np.linalg.lstsq(_parabola((points[near] - centre) / reach) * weights, values / units * weights, rcond=1e-10)[0]

    value = lambda u: (_parabola(u[None]) @ model)[0]  # noqa: E731
    slope = lambda u: _parabola_slope(u) @ model  # noqa: E731
    low, high = np.maximum(-centre / reach, -1.0), np.minimum((1.0 - centre) / reach, 1.0)
    limits = [{"type": "ineq", "fun": lambda u: -value(u)[1:] - margin / units[1:], "jac": lambda u: -slope(u)[:, 1:].T}] if excesses.shape[1] else []
    found = minimize(lambda u: value(u)[0], np.zeros(n), jac=lambda u: slope(u)[:, 0], bounds=list(zip(low, high)), constraints=limits, method="SLSQP", options={"maxiter": 60})
    return (np.clip(centre + reach * found.x, 0.0, 1.0), value(found.x)[1:] * units[1:]) if np.isfinite(found.x).all() else None


def _terms(n: int) -> int:
    return (n + 1) * (n + 2) // 2


def _parabola(u: np.ndarray) -> np.ndarray:
    """(N, terms) the terms 1, u_i and u_i u_j of points (N, n)."""
    i, j = np.triu_indices(u.shape[1])
    return np.hstack([np.ones((len(u), 1)), u, u[:, i] * u[:, j]])


def _parabola_slope(u: np.ndarray) -> np.ndarray:
    """(n, terms) derivatives of these terms at one point (n,)."""
    n = len(u)
    i, j = np.triu_indices(n)
    pairs = np.zeros((n, len(i)))
    np.add.at(pairs, (i, np.arange(len(i))), u[j])
    np.add.at(pairs, (j, np.arange(len(j))), u[i])
    return np.hstack([np.zeros((n, 1)), np.eye(n), pairs])
