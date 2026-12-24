r"""Fitting a simulation to a record: what reproduces it best, and how sure that is.

The unknowns ``z`` are scaled so that each is standard normal before anybody looks at the record.

*Estimate.* :func:`fit` minimises the squared differences between record and simulation, each over the
usual difference in its channel, plus ``|z|^2``. A simulation has no closed form, but a batch of flights
costs little more than one: all the perturbed rockets fly together, the sensitivities ``J`` come from
central differences, and several Gauss-Newton steps with Levenberg's and Marquardt's damping are again
tried in one batch. The fit is robust (iteratively reweighted for Student's t distribution), because at the
end of a burn that took a little longer the acceleration is off by all of the thrust for a moment.

Differences that last for many values are few pieces of evidence, not many, and count accordingly.

*Uncertainty.* The estimate is what reproduces this flight best. The truth may be something else, because
part of what the fit has blamed on the unknowns is due to errors of the simulation and of the sensors that last for
seconds. :mod:`~ember_sim.sysid.errors` finds out how strong these are and what the record says about the
unknowns once they are allowed for: a normal distribution with another mean, usually nearer to
what was expected beforehand, and a covariance. The uncertainty that is reported is the expected square of the distance
between estimate and truth, the covariance plus the square of the distance to that mean.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import maximum_filter1d

from .errors import FREEDOM, Channel, ErrorModel, Process

#: (S, P) values of the unknowns -> (S, N) what the instruments would have shown, NaN where the simulation failed
Simulate = Callable[[np.ndarray], np.ndarray]

_STEP = 0.1                                 # in units of the usual spread, for the sensitivities
_DAMPING = (0.0, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)     # tried together
_LONGEST_STEP = 3.0                         # in units of the usual spread; beyond that the linearisation means nothing
_PROBE = 0.2                                # of a step, to find out how the simulation bends along it
_LEAST_EVIDENCE = 12                        # independent values that a channel counts for, at least
_REWEIGHTED = 8                             # iterations after which the weights stay, because they could change back and forth for ever


@dataclass
class Fit:
    z: np.ndarray               # (P,) what reproduces the record best
    simulated: np.ndarray       # (N,)
    jacobian: np.ndarray        # (N, P)
    weights: np.ndarray         # (N,) of the squared differences
    outliers: np.ndarray        # (N,) factor in these for values that are off by more than usual, 1 for the others
    precision: np.ndarray       # (P,) of the prior
    iterations: int
    converged: bool
    history: list[float] = field(default_factory=list)      # cost after every iteration
    # What follows is known after the last iteration.
    errors: ErrorModel | None = None
    mean: np.ndarray | None = None              # (P,) of the unknowns given the record, lasting errors allowed for
    spread: np.ndarray | None = None            # (P, P) covariance of the unknowns given the record

    @property
    def covariance(self) -> np.ndarray:
        """(P, P) expected product of the distances between estimates and truth."""
        return self.spread + np.outer(self.mean - self.z, self.mean - self.z)

    @property
    def deviation(self) -> np.ndarray:
        return np.sqrt(np.diag(self.covariance))

    def costs(self, z: np.ndarray, difference: np.ndarray) -> np.ndarray:
        """For (S, P) values of the unknowns and the (S, N) differences they lead to."""
        return 0.5 * difference**2 @ self.weights + 0.5 * z**2 @ self.precision


def fit(simulate: Simulate, channels: Sequence[Channel], processes: Mapping[str, Process], dt: float, precision: np.ndarray, *,
        low: np.ndarray, high: np.ndarray, guesses: int = 32, iterations: int = 60, seed: int = 0, progress: Callable[[Fit], bool] | None = None) -> Fit:
    """The unknowns that reproduce a record best, and how far the truth may be from them.

    Args:
        channels: the record.
        processes: what else sets the simulation off, by the names in the paths of the channels.
        dt: interval of the clock they share, s. It starts where errors of the simulation start, at liftoff.
        precision: (P,) of the prior of each unknown: 1 for the usual spread, 0 for no idea at all.
        low, high: (P,) limits of the unknowns.
        guesses: flights at random values of the unknowns, the best of which is the start. Some
            unknowns have no effect to first order where they are zero, as the tilt of a vertical
            rail on the apogee, so the usual values can be a place without any direction to go.
        progress: called after every iteration; a true result ends the fit.
    """
    record = np.concatenate([c.value for c in channels])

    def costs(z: np.ndarray, simulated: np.ndarray, weights: np.ndarray) -> np.ndarray:
        good, out = np.isfinite(simulated).all(axis=1), np.full(len(z), math.inf)
        out[good] = 0.5 * (record - simulated[good]) ** 2 @ weights + 0.5 * z[good] ** 2 @ precision
        return out

    spread = np.minimum(1.0 / np.sqrt(np.maximum(precision, 1e-12)), _LONGEST_STEP)
    trials = np.clip(np.vstack([np.zeros(len(precision)), spread * np.random.default_rng(seed).standard_normal((guesses, len(precision)))]), low, high)
    tried = simulate(trials)
    z, history = trials[int(np.argmin(costs(trials, tried, _weigh(channels, record - tried[0], _doubts(channels, tried[0]))[0])))], []
    for iteration in range(1, iterations + 1):
        simulated, jacobian = _linearise(simulate, z, low, high)
        difference = record - simulated
        if iteration <= _REWEIGHTED:
            weights, outliers = _settled_weights(channels, difference, _doubts(channels, simulated), jacobian, z, precision)
        information, slope = (jacobian.T * weights) @ jacobian + np.diag(precision), (jacobian.T * weights) @ difference - precision * z
        cost = float(costs(z[None], simulated[None], weights)[0])
        history.append(cost)
        free = ~(((z <= low) & (slope < 0)) | ((z >= high) & (slope > 0)))      # the others would have to leave their limits
        damped = [_Damped(information[np.ix_(free, free)], damping) for damping in _DAMPING]
        steps = np.zeros((len(_DAMPING), len(z)))
        steps[:, free] = [d.step(slope[free]) for d in damped]
        settled = steps[0] @ information @ steps[0] < 0.05**2 * max(1, free.sum())       # far less than any uncertainty
        result = Fit(z, simulated, jacobian, weights, outliers, precision, iteration, bool(settled), history)
        if (progress is not None and progress(result)) or settled:
            break
        # A little way along each step the simulation already shows how it bends, and the rest of the way can allow for that.
        bend = simulate(np.clip(z + _PROBE * steps, low, high)) - simulated - _PROBE * steps @ jacobian.T
        turns = np.zeros_like(steps)
        turns[:, free] = [d.step(-(jacobian[:, free].T * weights) @ b / _PROBE**2) for d, b in zip(damped, np.nan_to_num(bend))]
        turns[np.abs(turns).max(axis=1) > np.abs(steps).max(axis=1)] = 0.0
        trials = np.clip(z + steps + turns, low, high)
        tried = costs(trials, simulate(trials), weights)
        best = int(np.argmin(tried))
        if not tried[best] < cost - 1e-4:
            result.converged = True     # as good as the simulation is smooth
            break
        z = trials[best]
    difference = record - result.simulated + result.jacobian @ result.z         # to the linearised simulation with the usual values
    result.errors = ErrorModel.usual(channels, processes, dt).learn(difference, result.jacobian)
    result.mean, result.spread = result.errors.judge(difference, result.jacobian, precision)
    return result


def _doubts(channels: Sequence[Channel], simulated: np.ndarray) -> list[np.ndarray]:
    """(n,) for each channel: errors to be expected at certain values. An acceleration that jumps is off by the whole
    jump if that comes a little early, and a fit that insists on such values gets nowhere."""
    out, first = [], 0
    for c in channels:
        slope = np.abs(np.gradient(simulated[first:first + len(c.value)]))
        out.append(np.hypot(c.doubt, c.timing * maximum_filter1d(slope, 3)))
        first += len(c.value)
    return out


def _settled_weights(channels: Sequence[Channel], difference: np.ndarray, doubts: list[np.ndarray], jacobian: np.ndarray, z: np.ndarray,
                     precision: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weights that agree with the differences that will be left after the next step, as far as the linearised simulation can tell.

    There can be two such sets: small weights, with which the unknowns stay where they are and the
    differences large, and large ones, with which both change. The aim is to reproduce the record,
    so the search starts from what is left when the unknowns are nearly free.
    """
    def left(weights: np.ndarray, precision: np.ndarray) -> np.ndarray:
        pull = jacobian.T * weights
        return difference - jacobian @ (np.linalg.pinv(pull @ jacobian + np.diag(precision)) @ (pull @ difference - precision * z))

    after = left(_weigh(channels, difference, doubts)[0], 0.01 * precision)
    for _ in range(50):
        weights, outliers = _weigh(channels, after, doubts)
        before, after = after, left(weights, precision)
        if np.abs(after - before) @ np.sqrt(weights) < 1e-3 * len(after):
            break
    return weights, outliers


def _weigh(channels: Sequence[Channel], difference: np.ndarray, doubts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Weights (N,) of the squared differences, and what of these is due to single values being off by more than usual.

    What is usual in a channel is found together with the outliers, as the scale of the t distribution
    under which the differences are most probable. It comes on top of the ``doubts``. A channel whose
    differences last for ``k`` values holds only one in ``k`` independent ones.
    """
    weights, outliers, first = np.empty_like(difference), np.empty_like(difference), 0
    for c, doubt in zip(channels, doubts):
        rows = slice(first, first + len(c.value))
        first, off = rows.stop, difference[rows]
        least = max(c.noise, 1e-9) ** 2
        scale = max(float(np.mean(off**2)), least)
        for _ in range(30):
            square = off**2 / (scale + doubt**2)
            factor = (FREEDOM + 1.0) / (FREEDOM + square)
            scale = max(scale * float(np.mean(factor * square)), least)
        outliers[rows] = np.minimum(factor, 1.0)
        weights[rows] = factor / (scale + doubt**2)
        weights[rows] /= _lasting(np.sqrt(weights[rows]) * off)
    return weights, outliers


def _lasting(values: np.ndarray) -> float:
    """How many values in a row amount to one independent one: the integral of the autocorrelation up to its first zero.

    A simulation that starts out far from the record is off by the same amount for most of the flight, which would
    leave two or three independent values, and the prior could hold it there. So a channel always counts as a dozen.
    """
    n, power = len(values), float(values @ values)
    if n <= _LEAST_EVIDENCE or power == 0.0:
        return 1.0
    correlation = np.correlate(values, values, "full")[n:] / power
    end = np.flatnonzero(correlation <= 0.0)
    return min(1.0 + 2.0 * float(correlation[:end[0] if len(end) else n].sum()), n / _LEAST_EVIDENCE)


class _Damped:
    """Steps to the minimum of a quadratic function, shorter the larger the damping is."""

    def __init__(self, information: np.ndarray, damping: float):
        self.factor = cho_factor(information + damping * np.diag(np.diag(information)) + 1e-9 * np.eye(len(information)))

    def step(self, slope: np.ndarray) -> np.ndarray:
        step = cho_solve(self.factor, slope)
        return step * min(1.0, _LONGEST_STEP / max(np.abs(step).max(initial=0.0), 1e-12))


def _linearise(simulate: Simulate, z: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What is simulated at ``z`` (N,), and its derivative (N, P)."""
    steps = _STEP * np.eye(len(z))
    up, down = np.minimum(z + steps, high), np.maximum(z - steps, low)
    centre, above, below = np.split(simulate(np.vstack([z, up, down])), [1, 1 + len(z)])
    # Where a neighbour fails, say does not lift off, the other side has to do.
    good = [np.isfinite(side).all(axis=1, keepdims=True) for side in (above, below)]
    ends = [np.where(ok, side, centre) for ok, side in zip(good, (above, below))]
    width = np.where(good[0], up - z, 0.0).sum(axis=1) + np.where(good[1], z - down, 0.0).sum(axis=1)
    return centre[0], ((ends[0] - ends[1]) / np.where(width > 0.0, width, 1.0)[:, None]).T
