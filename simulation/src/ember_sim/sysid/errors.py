r"""What sets a simulation off from a record besides the unknowns, and how much that is.

After the best fit a simulation is still off by metres, smoothly and for seconds: the real drag curve and
the real thrust curve have other shapes, and the pressure at the vents of a barometer sways with the air
that flows past them. Whoever takes that for white noise counts hundreds of samples as independent
evidence and arrives at error bars that are ten times too small. So a difference is described as

  difference = J z + sum over processes of (path x process) + noise.

A *process* is random but lasting, an Ornstein-Uhlenbeck process with a strength and a correlation time. Its
*path* says how it gets to a channel. A force that nobody has modelled goes directly into an
accelerometer, its integral into the speed and its double integral into the height, as far as drag does
not take the difference in speed away again (:func:`motion`). The error of a sensor goes only into the
channel of that sensor. The *noise* is independent from value to value; its tails are those of Student's t
distribution, so that a few values far off do not pass for a large error at all times.

How strong all of this is follows from what no values of the unknowns ``z`` can explain. The probability
of the differences with all ``z`` integrated out has a closed form ("restricted maximum likelihood"),
and it is largest for the right strengths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.linalg import block_diag, cho_solve, solve_triangular
from scipy.optimize import minimize

FREEDOM = 4.0                               # degrees of freedom of the t distribution
_FLAT = 1e-4                                # precision of a prior that says next to nothing
_DOUBT = math.log(10.0)                     # strengths and times ten times larger or smaller than usual are no surprise


@dataclass(frozen=True)
class Process:
    strength: float                         # usual standard deviation, in whatever unit its paths expect
    time: float                             # s, usual correlation time


@dataclass(frozen=True)
class Channel:
    """One measured quantity on the common clock."""

    name: str
    value: np.ndarray                       # (n,)
    noise: float                            # standard deviation of the noise as far as the record itself shows it
    paths: Mapping[str, np.ndarray]         # process -> (n, G), from its value in every interval of the clock to these values
    doubt: np.ndarray | float = 0.0         # (n,) usual size of lasting errors of the sensor itself, by which a fit had better not be led
    timing: float = 0.0                     # intervals of the clock by which sudden changes may come early or late, for the same reason


def motion(dt: float, damping: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What becomes of an acceleration that acts during one interval of the clock: a change of the
    acceleration felt, of the speed and of the distance in all later ones, (G, G) each.

    ``damping`` (G,) is the rate at which drag undoes a small change of speed, 1/s.
    """
    n = len(damping)
    push, speed, distance = np.eye(n), np.zeros((n, n)), np.zeros((n, n))
    speed[0], distance[0] = 0.5 * dt * push[0], 0.125 * dt**2 * push[0]
    for k in range(1, n):
        speed[k] = math.exp(-dt * damping[k]) * speed[k - 1] + 0.5 * dt * (push[k - 1] + push[k])
        distance[k] = distance[k - 1] + 0.5 * dt * (speed[k - 1] + speed[k])
    return push - damping[:, None] * speed, speed, distance


@dataclass(frozen=True)
class _Group:
    """Channels that share a process, and all processes that act on them.

    Attributes:
        rows: places of the values of each channel among all values.
        paths: (n, m G) for each channel, from the courses of the m processes in a row.
        settings: logarithms of the strengths, of the correlation times (s), and of the noise of each channel.
        usual: the same as far as they are known beforehand.
    """

    processes: tuple[str, ...]
    rows: tuple[slice, ...]
    paths: tuple[np.ndarray, ...]
    settings: np.ndarray
    usual: np.ndarray

    @property
    def strengths(self) -> np.ndarray:
        return np.exp(self.settings[:len(self.processes)])

    @property
    def times(self) -> np.ndarray:
        return np.exp(self.settings[len(self.processes):2 * len(self.processes)])

    @property
    def noise(self) -> np.ndarray:
        return np.exp(self.settings[2 * len(self.processes):])

    @property
    def intervals(self) -> int:
        return self.paths[0].shape[1] // len(self.processes)

    def improbability(self) -> float:
        """Minus the logarithm of the probability of the settings before anybody has seen the record."""
        return 0.5 * float((((self.settings - self.usual) / _DOUBT) ** 2).sum())


@dataclass(frozen=True)
class _Sums:
    """All that the evidence needs to know about the values of one channel, whatever the settings are."""

    count: int
    paths: np.ndarray           # (m G, m G) sum over the values of path times path
    mixed: np.ndarray           # (m G, K) of path times what is looked at
    squares: np.ndarray         # (K, K) of that times itself


class ErrorModel:
    """Processes and noise in a number of channels, with their settings.

    The covariance of the N values is never formed. The inverse covariance of a process is tridiagonal,
    so the work is one Cholesky factor of the size of the clock (Woodbury's identity).
    """

    def __init__(self, dt: float, groups: Sequence[_Group], weights: np.ndarray):
        self.dt, self.groups = dt, tuple(groups)
        self.weights = weights                  # (N,) of the values, less than one where the noise is unusually large

    @classmethod
    def usual(cls, channels: Sequence[Channel], processes: Mapping[str, Process], dt: float) -> "ErrorModel":
        """What to assume before any fit."""
        first, groups, left = np.cumsum([0, *(len(c.value) for c in channels)]), [], list(range(len(channels)))
        while left:
            names, members = set(channels[left[0]].paths), []
            while new := [k for k in left if names & set(channels[k].paths)]:
                members += new
                left = [k for k in left if k not in new]
                names |= {name for k in new for name in channels[k].paths}
            acting, members = tuple(name for name in processes if name in names), sorted(members)
            absent = lambda c: np.zeros_like(next(iter(c.paths.values())))  # noqa: E731
            usual = np.log([*(processes[p].strength for p in acting), *(processes[p].time for p in acting),
                            *(max(channels[k].noise, 1e-4 * np.ptp(channels[k].value), 1e-9) for k in members)])
            groups.append(_Group(acting, tuple(slice(first[k], first[k + 1]) for k in members),
                                 tuple(np.hstack([channels[k].paths.get(p, absent(channels[k])) for p in acting]) for k in members), usual, usual))
        return cls(dt, groups, np.ones(first[-1]))

    @property
    def settings(self) -> dict[str, tuple[float, float]]:
        """Strength and correlation time (s) of every process."""
        return {name: (float(s), float(t)) for g in self.groups for name, s, t in zip(g.processes, g.strengths, g.times)}

    # -- using it --------------------------------------------------------------------------

    def explain(self, differences: np.ndarray, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        """The most probable course (G, S) of every process for each of the differences (N, S), or with ``rng`` a random one of those that are possible."""
        out = {}
        for g in self.groups:
            weigh = [(path * (self.weights[rows, None] / noise**2)).T for rows, path, noise in zip(g.rows, g.paths, g.noise)]
            factor = np.linalg.cholesky(self._inverse_covariance(g)[0] + sum(w @ path for w, path in zip(weigh, g.paths)))
            courses = cho_solve((factor, True), sum(w @ differences[rows] for w, rows in zip(weigh, g.rows)))
            if rng is not None:
                courses = courses + solve_triangular(factor.T, rng.standard_normal(courses.shape), lower=False)
            out.update(zip(g.processes, np.split(courses, len(g.processes))))
        return out

    def _inverse_covariance(self, g: _Group) -> tuple[np.ndarray, float]:
        """Of the processes of a group, and the logarithm of the determinant of the covariance."""
        parts = [_inverse_of_one(strength, time, self.dt, g.intervals) for strength, time in zip(g.strengths, g.times)]
        return block_diag(*(inverse for inverse, _ in parts)), sum(determinant for _, determinant in parts)

    # -- learning it -----------------------------------------------------------------------

    def learn(self, difference: np.ndarray, jacobian: np.ndarray) -> "ErrorModel":
        """The settings under which the ``difference`` (N,) of record and simulation is most probable, whatever the unknowns are."""
        both = np.column_stack([jacobian, difference])
        # The weights depend on the settings and the other way round. They come first, or the few values
        # at the end of a burn that takes a little longer would pass for a large error at all times.
        model = self._reweighted(both)
        for _ in range(2):
            sums = [model._sums(g, both) for g in model.groups]
            for k in range(len(model.groups)):
                others = [model._evidence(g, s) for i, (g, s) in enumerate(zip(model.groups, sums)) if i != k]
                groups = list(model.groups)
                groups[k] = model._learned(groups[k], sums[k], others)
                model = ErrorModel(self.dt, groups, model.weights)
            model = model._reweighted(both)
        return model

    def judge(self, difference: np.ndarray, jacobian: np.ndarray, precision: np.ndarray, *, draws: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """What the differences (N,) say about unknowns whose prior is normal around zero with this ``precision`` (P,).

        Returns the mean (P,) and the covariance (P, P) of the unknowns given the record.

        A single flight, ten or twenty times as long as an error lasts, shows the settings only roughly, so
        the result is averaged over all that are probable. They are drawn from the normal distribution
        that fits their probability at its maximum, and each draw counts as much as it is more probable
        than that distribution says (importance sampling).
        """
        both, prior, rng = np.column_stack([jacobian, difference]), np.diag(precision), np.random.default_rng(seed)
        sums = [self._sums(g, both) for g in self.groups]
        drawn, off = [], np.zeros(draws)        # settings of each group; how improbable they are among those drawn
        for k, (g, s) in enumerate(zip(self.groups, sums)):
            others = [self._evidence(o, t) for i, (o, t) in enumerate(zip(self.groups, sums)) if i != k]
            values, axes = np.linalg.eigh(_curvature(lambda x: self._surprise(replace(g, settings=x), s, others), g.settings))
            white = rng.standard_normal((draws, len(values)))
            drawn.append(g.settings + white / np.sqrt(np.maximum(values, 1.0 / _DOUBT**2)) @ axes.T)
            off += 0.5 * (white**2).sum(axis=1)
        chance, means, covariances = np.zeros(draws), np.zeros((draws, len(precision))), np.zeros((draws, len(precision), len(precision)))
        for k in range(draws):
            groups = [replace(g, settings=x[k]) for g, x in zip(self.groups, drawn)]
            parts = [self._evidence(g, s) for g, s in zip(groups, sums)]
            chance[k] = off[k] - self._surprise_of(parts) - sum(g.improbability() for g in groups)
            gram = sum(part for part, _ in parts)
            covariances[k] = np.linalg.pinv(gram[:-1, :-1] + prior)
            means[k] = covariances[k] @ gram[:-1, -1]
        share = np.exp(chance - chance.max())
        share /= share.sum()
        mean = share @ means
        return mean, np.tensordot(share, covariances, axes=1) + ((means - mean).T * share) @ (means - mean)

    def information(self, jacobian: np.ndarray) -> np.ndarray:
        """``J^T C^-1 J`` (P, P): what the record says about the unknowns, in units of what is known beforehand."""
        return sum(self._evidence(g, self._sums(g, jacobian))[0] for g in self.groups)

    def _sums(self, g: _Group, values: np.ndarray) -> list[_Sums]:
        out = []
        for rows, path in zip(g.rows, g.paths):
            weighted, mine = path.T * self.weights[rows], values[rows]
            out.append(_Sums(len(mine), weighted @ path, weighted @ mine, (mine * self.weights[rows, None]).T @ mine))
        return out

    def _evidence(self, g: _Group, sums: list[_Sums]) -> tuple[np.ndarray, float]:
        """``V^T C^-1 V`` over the channels of a group, where ``C`` is the covariance of errors and noise, and the logarithm of its determinant up to a constant."""
        shares = 1.0 / g.noise**2
        inverse, determinant = self._inverse_covariance(g)
        factor = np.linalg.cholesky(inverse + sum(share * s.paths for share, s in zip(shares, sums)))
        taken = solve_triangular(factor, sum(share * s.mixed for share, s in zip(shares, sums)), lower=True, check_finite=False)
        determinant += 2.0 * float(np.log(np.diag(factor)).sum() + sum(s.count * math.log(noise) for s, noise in zip(sums, g.noise)))
        return sum(share * s.squares for share, s in zip(shares, sums)) - taken.T @ taken, determinant

    def _surprise(self, g: _Group, sums: list[_Sums], others: Sequence[tuple[np.ndarray, float]]) -> float:
        """Minus the logarithm of the probability of the record and of the settings of one group. ``others`` is the evidence of the other groups."""
        try:
            return self._surprise_of([self._evidence(g, sums), *others]) + g.improbability()
        except np.linalg.LinAlgError:
            return 1e12

    @staticmethod
    def _surprise_of(parts: Sequence[tuple[np.ndarray, float]]) -> float:
        """Minus the logarithm of the probability of the record, up to a constant, whatever the unknowns are."""
        gram, determinant = (sum(v) for v in zip(*parts))
        factor = np.linalg.cholesky(_hardly_restricted(gram[:-1, :-1]))
        explained = solve_triangular(factor, gram[:-1, -1], lower=True, check_finite=False)
        return 0.5 * float(gram[-1, -1] - explained @ explained + determinant) + float(np.log(np.diag(factor)).sum())

    def _learned(self, g: _Group, sums: list[_Sums], others: Sequence[tuple[np.ndarray, float]]) -> _Group:
        m = len(g.processes)
        floor, ceiling = g.usual - 3.0 * _DOUBT, g.usual + 3.0 * _DOUBT
        floor[m:2 * m], ceiling[m:2 * m] = math.log(2.0 * self.dt), math.log(max(g.intervals, 4) * self.dt)
        floor[2 * m:] = g.usual[2 * m:] - _DOUBT        # the record itself shows how much noise there is at least
        starts = [g.settings]
        if g.settings is g.usual:       # the first time: there may also be hardly any lasting error
            starts.append(g.usual - _DOUBT * (np.arange(len(g.usual)) < m))
        results = [minimize(lambda x: self._surprise(replace(g, settings=x), sums, others), np.clip(start, floor, ceiling), method="L-BFGS-B",
                            bounds=list(zip(floor, ceiling)), options=dict(maxiter=25, ftol=1e-5, eps=1e-3)) for start in starts]
        return replace(g, settings=min(results, key=lambda r: r.fun).x)

    def _reweighted(self, both: np.ndarray) -> "ErrorModel":
        """Less weight for values whose noise would have to be much larger than usual."""
        gram = sum(self._evidence(g, self._sums(g, both))[0] for g in self.groups)
        left = both[:, -1] - both[:, :-1] @ np.linalg.solve(_hardly_restricted(gram[:-1, :-1]), gram[:-1, -1])
        courses, weights = self.explain(left[:, None]), self.weights.copy()
        for g in self.groups:
            together = np.concatenate([courses[p][:, 0] for p in g.processes])
            for rows, path, usual in zip(g.rows, g.paths, g.noise):
                weights[rows] = (FREEDOM + 1.0) / (FREEDOM + ((left[rows] - path @ together) / usual) ** 2)
        return ErrorModel(self.dt, self.groups, weights)


def _hardly_restricted(information: np.ndarray) -> np.ndarray:
    """Information about the unknowns together with a prior that says next to nothing. It covers the rounding errors, too."""
    return information + (_FLAT + 1e-12 * float(np.trace(information))) * np.eye(len(information))


def _inverse_of_one(strength: float, time: float, dt: float, n: int) -> tuple[np.ndarray, float]:
    """Inverse covariance of an Ornstein-Uhlenbeck process at ``n`` instants, and the logarithm of the determinant of the covariance."""
    rho = math.exp(-dt / time)
    fresh = strength**2 * (1.0 - rho**2)            # variance of what is new in every interval
    diagonal = np.full(n, 1.0 + rho**2)
    diagonal[[0, -1]] = 1.0
    inverse = np.diag(diagonal) - rho * (np.eye(n, k=1) + np.eye(n, k=-1))
    return inverse / fresh, 2.0 * math.log(strength) + (n - 1) * math.log(fresh)


def _curvature(f: Callable[[np.ndarray], float], x: np.ndarray, step: float = 0.1) -> np.ndarray:
    """Second derivatives by central differences."""
    n, e = len(x), step * np.eye(len(x))
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            out[i, j] = out[j, i] = (f(x + e[i] + e[j]) - f(x + e[i] - e[j]) - f(x - e[i] + e[j]) + f(x - e[i] - e[j])) / (4.0 * step**2)
    return out
