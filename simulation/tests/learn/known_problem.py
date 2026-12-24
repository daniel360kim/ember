"""A stand-in for the rocket environment whose best policy and values are known.

One axis of a finless rocket near the vertical is a linear system: tilt, tilt rate and nozzle angle. The
nozzle follows the command with a lag. With a quadratic cost and a discount, a Riccati equation gives
the best feedback, and a Lyapunov equation the value of any linear feedback, which is something to
hold a learning algorithm against. It is also a thousand times faster than the real environment.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
import torch
from torch import Tensor

from ember_sim.learn.algorithms import make_algorithm
from ember_sim.learn.env import StepResult
from ember_sim.learn.policy import ActorNet
from ember_sim.spec import PolicyNetSpec

AUTHORITY = 9.0                         # rad/s^2 for an action of 1
LAG = 0.05                              # s
DT = 0.02                               # s
SCALES = np.array([0.1, 0.5, 1.0])      # an observation is the state divided by these
START = np.array([0.05, 0.15, 0.0])     # standard deviation of the state an episode begins with
FAILURE = 5.0                           # cost


class LinearRocket:
    """The interface of ``RocketVecEnv`` as far as algorithms use it.

    Args:
        length: steps after which an episode is cut. The first episodes are cut at random times before.
        limit: tilt (rad) at which an episode ends as a failure, or None. The known solution assumes none.
        shaken: standard deviation of the random kick to the tilt rate in every step, rad/s.
        instability: tilt acceleration per tilt, 1/s^2. Above zero, and without a ``limit``, a policy that does not
            stabilise the rocket has no finite value.
    """

    obs_dim, act_dim, dt = 3, 1, DT
    device = torch.device("cpu")

    def __init__(self, num_envs: int, *, length: int = 60, limit: float | None = None, shaken: float = 0.02, instability: float = 0.0, dtype=torch.float32):
        self.num_envs, self.max_episode_steps, self.limit, self.shaken, self.dtype = num_envs, length, limit, shaken, dtype
        a = np.array([[0.0, 1.0, 0.0], [instability, 0.0, AUTHORITY], [0.0, 0.0, -1.0 / LAG]])
        exact = scipy.linalg.expm(DT * np.block([[a, np.array([[0.0], [0.0], [1.0 / LAG]])], [np.zeros((1, 4))]]))
        self.a, self.b = exact[:3, :3], exact[:3, 3:]
        self.q, self.r = DT * np.diag([10.0, 0.2, 0.0]), DT * 0.1       # cost of a step: x' q x + r action^2
        self._a, self._b, self._q, self._scales, self._start = (torch.tensor(v, dtype=dtype) for v in (self.a, self.b, np.diag(self.q), SCALES, START))
        self._generator = torch.Generator().manual_seed(0)

    def reset(self, generator: torch.Generator | None = None) -> Tensor:
        self._generator = generator or self._generator
        self.x = self._fresh()
        self.age = torch.randint(self.max_episode_steps, (self.num_envs,), generator=self._generator)
        return self.x / self._scales

    def step(self, action: Tensor) -> StepResult:
        cost = self.x.square() @ self._q + self.r * action[:, 0].square()
        kick = torch.randn(self.num_envs, 1, generator=self._generator, dtype=self.dtype) * torch.tensor([0.0, self.shaken, 0.0], dtype=self.dtype)
        x = self.x @ self._a.T + action @ self._b.T + kick
        self.age = self.age + 1
        terminated = x[:, 0].abs() > (torch.inf if self.limit is None else self.limit)
        truncated = (self.age >= self.max_episode_steps) & ~terminated
        over = terminated | truncated
        cost = cost + FAILURE * terminated
        self.x, self.age = torch.where(over[:, None], self._fresh(), x), self.age * ~over
        return StepResult(obs=self.x / self._scales, reward=self.dt - cost, cost=cost, terminated=terminated, truncated=truncated,
                          final_obs=x / self._scales, success=truncated, terms={})

    def detach(self) -> Tensor:
        self.x = self.x.detach()
        return self.x / self._scales

    def _fresh(self) -> Tensor:
        return self._start * torch.randn(self.num_envs, 3, generator=self._generator, dtype=self.dtype)

    # -- what is known about it ----------------------------------------------------------

    def best_gain(self, gamma: float) -> np.ndarray:
        """(3,) of the best policy, ``action = -gain @ obs``."""
        g = np.sqrt(gamma)
        p = scipy.linalg.solve_discrete_are(g * self.a, g * self.b, self.q, np.array([[self.r]]))
        return np.linalg.solve(self.r + gamma * self.b.T @ p @ self.b, gamma * self.b.T @ p @ self.a)[0] * SCALES

    def value(self, gain: np.ndarray, gamma: float, noise: float = 0.0) -> tuple[np.ndarray, float]:
        """(3, 3) and scalar: ``obs @ P @ obs + c`` is the discounted cost to come under ``action = -gain @ obs``.

        Args:
            noise: standard deviation of something random added to every action.
        """
        k = (gain / SCALES)[None]
        closed = np.sqrt(gamma) * (self.a - self.b @ k)
        assert np.abs(np.linalg.eigvals(closed)).max() < 1.0, "this feedback has no finite value"
        p = scipy.linalg.solve_discrete_lyapunov(closed.T, self.q + self.r * k.T @ k)
        shaking = gamma * (self.shaken**2 * p[1, 1] + noise**2 * float(self.b[:, 0] @ p @ self.b[:, 0])) + self.r * noise**2
        return p * np.outer(SCALES, SCALES), shaking / (1.0 - gamma)

    def mean_cost(self, gain: np.ndarray, gamma: float) -> float:
        """Discounted cost to come at the start of an episode, averaged over the starts."""
        p, c = self.value(gain, gamma)
        return float(np.sum(np.diag(p) * (START / SCALES) ** 2)) + c


LINEAR = PolicyNetSpec(type="linear")


def learner(spec, env: LinearRocket, policy: PolicyNetSpec = LINEAR, *, iterations: int = 100, seed: int = 0):
    """An algorithm with a fresh actor on the linear rocket."""
    torch.manual_seed(seed)
    actor = ActorNet(policy, env.obs_dim, env.act_dim).to(env.dtype)
    return make_algorithm(spec, env, actor, iterations=iterations, generator=torch.Generator().manual_seed(seed + 1))


def gain_of(actor: ActorNet) -> np.ndarray:
    """(3,) such that the actor does about ``-gain @ obs`` near the origin."""
    at = torch.zeros(1, actor.obs_dim, dtype=actor.head.weight.dtype)
    return -torch.autograd.functional.jacobian(lambda obs: actor(obs, actor.initial_memory(1, dtype=at.dtype))[0], at)[0, 0, 0].numpy()


def set_gain(actor: ActorNet, gain: np.ndarray) -> None:
    """Make a linear actor do ``tanh(-gain @ obs)``."""
    with torch.no_grad():
        actor.head.weight.copy_(-torch.as_tensor(gain[None]))
        actor.head.bias.zero_()


def slope_along(objective, weights: list[Tensor], direction: list[Tensor], step: float = 1e-6) -> float:
    """Derivative of ``objective()`` when all weights move along ``direction``, by central differences."""
    ends = []
    for sign in (1.0, -2.0, 1.0):       # there, to the other side, and back
        with torch.no_grad():
            for w, d in zip(weights, direction):
                w.add_(sign * step * d)
        ends.append(float(objective()) if len(ends) < 2 else 0.0)
    return (ends[0] - ends[1]) / (2.0 * step)
