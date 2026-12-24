"""Searching the gains of a controller against dispersed flights.

::

    result = tune(TuneSpec.from_yaml(path), base_dir=path.parent)
    result.controller           # the specification of the best controller

*What is minimised.* Candidates fly boosts from pad or rod in the training environment (``learn.env``), every flight
with a dispersed rocket, air and starting tilt of its own. What it costs is what it would cost a policy in
training: mostly the squared tilt, a little nozzle work, and a lot if the rocket is lost. The objective blends
the average over all flights with the average over the worst tenth, by ``robustness``.

*How.* ``cma`` evolves a population (:class:`~ember_sim.learn.algorithms.es.CmaEs`), all of it flown in one batch.
``gradient`` follows the gradient of the objective through sensors, controller, servo and physics. In both,
every iteration draws new flights, so that gains cannot adapt to the luck of a few, but all candidates
of an iteration fly the same ones. The path of the search then meets the starting point in a run-off over
more fresh flights, and the winner is the result.

*What it is worth.* The starting point and the result are finally compared in the flight simulator over flights that
the search has not seen (``control.evaluate``). The stability margins of both loops are reported, too, but the
search does not use them; see :func:`stability`.

The job "tune" leaves in its run directory a row of metrics for each iteration, and

    artifacts/controller.yaml   the best controller, as it goes into a mission
    artifacts/comparison.json   as from the job "evaluate", with the contenders "before" and "after"
    rollouts/0.npz, 1.npz       their first flights

and as its summary the ``controller``, its ``gains`` {name: {before, after, low, high}}, and by "before" and "after" the
``objective`` in the run-off, the table of ``contenders`` and ``held_within_deg`` as from the job "evaluate", and the ``margins``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from ..runs import Run
from ..spec.control import ControllerSpec, EstimatorSpec, FirmwareSpec
from ..spec.jobs import Contender, EvaluationSpec, TuneSpec
from ..spec.training import AscentTask, BpttSpec, TrainingSpec
from .analysis import loop_analysis
from .base import Controller
from .evaluate import Comparison, record
from .factory import build_controller
from .linearize import rows

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

#: What is tuned if ``bounds`` does not say, by type of controller. Of the acceptable values of LQR and MPC only the
#: ratios matter, so one of them stays as it is.
MAIN_GAINS: dict[str, tuple[str, ...]] = {
    "pid": ("kp", "ki", "kd"),
    "firmware": ("kp", "ki", "kd"),
    "lqr": ("rate_max_deg_s", "integral_max_deg_s", "gimbal_max_deg"),
    "indi": ("attitude_bandwidth", "rate_bandwidth", "filter_hz"),
    "mpc": ("rate_max_deg_s", "gimbal_max_deg"),
}

_REACH = 8.0            # factor by which a gain may rise or fall if ``bounds`` does not say
_CANDIDATES = 16        # flown at the same time
_FIRST_STEP = 0.15      # standard deviation of the first generation, fraction of the range of each gain
_WORST = 0.1            # share of the flights that count as the worst
_STEP = 0.04            # of the gradient method, fraction of the range
_LOUDEST = 10.0         # times the median: how much one flight may contribute to a gradient
_RUN_OFF = 4            # times ``flights``: over how many the finalists compete
_CHECKED = 200          # flights of the final comparison
_FRESH = 1_000_003      # added to the seed for it
_TILT = 3.0             # deg, largest starting tilt
_INSTANTS = 25          # of the burn at which stability is examined


# --- what is searched -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Range:
    """Values a gain may take, mapped to the unit interval: by ratio if they are all positive, else evenly."""

    low: float
    high: float

    def place(self, value: float) -> float:
        value = min(max(value, self.low), self.high)
        return math.log(value / self.low) / math.log(self.high / self.low) if self.low > 0 else (value - self.low) / (self.high - self.low)

    def value(self, place: Any) -> Any:
        """For a number or a tensor of them."""
        return self.low * (self.high / self.low) ** place if self.low > 0 else self.low + (self.high - self.low) * place


class Space:
    """The gains to be searched, as a unit cube.

    Attributes:
        start: where the search begins: the gains of ``controller``, or the nearest ones in range.
    """

    def __init__(self, controller: ControllerSpec, bounds: Mapping[str, tuple[float, float]]):
        if isinstance(controller, FirmwareSpec) and controller.policy:
            raise ValueError("the policy on board steers, not the gains of the firmware; leave out 'policy' to tune those, or train the policy further")
        self.controller = controller
        self.ranges = {name: self._checked(name, *limits) for name, limits in bounds.items()} or self._usual()
        self.names = list(self.ranges)
        self.start = np.array([r.place(getattr(controller, name)) for name, r in self.ranges.items()])

    @property
    def holds_controller(self) -> bool:
        """Whether the gains that the search begins with are allowed as its result."""
        return all(r.low <= getattr(self.controller, name) <= r.high for name, r in self.ranges.items())

    def _usual(self) -> dict[str, Range]:
        """The main gains, around where they are. One that is zero has been switched off and stays so."""
        names = MAIN_GAINS.get(self.controller.type)
        if names is None:
            raise ValueError(f"a controller of the type {self.controller.type!r} has no gains to tune; choose one of {', '.join(MAIN_GAINS)}"
                             + (", or train the policy further" if self.controller.type == "policy" else ""))
        ranges = {name: Range(value / _REACH, value * _REACH) for name in names if (value := getattr(self.controller, name)) > 0}
        if not ranges:
            raise ValueError(f"{', '.join(names)} are all zero, so there is nothing to start from; give at least one of them a value")
        return ranges

    def _checked(self, name: str, low: float, high: float) -> Range:
        value = getattr(self.controller, name, None)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            numbers = [k for k, v in self.controller if isinstance(v, (int, float)) and not isinstance(v, bool)]
            raise ValueError(f"bounds: {name!r} is not a number of a {self.controller.type!r} controller; it has {', '.join(numbers)}")
        if not low < high:
            raise ValueError(f"bounds: the range of {name!r} is empty, {low:g} to {high:g}")
        self._with({name: low}), self._with({name: high})     # says which values the controller does not accept
        return Range(low, high)

    def _with(self, values: Mapping[str, float]) -> ControllerSpec:
        whole = {name: round(v) if isinstance(getattr(self.controller, name), int) else float(f"{v:.4g}") for name, v in values.items()}
        return type(self.controller).model_validate({**self.controller.model_dump(), **whole})

    def values(self, place: Sequence[float]) -> dict[str, float]:
        """The gains at a point. Beyond the walls of the cube space is folded back, so a search needs no limits."""
        inside = 1.0 - np.abs(np.mod(place, 2.0) - 1.0)
        return {name: r.value(float(p)) for (name, r), p in zip(self.ranges.items(), inside)}

    def specification(self, place: Sequence[float]) -> ControllerSpec:
        """The controller at a point, its gains rounded to four digits."""
        return self._with(self.values(place))


# --- what is minimised --------------------------------------------------------------------------------------


@dataclass
class Flown:
    cost: Tensor        # (candidates, flights)
    held: Tensor        # (candidates, flights) bool


def objective(cost: Tensor, robustness: float) -> Tensor:
    """(...,) blend of the mean of costs (..., flights) and the mean of the worst tenth of them."""
    worst = cost.topk(max(1, round(_WORST * cost.shape[-1])), dim=-1).values.mean(dim=-1)
    return (1.0 - robustness) * cost.mean(dim=-1) + robustness * worst


class Trials:
    """Boosts of ``candidates`` controllers at a time, each through the same ``spec.flights`` dispersed flights."""

    def __init__(self, spec: TuneSpec, candidates: int, *, rounds: int, base_dir: str | Path | None = None):
        """``rounds`` says how often :meth:`fly` will be called, which decides whether native code is worth building."""
        from ..learn.env import RocketVecEnv
        from ..sim.vehicle import compile_vehicle, find_vehicle

        if spec.launch.mode == "free":
            raise ValueError("candidates are judged by whole boosts, which begin on the ground; choose the launch mode 'pad' or 'rail'")
        design, folder = find_vehicle(spec.vehicle, base_dir)
        vehicle = compile_vehicle(design, spec.environment, spec.launch, base_dir=folder)
        task = AscentTask(start="pad", initial_tilt_deg=_TILT, guidance=spec.guidance)
        training = TrainingSpec(vehicle=spec.vehicle, environment=spec.environment, task=task, randomization=spec.dispersions, estimator=spec.estimator,
                                num_envs=candidates * spec.flights, seed=spec.seed, device="cpu", algorithm=BpttSpec(horizon=None), iterations=rounds)
        self.env = RocketVecEnv(training, vehicle, base_dir=base_dir, autoreset=False)
        self.candidates, self.flights, self.base_dir = candidates, spec.flights, base_dir

    def build(self, controller: ControllerSpec) -> Controller:
        return build_controller(controller, self.env.vehicle, dt=self.env.dt, base_dir=self.base_dir).requires_grad_(False)

    def try_to_build(self, controller: ControllerSpec) -> Controller | None:
        """None if it cannot be built: gains that are fine one by one can be impossible together, or for this rocket."""
        try:
            return self.build(controller)
        except ValueError:
            return None

    @torch.no_grad()
    def fly(self, controllers: Sequence[Controller | None]) -> Flown:
        """Send every controller through the same new flights. One that is None could not be built and costs infinitely much."""
        team = {k: c for k, c in enumerate(controllers) if c is not None}
        memories = {k: c.initial_memory(self.flights, dtype=torch.float64) for k, c in team.items()}

        def steer(nav, ref):
            command = nav.omega.new_zeros(self.env.num_envs, 2)
            for k, controller in team.items():
                mine = slice(k * self.flights, (k + 1) * self.flights)
                turn, memories[k] = controller(rows(nav, mine), rows(ref, mine), memories[k])
                command[mine] = turn[:, :2]
            return command

        flown = self.steer(steer)
        flown.cost[[k for k in range(self.candidates) if k not in team]] = math.inf
        return flown

    def steer(self, command: Callable[..., Tensor]) -> Flown:
        """Fly the whole batch with ``command(nav, ref)``, plant inputs in double precision whatever the environment has."""
        from ..learn.algorithms.es import share_episodes

        env = self.env
        env.reset()
        share_episodes(env, self.candidates)
        cost, held = torch.zeros(env.num_envs, dtype=torch.float64), torch.zeros(env.num_envs, dtype=torch.bool)
        flying = ~held
        while flying.any():
            step = env.step(env.label(command(_double(env.state.nav), _double(env.state.ref)).to(env.dtype)))
            cost = cost + step.cost * flying
            held = held | (step.success & flying)
            flying = flying & ~(step.terminated | step.truncated)
        return Flown(cost.unflatten(0, (self.candidates, -1)), held.unflatten(0, (self.candidates, -1)))


def _double(value: Any) -> Any:
    return replace(value, **{f.name: getattr(value, f.name).double() for f in fields(value)})


# --- how it is searched ---------------------------------------------------------------------------------------


class Evolution:
    """Covariance matrix adaptation. Works for every controller, because it only looks at costs."""

    candidates = _CANDIDATES

    def __init__(self, spec: TuneSpec, space: Space, trials: Trials):
        from ..learn.algorithms.es import CmaEs

        self.spec, self.space, self.trials = spec, space, trials
        self.search = CmaEs(torch.as_tensor(space.start), _FIRST_STEP, self.candidates, generator=torch.Generator().manual_seed(spec.seed))

    @property
    def place(self) -> np.ndarray:
        return self.search.mean.numpy()

    def step(self, i: int) -> dict[str, float]:
        places = self.search.ask()
        flown = self.trials.fly([self.trials.try_to_build(self.space.specification(p)) for p in places.numpy()])
        costs = objective(flown.cost, self.spec.robustness)
        self.search.tell(places, costs)
        return {"objective": costs.min().item(), "held_rate": flown.held.double().mean().item(), "sigma": self.search.sigma}


class Descent:
    """Adam on the gradient of the objective with respect to the gains of a PID, through the whole flight."""

    candidates = 1

    def __init__(self, spec: TuneSpec, space: Space, trials: Trials):
        self.spec, self.space, self.trials, self.pid = spec, space, trials, trials.build(space.controller)
        if fixed := [name for name in space.names if name not in dict(self.pid.named_parameters())]:
            raise ValueError(f"the method 'gradient' moves only the gains kp, ki and kd of a 'pid', not {', '.join(fixed)}; use the method 'cma'")
        self._place = torch.as_tensor(space.start).clone().requires_grad_(True)
        self.optimizer = torch.optim.Adam([self._place], lr=_STEP)
        # Without this the gradient calls for ever more kd, blind to the hunting it starts in a linkage with free play.
        trials.env.loop.chain.exact_play = True

    @property
    def place(self) -> np.ndarray:
        return self._place.detach().numpy().copy()

    def step(self, i: int) -> dict[str, float]:
        # Every flight has a copy of the gains, so that its part of the gradient can be seen.
        copies = self._place.detach().expand(self.trials.flights, -1).clone().requires_grad_(True)
        gains = {name: r.value(copies[:, k : k + 1]) for k, (name, r) in enumerate(self.space.ranges.items())}
        memory = self.pid.initial_memory(self.trials.flights, dtype=torch.float64)

        def steer(nav, ref):
            nonlocal memory
            command, memory = torch.func.functional_call(self.pid, gains, (nav, ref, memory))
            return command

        flown = self.trials.steer(steer)
        loss = objective(flown.cost, self.spec.robustness).sum()
        loss.backward()
        self._place.grad = _tamed(copies.grad).sum(dim=0)
        self.optimizer.param_groups[0]["lr"] = _STEP * (1.0 - 0.9 * i / self.spec.iterations)
        self.optimizer.step()
        self._place.data.clamp_(0.0, 1.0)
        return {"objective": loss.item(), "held_rate": flown.held.double().mean().item(), "gradient_norm": self._place.grad.norm().item()}


def _tamed(gradients: Tensor) -> Tensor:
    """Gradients (flights, n) of which none is much larger than the others: a rocket that tumbles has one that is
    huge and says nothing."""
    gradients = torch.nan_to_num(gradients, nan=0.0, posinf=0.0, neginf=0.0)
    size = gradients.norm(dim=-1, keepdim=True)
    return gradients * (_LOUDEST * size.median() / size.clamp_min(1e-30)).clamp(max=1.0)


# --- the whole search ------------------------------------------------------------------------------------------


@dataclass
class Tuned:
    """What came out of a search. ``before`` is the starting point."""

    before: ControllerSpec
    controller: ControllerSpec
    ranges: dict[str, Range]
    objective: dict[str, float]             # "before" and "after", over the flights of the run-off; empty if there was none
    margins: dict[str, dict[str, float]]    # likewise, see :func:`stability`

    def gains(self) -> dict[str, dict[str, float]]:
        return {name: {"before": getattr(self.before, name), "after": getattr(self.controller, name), "low": r.low, "high": r.high} for name, r in self.ranges.items()}

    def at_the_edge(self) -> list[str]:
        """Gains that would perhaps have gone further."""
        return [name for name, r in self.ranges.items() if not 0.02 < r.place(getattr(self.controller, name)) < 0.98]


def tune(spec: TuneSpec, *, base_dir: str | Path | None = None, report: Callable[[int, dict[str, float]], None] | None = None,
         should_stop: Callable[[], bool] | None = None) -> Tuned:
    """Search the gains of ``spec.controller``.

    Args:
        base_dir: folder that relative file names in ``spec`` start from.
        report: called after every iteration with its number and its metrics.
        should_stop: when it returns true, the search ends after the present iteration, without a run-off.
    """
    if spec.method == "gradient" and spec.controller.type != "pid":
        raise ValueError(f"the method 'gradient' needs a controller of the type 'pid', not {spec.controller.type!r}; use the method 'cma'")
    space, stopped = Space(spec.controller, spec.bounds), should_stop or (lambda: False)
    method = {"cma": Evolution, "gradient": Descent}[spec.method]
    trials = Trials(spec, method.candidates, rounds=spec.iterations + _RUN_OFF, base_dir=base_dir)
    margins = {"before": stability(trials.env.vehicle, trials.build(spec.controller), spec.estimator)}
    search, path = method(spec, space, trials), [space.start]
    for i in range(spec.iterations):
        metrics = search.step(i)
        path.append(search.place)
        if report is not None:
            report(i, {**metrics, **space.values(search.place)})
        if stopped():
            break
    if stopped():
        best, costs = next((c for c in map(space.specification, reversed(path)) if trials.try_to_build(c) is not None), spec.controller), {}
    else:
        if trials.candidates < _CANDIDATES:
            trials = Trials(spec, _CANDIDATES, rounds=_RUN_OFF, base_dir=base_dir)
        best, costs = run_off(spec, space, trials, path)
    margins["after"] = stability(trials.env.vehicle, trials.build(best), spec.estimator)
    return Tuned(spec.controller, best, space.ranges, costs, margins)


def run_off(spec: TuneSpec, space: Space, trials: Trials, path: Sequence[np.ndarray]) -> tuple[ControllerSpec, dict[str, float]]:
    """The best among the starting point, the last points of a search and their average, and the objective of the
    starting point and of the best.

    New flights in every iteration keep a search from ever coming to rest. The average is steadier than any single point.
    """
    points = [np.mean(path[len(path) // 2:], axis=0), *path[-(trials.candidates - 2):]]
    finalists = [spec.controller, *map(space.specification, points)]
    controllers = [trials.build(spec.controller), *map(trials.try_to_build, finalists[1:])]
    controllers += [None] * (trials.candidates - len(finalists))
    costs = objective(torch.cat([trials.fly(controllers).cost for _ in range(_RUN_OFF)], dim=-1), spec.robustness)
    first = 0 if space.holds_controller else 1
    best = first + int(costs[first:].argmin())
    return finalists[best], {"before": costs[0].item(), "after": costs[best].item()}


def stability(vehicle: "Vehicle", controller: Controller, estimator: EstimatorSpec) -> dict[str, float]:
    """What the control loop of the nominal rocket can take at the worst instant of the burn.

    ``stable_share`` is the share of the burn in which the loop is stable, the others are the smallest margins during
    that time, named as in :func:`~ember_sim.control.analysis.loop_analysis`, NaN if it never is.

    Good to know, but no reason to reject a candidate. Margins hold every instant of the burn frozen, while a
    rocket passes through it once. Among eleven sets of PID gains for the Atlas, the one with the largest disc margin (0.22)
    lost 4 rockets in 192, and one whose loop is unstable for the last tenth of the burn, too short to matter, lost none.
    The dispersed flights know about loop gain and delay anyway, because both are dispersed: tuned by them alone, the
    disc margin of the INDI controller rose from 0.23 to 0.39.
    """
    found = loop_analysis(vehicle, controller, estimator, sweep=_INSTANTS)
    stable = found["sweep_stable"]
    names = ("gain_margin_db", "gain_reduction_db", "phase_margin_deg", "delay_margin", "disc_margin")
    smallest = lambda name: float(found[f"sweep_{name}"][stable].min()) if stable.any() else math.nan  # noqa: E731
    return {"stable_share": float(stable.mean()), **{name: smallest(name) for name in names}}


# --- the job -----------------------------------------------------------------------------------------------------


def run_job(run: Run) -> dict[str, Any]:
    """The job "tune" of ``jobs.py``."""
    spec = TuneSpec.model_validate(run.config)
    run.progress(0.0, "building the vehicle")

    def report(i: int, metrics: dict[str, float]) -> None:
        run.log(iteration=i, **metrics)
        run.progress(0.75 * (i + 1) / spec.iterations, f"iteration {i + 1} of {spec.iterations}")

    tuned = tune(spec, report=report, should_stop=run.should_stop)
    tuned.controller.to_yaml(run.file("artifacts", "controller.yaml"))
    for name in tuned.at_the_edge():
        run.message(f"{name} ended at the edge of its range; give it more room in 'bounds'", "warning")
    if tuned.controller == spec.controller:
        run.message("the search has found nothing better than the starting point")
    contenders = [Contender(name="before", controller=spec.controller), Contender(name="after", controller=tuned.controller)]
    comparison = Comparison(EvaluationSpec(
        vehicle=spec.vehicle, environment=spec.environment, launch=spec.launch, estimator=spec.estimator, guidance=spec.guidance, contenders=contenders,
        dispersions=spec.dispersions, flights=_CHECKED, initial_tilt_deg=_TILT, seed=spec.seed + _FRESH))
    record(run, comparison, lambda fraction, text: run.progress(0.8 + 0.2 * fraction, text))
    return {
        "controller": tuned.controller.model_dump(mode="json"), "gains": tuned.gains(), "objective": tuned.objective,
        "held_within_deg": comparison.spec.max_tilt_deg, "contenders": comparison.summary().get("contenders", {}), "margins": tuned.margins,
    }
