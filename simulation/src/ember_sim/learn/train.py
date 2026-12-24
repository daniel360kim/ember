"""Training runs: from a :class:`~ember_sim.spec.training.TrainingSpec` to a policy that flies.

::

    run = create_job(store, "train", spec)
    execute(run)                            # "ember train file.yaml" does the same

A run leaves behind

    metrics.jsonl               one row per iteration: iteration, env_steps, steps_per_second, cost, reward,
                                episode_length (steps), success_rate, and what the algorithm reports. Rows of
                                iterations with an evaluation also have eval_cost, eval_success_rate and, in
                                degrees, eval_tilt_mean and eval_tilt_p95 (of the largest tilt of each flight) and
                                eval_tilt_final. Row 0 is the evaluation of the policy before any training.
    checkpoints/best.pt         the policy whose evaluation had the lowest cost
    checkpoints/last.pt         the policy of the latest evaluation, and all that is needed to go on from there
    rollouts/<iteration>.npz    runs.Snapshot of the first flights of an evaluation

and a summary, brought up to date by every evaluation:

    goal                                                what a flight has to be to count as a success: "held" within
                                                        max_tilt_deg of where the nose should point until burnout, or
                                                        "landed" as softly and as upright as the task wants it
    success_rate, cost, tilt_mean_deg, tilt_p95_deg     of the best policy
    iterations, env_steps, minutes                      spent so far
    best        {"iteration", "cost", "success_rate", "tilt_mean", "tilt_p95", "tilt_final"}
    reference   {"unguided": {...}, "pid": {...}}       the same figures for the rocket without control and
                                                        with the PID and gains of the firmware

An evaluation flies the policy without exploration and at full randomisation. Its flights are the
same every time, whatever ``spec.seed`` is, so numbers can be compared between iterations and runs.

Executing a run directory that has a checkpoint already continues it: ``python -m ember_sim.jobs
RUN_DIR`` after a crash or a stop. To start a new run from the policy of another, use
``spec.init_from``.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import torch

from ..runs import Run, RunStore, Snapshot
from ..spec.control import ControllerSpec, NoController, PidSpec
from ..spec.training import PolicyNetSpec, TrainingSpec
from .algorithms import make_algorithm
from .env import RocketVecEnv
from .policy import ActorNet, build_interface, checkpoint_path, load_policy, read_checkpoint, save_policy
from .randomize import ramp

_EVALUATION_SEED = 7_000_000    # of the flights in every evaluation of every run


def run_job(run: Run) -> dict[str, Any]:
    """The job "train" of ``jobs.py``."""
    return train(TrainingSpec.model_validate(run.config), run)


def train(spec: TrainingSpec, run: Run, *, base_dir: str | Path | None = None) -> dict[str, Any]:
    """Train a policy, leave the results in ``run`` and return its summary.

    Args:
        base_dir: folder that relative file names in ``spec`` start from.
    """
    last = run.path / "checkpoints" / "last.pt"
    if last.exists():
        (run.path / "STOP").unlink(missing_ok=True)     # it was meant for the session that wrote the checkpoint
    run.progress(0.0, "building the vehicle")
    trainer = Trainer(spec, run, RocketVecEnv(spec, base_dir=base_dir))
    if last.exists():
        trainer.resume(last)
    elif spec.init_from:
        trainer.start_from(spec.init_from)
    return trainer.train()


class Trainer:
    """A training run in progress.

    Attributes:
        iteration: iterations finished.
        best: figures of the best evaluation so far, and its iteration.
        reference: figures of the unguided rocket and of the PID.
    """

    def __init__(self, spec: TrainingSpec, run: Run, env: RocketVecEnv):
        self.spec, self.run, self.env = spec, run, env
        self.generator = torch.Generator(env.device).manual_seed(spec.seed + 1)
        with torch.random.fork_rng(devices=[]):     # networks draw their first weights from the global generator
            torch.manual_seed(spec.seed)
            self.actor = ActorNet(spec.policy, env.obs_dim, env.act_dim).to(env.device, env.dtype)
            self.algorithm = make_algorithm(spec.algorithm, env, self.actor, iterations=spec.iterations, generator=self.generator)
        self.iteration = 0
        self.best: dict[str, float] | None = None
        self.reference: dict[str, dict[str, float]] = {}
        self._start = time.monotonic()      # moved back by the time of earlier sessions

    @property
    def minutes(self) -> float:
        """Wall time spent on the run."""
        return (time.monotonic() - self._start) / 60.0

    @property
    def spent(self) -> float:
        """Share of the budget, from 0 to 1, of the part that runs out first."""
        spec = self.spec
        limits = ((self.iteration, spec.iterations), (self.algorithm.env_steps, spec.max_env_steps), (self.minutes, spec.max_minutes))
        return min(1.0, max(used / limit for used, limit in limits if limit is not None))

    # -- where to begin ---------------------------------------------------------------------

    def resume(self, checkpoint: Path) -> None:
        """Go on where this run left off. Its flights in progress were not saved, so new ones begin."""
        saved = read_checkpoint(checkpoint)
        extra = saved["extra"]
        self.actor.load_state_dict(saved["actor"])
        self.algorithm.load_state_dict(extra["algorithm"]["state"])
        self.algorithm.env_steps = extra["env_steps"]
        self.iteration, self.best, self.reference = extra["iteration"], extra["best"], extra["reference"]
        self._start -= 60.0 * extra["minutes"]
        # With the old seeds the run would meet the rockets of its first iterations again.
        seed = self.spec.seed + 1000 * self.iteration
        self.env.reset(torch.Generator(self.env.device).manual_seed(seed))
        self.generator.manual_seed(seed + 1)
        self.run.message(f"continuing after iteration {self.iteration}")

    def start_from(self, source: str) -> None:
        """Take over the policy of a checkpoint or run. If the same algorithm trained it, take over critic and optimisers too."""
        path = checkpoint_path(source, RunStore(self.run.path.parent))
        controller = load_policy(path, self.env.vehicle)
        theirs, ours = dict(controller.interface.spec), dict(self.spec.policy)
        if other := [f"{name} is {theirs[name]}, not {ours[name]}" for name in ours if theirs[name] != ours[name]]:
            raise ValueError(f"init_from: the policy in {path} is of another kind than this run is to train: {'; '.join(other)}. "
                             "Give the run the same 'policy' section, or leave out init_from")
        self.actor.load_state_dict(controller.actor.state_dict())
        trained = read_checkpoint(path).get("extra", {}).get("algorithm", {})
        same = trained.get("type") == self.spec.algorithm.type
        if same:
            self.algorithm.load_state_dict(trained["state"])
        self.run.message(f"starting from {path}" + (f", with the state of {self.spec.algorithm.type}" if same else ""))

    # -- training ------------------------------------------------------------------------------

    def train(self) -> dict[str, Any]:
        """Iterate until the budget is spent or somebody asks to stop."""
        run = self.run
        if self.iteration == 0:
            run.progress(0.0, "flying the unguided rocket and the PID")
            self.reference = {"unguided": self.fly_controller(NoController()), "pid": self.fly_controller(PidSpec())}
            self._log({"iteration": 0, "env_steps": 0, **self.evaluate()})
        over = self.spent >= 1.0
        while not over:
            row = self.advance()
            over = self.spent >= 1.0 or run.should_stop()
            if over or self.iteration % self.spec.eval_every == 0:
                row |= self.evaluate()
            self._log(row)
            run.progress(self.spent, f"iteration {self.iteration}, best policy: {self.best['success_rate']:.1%} {self.env.task.goal}")
        return self.summary()

    def _log(self, row: dict[str, Any]) -> None:
        """With a clock that goes on when the run is resumed."""
        self.run.log(**row, wall_time=round(60.0 * self.minutes, 3))

    def advance(self) -> dict[str, Any]:
        """One iteration of the algorithm. Returns its row of metrics."""
        steps, start = self.algorithm.env_steps, time.monotonic()
        self.env.set_difficulty(ramp(self.iteration, self.spec.randomization_ramp))
        try:
            metrics = self.algorithm.iterate(self.iteration)
            if not all(bool(p.isfinite().all()) for p in self.actor.parameters()):
                raise FloatingPointError("the weights of the policy are no longer finite")
        except FloatingPointError as e:
            raise RuntimeError(f"training diverged in iteration {self.iteration + 1}: {e}. The last evaluated policy is intact in checkpoints/last.pt. "
                               "Try a smaller step size, or a shorter horizon") from e
        self.iteration += 1
        flown = self.algorithm.env_steps - steps
        return {"iteration": self.iteration, "env_steps": self.algorithm.env_steps, "steps_per_second": flown / (time.monotonic() - start), **metrics}

    def summary(self) -> dict[str, Any]:
        best = self.best
        return {
            "goal": self.env.task.goal, "success_rate": best["success_rate"], "cost": best["cost"], "tilt_mean_deg": best["tilt_mean"], "tilt_p95_deg": best["tilt_p95"],
            "iterations": self.iteration, "env_steps": self.algorithm.env_steps, "minutes": round(self.minutes, 2),
            "best": best, "reference": self.reference,
        }

    # -- evaluation -------------------------------------------------------------------------------

    def evaluate(self) -> dict[str, float]:
        """Fly the policy as it is now and save it. Returns the figures for the row of metrics."""
        figures, flights = self._fly(self.env, self.actor)
        if self.spec.snapshot_envs:
            flights.meta["iteration"] = self.iteration
            flights.save(self.run.file("rollouts", f"{self.iteration}.npz"))
        if self.best is None or figures["cost"] < self.best["cost"]:
            self.best = {"iteration": self.iteration, **figures}
            self._save("best.pt")
        self._save("last.pt")
        self.run.update(summary=self.summary())
        return {f"eval_{name}": value for name, value in figures.items()}

    def fly_controller(self, controller: ControllerSpec) -> dict[str, float]:
        """Figures of a classical controller on the flights of the evaluation.

        It goes through the environment as the base of a 'residual' policy that never corrects it.
        """
        env = copy.copy(self.env)
        interface = build_interface(PolicyNetSpec(type="linear", action="residual", residual_base=controller), env.task.facts, env.vehicle)
        env.interface = interface.to(device=env.device, dtype=env.dtype)
        silent = ActorNet(interface.spec, interface.obs_dim, interface.act_dim).to(env.device, env.dtype)
        for weights in silent.parameters():
            torch.nn.init.zeros_(weights)
        return self._fly(env, silent)[0]

    def _fly(self, env: RocketVecEnv, actor: ActorNet) -> tuple[dict[str, float], Snapshot]:
        metrics, flights = env.snapshot(actor, self.spec.eval_episodes, _EVALUATION_SEED)
        names = {"cost": "cost", "success_rate": "success", "tilt_mean": "tilt_max_deg", "tilt_p95": "tilt_max_p95_deg", "tilt_final": "tilt_final_deg"}
        return {ours: metrics[theirs] for ours, theirs in names.items()}, flights

    def _save(self, name: str) -> None:
        save_policy(
            self.run.file("checkpoints", name), self.env.controller(self.actor),
            iteration=self.iteration, env_steps=self.algorithm.env_steps, minutes=self.minutes, best=self.best, reference=self.reference,
            algorithm={"type": self.spec.algorithm.type, "state": self.algorithm.state_dict()},
        )
