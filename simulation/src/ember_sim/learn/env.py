"""Many independent rockets in one batch, for learning to fly them.

::

    env = RocketVecEnv(spec)
    actor = ActorNet(spec.policy, env.obs_dim, env.act_dim)
    obs, memory = env.reset(), actor.initial_memory(env.num_envs)
    for _ in range(iterations):
        cost = 0.0
        for _ in range(horizon):
            action, memory = actor(obs, memory)
            step = env.step(action)     # step.cost for gradient methods, step.reward for the others
            obs, cost = step.obs, cost + step.cost.mean()
            memory = memory * ~(step.terminated | step.truncated)[:, None]
        cost.backward()                 # reaches back through sensors, physics and servo to the actor
        ...
        obs, memory = env.detach(), memory.detach()
    save_policy(path, env.controller(actor))

One step is one tick of the flight computer. It runs through the same pieces as a flight in
``sim.flight``: action to command, actuator chain, equations of motion, sensors, navigation filter,
guidance, features. All of it is differentiable.

Everything that lasts longer than a step is in one :class:`EnvState`, one row per rocket, and a step
is a function from one such state to the next. So a finished row can be replaced without the
others noticing, the graph can be cut in one place, and an evaluation cannot disturb training.
"""

from __future__ import annotations

import copy
import inspect
import math
import warnings
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import torch
from torch import Tensor

from ..control.base import NavState, Reference
from ..control.guidance import point_nose
from ..control.linearize import linearize, reference_plant, vertical_flight
from ..core.constants import P_SL
from ..core.integrate import rk4_step
from ..core.math3d import quat_conj, quat_mul, quat_rotate, tilt_angle
from ..core.param_defs import PARAMS, param_slice
from ..core.params import EpisodeParams
from ..core.state import S
from ..core.types import PlantOutput
from ..dynamics.compiled import CompiledPlant
from ..dynamics.interfaces import EpisodeContext
from ..dynamics.plant import Plant
from ..runs import Snapshot
from ..sim.assemble import build_loop
from ..sim.dispersion import usual_dispersions
from ..sim.loop import LoopMemory
from ..sim.vehicle import Vehicle, compile_vehicle, find_vehicle
from ..spec.environment import LaunchSpec
from ..spec.training import TrainingSpec
from .policy import ActorNet, PolicyController, build_interface
from .randomize import sample_episodes
from .tasks import attitude_miss, build_task

_FIRST_MOTION = 1e-5    # m/s upward that count as having left the pad
_SNAPSHOT_RATE = 50.0   # Hz, recorded for the gym view
_STIFFEST = 2.0         # largest pole times step length; RK4 becomes unstable at 2.8
_TOGETHER = 1024        # most episodes evaluated at once


# --- state ------------------------------------------------------------------------------------


@dataclass
class EnvState:
    """Everything that persists between two steps, one row per rocket."""

    t: Tensor               # (N, 1) s since the launch command
    x: Tensor               # (N, n) state of the plant
    cg: Tensor              # (N, 3) m, where the centre of mass sits in the airframe
    ctx: EpisodeContext
    loop: LoopMemory
    policy: Tensor          # (N, m) memory of the policy interface
    nav: NavState           # what the flight computer believes, and
    ref: Reference          # wants, at time ``t``
    obs: Tensor             # (N, obs_dim)
    age: Tensor             # (N, 1) steps since the episode began

    def detach(self) -> "EnvState":
        return _map(Tensor.detach, self)

    def where(self, mask: Tensor, other: "EnvState") -> "EnvState":
        """Rows of ``other`` where ``mask`` (N,) is true, else rows of this one."""
        mask = mask.unsqueeze(-1)
        return _map(lambda mine, theirs: torch.where(mask, theirs, mine), self, other)

    def rows(self, index: Tensor | slice) -> "EnvState":
        return _map(lambda v: v[index], self)


def _map(fn: Callable[..., Tensor], *nodes: Any) -> Any:
    """Apply ``fn`` to every tensor of a state, together with its counterparts in other states."""
    first = nodes[0]
    if isinstance(first, Tensor):
        return fn(*nodes)
    if isinstance(first, EpisodeParams):
        return EpisodeParams(fn(*(n.data for n in nodes)))
    return type(first)(**{f.name: _map(fn, *(getattr(n, f.name) for n in nodes)) for f in fields(first)})


@dataclass
class StepResult:
    """What one control step led to. All tensors have N rows.

    ``reward + cost`` is ``weights.alive * dt`` for every row.
    """

    obs: Tensor             # (N, obs_dim) what to act on next; of a new episode where one has ended
    reward: Tensor          # (N,)
    cost: Tensor            # (N,) differentiable, already multiplied by the control period
    terminated: Tensor      # (N,) bool, nothing after this step matters
    truncated: Tensor       # (N,) bool, the episode was cut here; bootstrap with the value of final_obs
    final_obs: Tensor       # (N, obs_dim) what this step led to, before any new episode began
    success: Tensor         # (N,) bool, set in the step that ends an episode
    terms: dict[str, Tensor]  # weighted parts of the cost by name, (N,) each


# --- dynamics -----------------------------------------------------------------------------------


class Dynamics:
    """The plant as the environment uses it: evaluations, and RK4 steps of ``h`` seconds.

    ``dynamics.compiled.CompiledPlant`` has the same two methods and takes its place on the CPU.
    """

    def __init__(self, plant: Plant):
        self.plant = plant

    def evaluate(self, t: Tensor, x: Tensor, u: Tensor, ctx: EpisodeContext) -> PlantOutput:
        return self.plant.evaluate(t, x, u, ctx)

    def step(self, t: Tensor, x: Tensor, u: Tensor, ctx: EpisodeContext, h: float) -> Tensor:
        return rk4_step(lambda tt, xx: self.evaluate(tt, xx, u, ctx).xdot, t, x, h)


class _Parameters:
    """Episode parameters as plain attributes. The caching of :class:`EpisodeParams` is more than ``torch.compile`` can follow."""

    def __init__(self, data: Tensor):
        self.data = data
        for p in PARAMS:
            setattr(self, p.name, data[:, param_slice(p.name)])


class GraphDynamics(Dynamics):
    """The plant through ``torch.compile``, for graphics cards.

    A single evaluation is compiled, not the whole step, which would unroll four of them: one alone
    keeps the compiler busy for a minute or two. It specialises on the batch size and on what needs a
    gradient, so it is only ever shown two cases, with and without gradients, always with ``batch``
    rows. Should it fail, the eager plant takes over.
    """

    def __init__(self, plant: Plant, batch: int, *, lights_motor: bool):
        super().__init__(plant)
        self.batch: int | None = batch      # the number of rows every call must have; None if any will do
        self.lights_motor = lights_motor
        # Compiled code is kept per function, not per plant, and only a few versions of it, unless one asks for a separate store.
        separate = {"isolate_recompiles": True} if "isolate_recompiles" in inspect.signature(torch.compile).parameters else {}
        self._compiled = torch.compile(self._evaluate, fullgraph=True, dynamic=False, **separate)

    def _evaluate(self, t, x, u, parameters, t_ignite, on_rail, t_deploy, fill_time) -> PlantOutput:
        return self.plant.evaluate(t, x, u, EpisodeContext(_Parameters(parameters), t_ignite, on_rail, t_deploy, fill_time))

    def evaluate(self, t, x, u, ctx):
        if self._compiled is None:
            return super().evaluate(t, x, u, ctx)
        lit = ctx.t_ignite
        needs_grad = torch.is_grad_enabled() and (x.requires_grad or u.requires_grad or lit.requires_grad)
        tracked = _tracked if needs_grad else Tensor.detach
        x, u, lit = tracked(x), tracked(u), tracked(lit) if self.lights_motor else lit
        try:
            with torch.set_grad_enabled(needs_grad):
                # Contiguous, because the compiled code is tied to the memory layout as well.
                return self._compiled(*(v.contiguous() for v in (t, x, u, ctx.ep.data, lit, ctx.on_rail, ctx.t_deploy, ctx.fill_time)))
        except Exception as e:
            self._compiled = self.batch = None
            result = super().evaluate(t, x, u, ctx)     # a mistake of the caller shows up here again, as itself
            reason = f"{type(e).__name__}: {e}".splitlines()[0]
            warnings.warn(f"torch.compile failed, training goes on several times slower without: {reason}", stacklevel=2)
            return result


def _tracked(v: Tensor) -> Tensor:
    """The same tensor, made to require a gradient if it does not."""
    return v if v.requires_grad else v.detach().requires_grad_(True)


def compiling_pays(spec: TrainingSpec, evaluations: float) -> bool:
    """Whether a run of this many plant evaluations is long enough to wait for a compiler.

    Measured with the Atlas on one core: 3 ms plus 9 us per rocket saved in every evaluation, against up
    to half a minute of compiling. Later runs find the result in a cache, but nobody can rely on that.
    """
    saved = evaluations * (3e-3 + 9e-6 * spec.num_envs)
    if spec.max_minutes is not None:
        saved = min(saved, 60.0 * spec.max_minutes)
    return saved > 60.0


# --- environment ----------------------------------------------------------------------------------


class RocketVecEnv:
    """N independent rockets flying one task, stepped together.

    Args:
        spec: task, randomisation, estimator, policy interface and numerics of the training run.
        vehicle: the compiled vehicle, to save the time of building it again. It is copied, not changed.
        base_dir: folder that relative file names in ``spec`` start from.
        device: overrides ``spec.device``; without either, CUDA if there is any, else the CPU.
        dtype: float64 is for checking gradients.
        compile: True or False, or "auto" to compile the dynamics when the run ``spec`` describes is
            long enough to earn back the time.
        autoreset: False leaves rockets whose episode has ended where they are, until :meth:`reset`.

    Attributes:
        num_envs, obs_dim, act_dim: batch size and widths.
        dt: control period, s.
        max_episode_steps: no episode lasts longer.
        randomization: what differs between the rockets, that of ``spec`` or the usual one.
        task, interface, loop, plant: the pieces, for whoever needs to look inside.
        difficulty: see :meth:`set_difficulty`.
    """

    def __init__(self, spec: TrainingSpec, vehicle: Vehicle | None = None, *, base_dir: str | Path | None = None,
                 device: str | torch.device | None = None, dtype: torch.dtype = torch.float32, compile: bool | Literal["auto"] = "auto",
                 autoreset: bool = True):
        self.spec, self.dtype, self.autoreset = spec, dtype, autoreset
        self.device = torch.device(device or spec.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        base = Path(base_dir) if base_dir is not None else None
        self.vehicle = vehicle or build_vehicle(spec, base)
        self.dt = 1.0 / self.vehicle.spec.avionics.control_rate
        self.num_envs = spec.num_envs

        place = dict(device=self.device, dtype=dtype)
        self.randomization = spec.randomization or usual_dispersions(self.vehicle.configurations[0].built.geometry, "recovery")
        self.task = build_task(spec.task, self.vehicle, dt=self.dt, randomization=self.randomization).to(**place)
        self.interface = copy.deepcopy(build_interface(spec.policy, self.task.facts, self.vehicle, base_dir=base)).to(**place)
        self.loop = build_loop(self.vehicle, estimator=spec.estimator, guidance=self.task.guidance, controller=None, dt=self.dt).to(**place)
        self.plant = copy.deepcopy(self.vehicle.plant).to(**place)
        self.obs_dim, self.act_dim = self.interface.obs_dim, self.interface.act_dim
        self.substeps = max(1, math.ceil(self.dt / spec.sim_dt - 1e-6))
        check_step(self.vehicle, self.dt / self.substeps)
        self.max_episode_steps = math.ceil(self.task.longest / self.dt) + 1
        if compile == "auto":
            compile = compiling_pays(spec, self._evaluations())
        if not compile:
            self.dynamics = Dynamics(self.plant)
        elif self.device.type == "cpu":
            self.dynamics = CompiledPlant(self.plant, background=False)
        else:
            self.dynamics = GraphDynamics(self.plant, self.num_envs, lights_motor=self.task.lights_motor)

        self._rest = self.plant.layout.zeros(1, **place)
        self.difficulty = 1.0
        self._generator = torch.Generator(self.device).manual_seed(spec.seed)
        self._state: EnvState | None = None
        self._spare: EnvState | None = None     # episodes prepared in advance,
        self._taken = 0                         # of which this many have been used

    @property
    def _fixed_batch(self) -> int | None:
        return getattr(self.dynamics, "batch", None)

    def _evaluations(self) -> float:
        """Rough number of plant evaluations in the whole run."""
        spec = self.spec
        steps = spec.iterations * (getattr(spec.algorithm, "horizon", None) or self.max_episode_steps)
        if spec.max_env_steps is not None:
            steps = min(steps, spec.max_env_steps / spec.num_envs)
        steps += spec.iterations / spec.eval_every * self.max_episode_steps
        return steps * (4 * self.substeps + 1)

    # -- stepping ------------------------------------------------------------------------------

    @property
    def state(self) -> EnvState:
        """All that the rockets are and remember. Set it to go on from somewhere else, for example with some of them in several copies:
        ``env.state = env.state.rows(index)``."""
        if self._state is None:
            raise RuntimeError("call reset() before using the environment")
        return self._state

    @state.setter
    def state(self, state: EnvState) -> None:
        if len(state.t) != self.num_envs:
            raise ValueError(f"the environment flies {self.num_envs} rockets, and this is the state of {len(state.t)}")
        self._state = state

    def reset(self, generator: torch.Generator | None = None) -> Tensor:
        """Start a new episode in every row and return the observations (N, obs_dim).

        Args:
            generator: source of all randomness from now on, on the device of the environment.
                Without one the environment goes on with its own, seeded by ``spec.seed``.
        """
        if generator is not None:
            self._generator = generator
        self._spare = None
        self._state = self._episodes(self.num_envs, self._generator, self.difficulty)
        return self._state.obs

    def step(self, action: Tensor) -> StepResult:
        """Fly one control period with an action (N, act_dim), nominally in [-1, 1].

        Rows whose episode ends start a new one at once, and ``obs`` belongs to that. Whoever keeps
        something per row, like the memory of a recurrent policy, has to start it over as well.
        """
        if action.shape != (self.num_envs, self.act_dim):
            raise ValueError(f"expected actions of shape {(self.num_envs, self.act_dim)}, got {tuple(action.shape)}")
        state, result = self._advance(self.state, action, self._generator)
        over = result.terminated | result.truncated
        if self.autoreset and over.any():
            state = self._restart(state, over)
            result.obs = state.obs
        self._state = state
        return result

    def detach(self) -> Tensor:
        """Cut the autograd graph here and return the current observations without their history."""
        self._state = self.state.detach()
        return self._state.obs

    def set_difficulty(self, fraction: float) -> None:
        """Scale initial conditions and randomisation of episodes that start from now on, 0 to 1.

        0 is the nominal rocket without tilt or rates, 1 what the specification asks for.
        Evaluations always use the full difficulty.
        """
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"difficulty is a fraction from 0 to 1, got {fraction}")
        if fraction != self.difficulty:
            self.difficulty, self._spare = fraction, None

    def label(self, command: Tensor) -> Tensor:
        """The action (N, act_dim) that would come closest to giving this plant input now, for imitation."""
        s = self.state
        return self.interface.label(command, s.nav, s.ref, s.policy)

    def controller(self, actor: ActorNet) -> PolicyController:
        """A copy of the actor that can be saved, or flown in a ``ClosedLoop``."""
        return PolicyController(copy.deepcopy(actor), copy.deepcopy(self.interface))

    def thrust(self, state: EnvState) -> Tensor:
        """(N,) N, all motors together, at sea-level pressure. For display."""
        sea_level = torch.full_like(state.t, P_SL)
        return self.plant.propulsion.sample(state.t, state.ctx.t_ignite, sea_level, state.ctx.ep).thrust.sum(dim=-1)

    # -- one step, as a function of the state -----------------------------------------------------

    def _advance(self, s: EnvState, action: Tensor, generator: torch.Generator) -> tuple[EnvState, StepResult]:
        command, policy = self.interface.command(action, s.nav, s.ref, s.policy)
        ctx = self._ignite(s.ctx, policy)
        u, loop = self.loop.actuate(command, ctx.ep, s.loop)
        t, x = s.t, s.x
        h = self.dt / self.substeps
        for _ in range(self.substeps):
            x = self.dynamics.step(t, x, u, ctx, h)
            t = t + h
            ctx = self._release(ctx, x, s.cg)
        lost = ~torch.isfinite(x).all(dim=-1)
        x = torch.where(lost.unsqueeze(-1), self._rest, x)      # so that everything after this stays finite; the row ends below
        out = self.dynamics.evaluate(t, x, u, ctx)
        nav, ref, loop = self.loop.observe(t, out, x, ctx, loop, generator)
        obs, policy = self.interface.observe(nav, ref, policy)
        state = EnvState(t, x, out.mass.cg, ctx, loop, policy, nav, ref, obs, s.age + 1.0)
        return state, self._assess(state, out, command, s.loop.command, lost)

    def _assess(self, s: EnvState, out: PlantOutput, command: Tensor, previous: Tensor, lost: Tensor) -> StepResult:
        """Cost, reward and end of the episode, from the true state and not from what the sensors make of it."""
        task, w = self.task, self.task.weights
        truth = true_navigation(s.t, s.x, out)
        goal = self.loop.guidance(truth, s.loop.launch_quat)
        miss = attitude_miss(truth, goal)
        verdict = task.judge(s.t, s.x, out, s.ctx, miss)
        failed = verdict.failed | lost
        terminated = verdict.terminated | lost
        truncated = (verdict.truncated | (s.age[:, 0] >= self.max_episode_steps)) & ~terminated

        being = task.state_cost(truth, goal, miss)
        terms = {name: self.dt * v for name, v in {**being, **task.action_cost(command, previous)}.items()}
        final = w.terminal * (sum(being.values()) + task.arrival_cost(s.x, miss))
        terms["final"] = torch.where(terminated | truncated, final, torch.zeros_like(final))
        terms["failure"] = w.failure * failed.to(final.dtype)
        cost = sum(terms.values())
        return StepResult(
            obs=s.obs, reward=w.alive * self.dt - cost, cost=cost, terminated=terminated, truncated=truncated,
            final_obs=s.obs, success=verdict.success & ~failed, terms=terms,
        )

    def _ignite(self, ctx: EpisodeContext, policy: Tensor) -> EpisodeContext:
        """Light the landing motor when the policy interface has said so."""
        if not self.task.lights_motor:
            return ctx
        lit = self.interface.lit_at(policy) + self.task.facts.ignition_delay
        return ctx.replace(t_ignite=torch.where(self.task.steered > 0.5, lit, ctx.t_ignite))

    def _release(self, ctx: EpisodeContext, x: Tensor, cg: Tensor) -> EpisodeContext:
        """Let go of rockets that have left the pad or the end of the rail. ``cg`` may be one tick old.

        A flight analysis finds the moment exactly; here it is rounded up to the next physics step.
        """
        if not self.task.guided:
            return ctx
        guide = self.plant.guide
        climb = x[:, S.VEL.stop - 1 : S.VEL.stop]
        free = guide.travel(x[:, S.POS], cg, ctx.ep) > guide.length if guide.length > 0 else climb > _FIRST_MOTION
        return ctx.replace(on_rail=torch.where(free, torch.zeros_like(ctx.on_rail), ctx.on_rail))

    # -- new episodes -------------------------------------------------------------------------------

    @torch.no_grad()
    def _episodes(self, n: int, generator: torch.Generator, difficulty: float) -> EnvState:
        """``n`` fresh episodes, up to and including their first observation."""
        like = dict(device=self.device, dtype=self.dtype)
        ep = sample_episodes(self.randomization, n, generator, fraction=difficulty, **like)
        t, x, ctx = self.task.start(self.plant, ep, generator, difficulty)
        x, launched = self._on_course(t, x, ctx)
        u = torch.zeros(n, self.plant.controls.dim, **like)
        from_foot = quat_rotate(x[:, S.QUAT], self.dynamics.evaluate(t, x, u, ctx).mass.cg)
        x = torch.cat([x[:, S.POS] + from_foot, x[:, S.QUAT.start:]], dim=-1)
        out = self.dynamics.evaluate(t, x, u, ctx)
        loop = self.loop.initial_memory(t, out, x, ctx)
        loop.launch_quat = torch.where(ctx.on_rail > 0.5, loop.launch_quat, launched)
        nav, ref, loop = self.loop.observe(t, out, x, ctx, loop, generator)
        obs, policy = self.interface.observe(nav, ref, self.interface.initial_memory(n, **like))
        return EnvState(t, x, out.mass.cg, ctx, loop, policy, nav, ref, obs, torch.zeros_like(t))

    def _on_course(self, t: Tensor, x: Tensor, ctx: EpisodeContext) -> tuple[Tensor, Tensor]:
        """Turn rockets that start in flight to where the guidance wants them by then.

        The task starts them around the vertical. Under a pitch programme they would begin with an
        error that no flight ever has. Also returns the attitude (N, 4) they were launched in.
        """
        vertical = x.new_tensor([[0.0, 0.0, 1.0]]) if self.plant.guide is None else self.plant.guide.nominal
        launched = point_nose(x[:, S.QUAT], vertical.expand(len(x), 3))
        still = torch.zeros_like(x[:, S.OMEGA])
        course = self.loop.guidance(NavState(t, launched, still, still, x[:, 2:3], x[:, S.VEL], x[:, S.POS]), launched)
        turn = quat_mul(course.quat, quat_conj(launched))
        turned = torch.cat([x[:, S.POS], quat_mul(turn, x[:, S.QUAT]), quat_rotate(turn, x[:, S.VEL]), x[:, S.OMEGA] + course.omega, x[:, S.GIMBAL.start:]], dim=-1)
        return torch.where(ctx.on_rail > 0.5, x, turned), launched

    def _restart(self, state: EnvState, over: Tensor) -> EnvState:
        """Replace finished rows by fresh episodes.

        Those are prepared N at a time. Sampling, aligning sensors and evaluating the plant for a
        handful of rows costs almost as much as for all of them, and some row ends in nearly
        every step.
        """
        rows = over.nonzero().squeeze(-1)
        if self._spare is None or self._taken + len(rows) > self.num_envs:
            self._spare, self._taken = self._episodes(self.num_envs, self._generator, self.difficulty), 0
        fresh = self._spare.rows(slice(self._taken, self._taken + len(rows)))
        self._taken += len(rows)
        return _map(lambda old, new: old.index_put((rows,), new), state, fresh)

    # -- evaluation -----------------------------------------------------------------------------------

    @torch.no_grad()
    def snapshot(self, policy: ActorNet, episodes: int, seed: int) -> tuple[dict[str, float], Snapshot]:
        """Fly complete episodes at full difficulty and report how it went.

        Training does not notice: its state, random numbers and difficulty stay as they are. The same
        seed gives the same rockets, starts and gusts every time, so numbers from different
        iterations can be compared.

        Args:
            policy: anything with the call and ``initial_memory`` of :class:`ActorNet`.
            episodes: how many to average over.

        Returns:
            Means over all episodes (``success`` and ``failure`` as fractions, ``return``, ``cost``,
            ``tilt_rms_deg``, ...), the 95th percentile ``tilt_max_p95_deg`` of ``tilt_max_deg``, and the
            first ``spec.snapshot_envs`` flights for the gym view.
        """
        generator = torch.Generator(self.device).manual_seed(seed)
        size = self._fixed_batch or _TOGETHER
        batches = [
            self._fly_out(policy, min(size, episodes - first), generator, record=self.spec.snapshot_envs if first == 0 else 0)
            for first in range(0, episodes, size)
        ]
        flights = {name: torch.cat([b[0][name] for b in batches]) for name in batches[0][0]}
        metrics = {name: float(v.mean()) for name, v in flights.items()}
        metrics["tilt_max_p95_deg"] = float(flights["tilt_max_deg"].quantile(0.95))
        return metrics, batches[0][1].snapshot(success_rate=metrics["success"])

    def _fly_out(self, policy: ActorNet, wanted: int, generator: torch.Generator, *, record: int) -> tuple[dict[str, Tensor], "_Recorder"]:
        """Fly ``wanted`` episodes to their end without starting new ones."""
        rows = self._fixed_batch or wanted
        state = self._episodes(rows, generator, 1.0)
        memory = policy.initial_memory(rows, device=self.device, dtype=self.dtype)
        recorder = _Recorder(self, state, wanted, min(record, wanted))
        flying = torch.arange(rows, device=self.device) < wanted
        while flying.any():
            action, memory = policy(state.obs, memory)
            after, result = self._advance(state, action, generator)
            state = state.where(flying, after)
            recorder.add(state, result, flying)
            flying = flying & ~(result.terminated | result.truncated)
        return recorder.summary(), recorder


def true_navigation(t: Tensor, x: Tensor, out: PlantOutput) -> NavState:
    """What a perfect navigation filter would say."""
    return NavState(t, x[:, S.QUAT], x[:, S.OMEGA], out.specific_force_b, x[:, 2:3], x[:, S.VEL], x[:, S.POS])


def build_vehicle(spec: TrainingSpec, base_dir: Path | None = None) -> Vehicle:
    """The vehicle of a training run in its environment, on a vertical pad or, for landings, in the air."""
    design, folder = find_vehicle(spec.vehicle, base_dir)
    launch = LaunchSpec(mode="pad" if spec.task.type == "ascent" else "free")
    return compile_vehicle(design, spec.environment, launch, base_dir=folder)


def check_step(vehicle: Vehicle, step: float) -> None:
    """Refuse a physics step (s) with which the fastest motion of the vehicle, a stiff servo or a bending airframe, would blow up."""
    standing = linearize(reference_plant(vehicle), vertical_flight(vehicle, [0.0]))
    fastest = float(np.abs(np.linalg.eigvals(standing.a[0])).max())     # 1/s
    if fastest * step > _STIFFEST:
        raise ValueError(f"a physics step of {1e3 * step:g} ms is too long for {vehicle.spec.name!r}, which has a motion of {fastest / (2 * math.pi):.0f} Hz; "
                         f"lower sim_dt to {_STIFFEST / fastest:.2g} or less" + (", or switch off structure.flexible" if vehicle.spec.structure.flexible else ""))


# --- records of an evaluation ------------------------------------------------------------------------


class _Recorder:
    """Per-episode totals of all rows, and histories of the first few."""

    def __init__(self, env: RocketVecEnv, state: EnvState, wanted: int, rockets: int):
        self.env, self.wanted, self.rockets = env, wanted, rockets
        self.every = max(1, round(1.0 / (_SNAPSHOT_RATE * env.dt)))
        zero = torch.zeros(wanted, device=env.device, dtype=env.dtype)
        self.totals = {name: zero for name in ("return", "cost", "seconds", "tilt2", "rate2", "gimbal2", "worst_tilt")}
        self.outcome = torch.full((wanted,), 2, device=env.device)
        self.steps = 0
        self.frames: list[dict[str, Tensor]] = []
        self._frame(state, torch.zeros_like(state.age[:, 0]), torch.ones_like(state.age[:, 0], dtype=torch.bool))

    def add(self, state: EnvState, result: StepResult, flying: Tensor) -> None:
        """``flying`` says which rows took part in this step."""
        env, n = self.env, self.wanted
        on = flying[:n].to(env.dtype)
        tilt = tilt_angle(state.x[:n, S.QUAT])[:, 0]
        nozzle = env.plant.servo.deflection(state.x[:n, S.GIMBAL])
        new = {
            "return": result.reward[:n], "cost": result.cost[:n], "seconds": env.dt, "tilt2": tilt**2 * env.dt,
            "rate2": (state.x[:n, 10:12] ** 2).sum(-1) * env.dt, "gimbal2": (nozzle**2).sum(-1) * env.dt,
        }
        self.totals.update({name: self.totals[name] + on * v for name, v in new.items()})
        self.totals["worst_tilt"] = torch.maximum(self.totals["worst_tilt"], on * tilt)
        ended = flying & (result.terminated | result.truncated)
        verdict = torch.where(result.success, 1, torch.where(result.terminated, 0, 2))
        self.outcome = torch.where(ended[:n], verdict[:n], self.outcome)
        self.state = state
        self.steps += 1
        if self.steps % self.every == 0 or not (flying & ~ended).any():
            self._frame(state, result.reward, flying)

    def _frame(self, state: EnvState, reward: Tensor, flying: Tensor) -> None:
        shown = state.rows(slice(self.rockets))
        x, flying = shown.x, flying[: self.rockets]
        self.frames.append({
            "time": x.new_tensor(self.steps * self.env.dt), "position": x[:, S.POS], "quaternion": x[:, S.QUAT], "gimbal": self.env.plant.servo.deflection(x[:, S.GIMBAL]),
            "thrust": self.env.thrust(shown) * flying, "alive": flying, "tilt": tilt_angle(x[:, S.QUAT])[:, 0],
            "reward": reward[: self.rockets] / self.env.dt * flying, "flight_time": shown.t[:, 0],
        })

    def summary(self) -> dict[str, Tensor]:
        """One number per episode, by name."""
        total, x = self.totals, self.state.x[: self.wanted]
        seconds = total["seconds"].clamp_min(self.env.dt)
        degrees = 180.0 / math.pi
        figures = {
            "success": (self.outcome == 1).to(x.dtype), "failure": (self.outcome == 0).to(x.dtype),
            "return": total["return"], "cost": total["cost"], "episode_seconds": total["seconds"],
            "tilt_rms_deg": degrees * (total["tilt2"] / seconds).sqrt(), "tilt_max_deg": degrees * total["worst_tilt"],
            "tilt_final_deg": degrees * tilt_angle(x[:, S.QUAT])[:, 0], "rate_rms_deg_s": degrees * (total["rate2"] / seconds).sqrt(),
            "gimbal_rms_deg": degrees * (total["gimbal2"] / seconds).sqrt(),
        }
        distance = x[:, :2].norm(dim=-1)
        if self.env.task.lights_motor:
            figures |= {"final_descent_speed": -x[:, S.VEL.stop - 1], "final_distance": distance}
        else:
            figures["final_drift"] = distance
        return figures

    def snapshot(self, **meta: Any) -> Snapshot:
        env = self.env
        frames = {name: np.stack([f[name].cpu().numpy() for f in self.frames]) for name in self.frames[0]}
        channels = {name: frames.pop(name) for name in ("tilt", "reward", "flight_time")}
        geometry = env.vehicle.configurations[0].built.geometry
        return Snapshot(
            **frames, outcome=self.outcome[: self.rockets].cpu().numpy(), channels=channels,
            meta={**meta, "task": env.spec.task.type, "vehicle": env.vehicle.spec.name, "length": geometry.length, "gimbal_limit": env.task.facts.gimbal_limit},
        )
