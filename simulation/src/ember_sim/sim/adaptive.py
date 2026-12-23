"""Adaptive integration of a batch of flights, every row with its own clock and step size.

Dormand-Prince 5(4) with local extrapolation, a PI step controller and the free fourth-order
continuous extension, as in Hairer, Norsett & Wanner, *Solving Ordinary Differential
Equations I* (2nd ed., II.4 to II.6) and their code DOPRI5. Each row accepts, rejects and
sizes its steps on its own, so its trajectory does not depend on what else is in the batch.

Three things happen between the ends of a flight:

  stops     Instants known beforehand at which the right-hand side jumps: control updates,
            ignition, burnout, canopy opening. No step crosses one, and the derivative is
            taken just before it on arrival and just after it on departure, so a jump is
            never averaged into a step.
  events    Zero crossings of a function of the state: rail exit, apogee, landing. They are
            found inside an accepted step on the continuous extension, and the row lands
            just past the crossing, by at most 1 ns. A handler may then change the state and
            the context.
  samples   Uniform-rate output, read off the continuous extension without shortening steps.
            At a stop or an event they show what holds from that instant on.

Everything is out of place. With gradients enabled the result is differentiable, including
the dependence of event times on the state and the parameters; the step sizes themselves are
treated as constants. Wrap the call in ``torch.no_grad()`` when gradients are not wanted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import Tensor

from ..core.state import S, StateLayout

Rhs = Callable[[Tensor, Tensor, Any], Tensor]

# Dormand & Prince (1980), stages 2 to 7. The last row of _A is the fifth-order solution.
_C = (1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
_A = (
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
# Fifth-order minus fourth-order solution.
_E = (71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)
# Quartic term of the continuous extension (DOPRI5; the same polynomial as Shampine, 1986).
_D = (
    -12715105075 / 11282082432, 0.0, 87487479700 / 32700410799, -10690763975 / 1880347072,
    701980252875 / 199316789632, -1453857185 / 822651844, 69997945 / 29380423,
)

# Step controller, the defaults of DOPRI5.
_SAFETY, _SHRINK, _GROW, _BETA = 0.9, 0.2, 10.0, 0.04
_ALPHA = 0.2 - 0.75 * _BETA

_EVENT_TOL = 1e-9    # s, width of the final bracket around an event
_INNER_NODES = (0.25, 0.5, 0.75)  # where event functions are checked inside a step, evenly spaced
_BURST = 20          # events in a row, each within 1 us of the last, that count as stuck

# Magnitudes that turn ``atol`` into an absolute error for each part of the base state.
_TYPICAL = ((S.POS, 100.0), (S.QUAT, 1.0), (S.VEL, 10.0), (S.OMEGA, 1.0), (S.GIMBAL, 1.0), (S.GIMBAL_RATE, 1.0))


class IntegrationError(RuntimeError):
    """The integration cannot continue because of batch row ``row``; the message has the time, state and likely cause."""

    def __init__(self, message: str, row: int):
        super().__init__(message)
        self.row = row


@dataclass(frozen=True)
class Event:
    """Fires when ``fn(t, x, ctx)``, shape (B,) or (B, 1), reaches zero from one side.

    ``direction`` +1 takes rising crossings only, -1 falling ones, 0 both. A function that
    starts at zero does not fire when it leaves. If the handler sends the function back to
    where it came from, like a bounce, the event can fire again. A terminal event ends the
    row, after the handler has seen it.

    A function must not rest at zero, because rounding would then decide when it fires; that
    raises an error. The height and climb rate of a rocket standing on its pad do. Return a
    constant until the event applies, ``torch.where(ctx.on_rail > 0.5, 1.0, climb_rate)``, and
    for the liftoff itself watch "travel minus a micrometre".

    ``fn`` is evaluated about five times per accepted step, so it should be cheap.
    """

    name: str
    fn: Callable[[Tensor, Tensor, Any], Tensor]
    direction: int = 0
    terminal: bool = False


@dataclass
class EventLog:
    """Every event that fired, in chronological order for each row."""

    names: tuple[str, ...]
    row: Tensor             # (N,) batch row
    index: Tensor           # (N,) position in ``names``
    time: Tensor            # (N,) s
    state: Tensor           # (N, n) on arrival, before ``on_event`` changed it
    batch: int

    def first(self, name: str) -> tuple[Tensor, Tensor]:
        """Time (B,) and state (B, n) at the first ``name`` of each row, NaN where it never happened."""
        mine = (self.index == self.names.index(name)).nonzero().squeeze(-1)
        rows, order = np.unique(self.row[mine].cpu().numpy(), return_index=True)
        pick, rows = mine[torch.as_tensor(order, device=mine.device)], torch.as_tensor(rows, device=mine.device)
        t = self.time.new_full((self.batch,), math.nan).index_put((rows,), self.time[pick])
        x = self.state.new_full((self.batch, self.state.shape[-1]), math.nan).index_put((rows,), self.state[pick])
        return t, x


@dataclass
class Samples:
    """Uniform-rate output on a grid that starts at each row's ``t0``."""

    t: Tensor               # (N, B) s
    x: Tensor               # (N, B, n); rows that have ended repeat their final state
    observed: Tensor        # (N, B, m) what ``observe`` returned, m = 0 without it
    alive: Tensor           # (N, B) bool, false once a row has ended


@dataclass
class Solution:
    t: Tensor               # (B, 1) s, where each row ended
    x: Tensor               # (B, n) state there, after any handler
    ctx: Any
    events: EventLog
    samples: Samples | None
    steps: Tensor           # (B,) accepted steps
    rejections: Tensor      # (B,) rejected steps
    evaluations: int        # calls of the right-hand side, each on the whole batch


def next_tick(t: Tensor, period: float) -> Tensor:
    """First multiple of ``period`` later than ``t``, even when ``t`` is a rounded multiple itself."""
    nearest = torch.round(t / period)
    return torch.where(nearest * period > t + _resolution(t), nearest, nearest + 1.0) * period


def integrate(
    f: Rhs,
    t0: Tensor | float,
    x0: Tensor,
    ctx: Any = None,
    *,
    t_end: Tensor | float,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    dt0: float = 1e-3,
    dt_max: float = math.inf,
    layout: StateLayout | None = None,
    events: Sequence[Event] = (),
    on_event: Callable[[Tensor, Tensor, Any, dict[str, Tensor]], tuple[Tensor, Any]] | None = None,
    stops: Callable[[Tensor, Any], Tensor] | None = None,
    on_stop: Callable[[Tensor, Tensor, Any, Tensor], tuple[Tensor, Any]] | None = None,
    sample_dt: float | None = None,
    observe: Callable[[Tensor, Tensor, Any], Tensor] | None = None,
    max_steps: int = 1_000_000,
) -> Solution:
    """Integrate ``x' = f(t, x, ctx)`` from ``t0`` to ``t_end`` or a terminal event, row by row.

    A flight from a rail to apogee, with ``ctx`` an ``EpisodeContext``::

        def release(t, x, ctx, fired):
            return x, ctx.replace(on_rail=torch.where(fired["rail_exit"], 0.0, ctx.on_rail))

        def climbing(t, x, ctx):    # the climb rate rests at zero on the rail, so wait until it is left
            return torch.where(ctx.on_rail > 0.5, 1.0, x[:, 9:10])

        integrate(lambda t, x, ctx: plant(t, x, u, ctx), 0.0, x0, ctx, t_end=600.0, dt_max=0.1, layout=plant.layout,
                  stops=lambda t, ctx: ctx.t_ignite + burn_time, on_event=release,
                  events=[Event("rail_exit", beyond_rail, +1), Event("apogee", climbing, -1, terminal=True)])

    Args:
        f: right-hand side for the whole batch, ``t`` (B, 1), ``x`` (B, n) -> (B, n). Rows are
            at different times. Rows that have ended are still evaluated and ignored.
        t0, t_end: seconds, one value or one per row.
        ctx: anything the callbacks need (flight context, held control command, ...). The
            integrator only passes it on; handlers replace it.
        rtol, atol: error allowed per step in each physical quantity, ``rtol * |quantity| +
            atol * typical size``. With a ``layout`` a quantity is a whole vector (position,
            velocity, body rate, ...), so accuracy does not depend on the choice of axes;
            without one it is a single component of typical size 1.
        dt0, dt_max: first step to try, and the largest step, s. A long step can miss a short
            pulse that no stop announces, so limit it. A stop up to 1 percent further away is
            still reached in one step.
        layout: vehicle state layout. Also renormalizes the attitude quaternion every step.
        events: functions watched for zero crossings. Crossings closer than 1 ns are one instant.
        on_event: ``(t, x, ctx, fired) -> (x, ctx)`` with ``fired[name]`` a (B, 1) mask. It may
            change only the rows that fired (``torch.where``, ``EpisodeContext.where``). Sign
            changes it causes are not crossings. If it enables an event that is already past,
            say a chute set for 150 m after an apogee at 120 m, it has to act on that itself.
        stops: ``(t, ctx) -> (B, K)`` instants, K >= 1, at which ``f`` may jump. Past ones are
            ignored, so fixed times can be returned as they are; see also :func:`next_tick`.
        on_stop: ``(t, x, ctx, hit) -> (x, ctx)`` with ``hit`` (B, K) marking the instants just
            reached. It runs before ``on_event`` and not for rows that have ended. Every stop
            later than ``t0`` is reported exactly once.
        sample_dt: spacing of the output samples, s; None for no samples.
        observe: ``(t, x, ctx) -> (B, m)`` recorded with every sample, for quantities that
            live in the context.
        max_steps: give up after this many trial steps.

    Raises:
        IntegrationError: the tolerance cannot be met with any step, an event function rests at
            zero, events pile up at one instant, or ``max_steps`` is exceeded.
    """
    if x0.ndim != 2 or (layout is not None and x0.shape[1] != layout.dim):
        raise ValueError(f"x0 must have shape (batch, {'state' if layout is None else layout.dim}), got {tuple(x0.shape)}")
    if not (dt0 > 0 and dt_max > 0):
        raise ValueError("dt0 and dt_max must be positive")
    t0, t_end = _column(t0, x0), _column(t_end, x0)
    if bool((t_end < t0).any()):
        raise ValueError("t_end lies before t0")
    x0 = layout.project(x0) if layout is not None else x0
    watch = _EventWatch(events, t0, x0, ctx)
    sampler = _Sampler(t0, sample_dt, observe) if sample_dt is not None else None
    run = _Run(f, t0, x0, ctx, t_end, min(dt0, dt_max), dt_max, layout, _Tolerance(layout, x0, rtol, atol), watch, sampler, stops, on_stop, on_event)
    for _ in range(max_steps):
        if bool(run.done.all()):
            break
        run.advance()
    if not bool(run.done.all()):
        raise run.failure(~run.done, f"no end after {max_steps} steps")
    return run.solution()


# --- implementation -------------------------------------------------------------------------


def _resolution(t: Tensor) -> Tensor:
    """Instants closer than this many seconds are the same instant: a few rounding errors of the clock."""
    return 16.0 * torch.finfo(t.dtype).eps * t.detach().abs().clamp_min(1.0)


def _column(value: Tensor | float, like: Tensor) -> Tensor:
    """One value, or one per row, as a (B, 1) tensor."""
    v = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    return v.reshape(-1, 1).expand(like.shape[0], 1)


class _Tolerance:
    """Error of a step over the allowed error, for each physical quantity in the state."""

    def __init__(self, layout: StateLayout | None, x: Tensor, rtol: float, atol: float):
        finest = 100.0 * torch.finfo(x.dtype).eps
        if rtol < finest:
            raise ValueError(f"rtol={rtol:g} is below what {x.dtype} can resolve; use at least {finest:.2g} or integrate in float64")
        parts = [(slice(i, i + 1), 1.0) for i in range(x.shape[1])]
        if layout is not None:
            parts = [*_TYPICAL, *parts[S.BASE:]]
        self.member = x.new_zeros(x.shape[1], len(parts))
        for column, (part, _) in enumerate(parts):
            self.member[part, column] = 1.0
        self.rtol, self.floor = rtol, atol * x.new_tensor([size for _, size in parts])

    def ratios(self, step: _Step) -> Tensor:
        """(B, quantities), at most 1 where the step is accurate enough."""
        length = torch.maximum(step.x0**2 @ self.member, step.x1**2 @ self.member).sqrt()
        return (step.error**2 @ self.member).sqrt() / (self.floor + self.rtol * length)


class _Step:
    """A trial step of every row, with its continuous extension."""

    def __init__(self, t: Tensor, h: Tensor, x0: Tensor, x1: Tensor, k: Tensor, e: Tensor, d: Tensor, project: Callable[[Tensor], Tensor]):
        self.t, self.h, self.x0, self.x1, self.k, self.project = t, h, x0, x1, k, project
        self.error = (h * (k @ e)).detach()
        r1 = x1 - x0
        r2 = h * k[..., 0] - r1
        self._nested = r1, r2, r1 - h * k[..., -1] - r2, h * (k @ d)

    def time(self, theta: Tensor | float) -> Tensor:
        return self.t + theta * self.h

    def state(self, theta: Tensor | float) -> Tensor:
        """State at the fraction ``theta`` of the step, fourth-order accurate."""
        r1, r2, r3, r4 = self._nested
        s = 1.0 - theta
        return self.project(self.x0 + theta * (r1 + s * (r2 + theta * (r3 + s * r4))))


class _Run:
    """An integration in progress. Tensors have one entry per row."""

    def __init__(self, f, t0, x0, ctx, t_end, dt0, dt_max, layout, tolerance, watch, sampler, stops, on_stop, on_event):
        self.f, self.layout, self.tolerance, self.dt_max = f, layout, tolerance, dt_max
        self.watch, self.sampler, self.stops, self.on_stop, self.on_event = watch, sampler, stops, on_stop, on_event
        self.project = layout.project if layout is not None else (lambda x: x)
        self.a, self.e, self.d = [x0.new_tensor(w) for w in _A], x0.new_tensor(_E), x0.new_tensor(_D)
        self.t, self.x, self.ctx, self.t_end = t0, x0, ctx, t_end
        self.h = torch.full_like(t0, dt0)               # step the controller wants next
        self.last_ratio = torch.full_like(t0, 1e-4)
        self.k1 = torch.zeros_like(x0)
        self.stale = torch.ones_like(t0, dtype=torch.bool)  # k1 does not belong to (t, x, ctx) yet
        self.done = t0 >= t_end - _resolution(t0)
        self.steps, self.rejections, self.evaluations = torch.zeros_like(t0), torch.zeros_like(t0), 0

    def advance(self) -> None:
        """Try a step on every unfinished row; accept, cut short or reject it row by row."""
        just_after = self.t + _resolution(self.t)
        h, stop, reaches, pending = self._plan(just_after)
        if bool(self.stale.any()):
            self.k1 = torch.where(self.stale, self._rhs(just_after, self.x), self.k1)
            self.stale = torch.zeros_like(self.stale)
        t_last = torch.where(reaches, stop - _resolution(stop), self.t + h)
        step = self._try(h, t_last)
        accepted = self._judge(step)
        if not bool(accepted.any()):
            return
        theta, fired = self.watch.locate(step, accepted, t_last, self.ctx)
        self._refuse_resting_events()
        whole = theta >= 1.0
        t = torch.where(whole, torch.where(reaches, stop, self.t + h), step.time(theta))
        x = step.x1 if bool(whole.all()) else torch.where(whole, step.x1, step.state(theta))
        ended = accepted & (self.watch.ends(fired) | (t >= self.t_end - _resolution(t)))
        if self.sampler is not None:
            self.sampler.record(step, t, accepted, ended, self.ctx)
        self.t, self.x = torch.where(accepted, t, self.t), torch.where(accepted, x, self.x)
        self.k1 = torch.where(accepted, step.k[..., -1], self.k1)
        self.steps, self.done = self.steps + accepted, self.done | ended
        landed = accepted & reaches & whole & ~ended
        stops_hit = landed & (pending > just_after) & (pending <= self.t + _resolution(self.t)) if pending is not None else None
        self._handle(landed, stops_hit, fired)

    def _plan(self, just_after: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Step sizes, the next stop of each row, whether the step reaches it, and all stops."""
        stop, pending = self.t_end, None
        if self.stops is not None:
            pending = self.stops(self.t, self.ctx)
            stop = torch.minimum(stop, torch.where(pending > just_after, pending, math.inf).amin(-1, keepdim=True))
        gap = stop - self.t
        reaches = (gap <= 1.01 * self.h) & ~self.done
        # Two equal steps are better than a long one and a sliver.
        h = torch.where(reaches, gap, torch.minimum(self.h, 0.5 * gap.detach()))
        return torch.where(self.done, torch.zeros_like(h), h), stop, reaches, pending

    def _rhs(self, t: Tensor, x: Tensor) -> Tensor:
        self.evaluations += 1
        return self.f(t, x, self.ctx)

    def _try(self, h: Tensor, t_last: Tensor) -> _Step:
        """Stages of a step of length ``h``. ``t_last`` is its end, or just before it at a stop."""
        k = [self.k1]
        for c, weights in zip(_C, self.a):
            x = self.x + h * (torch.stack(k, dim=-1) @ weights)
            if len(k) == 6:
                # Projected before the last stage, which is then exactly the next step's first.
                x = self.project(x)
            k.append(self._rhs(self.t + c * h if c < 1.0 else t_last, x))
        return _Step(self.t, h, self.x, x, torch.stack(k, dim=-1), self.e, self.d, self.project)

    @torch.no_grad()
    def _judge(self, step: _Step) -> Tensor:
        """Which rows accept the step. Also sets the size of the next one."""
        ratios = self.tolerance.ratios(step)
        ratio = torch.where(ratios.isfinite(), ratios, math.inf).amax(-1, keepdim=True).clamp_min(1e-10)
        accepted, rejected = (ratio <= 1.0) & ~self.done, (ratio > 1.0) & ~self.done
        size = _SAFETY * ratio.pow(-_ALPHA)
        grown = (size * self.last_ratio.pow(_BETA)).clamp(_SHRINK, _GROW)
        proposal = step.h * torch.where(accepted, grown, size.clamp(_SHRINK, 1.0))
        # A step cut short by a stop says nothing against the size the controller wanted.
        proposal = torch.where(accepted & (step.h < self.h), torch.maximum(self.h, proposal), proposal)
        self.h = torch.where(self.done, self.h, proposal.clamp_max(self.dt_max))
        self.last_ratio = torch.where(accepted, ratio.clamp_min(1e-4), self.last_ratio)
        self.rejections = self.rejections + rejected
        underflow = rejected & (self.h < 4.0 * _resolution(self.t))
        if bool(underflow.any()):
            error = self.failure(underflow, "step size underflow")
            raise IntegrationError(f"{error}. {self._diagnose(step.k[error.row], ratios[error.row])}", error.row)
        return accepted

    def _refuse_resting_events(self) -> None:
        resting = self.watch.resting
        if bool(resting.any()):
            names = ", ".join(n for n, rests in zip(self.watch.names, resting.any(0).tolist()) if rests)
            raise self.failure(resting, f"the event function of {names} rests at exactly zero, where rounding decides when it fires; "
                                        "let it return a nonzero constant until the event applies")

    def _handle(self, landed: Tensor, stops_hit: Tensor | None, fired: Tensor) -> None:
        """Run the handlers for rows that landed on a stop or an event. Those rows restart from there."""
        just_after = self.t + _resolution(self.t)
        if bool(landed.any()):
            if self.on_stop is not None:
                x, self.ctx = self.on_stop(self.t, self.x, self.ctx, stops_hit)
                self.x = torch.where(landed, x, self.x)
            fired = fired | self.watch.jumps(just_after, self.x, self.ctx, landed)
        hit = fired.any(-1, keepdim=True)
        if bool(hit.any()):
            stuck = self.watch.log(self.t, self.x, fired)
            if bool(stuck.any()):
                raise self.failure(stuck, f"events ({', '.join(self.watch.names)}) keep firing at one instant; the handler must leave the state "
                                          "or the context so that they cannot recur at once")
            if self.on_event is not None:
                x, self.ctx = self.on_event(self.t, self.x, self.ctx, dict(zip(self.watch.names, fired.split(1, dim=-1))))
                self.x = torch.where(hit, x, self.x)
            self.done = self.done | self.watch.ends(fired)
            self.watch.restart(just_after, self.x, self.ctx, hit)
        self.stale = (landed | hit) & ~self.done

    def solution(self) -> Solution:
        samples = self.sampler.result(self.t, self.x, self.ctx) if self.sampler is not None else None
        return Solution(self.t, self.x, self.ctx, self.watch.result(self.t, self.x), samples,
                        self.steps.squeeze(-1).long(), self.rejections.squeeze(-1).long(), self.evaluations)

    # -- error messages --------------------------------------------------------------

    def failure(self, rows: Tensor, what: str) -> IntegrationError:
        """The error to raise for the first of the marked rows (B, ...)."""
        row = int(rows.nonzero()[0, 0])
        state = ", ".join(f"{v:.6g}" for v in self.x[row].tolist())
        return IntegrationError(f"{what}: row {row} at t = {float(self.t[row, 0]):.9g} s with step {float(self.h[row, 0]):.3g} s and state [{state}]", row)

    def _diagnose(self, k: Tensor, ratios: Tensor) -> str:
        """Why no step was small enough for one row, from its stage derivatives and error ratios."""
        bad = (~k.isfinite()).any(-1).nonzero().flatten().tolist()
        if bad:
            return f"The derivative of {self._names(bad)} is not finite there; check the model's inputs at this state"
        worst = self.tolerance.member[:, int(ratios.argmax())].nonzero().flatten().tolist()
        return (f"The error of {self._names(worst)} stays above the tolerance however small the step. Either the right-hand side jumps at a time or state "
                "the integrator was not told about (add a stop or an event), or the motion diverges, or the tolerance is too tight")

    def _names(self, indices: list[int]) -> str:
        """State components in words."""
        names = [f"x[{i}]" for i in range(self.x.shape[1])]
        if self.layout is not None:
            blocks = {k.lower(): v for k, v in vars(S).items() if isinstance(v, slice)} | self.layout.extra
            for block, part in blocks.items():
                names[part] = [f"{block}[{j}]" for j in range(part.stop - part.start)]
        return ", ".join(names[i] for i in indices)


class _EventWatch:
    """Evaluates the event functions along accepted steps and finds where they cross zero."""

    def __init__(self, events: Sequence[Event], t: Tensor, x: Tensor, ctx: Any):
        self.events, self.names = tuple(events), tuple(e.name for e in events)
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"event names must be unique, got {self.names}")
        self.up, self.down, self.terminal = (torch.tensor(flags, dtype=torch.bool, device=x.device) for flags in (
            [e.direction >= 0 for e in events], [e.direction <= 0 for e in events], [e.terminal for e in events]))
        self.values = self._evaluate(t + _resolution(t), x, ctx)            # (B, E) where the next step starts
        self.resting = torch.zeros_like(self.values, dtype=torch.bool)      # zero at both ends of the last step
        self.burst, self.last_time = torch.zeros_like(t), torch.full_like(t, -math.inf)
        self.entries: list[tuple[Tensor, ...]] = []

    @torch.no_grad()
    def _evaluate(self, t: Tensor, x: Tensor, ctx: Any) -> Tensor:
        """(B, E)"""
        return torch.cat([t[:, :0], *(e.fn(t, x, ctx).reshape(-1, 1) for e in self.events)], dim=-1)

    def ends(self, fired: Tensor) -> Tensor:
        return (fired & self.terminal).any(-1, keepdim=True)

    def _crossings(self, before: Tensor, after: Tensor) -> tuple[Tensor, Tensor]:
        """Rising and falling crossings, wanted ones only, between successive values (N, B, E)."""
        return (before < 0) & (after >= 0) & self.up, (before > 0) & (after <= 0) & self.down

    def locate(self, step: _Step, accepted: Tensor, t_last: Tensor, ctx: Any) -> tuple[Tensor, Tensor]:
        """Fraction of the step at which each row lands, 1 without events, and what fired there (B, E)."""
        whole, none = torch.ones_like(step.t), torch.zeros_like(self.values, dtype=torch.bool)
        if not self.events:
            return whole, none
        with torch.no_grad():
            inner = [self._evaluate(step.time(n), step.state(n), ctx) for n in _INNER_NODES]
            end = self._evaluate(t_last, step.x1, ctx)
            g, nodes = self._add_extremum(step, torch.stack([self.values, *inner, end]), ctx)
            self.resting = accepted & (self.values == 0) & (end == 0)
            self.values = torch.where(accepted, end, self.values)
            rise, fall = self._crossings(g[:-1], g[1:])
            found = (rise | fall) & accepted
            if not bool(found.any()):
                return whole, none
            width = _resolution(step.t).clamp_min(_EVENT_TOL) / torch.where(accepted, step.h, 1.0)
            first = found.long().argmax(0, keepdim=True)
            pick = lambda a: a.gather(0, first).squeeze(0)  # noqa: E731
            at = self._bisect(step, pick(nodes[:-1]), pick(nodes[1:]), pick(rise), found.any(0), width, ctx)
            # Everything within the time tolerance of the first event happens at one instant.
            fired = at.isfinite() & (at <= at.amin(-1, keepdim=True) + width)
            theta = torch.where(fired, at, -math.inf).amax(-1, keepdim=True)
            theta = torch.where(fired.any(-1, keepdim=True) & (theta < 1.0 - width), theta, whole)
        if torch.is_grad_enabled() and step.x1.requires_grad:
            theta = self._attach_gradient(step, theta, fired, ctx)
        return theta, fired

    def _add_extremum(self, step: _Step, g: Tensor, ctx: Any) -> tuple[Tensor, Tensor]:
        """Values (N, B, E) and their fractions of the step, with one more node where a function may dip through zero and back.

        The parabola through three neighbouring values predicts such a dip; the function is
        then evaluated at its vertex. This finds both crossings of a grazing pass.
        """
        nodes = g.new_tensor((0.0, *_INNER_NODES, 1.0)).reshape(-1, 1, 1).expand_as(g)
        a, m, b = g[:-2], g[1:-1], g[2:]
        slope, bend = 0.5 * (b - a), a - 2.0 * m + b
        offset = -slope / bend
        dips = (a * m >= 0) & (m * b >= 0) & (m * (m + 0.5 * slope * offset) < 0) & (offset.abs() < 1.0)
        if not bool(dips.any()):
            return g, nodes
        vertex = (nodes[1:-1] + offset * _INNER_NODES[0]).gather(0, dips.long().argmax(0, keepdim=True))
        vertex = torch.where(dips.any(0), vertex, 1.0)
        extra = [e.fn(step.time(v), step.state(v), ctx).reshape(-1, 1) for e, v in zip(self.events, vertex[0].split(1, dim=-1))]
        nodes, order = torch.cat([nodes, vertex]).sort(dim=0, stable=True)
        return torch.cat([g, torch.cat(extra, dim=-1).unsqueeze(0)]).gather(0, order), nodes

    def _bisect(self, step: _Step, low: Tensor, high: Tensor, rises: Tensor, found: Tensor, width: Tensor, ctx: Any) -> Tensor:
        """Crossing in each bracket (B, E), taken on its far side so that it has just happened; inf if none."""
        columns = []
        for i, event in enumerate(self.events):
            lo, hi, up, mine = (a[:, i:i + 1] for a in (low, high, rises, found))
            while bool((wide := mine & (hi - lo > width)).any()):
                mid = 0.5 * (lo + hi)
                g = event.fn(step.time(mid), step.state(mid), ctx).reshape(-1, 1)
                past = torch.where(up, g >= 0, g <= 0)
                lo, hi = torch.where(wide & ~past, mid, lo), torch.where(wide & past, mid, hi)
            columns.append(torch.where(mine, hi, math.inf))
        return torch.cat(columns, dim=-1)

    def _attach_gradient(self, step: _Step, theta: Tensor, fired: Tensor, ctx: Any) -> Tensor:
        """Same value, but its derivative follows the event: d(theta) = -dg / (dg/dtheta)."""
        lead = fired & (fired.cumsum(-1) == 1)      # the first event listed speaks for simultaneous ones
        for i, event in enumerate(self.events):
            mine = lead[:, i:i + 1] & (theta < 1.0)
            if not bool(mine.any()):
                continue
            at = theta.detach().requires_grad_()
            g = event.fn(step.time(at), step.state(at), ctx).reshape(-1, 1)
            slope, = torch.autograd.grad(g.sum(), at, retain_graph=True, allow_unused=True) if g.requires_grad else (None,)
            if slope is not None:   # None for a switch such as torch.where(z > 10, 1, -1)
                # At a tangency the event time has no derivative; leave it constant there.
                theta = theta - (g - g.detach()) / torch.where(mine & (slope != 0), slope, math.inf)
        return theta

    def jumps(self, t: Tensor, x: Tensor, ctx: Any, landed: Tensor) -> Tensor:
        """Functions that changed sign across a stop, e.g. thrust minus weight at ignition, have crossed zero."""
        after = self._evaluate(t, x, ctx)
        rise, fall = self._crossings(self.values, after)
        self.values = torch.where(landed, after, self.values)
        return (rise | fall) & landed

    def log(self, t: Tensor, x: Tensor, fired: Tensor) -> Tensor:
        """Note what fired. Returns the rows (B, 1) in which events keep firing without time passing."""
        row, index = fired.nonzero(as_tuple=True)
        self.entries.append((row, index, t[row, 0], x[row]))
        now, hit = t.detach(), fired.any(-1, keepdim=True)
        self.burst = torch.where(hit, torch.where(now - self.last_time < 1e-6, self.burst + 1.0, 0.0), self.burst)
        self.last_time = torch.where(hit, now, self.last_time)
        return self.burst >= _BURST

    def restart(self, t: Tensor, x: Tensor, ctx: Any, hit: Tensor) -> None:
        """Take the values afresh after ``on_event``. A sign change made by the handler is not a crossing."""
        self.values = torch.where(hit, self._evaluate(t, x, ctx), self.values)

    def result(self, t: Tensor, x: Tensor) -> EventLog:
        nothing = torch.zeros(0, dtype=torch.long, device=t.device)
        row, index, time, state = (torch.cat(c) for c in zip((nothing, nothing, t[:0, 0], x[:0]), *self.entries))
        return EventLog(self.names, row, index, time, state, x.shape[0])


class _Sampler:
    """Collects uniform-rate output while the integration runs."""

    def __init__(self, t0: Tensor, period: float, observe: Callable[[Tensor, Tensor, Any], Tensor] | None):
        self.t0, self.period, self.observe = t0, period, observe
        self.count = torch.zeros_like(t0)       # samples taken so far
        self.records: list[tuple[Tensor, ...]] = []

    def record(self, step: _Step, t: Tensor, accepted: Tensor, ended: Tensor, ctx: Any) -> None:
        """Record the output instants a step to ``t`` covers: its start but not its end, unless the row ends there."""
        close = _resolution(t)
        until = torch.where(ended, t + close, t - close)
        while True:
            at = self.t0 + self.count * self.period
            due = accepted & (at < until)
            if not bool(due.any()):
                return
            theta = torch.where(due, (at - step.t) / torch.where(due, step.h, 1.0), 0.0).clamp(0.0, 1.0)
            x = step.state(theta)
            row = due.nonzero()[:, 0]
            seen = self.observe(at, x, ctx)[row] if self.observe is not None else x[row, :0]
            self.records.append((self.count[row, 0].long(), row, x[row], seen))
            self.count = self.count + due

    def result(self, t: Tensor, x: Tensor, ctx: Any) -> Samples:
        """Samples on the common grid; rows that ended early are filled up with their final state."""
        n = int(self.count.max())
        clock = torch.arange(n, dtype=t.dtype, device=t.device).unsqueeze(-1)
        final = self.observe(t, x, ctx) if self.observe is not None else x[:, :0]
        x, seen = x.expand(n, *x.shape), final.expand(n, *final.shape)
        if self.records:
            index, row, states, extras = (torch.cat(c) for c in zip(*self.records))
            x, seen = x.index_put((index, row), states), seen.index_put((index, row), extras)
        return Samples(self.t0.T + clock * self.period, x, seen, clock < self.count.T)
