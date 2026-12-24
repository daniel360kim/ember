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
from functools import cached_property, lru_cache
from typing import Any, Callable, Protocol, Sequence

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


@dataclass(frozen=True)
class Method:
    """An explicit Runge-Kutta method whose last stage is the derivative at the end of the step."""

    nodes: tuple[float, ...]                    # of stage 2 and those after it
    weights: tuple[tuple[float, ...], ...]      # of the earlier stages in each of these; the last row is the solution
    error: tuple[float, ...]                    # of all stages in the error estimate; zeros if there is none
    quartic: tuple[float, ...]                  # of all stages in the quartic term of the continuous extension


DOPRI5 = Method(_C, _A, _E, _D)
#: The classic method. It cannot tell its error, so every step is ``dt_max`` long.
RK4 = Method((1 / 2, 1 / 2, 1.0, 1.0), ((1 / 2,), (0.0, 1 / 2), (0.0, 0.0, 1.0), (1 / 6, 1 / 3, 1 / 3, 1 / 6)), (0.0,) * 5, (0.0,) * 5)


# Step controller, the defaults of DOPRI5.
_SAFETY, _SHRINK, _GROW, _BETA = 0.9, 0.2, 10.0, 0.04
_ALPHA = 0.2 - 0.75 * _BETA

_EVENT_TOL = 1e-9    # s, width of the final bracket around an event
_INNER_NODES = (0.25, 0.5, 0.75)  # where event functions are checked inside a step, evenly spaced
_BURST = 20          # events in a row, each within 1 us of the last, that count as stuck
_AT_ONCE = 64        # samples per row taken from a step together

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
    for the liftoff itself watch "travel minus a millimetre": on the pad a swinging motor moves
    the CG by microns.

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
    """Uniform-rate output on a grid that starts at each row's ``t0``, or at ``sample_from``.

    It is kept as a list, in which rows that ended early take no space, and laid out on the grid
    when asked for ``t``, ``x``, ``observed`` or ``alive``.
    """

    first: Tensor           # (B, 1) s, time of the first sample
    period: float           # s
    index: Tensor           # (S,) position on the grid
    row: Tensor             # (S,)
    states: Tensor          # (S, n)
    extras: Tensor          # (S, m) what ``observe`` returned, m = 0 without it
    count: Tensor           # (B, 1) samples of each row
    final: tuple[Tensor, Tensor]    # (B, n) and (B, m), at the end of each row

    @property
    def times(self) -> Tensor:
        """(S,) s"""
        return self.first[self.row, 0] + self.index.to(self.first) * self.period

    @cached_property
    def _clock(self) -> Tensor:
        return torch.arange(int(self.count.max()), dtype=self.first.dtype, device=self.first.device).unsqueeze(-1)

    @cached_property
    def t(self) -> Tensor:
        """(N, B) s"""
        return self.first.T + self._clock * self.period

    @cached_property
    def x(self) -> Tensor:
        """(N, B, n); rows that have ended repeat their final state."""
        return self._laid_out(self.states, self.final[0])

    @cached_property
    def observed(self) -> Tensor:
        """(N, B, m)"""
        return self._laid_out(self.extras, self.final[1])

    @cached_property
    def alive(self) -> Tensor:
        """(N, B) bool, false once a row has ended."""
        return self._clock < self.count.T

    def _laid_out(self, values: Tensor, final: Tensor) -> Tensor:
        return final.expand(len(self._clock), *final.shape).index_put((self.index, self.row), values)


@dataclass
class Solution:
    t: Tensor               # (B, 1) s, where each row ended
    x: Tensor               # (B, n) state there, after any handler
    ctx: Any
    events: EventLog
    samples: Samples | None
    steps: Tensor           # (B,) accepted steps
    rejections: Tensor      # (B,) rejected steps
    evaluations: int        # calls of the right-hand side, each on the whole batch; what a shortcut does counts as many as its slowest row needs


class Shortcut(Protocol):
    """Takes rows through many steps at once, like ``sim.native.NativeLeg``."""

    def fly(self, run: "_Run") -> "Landing | None":
        """Move every unfinished row of ``run`` to where Python has to deal with something, as if by :meth:`_Run.step`. None if it cannot (yet)."""


@dataclass
class Landing:
    """Why a :class:`Shortcut` has handed rows back. Those without any mark can go on where they are."""

    landed: Tensor          # (B, 1) bool, on a stop that a handler has to see
    hit: Tensor             # (B, K) bool, which of the stops these are
    fired: Tensor           # (B, E) bool, events that have just happened
    ended: Tensor           # (B, 1) bool, at the end of the integration or on a terminal event
    odd: Tensor             # (B, 1) bool, where the next step has to be taken in Python, because something is wrong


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
    sample_from: Tensor | float | None = None,
    observe: Callable[[Tensor, Tensor, Any], Tensor] | None = None,
    max_steps: int = 1_000_000,
    method: Method = DOPRI5,
    shortcut: Shortcut | None = None,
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
            at different times. Rows that have ended are still evaluated and ignored. If ``f``
            has a method ``run(function, inputs, ctx, **structure)``, whole steps go through
            that. It has to return what ``function(lambda t, x: f(t, x, ctx), *inputs, **structure)``
            does, and may be faster at it, like ``CompiledPlant.run``.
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
            say a chute set for 150 m after an apogee at 120 m, it has to act on that itself. So
            it does if it sets a stop to the present instant, say a chute without any delay.
        stops: ``(t, ctx) -> (B, K)`` instants, K >= 1, at which ``f`` may jump. Past ones are
            ignored, so fixed times can be returned as they are; see also :func:`next_tick`.
        on_stop: ``(t, x, ctx, hit) -> (x, ctx)`` with ``hit`` (B, K) marking the instants just
            reached. It runs before ``on_event`` and not for rows that have ended. Every stop
            later than ``t0`` is reported exactly once.
        sample_dt: spacing of the output samples, s; None for no samples.
        sample_from: instant of the first sample, one value or one per row, not before ``t0``.
        observe: ``(t, x, ctx) -> (B, m)`` recorded with every sample, for quantities that
            live in the context.
        max_steps: give up after this many trial steps.
        method: ``DOPRI5``, or ``RK4`` for fixed steps of ``dt_max``, whatever the tolerance.
        shortcut: does many steps at once where it can. It must come to the same results.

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
    finest = 50.0 * torch.finfo(x0.dtype).eps
    if rtol < finest and any(method.error):
        raise ValueError(f"rtol={rtol:g} is below what {x0.dtype} can resolve; use at least {finest:.2g} or integrate in float64")
    x0 = layout.project(x0) if layout is not None else x0
    watch = _EventWatch(events, t0, x0, ctx)
    sampler = _Sampler(t0 if sample_from is None else _column(sample_from, x0), sample_dt, observe) if sample_dt is not None else None
    run = _Run(f, t0, x0, ctx, t_end, min(dt0, dt_max), (rtol, atol, dt_max), layout, watch, sampler, stops, on_stop, on_event, method)
    while not bool(run.done.all()):
        if bool((exhausted := ~run.done & (run.tries >= max_steps)).any()):
            raise run.failure(exhausted, f"no end after {max_steps} steps")
        landing = shortcut.fly(run) if shortcut is not None else None
        if landing is None:
            run.step()
        else:
            run.land(landing)
    return run.solution()


# --- implementation -------------------------------------------------------------------------


def _resolution(t: Tensor) -> Tensor:
    """Instants closer than this many seconds are the same instant: a few rounding errors of the clock."""
    return 16.0 * torch.finfo(t.dtype).eps * t.detach().abs().clamp_min(1.0)


def _ahead(t: Tensor, pending: Tensor) -> tuple[Tensor, Tensor]:
    """Just after ``t``, and the first of the instants ``pending`` (B, K) that is later than that, infinite if there is none."""
    just_after = t + _resolution(t)
    return just_after, torch.where(pending > just_after, pending, math.inf).amin(-1, keepdim=True)


def _column(value: Tensor | float, like: Tensor) -> Tensor:
    """One value, or one per row, as a (B, 1) tensor."""
    v = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    return v.reshape(-1, 1).expand(like.shape[0], 1)


@lru_cache(maxsize=32)
def _constants(method: Method, layout: StateLayout | None, n: int, dtype: torch.dtype, device: torch.device) -> tuple[Any, ...]:
    """Weights of the stages, of the error estimate and of the quartic term; which of the ``n`` state components
    make up each physical quantity (n, quantities); and the typical size of these."""
    parts = [(slice(i, i + 1), 1.0) for i in range(n)]
    if layout is not None:
        parts = [*_TYPICAL, *parts[S.BASE:]]
    with torch.inference_mode(False):       # the tensors outlive this call and may meet autograd later
        member = torch.zeros(n, len(parts), dtype=dtype, device=device)
        for column, (part, _) in enumerate(parts):
            member[part, column] = 1.0
        weights = [member.new_tensor(w) for w in method.weights]
        return weights, member.new_tensor(method.error), member.new_tensor(method.quartic), member, member.new_tensor([size for _, size in parts])


def _error_ratios(error: Tensor, x0: Tensor, x1: Tensor, rtol: Tensor, atol: Tensor, member: Tensor, typical: Tensor) -> Tensor:
    """Error of a step over the allowed error (B, quantities), at most 1 where it is accurate enough."""
    length = torch.maximum(x0**2 @ member, x1**2 @ member).sqrt()
    return (error**2 @ member).sqrt() / (atol * typical + rtol * length)


def _between(theta: Tensor | float, x0: Tensor, x1: Tensor, r2: Tensor, r3: Tensor, r4: Tensor) -> Tensor:
    """The continuous extension at the fraction ``theta`` of a step, fourth-order accurate."""
    s = 1.0 - theta
    return x0 + theta * (x1 - x0 + s * (r2 + theta * (r3 + s * r4)))


def _attempt(
    f: Callable[[Tensor, Tensor], Tensor], t: Tensor, x: Tensor, k1: Tensor, stop: Tensor, wanted: Tensor, last_ratio: Tensor, active: Tensor,
    rtol: Tensor, atol: Tensor, dt_max: Tensor, *, method: Method, layout: StateLayout | None, inside: tuple[float, ...],
) -> tuple[Tensor, ...]:
    """Everything about a trial step that needs no callback: its length, its stages, the verdict, the length of the next one.

    It consists of torch operators on (B, k) tensors, so that native code can take it over whole.
    The inputs are the instant each row must not step across, the step the controller wants, the
    error ratio of the last accepted step, and 1 for rows that have not ended, else 0. ``inside``
    are fractions of the step at which the state is wanted, too. See :class:`_Step` for the results.
    """
    weights, error_weights, quartic_weights, member, typical = _constants(method, layout, x.shape[1], x.dtype, x.device)
    project = layout.project if layout is not None else (lambda x: x)
    gap = stop - t
    reaches = gap <= 1.01 * wanted
    # Two equal steps are better than a long one and a sliver.
    h = torch.where(active > 0.5, torch.where(reaches, gap, torch.minimum(wanted, 0.5 * gap.detach())), 0.0)
    end = torch.where(reaches, stop, t + h)
    slack = _resolution(end)
    before_end = torch.where(reaches, end - slack, end)

    stages = [k1]
    for c, w in zip(method.nodes, weights):
        y = x + h * (torch.stack(stages, dim=-1) @ w)
        if len(stages) == len(weights):
            y = project(y)      # before the last stage, which is then exactly the next step's first
        stages.append(f(t + c * h if c < 1.0 else before_end, y))
    k = torch.stack(stages, dim=-1)
    r2 = h * k1 - (y - x)
    r3 = y - x - h * stages[-1] - r2
    r4 = h * (k @ quartic_weights)
    states = [project(_between(theta, x, y, r2, r3, r4)) for theta in inside]

    with torch.no_grad():
        ratios = _error_ratios(h * (k @ error_weights), x, y, rtol, atol, member, typical)
        sound = torch.cat([ratios, y, stages[-1]], dim=-1).isfinite().all(-1, keepdim=True)     # a method without an error estimate can still diverge
        ratio = torch.where(sound, ratios.amax(-1, keepdim=True).clamp_min(1e-10), math.inf)
        good = ratio <= 1.0
        size = _SAFETY * ratio.pow(-_ALPHA)
        proposal = h * torch.where(good, (size * last_ratio.pow(_BETA)).clamp(_SHRINK, _GROW), size.clamp(_SHRINK, 1.0))
        # A step cut short by a stop says nothing against the size the controller wanted.
        proposal = torch.where(good & (h < wanted), torch.maximum(wanted, proposal), proposal)
        next_wanted = torch.where(active > 0.5, torch.minimum(proposal, dt_max), wanted)
        next_ratio = torch.where(good, ratio.clamp_min(1e-4), last_ratio)
    return h, end, before_end, slack, reaches.to(x.dtype), y, stages[-1], r2, r3, r4, ratio, next_wanted, next_ratio, *states


def _stride(f: Any, *inputs: Tensor, **structure: Any) -> tuple[Tensor, ...]:
    """What :func:`_attempt` returns, then everything that the plant says at the end of the step. For ``CompiledPlant.native``."""
    return (*_attempt(f, *inputs, **structure), *f.everything)


class _Step:
    """A trial step of every row, with its continuous extension.

    ``end`` is where it leads to if no event cuts it short, and ``before_end`` the same but just
    before the jump if a stop is there. ``slack`` is the resolution of the clock at that time.
    """

    def __init__(self, t: Tensor, x0: Tensor, results: Sequence[Tensor], project: Callable[[Tensor], Tensor]):
        self.t, self.x0, self.project = t, x0, project
        self.h, self.end, self.before_end, slack, reaches, self.x1, self.last, *self._bend, ratio, wanted, last_ratio = results[:13]
        self.slack, self.reaches, self.ratio, self.next_wanted, self.next_ratio = slack.detach(), reaches > 0.5, ratio.detach(), wanted.detach(), last_ratio.detach()
        self.inside = results[13:]

    def time(self, theta: Tensor | float) -> Tensor:
        return self.t + theta * self.h

    def state(self, theta: Tensor | float) -> Tensor:
        """State (B, n) at one fraction of the step for each row."""
        return self.project(_between(theta, self.x0, self.x1, *self._bend))

    def states(self, theta: Tensor) -> Tensor:
        """States (B, m, n) at ``m`` fractions of the step for each row, (B, m)."""
        x = _between(theta.unsqueeze(-1), *(v.unsqueeze(1) for v in (self.x0, self.x1, *self._bend)))
        return self.project(x.flatten(0, 1)).unflatten(0, theta.shape)


class _Run:
    """An integration in progress. Tensors have one entry per row."""

    def __init__(self, f, t0, x0, ctx, t_end, dt0, limits, layout, watch, sampler, stops, on_stop, on_event, method):
        self.f, self.layout, self.method = f, layout, method
        self.watch, self.sampler, self.stops, self.on_stop, self.on_event = watch, sampler, stops, on_stop, on_event
        self.project = layout.project if layout is not None else (lambda x: x)
        self.structure = dict(method=method, layout=layout, inside=_INNER_NODES if watch.events else ())
        self.limits = [torch.full_like(t0, v) for v in limits]      # rtol, atol, dt_max
        self.t, self.x, self.ctx, self.t_end = t0, x0, ctx, t_end
        self.wanted = torch.full_like(t0, dt0)          # step the controller wants next, s
        self.last_ratio = torch.full_like(t0, 1e-4)
        self.k1 = torch.zeros_like(x0)
        self.stale: Tensor | None = torch.ones_like(t0, dtype=torch.bool)   # rows whose k1 does not belong to (t, x, ctx) yet
        self.done = torch.zeros_like(self.stale)
        self.steps, self.tries, self.evaluations = torch.zeros_like(t0), torch.zeros_like(t0), 0
        self._finish(t0 >= t_end - _resolution(t0))

    def _finish(self, rows: Tensor) -> None:
        self.done = self.done | rows
        self.active = (~self.done).to(self.t.dtype)

    def land(self, landing: Landing) -> None:
        """Go on from where a shortcut has taken the rows."""
        if bool(landing.ended.any()):
            self._finish(landing.ended)
        if bool(landing.landed.any()):
            self._handle(landing.landed, landing.hit, landing.fired)
        elif bool(landing.fired.any()):
            self._handle(None, None, landing.fired)
        if bool(landing.odd.any()):
            waiting, last_ratio = ~(self.done | landing.odd), self.last_ratio
            self._finish(waiting)
            self.step()
            self.last_ratio = torch.where(waiting, last_ratio, self.last_ratio)
            self.done = self.done & ~waiting
            self._finish(torch.zeros_like(waiting))

    def step(self) -> None:
        """Try a step on every unfinished row; accept, cut short or reject it row by row."""
        pending = self.stops(self.t, self.ctx) if self.stops is not None else self.t_end
        just_after, stop = _ahead(self.t, pending)
        step = self._try(just_after, torch.minimum(self.t_end, stop))
        accepted = (step.ratio <= 1.0) & ~self.done
        self.wanted, self.last_ratio, self.tries = step.next_wanted, step.next_ratio, self.tries + self.active
        everyone = bool(accepted.all())     # the usual case, in which nothing has to be merged row by row
        if not everyone:
            self._refuse_underflow(accepted)
            if not bool(accepted.any()):
                return
        t, x, whole, fired = step.end, step.x1, accepted, None
        if (landing := self.watch.locate(step, accepted, self.ctx)) is not None:
            theta, fired = landing
            whole = theta >= 1.0
            t, x = torch.where(whole, t, step.time(theta)), torch.where(whole, x, step.state(theta))
        self._refuse_resting_events()
        ended = accepted & (t >= self.t_end - step.slack)
        if fired is not None:
            ended = ended | self.watch.ends(fired)
        if self.sampler is not None:
            self.sampler.record(step, t, accepted, ended, self.ctx)
        merge = lambda new, old: new if everyone else torch.where(accepted, new, old)  # noqa: E731
        self.t, self.x, self.k1 = merge(t, self.t), merge(x, self.x), merge(step.last, self.k1)
        self.steps = self.steps + accepted
        if bool(ended.any()):
            self._finish(ended)
        landed = accepted & whole & step.reaches & ~self.done
        if self.stops is not None and bool(landed.any()):
            self._handle(landed, landed & (pending > just_after) & (pending <= self.t + step.slack), fired)
        elif fired is not None:
            self._handle(None, None, fired)

    def _rhs(self, t: Tensor, x: Tensor) -> Tensor:
        self.evaluations += 1
        return self.f(t, x, self.ctx)

    def _try(self, just_after: Tensor, stop: Tensor) -> _Step:
        """A step from here toward the next ``stop`` of each row."""
        if self.stale is not None:
            self.k1 = torch.where(self.stale, self._rhs(just_after, self.x), self.k1)
            self.stale = None
        self.tried = self.t, self.x, self.k1, stop, self.wanted, self.last_ratio, self.active, *self.limits
        if hasattr(self.f, "run"):
            self.evaluations += len(self.method.nodes)
            results = self.f.run(_attempt, self.tried, self.ctx, **self.structure)
        else:
            results = _attempt(self._rhs, *self.tried, **self.structure)
        return _Step(self.t, self.x, results, self.project)

    def _refuse_underflow(self, accepted: Tensor) -> None:
        underflow = ~accepted & ~self.done & (self.wanted < 4.0 * _resolution(self.t))
        if bool(underflow.any()):
            error = self.failure(underflow, "step size underflow")
            raise IntegrationError(f"{error}. {self._diagnose(error.row)}", error.row)

    def _refuse_resting_events(self) -> None:
        resting = self.watch.resting
        if resting is not None and bool(resting.any()):
            names = ", ".join(n for n, rests in zip(self.watch.names, resting.any(0).tolist()) if rests)
            raise self.failure(resting, f"the event function of {names} rests at exactly zero, where rounding decides when it fires; "
                                        "let it return a nonzero constant until the event applies")

    def _handle(self, landed: Tensor | None, stops_hit: Tensor | None, fired: Tensor | None) -> None:
        """Run the handlers for rows that landed on a stop or an event. Those rows restart from there."""
        just_after = self.t + _resolution(self.t)
        if landed is not None:
            if self.on_stop is not None:
                x, self.ctx = self.on_stop(self.t, self.x, self.ctx, stops_hit)
                self.x = torch.where(landed, x, self.x)
            jumped = self.watch.jumps(just_after, self.x, self.ctx, landed)
            fired = jumped if fired is None else fired | jumped
        hit = fired.any(-1, keepdim=True)
        if bool(hit.any()):
            stuck = self.watch.log(self.t, self.x, fired)
            if bool(stuck.any()):
                raise self.failure(stuck, f"events ({', '.join(self.watch.names)}) keep firing at one instant; the handler must leave the state "
                                          "or the context so that they cannot recur at once")
            if self.on_event is not None:
                x, self.ctx = self.on_event(self.t, self.x, self.ctx, dict(zip(self.watch.names, fired.split(1, dim=-1))))
                self.x = torch.where(hit, x, self.x)
            self._finish(self.watch.ends(fired))
            self.watch.restart(just_after, self.x, self.ctx, hit)
        elsewhere = (hit if landed is None else landed | hit) & ~self.done
        self.stale = elsewhere if self.stale is None else self.stale | elsewhere

    def solution(self) -> Solution:
        samples = self.sampler.result(self.t, self.x, self.ctx) if self.sampler is not None else None
        return Solution(self.t, self.x, self.ctx, self.watch.result(self.t, self.x), samples,
                        self.steps.squeeze(-1).long(), (self.tries - self.steps).squeeze(-1).long(), self.evaluations)

    # -- error messages --------------------------------------------------------------

    def failure(self, rows: Tensor, what: str) -> IntegrationError:
        """The error to raise for the first of the marked rows (B, ...)."""
        row = int(rows.nonzero()[0, 0])
        state = ", ".join(f"{v:.6g}" for v in self.x[row].tolist())
        return IntegrationError(f"{what}: row {row} at t = {float(self.t[row, 0]):.9g} s with step {float(self.wanted[row, 0]):.3g} s and state [{state}]", row)

    @torch.no_grad()
    def _diagnose(self, row: int) -> str:
        """Why no step was small enough for one row. Repeats the last one to see its stages."""
        stages = [self.k1]

        def f(t: Tensor, x: Tensor) -> Tensor:
            stages.append(self._rhs(t, x))
            return stages[-1]

        step = _Step(self.t, self.x, _attempt(f, *self.tried, **self.structure), self.project)
        k = torch.stack(stages, dim=-1)
        bad = (~k[row].isfinite()).any(-1).nonzero().flatten().tolist()
        if bad:
            return f"The derivative of {self._names(bad)} is not finite there; check the model's inputs at this state"
        _, error_weights, _, member, typical = _constants(self.method, self.layout, self.x.shape[1], self.x.dtype, self.x.device)
        ratios = _error_ratios(step.h * (k @ error_weights), self.x, step.x1, *self.limits[:2], member, typical)
        worst = member[:, int(ratios[row].argmax())].nonzero().flatten().tolist()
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


def _clear_of_zero(g: Any) -> Any:
    """Which of the functions (N, B, E), an array or a tensor, cannot have touched zero between their values: all have the same sign,
    and none is so close to zero that the parabola through it and its neighbours could reach it."""
    return ((g > 0).all(0) | (g < 0).all(0)) & (abs(g[1:-1]) >= 0.25 * abs(g[2:] - g[:-2])).all(0)


class _EventWatch:
    """Evaluates the event functions along accepted steps and finds where they cross zero."""

    def __init__(self, events: Sequence[Event], t: Tensor, x: Tensor, ctx: Any):
        self.events, self.names = tuple(events), tuple(e.name for e in events)
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"event names must be unique, got {self.names}")
        self.up, self.down, self.terminal = (torch.tensor(flags, dtype=torch.bool, device=x.device) for flags in (
            [e.direction >= 0 for e in events], [e.direction <= 0 for e in events], [e.terminal for e in events]))
        self.values = self._evaluate(t + _resolution(t), x, ctx)            # (B, E) where the next step starts
        self.resting: Tensor | None = None      # (B, E) zero at both ends of the last step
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

    def locate(self, step: _Step, accepted: Tensor, ctx: Any) -> tuple[Tensor, Tensor] | None:
        """Fraction of the step at which each row lands, and what fired there (B, E), or None if nothing did."""
        self.resting = None
        if not self.events:
            return None
        with torch.no_grad():
            inner = [self._evaluate(step.time(n), x, ctx) for n, x in zip(_INNER_NODES, step.inside)]
            end = self._evaluate(step.before_end, step.x1, ctx)
            g = torch.stack([self.values, *inner, end])
            if _clear_of_zero(g.cpu().numpy()).all():       # numpy takes a fraction of torch's time for so few numbers
                self.values = torch.where(accepted, end, self.values)
                return None
            self.resting = accepted & (self.values == 0) & (end == 0)
            self.values = torch.where(accepted, end, self.values)
            g, nodes = self._add_extremum(step, g, ctx)
            rise, fall = self._crossings(g[:-1], g[1:])
            found = (rise | fall) & accepted
            if not bool(found.any()):
                return None
            width = step.slack.clamp_min(_EVENT_TOL) / torch.where(accepted, step.h, 1.0)
            first = found.long().argmax(0, keepdim=True)
            pick = lambda a: a.gather(0, first).squeeze(0)  # noqa: E731
            at = self._bisect(step, pick(nodes[:-1]), pick(nodes[1:]), pick(rise), found.any(0), width, ctx)
            # Everything within the time tolerance of the first event happens at one instant.
            fired = at.isfinite() & (at <= at.amin(-1, keepdim=True) + width)
            theta = torch.where(fired, at, -math.inf).amax(-1, keepdim=True)
            theta = torch.where(fired.any(-1, keepdim=True) & (theta < 1.0 - width), theta, 1.0)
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

    def __init__(self, first: Tensor, period: float, observe: Callable[[Tensor, Tensor, Any], Tensor] | None):
        self.first, self.period, self.observe = first, period, observe
        self.count = torch.zeros_like(first)    # samples taken so far
        self.next = first                       # time of the next one, s
        self.records: list[tuple[Tensor, ...]] = []

    def record(self, step: _Step, t: Tensor, accepted: Tensor, ended: Tensor, ctx: Any) -> None:
        """Record the output instants a step to ``t`` covers: its start but not its end, unless the row ends there."""
        until = torch.where(ended, t + step.slack, t - step.slack)
        while (ahead := float(torch.where(accepted, until - self.next, 0.0).detach().max())) > 0.0:
            offsets = torch.arange(min(int(ahead / self.period) + 1, _AT_ONCE), dtype=t.dtype, device=t.device)
            at = self.first + (self.count + offsets) * self.period      # (B, m)
            due = accepted & (at < until)
            theta = torch.where(due, (at - step.t) / torch.where(accepted, step.h, 1.0), 0.0).clamp(0.0, 1.0)
            x = step.states(theta)
            seen = x[..., :0] if self.observe is None else torch.stack([self.observe(at[:, j:j + 1], x[:, j], ctx) for j in range(len(offsets))], dim=1)
            row, j = due.nonzero(as_tuple=True)
            self.add(self.count + due.sum(-1, keepdim=True), (self.count[row, 0] + offsets[j]).long(), row, x[row, j], seen[row, j])

    def add(self, count: Tensor, *records: Tensor) -> None:
        """Take over samples, given by position on the grid (S,), row, state and observation. ``count`` (B, 1) are those of each row by now."""
        self.records.append(records)
        self.count, self.next = count, self.first + count * self.period

    def result(self, t: Tensor, x: Tensor, ctx: Any) -> Samples:
        final = x, self.observe(t, x, ctx) if self.observe is not None else x[:, :0]
        nothing = torch.zeros(0, dtype=torch.long, device=t.device)
        columns = zip((nothing, nothing, *(v[:0] for v in final)), *self.records)
        return Samples(self.first, self.period, *(torch.cat(c) for c in columns), self.count, final)
