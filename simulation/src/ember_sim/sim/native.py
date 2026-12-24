"""Whole stretches of a leg in native code.

:func:`~ember_sim.sim.adaptive.integrate` takes one step of all rockets at a time and comes back to Python after each
of them, to look for events, record samples and run the flight computer. For a rocket or two hundred that costs several
times what the physics do. Here a driver in C++ (``native.cpp``) goes through these motions, for every rocket at its own
pace and on several threads, until something happens that Python has to deal with: a motor lights, a canopy opens, an
event is found, the leg is over.

There is no equation in the driver. Whatever it calculates comes from the Python functions of the reference path,
recorded by ``dynamics.compiled``: the stages and the error of a step (``adaptive._attempt``), the continuous extension,
the event functions, the stops, the tick of the flight computer. Only the bookkeeping is written twice, and both ways
of doing it take the same decisions, so results agree to rounding errors, which the integrator turns into something far
below its tolerance.

A leg is flown like this as soon as its code is there. Until then the reference path does it. If only the control tick cannot
be recorded, because the controller searches for a plan, only that stays in Python. Software that is not made of torch, such
as the firmware, is called from here (``dynamics.compiled.call_rows``).
"""

from __future__ import annotations

import ctypes
import hashlib
import time
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from ..core.state import StateLayout
from ..dynamics.compiled import CompiledFunctions, CompiledPlant, CompiledSource, assembler, flatten, held, threads
from .adaptive import _EVENT_TOL, _INNER_NODES, Event, Landing, Method, _ahead, _between, _clear_of_zero, _Run, _stride

_PATIENCE = 0.25        # s after which the driver comes back in any case, for a look at the time or the stop button
_POLL = 0.05            # s between looks for code that is being built
_MOST_EVENTS = 64       # in one leg
# The end of a rocket's line and the beginning of its flags, in the order of native.cpp.
_SCALARS = ("wanted", "last_ratio", "t_end", "rtol", "atol", "dt_max", "first_sample", "taken", "steps", "tries", "stale")
_FLAGS = ("active", "landed", "ended", "odd")
FOR_PYTHON, QUIET, MARKED, TICK = range(4)      # what a stop is to the driver; at a marked one it leaves a sample

_FOLDER = Path(__file__).parent
_DRIVER = (_FOLDER / "native.cpp").read_text()
#: Stands for the code of everything that is recorded here and in ``sim.flight``.
SOURCES = [hashlib.sha256(file.read_bytes()).digest()
           for part in ("sim", "control", "estimation", "sensors") for file in sorted((_FOLDER.parent / part).glob("*.py"))]


class Laws(Protocol):
    """What the integrator asks for during a leg, as functions of time, state and context and of the numbers in this module.

    They consist of torch operators and do not branch on any of their arguments in Python.
    """

    def events(self, kind: str) -> list[Event]: ...
    def stops(self, t: Tensor, ctx: Any) -> Tensor: ...
    def observe(self, t: Tensor, x: Tensor, ctx: Any) -> Tensor: ...


# --- what is recorded ---------------------------------------------------------------------------------------


def _next_stop(laws: Laws, t: Tensor, x: Tensor, ctx: Any) -> tuple[Tensor, Tensor, Tensor]:
    pending = laws.stops(t, ctx)
    return *_ahead(t, pending), pending


def _observed(laws: Laws, t: Tensor, x: Tensor, ctx: Any) -> Tensor:
    return laws.observe(t, x, ctx)


def _on_the_way(laws: Laws, theta: Tensor, t: Tensor, h: Tensor, *bend: Tensor) -> tuple[Tensor, Tensor]:
    return t + theta * h, StateLayout.project(_between(theta, *bend))


def _values(laws: Laws, kind: str, t: Tensor, x: Tensor, ctx: Any) -> Tensor:
    return torch.cat([event.fn(t, x, ctx).reshape(-1, 1) for event in laws.events(kind)], dim=-1)


def _guided(laws: Laws, t: Tensor, x: Tensor, ctx: Any) -> Tensor:
    return _values(laws, "guided", t, x, ctx)


def _climbing(laws: Laws, t: Tensor, x: Tensor, ctx: Any) -> Tensor:
    return _values(laws, "climbing", t, x, ctx)


def _falling(laws: Laws, t: Tensor, x: Tensor, ctx: Any) -> Tensor:
    return _values(laws, "falling", t, x, ctx)


def _calm(laws: Laws, *values: Tensor) -> Tensor:
    return _clear_of_zero(torch.stack(values)).all(-1, keepdim=True)


def _ticked(computer: nn.Module, t: Tensor, x: Tensor, ctx: Any, out: Any, noise: Tensor) -> Any:
    return computer(t, x, ctx, out, noise)


_EVENTS = {"guided": _guided, "climbing": _climbing, "falling": _falling}


# --- the structures of the driver -------------------------------------------------------------------------------


class _Function(ctypes.Structure):
    _fields_ = [("block", ctypes.c_void_p), ("data", ctypes.c_void_p)]


class _Leg(ctypes.Structure):
    _fields_ = [
        *[(name, _Function) for name in ("plant", "stride", "ahead", "events", "calm", "dense", "observe", "tick")],
        *[(name, ctypes.c_void_p) for name in ("inside", "rising", "falling", "terminal", "kind", "noted")],
        ("period", ctypes.c_double), ("event_width", ctypes.c_double),
        *[(name, ctypes.c_int32) for name in ("states", "held", "context", "said", "observed", "draws", "watched", "stops", "inner")],
    ]


class _Flights(ctypes.Structure):
    _fields_ = [*[(name, ctypes.c_void_p) for name in ("line", "flags", "numbers", "ticks")], ("rows", ctypes.c_int64)]


@lru_cache
def _driver(dtype: torch.dtype, background: bool, cache_dir: str | Path | None) -> CompiledSource:
    return CompiledSource("driver", _DRIVER, dtype, background=background, cache_dir=cache_dir)


@lru_cache
def _prepared(library: ctypes.CDLL) -> ctypes.CDLL:
    """Tell ctypes about the functions of the driver."""
    sizes = ctypes.cast(library.sizes, ctypes.POINTER(ctypes.c_int64))
    if sizes[:2] != [ctypes.sizeof(_Leg), ctypes.sizeof(_Flights)]:
        raise RuntimeError("the structures in sim/native.py are not those in sim/native.cpp")
    library.fly.argtypes, library.fly.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double], ctypes.c_void_p
    library.recorded.argtypes, library.recorded.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_int64
    library.collect.argtypes, library.collect.restype = [ctypes.c_void_p] * 6, None
    return library


# --- flying -------------------------------------------------------------------------------------------------------


class Host(Protocol):
    """Whoever flies a leg. The driver leaves some things to it."""

    def random_numbers(self, t: Tensor, ctx: Any) -> Sequence[np.ndarray]:
        """Those for the next control ticks of every row, (ticks, draws) in one piece of memory. A row comes back for more when it has used them up."""

    def catch_up(self, t: Tensor, x: Tensor, ctx: Any, marks: tuple[Tensor, ...]) -> None:
        """Called after every stretch. ``marks`` are rows (N,), times (N, 1), states and observations at the marked stops that were passed."""


@dataclass
class _Plan:
    """A kind of leg as the driver wants to know it."""

    leg: _Leg
    functions: dict[str, str]               # those in ``leg`` whose numbers may be others in the next flight, with their names in ``NativeLegs.functions``
    events: int
    stops: int
    widths: list[int]                       # of what a rocket's line consists of: time, state, tensors of the context, first derivative, ...
    context: Callable[[Sequence[Tensor]], Any]      # puts the context together again
    kept: list[Any]                         # what the other pointers in ``leg`` lead to


class NativeLegs:
    """The code for the legs of one configuration of a vehicle.

    Args:
        laws: also answers for the event functions of the leg kinds in ``_EVENTS``.
        computer: ``computer(t, x, ctx, out, noise)`` is a control tick, ``out`` being what the plant says at that instant. It returns
            a (B, 1) tensor that is 1 where Python has to look at the result, and the new context. None if there are no ticks.
        stops: what each column of ``laws.stops`` is to the driver, for instance ``MARKED``.
        passed: gives the tensor in the context whose columns, one for each of the first stops, become true when a quiet or marked stop is passed.
    """

    def __init__(self, plant: CompiledPlant, laws: Laws, computer: nn.Module | None, stops: Sequence[int], passed: Callable[[Any], Tensor]):
        self.plant, self.laws, self.computer, self.stops, self.passed = plant, laws, computer, np.array(stops, np.int8), passed
        self._stops_without_ticks = np.where(self.stops == TICK, FOR_PYTHON, self.stops).astype(np.int8)
        self.wanted, self.look_again = False, 0.0       # and when, on the clock of time.monotonic, if code was missing
        self.functions: CompiledFunctions | None = None
        self.ticks: CompiledFunctions | None = None
        self._ticks_fit = False     # to the memory that the flight computer has in this flight
        self._warned = False
        self._plans: dict[tuple[str, Method, tuple[int, ...]], _Plan] = {}

    def begin(self) -> None:
        """A leg begins. If the plant is there as native code by now, the rest is asked for from here on. Not before, because the first
        flight of a new vehicle is over sooner if compiler and interpreter have nothing else to do than the plant and the flight."""
        self.wanted = self.wanted or self.plant.native() is not None

    def refresh(self) -> None:
        """Take note of what has been changed since the last flight, such as the gains of the controller."""
        self._ticks_fit = False
        for functions in (self.functions, self.ticks):
            if functions is not None:
                functions.refresh()

    def ask(self, t: Tensor, x: Tensor, ctx: Any) -> None:
        """Look the code up or start building it, given an instant of a flight for example. Done again only if the context has changed its form."""
        if self.functions is not None and self.functions.takes("observe", t, x, ctx):
            return
        here = t, x, ctx
        values = {kind: function(self.laws, *here) for kind, function in _EVENTS.items()}
        functions = {"ahead": _next_stop, "observe": _observed, "dense": _on_the_way}
        examples = {"ahead": here, "observe": here, "dense": (torch.full_like(t, 0.3), t, torch.full_like(t, 0.1), x, 1.1 * x + 0.1, *[0.1 * x] * 3)}
        for kind, v in values.items():
            functions[f"events_{kind}"], examples[f"events_{kind}"] = _EVENTS[kind], here
            functions[f"calm_{v.shape[1]}"], examples[f"calm_{v.shape[1]}"] = _calm, [v + 0.1 * k for k in range(len(_INNER_NODES) + 2)]
        self.functions = CompiledFunctions("legs", self.laws, functions, examples, sources=SOURCES, **self.plant.build_options)

    def ask_for_ticks(self, *example: Any) -> None:
        """The same for a control tick, given the arguments of one."""
        if self._ticks_fit:
            return
        self._ticks_fit = True
        if self.ticks is None or not self.ticks.takes("tick", *example):
            self.ticks = CompiledFunctions("tick", self.computer, {"tick": _ticked}, {"tick": example}, sources=SOURCES, **self.plant.build_options)

    def warn(self, *failures: Exception | None) -> None:
        """Say once why flights take longer than they could, if one of these is a reason. A control tick that stays in Python is none."""
        reason = next((failure for failure in failures if failure is not None), None)
        if reason is not None and not self._warned:
            self._warned = True
            warnings.warn(f"flights go from step to step in Python, many times slower than they could: {reason}", RuntimeWarning, stacklevel=2)

    def plan(self, kind: str, run: _Run, context: Sequence[Tensor]) -> _Plan | None:
        """None as long as code is missing, but for that of the control tick: without it Python runs the flight computer.
        ``context`` are the tensors in that of the run."""
        key = kind, run.method, tuple(v.shape[1] for v in context)
        plan = self._plans.get(key) or self._planned(kind, run, context)
        if plan is None:
            return None
        self._plans[key] = plan
        functions, leg = {place: self.functions[name] for place, name in plan.functions.items()}, plan.leg
        if any(f is None for f in functions.values()):
            return None
        for place, function in functions.items():
            setattr(leg, place, _Function(*function.address))
        leg.period, tick = run.sampler.period, self.ticks["tick"] if self.ticks is not None else None
        if tick is not None:
            leg.tick, leg.draws, leg.kind = _Function(*tick.address), tick.inputs[-1], self.stops.ctypes.data
        else:
            leg.tick, leg.draws, leg.kind = _Function(), 0, self._stops_without_ticks.ctypes.data
        return plan

    def _planned(self, kind: str, run: _Run, context: Sequence[Tensor]) -> _Plan | None:
        u, ctx, events = run.ctx.u, run.ctx.plant, self.laws.events(kind)
        if any(a is not b for a, b in zip(context, held(u, ctx))) or len(events) > _MOST_EVENTS:
            raise ValueError("the driver needs a context that begins with what the plant takes, and cannot look out for so many events")
        plant = self.plant.native()
        soon = torch.minimum(run.t_end, _ahead(run.t, self.laws.stops(run.t, run.ctx))[1])
        tried = run.t, run.x, self.plant(run.t, run.x, u, ctx), soon, run.wanted, run.last_ratio, run.active, *run.limits
        stride = self.plant.native(_stride, tried, u, ctx, **run.structure)
        functions = {name: name for name in ("ahead", "observe", "dense")} | {"events": f"events_{kind}", "calm": f"calm_{len(events)}"}
        if stride is None or (observe := self.functions["observe"]) is None:
            return None
        widths, n = [v.shape[1] for v in context], run.x.shape[1]
        passed, column = self.passed(run.ctx), np.arange(len(self.stops))
        first = sum(widths[:next(k for k, v in enumerate(context) if v is passed)])
        tables = dict(
            rising=np.array([e.direction >= 0 for e in events], np.int8), falling=np.array([e.direction <= 0 for e in events], np.int8),
            terminal=np.array([e.terminal for e in events], np.int8), inside=np.array(_INNER_NODES),
            noted=np.where(np.isin(self.stops, (QUIET, MARKED)), first + column, -1).astype(np.int32))
        leg = _Leg(
            plant=_Function(*plant.address), stride=_Function(*stride.address), **{name: v.ctypes.data for name, v in tables.items()},
            event_width=_EVENT_TOL, states=n, held=sum(plant.inputs[2:]), context=sum(widths), said=sum(plant.outputs),
            observed=sum(observe.outputs), watched=len(events), stops=len(self.stops), inner=len(_INNER_NODES))
        line = [1, n, *widths, n, len(events), *[1] * len(_SCALARS)]
        return _Plan(leg, functions, len(events), len(self.stops), line, assembler(run.ctx), [plant, stride, tables])


class NativeLeg:
    """One leg, for :func:`~ember_sim.sim.adaptive.integrate` as its ``shortcut``."""

    def __init__(self, legs: NativeLegs, kind: str, host: Host):
        self.legs, self.kind, self.host = legs, kind, host

    def fly(self, run: _Run) -> Landing | None:
        if not self.legs.wanted or time.monotonic() < self.legs.look_again:
            return None
        driver, context = _driver(run.t.dtype, **self.legs.plant.build_options), flatten(run.ctx)
        plan = self.legs.plan(self.kind, run, context)
        if driver.library is None or plan is None:
            self.legs.look_again = time.monotonic() + _POLL
            self.legs.warn(driver.failure, self.legs.functions.failure)
            return None
        rows, leg, library, lanes = len(run.t), plan.leg, _prepared(driver.library), 64 // run.t.element_size()
        stale = run.stale if run.stale is not None else torch.zeros_like(run.done)
        scalars = run.wanted, run.last_ratio, run.t_end, *run.limits, run.sampler.first, run.sampler.count, run.steps, run.tries, stale
        line = torch.cat([v.to(run.t.dtype) for v in (run.t, run.x, *context, run.k1, run.watch.values, *scalars)], dim=1)
        flags = torch.zeros(rows, len(_FLAGS) + plan.stops + plan.events, dtype=torch.int8)
        flags[:, _FLAGS.index("active")] = ~run.done[:, 0]
        numbers, ticks = self._random_numbers(run) if leg.tick.block else (np.zeros(rows, np.int64),) * 2
        flights = _Flights(line=line.data_ptr(), flags=flags.data_ptr(), numbers=numbers.ctypes.data, ticks=ticks.ctypes.data, rows=rows)
        records = library.fly(ctypes.byref(leg), ctypes.byref(flights), max(1, min(threads(), -(-int((~run.done).sum()) // lanes))), _PATIENCE)

        tries = run.tries
        t, x, *context, k1, values, wanted, last_ratio, _, _, _, _, _, count, run.steps, run.tries, stale = line.split(plan.widths, dim=1)
        run.t, run.x, run.k1, run.watch.values, run.wanted, run.last_ratio, run.stale = t, x, k1, values, wanted, last_ratio, stale > 0.0
        run.ctx = plan.context(context)
        run.evaluations += int((run.tries - tries).amax()) * len(run.method.nodes)
        grid, marks = self._collect(library, records, (1, leg.states, leg.observed), line.dtype)
        run.sampler.add(count, *grid)
        self.host.catch_up(run.t, run.x, run.ctx, marks)
        _, landed, ended, odd, hit, fired = (flags > 0).split([*[1] * len(_FLAGS), plan.stops, plan.events], dim=1)
        return Landing(landed, hit, fired, ended, odd)

    def _random_numbers(self, run: _Run) -> tuple[np.ndarray, np.ndarray]:
        """Where those for the next ticks of each row are, and for how many ticks they last."""
        self.numbers = self.host.random_numbers(run.t, run.ctx)     # kept because the driver reads them where they are
        return np.array([v.ctypes.data for v in self.numbers], np.int64), np.array([len(v) for v in self.numbers], np.int64)

    @staticmethod
    def _collect(library: ctypes.CDLL, records: int, widths: Sequence[int], dtype: torch.dtype) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """What was recorded on the grid of samples (place, row, state, observation) and at marked stops (row, time, state, observation)."""
        grid, marks = (library.recorded(records, k) for k in range(2))
        row, place = torch.empty(2, grid + marks, dtype=torch.long).unbind(0)
        t, x, seen = (torch.empty(grid + marks, width, dtype=dtype) for width in widths)
        library.collect(records, *(v.data_ptr() for v in (row, place, t, x, seen)))
        return (place[:grid], row[:grid], x[:grid], seen[:grid]), (row[grid:], t[grid:], x[grid:], seen[grid:])
