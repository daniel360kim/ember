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

A leg is flown like this as soon as its code is there. Until then, and where something cannot be recorded, such as a
controller that runs firmware or searches for a plan, the reference path does it, only the tick if it is only the tick.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from ..core.state import StateLayout
from ..dynamics.compiled import CompiledFunctions, CompiledPlant, CompiledSource, assembler, flatten, held
from .adaptive import _EVENT_TOL, _INNER_NODES, Event, Landing, _ahead, _attempt, _between, _clear_of_zero, _Run

_PATIENCE = 0.25        # s after which the driver comes back in any case, for a look at the time or the stop button
_MOST_EVENTS = 64       # in one leg
FOR_PYTHON, QUIET, MARKED, TICK = range(4)      # what a stop is to the driver; at a marked one it leaves a sample

_FOLDER = Path(__file__).parent
_SOURCES = [f.read_bytes() for part in ("sim", "control", "estimation", "sensors") for f in sorted((_FOLDER.parent / part).glob("*.py"))]
_DRIVER = (_FOLDER / "native.cpp").read_text()


class Laws(Protocol):
    """What the integrator asks for during a leg, as functions of time, state and context and of the numbers in this module.

    They consist of torch operators and do not branch on any of their arguments in Python.
    """

    def events(self, kind: str) -> list[Event]: ...
    def stops(self, t: Tensor, ctx: Any) -> Tensor: ...
    def observe(self, t: Tensor, x: Tensor, ctx: Any) -> Tensor: ...


# --- what is recorded ---------------------------------------------------------------------------------------


def _stride(f: Any, *inputs: Tensor, **structure: Any) -> tuple[Tensor, ...]:
    """A trial step, and everything that the plant says at its end."""
    return (*_attempt(f, *inputs, **structure), *f.everything)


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
    _fields_ = [
        *[(name, ctypes.c_void_p) for name in ("t", "x", "context", "k1", "values", "wanted", "last_ratio", "steps", "tries", "taken",
                                               "t_end", "rtol", "atol", "dt_max", "first", "numbers", "ticks", "active",
                                               "stale", "landed", "hit", "fired", "ended", "odd")],
        ("rows", ctypes.c_int64),
    ]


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
    library.recorded.argtypes, library.recorded.restype = [ctypes.c_void_p], ctypes.c_int64
    library.collect.argtypes, library.collect.restype = [ctypes.c_void_p] * 6, None
    return library


# --- flying -------------------------------------------------------------------------------------------------------


class NativeLegs:
    """The code for the legs of one configuration of a vehicle. The first leg asks for it.

    Args:
        laws: also answers for the event functions of the leg kinds in ``_EVENTS``.
        computer: ``computer(t, x, ctx, out, noise)`` is a control tick, ``out`` being what the plant says at that instant. It returns
            a (B, 1) tensor that is 1 where Python has to look at the result, and the new context. None if there are no ticks.
    """

    def __init__(self, plant: CompiledPlant, laws: Laws, computer: nn.Module | None):
        self.plant, self.laws, self.computer = plant, laws, computer
        self.functions: CompiledFunctions | None = None
        self.ticks: CompiledFunctions | None = None

    def refresh(self) -> None:
        """Take note of what has been changed since the last flight, such as the gains of the controller."""
        for functions in (self.functions, self.ticks):
            if functions is not None:
                functions.refresh()

    def ask(self, t: Tensor, x: Tensor, ctx: Any, draws: int) -> None:
        """Look the code up or start building it. The arguments are an instant of a flight, as an example, and the random numbers for a tick."""
        here, options = (t, x, ctx), self.plant.build_options
        if self.functions is None:
            values = {kind: function(self.laws, *here) for kind, function in _EVENTS.items()}
            functions = {"ahead": _next_stop, "observe": _observed, "dense": _on_the_way}
            examples = {"ahead": here, "observe": here, "dense": (torch.full_like(t, 0.3), t, torch.full_like(t, 0.1), x, 1.1 * x + 0.1, *[0.1 * x] * 3)}
            for kind, v in values.items():
                functions[f"events_{kind}"], examples[f"events_{kind}"] = _EVENTS[kind], here
                functions[f"calm_{v.shape[1]}"], examples[f"calm_{v.shape[1]}"] = _calm, [v + 0.1 * k for k in range(len(_INNER_NODES) + 2)]
            self.functions = CompiledFunctions("legs", self.laws, functions, examples, sources=_SOURCES, **options)
        if self.ticks is None and self.computer is not None:
            example = *here, self.plant.evaluate(t, x, ctx.u, ctx.plant), x.new_zeros(len(x), draws)
            self.ticks = CompiledFunctions("tick", self.computer, {"tick": _ticked}, {"tick": example}, sources=_SOURCES, **options)


class Host(Protocol):
    """Whoever flies a leg. The driver leaves some things to it."""

    def random_numbers(self, t: Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Those for the coming control ticks (flights, ticks, draws), and for every row (B,) which flight and which tick it goes on with."""

    def catch_up(self, t: Tensor, x: Tensor, ctx: Any, marks: tuple[Tensor, ...]) -> None:
        """Called after every stretch. ``marks`` are rows (N,), times (N, 1), states and observations at the marked stops that were passed."""


class NativeLeg:
    """One leg, for :func:`~ember_sim.sim.adaptive.integrate` as its ``shortcut``.

    Args:
        ctx: with which the leg starts. Its first tensors have to be those of ``dynamics.compiled.held``.
        stops: what each column of ``laws.stops`` is to the driver, for instance ``MARKED``.
        passed: the tensor in ``ctx`` with a column for each of the first stops, which becomes true when a quiet or marked one is passed.
    """

    def __init__(self, legs: NativeLegs, kind: str, ctx: Any, stops: Sequence[int], passed: Tensor, host: Host):
        parts, events = flatten(ctx), legs.laws.events(kind)
        if any(a is not b for a, b in zip(parts, held(ctx.u, ctx.plant))) or len(events) > _MOST_EVENTS:
            raise ValueError("the driver cannot handle such a context or so many events")
        self.legs, self.kind, self.host, self.events = legs, kind, host, len(events)
        self.widths, self.unpack = [v.shape[1] for v in parts], assembler(ctx)
        self.stops, first = np.array(stops, np.int8), sum(self.widths[:next(k for k, v in enumerate(parts) if v is passed)])
        self.tables = dict(     # kept here because the driver reads them where they are
            inside=np.array(_INNER_NODES), rising=np.array([e.direction >= 0 for e in events], np.int8), falling=np.array([e.direction <= 0 for e in events], np.int8),
            terminal=np.array([e.terminal for e in events], np.int8), noted=np.where(np.isin(stops, (QUIET, MARKED)), first + np.arange(len(stops)), -1).astype(np.int32))
        self.ready: _Leg | None = None

    def fly(self, run: _Run) -> Landing | None:
        driver = _driver(run.t.dtype, **self.legs.plant.build_options).library
        leg = self._leg(run) if driver is not None else None
        if leg is None:
            return None
        rows, active = len(run.t), ~run.done
        own = {
            "t": run.t, "x": run.x, "k1": run.k1, "values": run.watch.values, "wanted": run.wanted, "last_ratio": run.last_ratio,
            "steps": run.steps, "tries": run.tries, "taken": run.sampler.count,
        }
        own = {name: v.clone(memory_format=torch.contiguous_format) for name, v in own.items()}
        own["context"] = torch.cat([v.to(run.t.dtype) for v in flatten(run.ctx)], dim=1)
        flags = {name: torch.zeros(rows, width, dtype=torch.int8) for name, width in
                 {"landed": 1, "hit": len(self.stops), "fired": self.events, "ended": 1, "odd": 1}.items()}
        flags["stale"] = (run.stale if run.stale is not None else torch.zeros_like(active)).to(torch.int8)
        given = dict(zip(("t_end", "rtol", "atol", "dt_max", "first", "active"), (v.contiguous() for v in (run.t_end, *run.limits, run.sampler.first, active.to(torch.int8)))))
        numbers, ticks = self._random_numbers(run.t) if leg.tick.block else (np.zeros(rows, np.int64),) * 2

        pointers = {name: v.data_ptr() for name, v in (*own.items(), *flags.items(), *given.items())}
        flights = _Flights(rows=rows, numbers=numbers.ctypes.data, ticks=ticks.ctypes.data, **pointers)
        threads = max(1, min(torch.get_num_threads(), -(-int(active.sum()) // (64 // run.t.element_size()))))
        library = _prepared(driver)
        logs = library.fly(ctypes.byref(leg), ctypes.byref(flights), threads, _PATIENCE)
        row, index, t, x, seen = self._records(library, logs, (1, leg.states, leg.observed), run.t.dtype)

        run.evaluations += int((own["tries"] - run.tries).amax()) * len(run.method.nodes)
        run.t, run.x, run.k1, run.watch.values = own["t"], own["x"], own["k1"], own["values"]
        run.wanted, run.last_ratio, run.steps, run.tries = own["wanted"], own["last_ratio"], own["steps"], own["tries"]
        run.ctx, run.stale = self.unpack(own["context"].split(self.widths, dim=1)), flags["stale"] > 0
        grid = index >= 0
        run.sampler.add(own["taken"], index[grid], row[grid], x[grid], seen[grid])
        self.host.catch_up(run.t, run.x, run.ctx, tuple(v[~grid] for v in (row, t, x, seen)))
        return Landing(*(flags[name] > 0 for name in ("landed", "hit", "fired", "ended", "odd")))

    def _leg(self, run: _Run) -> _Leg | None:
        """All the code of the leg, or None as long as something is missing. Without a control tick alone it can do."""
        if self.ready is None:
            legs, u, ctx = self.legs, run.ctx.u, run.ctx.plant
            plant = legs.plant.native()
            if plant is None or legs.functions is None:
                return None
            soon = torch.minimum(run.t_end, _ahead(run.t, legs.laws.stops(run.t, run.ctx))[1])
            tried = run.t, run.x, legs.plant(run.t, run.x, u, ctx), soon, run.wanted, run.last_ratio, run.active, *run.limits
            code = {"plant": plant, "stride": legs.plant.native(_stride, tried, u, ctx, **run.structure)}
            code |= {name: legs.functions[name] for name in ("ahead", "observe", "dense")}
            code |= {"events": legs.functions[f"events_{self.kind}"], "calm": legs.functions[f"calm_{self.events}"]}
            if any(c is None for c in code.values()):
                return None
            self.ready = _Leg(
                **{name: _Function(*c.address) for name, c in code.items()}, period=run.sampler.period, event_width=_EVENT_TOL,
                **{name: v.ctypes.data for name, v in self.tables.items()}, states=run.x.shape[1], held=sum(plant.inputs[2:]), context=sum(self.widths),
                said=sum(plant.outputs), observed=sum(code["observe"].outputs), watched=self.events, stops=len(self.stops), inner=len(_INNER_NODES))
            self.code = code        # which holds on to what the addresses lead to
        tick = self.legs.ticks["tick"] if self.legs.ticks is not None else None
        kinds = self.stops if tick is not None else np.where(self.stops == TICK, FOR_PYTHON, self.stops).astype(np.int8)
        self.tables["kind"], self.code["tick"], self.ready.kind = kinds, tick, kinds.ctypes.data
        if tick is not None:
            self.ready.tick, self.ready.draws = _Function(*tick.address), tick.inputs[-1]
        return self.ready

    def _random_numbers(self, t: Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Where those for the next ticks of each row are, and how many ticks they cover."""
        self.table, flights, ticks = self.host.random_numbers(t)
        _, covered, draws = self.table.shape
        return self.table.ctypes.data + (flights * covered + ticks) * draws * self.table.itemsize, covered - ticks

    @staticmethod
    def _records(library: ctypes.CDLL, logs: int, widths: Sequence[int], dtype: torch.dtype) -> tuple[Tensor, ...]:
        """Row, place on the grid of samples (-1 for marks), time, state and observation of everything recorded."""
        n = library.recorded(logs)
        records = torch.empty(n, dtype=torch.long), torch.empty(n, dtype=torch.long), *(torch.empty(n, width, dtype=dtype) for width in widths)
        library.collect(logs, *(v.data_ptr() for v in records))
        return records
