r"""The plant as native code, made from its own Python source.

::

    fast = CompiledPlant(plant)
    xdot = fast(t, x, u, ctx)               # what plant(t, x, u, ctx) returns, to rounding error
    out = fast.evaluate(t, x, u, ctx)       # what plant.evaluate returns
    x = fast.step(t, x, u, ctx, 0.01)       # one RK4 step

One evaluation of the plant is several hundred torch operators. For a single rocket nearly all of
its 2 ms is spent on calling them; for thousands of rockets every operator walks through memory
again. This module turns the same equations into one C++ function. Nobody writes them twice:

*Recording.* The plant's code runs once on :class:`_Symbolic` tensors, whose elements are names of
C++ variables instead of numbers. Each operator it reaches adds statements to a :class:`_Program`
for one rocket. Gradients are torch's own: autograd differentiates the recorded run, and the
operators of its backward pass go into a second program in the same way.

*Building.* The machine's C++ compiler translates the statements. A variable is a SIMD vector with
one lane per rocket, 8 in double and 16 in single precision, and as many threads as torch uses share
the rows of a large batch. One library serves every batch size.

*Keeping.* Everything about a vehicle that is a number (tensors and floats) is an input of the
program. Everything else (classes, integers, switches, table sizes) is its *structure* and is
compiled in, so rockets of the same structure share a library in the cache. The name of the file is
a hash of the structure, the source code of the physics, the torch version and the processor's
instruction set. Where the Python code branches on a float, as in ``if friction > 0``, recording
notices, and the value of that float becomes part of the structure.

*Checking.* Whenever a library is loaded it is compared with the eager plant under a few dozen random
conditions, in case the hash has missed a change or the compiler has made a mistake. Whatever goes
wrong, the eager plant takes over, with one warning that says why.

The same machinery serves others. :meth:`CompiledPlant.run` turns any function of the state
derivative, such as a Runge-Kutta step, into native code that calls the plant's.
:class:`CompiledFunctions` does the same with functions of other objects, such as a flight computer.
``sim.native`` puts whole flights together from these.

Two things to know when changing the physics. An operator that has not been used before may need a
rule in ``_RULES``; the warning names it. And in rows that are not finite, more numbers may be NaN in the
eager plant than here, because zero times anything is left out of the programs.
"""

from __future__ import annotations

import contextlib
import copy
import ctypes
import dataclasses
import enum
import functools
import hashlib
import inspect
import json
import math
import operator
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Mapping, Sequence, Union

import numpy as np
import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
from torch.utils._pytree import tree_leaves, tree_map

from ..core.integrate import rk4_step
from ..core.params import PARAMS, EpisodeParams
from ..core.state import S
from ..core.types import PlantOutput
from ..deploy.native import self_contained
from ..files import add_file
from .interfaces import NEVER, EpisodeContext
from .plant import Plant


class _Unsupported(Exception):
    """There is no native code for something the plant does. The message says for what."""


# --- programs -------------------------------------------------------------------------------------

# Kinds of variables, by their type in C++: a real number, an integer, a truth value, several reals.
_REAL, _INT, _MASK, _MANY = "V", "I", "M", "auto"

_KINDS = {torch.float32: _REAL, torch.float64: _REAL, torch.int64: _INT, torch.int32: _INT, torch.bool: _MASK}


class _Var:
    """The result of a statement: a number known only when the program runs."""

    __slots__ = ("program", "index", "kind")

    def __init__(self, program: _Program, index: int, kind: str):
        self.program, self.index, self.kind = program, index, kind

    def __format__(self, spec: str) -> str:
        return f"v{self.index}"

    def __add__(self, other):
        return _arithmetic("+", self, other)

    def __radd__(self, other):
        return _arithmetic("+", other, self)

    def __sub__(self, other):
        return _arithmetic("-", self, other)

    def __rsub__(self, other):
        return _arithmetic("-", other, self)

    def __mul__(self, other):
        return _arithmetic("*", self, other)

    def __rmul__(self, other):
        return _arithmetic("*", other, self)

    def __neg__(self):
        return self.program.add(self.kind, "-{}", self)


_Cell = Union[_Var, float, int, bool]       # an element of a symbolic tensor


class _Literal:
    """A plain number in C++: ``{}`` makes a vector of it, ``{:d}`` leaves it alone."""

    def __init__(self, value: float | int | bool):
        self.value = value

    def __format__(self, spec: str) -> str:
        v = self.value
        if spec:
            return str(v)
        if isinstance(v, int):              # true is minus one
            return f"whole({-int(v) if isinstance(v, bool) else v})"
        return f"splat({v!r})" if math.isfinite(v) else f"splat({'NAN' if math.isnan(v) else 'INFINITY' if v > 0 else '-INFINITY'})"


class _Program:
    """Straight-line code for one rocket.

    A statement is a C++ expression with a placeholder for each operand. One that exists already
    is not added again, and :meth:`code` leaves out whatever the outputs do not depend on.
    """

    def __init__(self, dtype: torch.dtype):
        self.dtype = dtype
        self.statements: list[tuple[str, str, tuple[_Cell, ...]]] = []
        self.widths: list[int] = []             # numbers per rocket in each input
        self.outputs: list[np.ndarray] = []     # of cells
        self.shown: int | None = None           # how many outputs are for the caller, if not all; the others are for the gradient
        self.products: dict[int, tuple[Sequence[_Cell], _Table]] = {}       # by variable, the row and the table that it is the product of
        self._known: dict[tuple, _Var] = {}

    def add(self, kind: str, text: str, *operands: _Cell) -> _Var:
        key = (text, *(c.index if isinstance(c, _Var) else repr(c) for c in operands))
        if key not in self._known:
            self._known[key] = _Var(self, len(self.statements), kind)
            self.statements.append((kind, text, operands))
        return self._known[key]

    def input(self, *shape: int) -> _Symbolic:
        """The next input, one rocket's part of a batch: (1, *shape)."""
        first, size = sum(self.widths), math.prod(shape)
        self.widths.append(size)
        return _Symbolic(self, _array([self.add(_REAL, "in[{:d}]", first + k) for k in range(size)]).reshape(1, *shape))

    def output(self, *values: Tensor) -> None:
        self.outputs += [_as(_REAL, _loaded(v)) for v in values]

    def code(self) -> str:
        cells = [c for output in self.outputs for c in output.flat]
        needed: set[int] = set()
        waiting = [c.index for c in cells if isinstance(c, _Var)]
        while waiting:
            if (i := waiting.pop()) not in needed:
                needed.add(i)
                waiting += [c.index for c in self.statements[i][2] if isinstance(c, _Var)]
        write = lambda c: c if isinstance(c, _Var) else _Literal(c)  # noqa: E731
        lines = [f"  const {kind} v{i} = {text.format(*map(write, operands))};" for i in sorted(needed) for kind, text, operands in [self.statements[i]]]
        return "\n".join([*lines, *(f"  out[{k}] = {write(c)};" for k, c in enumerate(cells))])


def _array(cells: Any) -> np.ndarray:
    """A cell or a list of cells as an array, which numpy is kept from interpreting."""
    if isinstance(cells, np.ndarray):
        return cells
    out = np.empty(len(cells) if isinstance(cells, list) else (), object)
    out[...] = cells
    return out


# --- operators on cells -----------------------------------------------------------------------------


def _kind(cell: _Cell) -> str:
    if isinstance(cell, _Var):
        return cell.kind
    return _MASK if isinstance(cell, bool) else _INT if isinstance(cell, int) else _REAL


def _common(cells: Sequence[_Cell]) -> str:
    kinds = {_kind(c) for c in cells}
    return _REAL if _REAL in kinds else _INT if _INT in kinds else _MASK


def _convert(cell: _Cell, kind: str) -> _Cell:
    have = _kind(cell)
    if have == kind:
        return cell
    if not isinstance(cell, _Var):
        return {_REAL: float, _INT: int, _MASK: bool}[kind](cell)
    if kind == _MASK:
        return cell.program.add(_MASK, "{} != {}", cell, _convert(0, have))
    if have == _MASK:                       # true is minus one
        return _convert(cell.program.add(_INT, "-{}", cell), kind)
    return cell.program.add(kind, "real_part({})" if kind == _REAL else "whole_part({})", cell)


def _as(kind: str, cells: np.ndarray) -> np.ndarray:
    return _array(np.frompyfunc(lambda c: _convert(c, kind), 1, 1)(cells))


def _arithmetic(op: str, a: _Cell, b: _Cell) -> _Cell:
    """``a op b``, of which at least one is a variable, without adding zero or multiplying by zero or one.

    The matrices of a rocket are full of structural zeros; leaving them out halves the programs.
    """
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return NotImplemented       # numpy takes the array apart and comes back here
    kind = _common((a, b))
    if kind == _MASK:
        return _both(a, b) if op == "*" else _either(a, b)
    a, b = _convert(a, kind), _convert(b, kind)
    for c, other in ((a, b), (b, a)):
        if not isinstance(c, _Var) and op == "*" and c in (0, 1):
            return other if c else c
    if not isinstance(b, _Var) and b == 0:
        return a
    if not isinstance(a, _Var) and a == 0:
        return b if op == "+" else -b
    return (a if isinstance(a, _Var) else b).program.add(kind, f"{{}} {op} {{}}", a, b)


def _elementwise(fold: Callable, text: str, kind: str | None = None, *, operands: int = 2) -> Callable[..., Any]:
    """An operator on each element by itself: ``text`` for variables, ``fold`` for plain numbers.

    Operands are brought to a common kind, which is also that of the result unless ``kind`` is given.
    """
    def one(*cells: _Cell) -> _Cell:
        lead = next((c for c in cells if isinstance(c, _Var)), None)
        if lead is None:
            return np.asarray(fold(*cells)).item()
        common = _REAL if kind == _REAL else _common(cells)
        return lead.program.add(kind or common, text, *(_convert(c, common) for c in cells))

    return np.frompyfunc(one, operands, 1)


def _logical(op: str, absorbing: bool) -> Callable[..., Any]:
    """And, or: one operand equal to ``absorbing`` settles the result, the opposite changes nothing."""
    def one(a: _Cell, b: _Cell) -> _Cell:
        for c, other in ((a, b), (b, a)):
            if not isinstance(c, _Var):
                return absorbing if bool(c) == absorbing else other
        return a.program.add(_MASK, f"{{}} {op} {{}}", a, b)

    return np.frompyfunc(one, 2, 1)


def _choice(condition: _Cell, yes: _Cell, no: _Cell) -> _Cell:
    kind = _common((yes, no))
    yes, no = _convert(yes, kind), _convert(no, kind)
    return condition.program.add(kind, "{} ? {} : {}", condition, yes, no) if isinstance(condition, _Var) else yes if condition else no


def _quotient(a: _Cell, b: _Cell) -> _Cell:
    if isinstance(b, _Var) and not isinstance(a, _Var) and a == 0:
        return 0.0
    return _division(a, b)


_SMOOTH = {name: _elementwise(getattr(np, numpy_name), name + "({})", _REAL, operands=1) for name, numpy_name in {
    "sqrt": "sqrt", "exp": "exp", "log": "log", "log10": "log10", "sin": "sin", "cos": "cos", "tan": "tan", "sinh": "sinh", "cosh": "cosh",
    "tanh": "tanh", "asin": "arcsin", "acos": "arccos", "atan": "arctan", "asinh": "arcsinh", "floor": "floor"}.items()}
_division, _divide = _elementwise(np.divide, "{} / {}", _REAL), np.frompyfunc(_quotient, 2, 1)
_maximum, _minimum = _elementwise(np.maximum, "max({}, {})"), _elementwise(np.minimum, "min({}, {})")
_sign = _elementwise(np.sign, "sign({})", operands=1)
_both, _either, _where = _logical("&", False), _logical("|", True), np.frompyfunc(_choice, 3, 1)
_invert = np.frompyfunc(lambda c: c.program.add(_MASK, "~{}", c) if isinstance(c, _Var) else not c, 1, 1)


def _power(x: np.ndarray, exponent: Any) -> Any:
    if isinstance(exponent, (int, float)) and exponent in (1, 2, 3, 4):
        return math.prod([x] * int(exponent))
    if isinstance(exponent, (int, float)) and exponent == 0.5:
        return _SMOOTH["sqrt"](x)
    return _elementwise(np.power, "pow({}, {})", _REAL)(x, exponent)


def _clamp(x: np.ndarray, low: Any = None, high: Any = None) -> Any:
    x = x if low is None else _maximum(x, low)
    return x if high is None else _minimum(x, high)


def _lerp(start: np.ndarray, end: np.ndarray, weight: Any) -> np.ndarray:
    """Interpolation from the end that is nearer, as torch does it."""
    late = _RULES["ge"](_RULES["abs"](weight), 0.5)
    return _where(late, end, start) + _where(late, weight - 1.0, weight) * (end - start)


def _sinc(x: np.ndarray) -> np.ndarray:
    angle = x * math.pi
    return _where(_RULES["eq"](angle, 0.0), 1.0, _divide(_SMOOTH["sin"](angle), angle))


def _reduce(combine: Callable[..., Any]) -> Callable[..., Any]:
    """An operator that combines all elements along some dimensions."""
    def rule(x: np.ndarray, dim: Any = None, keepdim: bool = False, **_: Any) -> Any:
        axes = range(x.ndim) if dim is None or dim == [] else [dim] if isinstance(dim, int) else dim
        for axis in sorted((k % x.ndim for k in axes), reverse=True):
            x = combine.reduce(x, axis=axis, keepdims=keepdim)
        return x

    return rule


def _sum(x: np.ndarray, dim: Any = None, keepdim: bool = False, **_: Any) -> Any:
    if not x.size:
        return _reduce(np.add)(np.zeros(x.shape), dim, keepdim).astype(object)
    return _reduce(np.add)(_as(_INT, x) if _kind(x.flat[0]) == _MASK else x, dim, keepdim)


def _mean(x: np.ndarray, dim: Any = None, keepdim: bool = False, **_: Any) -> Any:
    total = _sum(x, dim, keepdim)
    return total * (np.size(total) / x.size)


def _norm(x: np.ndarray, order: float = 2, dim: Any = None, keepdim: bool = False, **_: Any) -> Any:
    if order != 2:
        raise _Unsupported(f"norms of order {order}")
    return _SMOOTH["sqrt"](_sum(x * x, dim, keepdim))


def _cross(a: np.ndarray, b: np.ndarray, dim: int = -1) -> np.ndarray:
    a, b = np.broadcast_arrays(np.moveaxis(a, dim, 0), np.moveaxis(b, dim, 0))
    return np.moveaxis(np.stack([a[i] * b[j] - a[j] * b[i] for i, j in ((1, 2), (2, 0), (0, 1))]), 0, dim)


def _filled(shape: Sequence[int], value: _Cell, dtype: torch.dtype) -> np.ndarray:
    out = np.empty(tuple(shape), object)
    out.fill(_convert(value, _KINDS[dtype]))
    return out


# --- views ------------------------------------------------------------------------------------------

# These work on arrays of anything, so a table can be turned and cut without loading it.


def _along(x: np.ndarray, dim: int, key: Any) -> np.ndarray:
    return x[(slice(None),) * (dim % x.ndim) + (key,)]


def _slice(x: np.ndarray, dim: int = 0, start: int | None = None, end: int | None = None, step: int = 1) -> np.ndarray:
    return _along(x, dim, slice(start, None if end is None else min(end, x.shape[dim]), step))


def _select(x: np.ndarray, dim: int, index: int) -> np.ndarray:
    return _along(x, dim, slice(index, index + 1 or None)).squeeze(dim)     # a view even if a single element is left


def _diagonal(x: np.ndarray, offset: int = 0, dim1: int = 0, dim2: int = 1) -> np.ndarray:
    d = np.diagonal(x, offset, dim1, dim2)
    d.flags.writeable = True            # it is a proper view, but numpy hands it out read-only
    return d


def _split(x: np.ndarray, size: int | Sequence[int], dim: int = 0) -> list[np.ndarray]:
    return np.split(x, range(size, x.shape[dim], size) if isinstance(size, int) else np.cumsum(size)[:-1], axis=dim)


def _expand(x: np.ndarray, size: Sequence[int], **_: Any) -> np.ndarray:
    new = len(size) - x.ndim
    return np.broadcast_to(x, [x.shape[k - new] if n == -1 else n for k, n in enumerate(size)])


_VIEWS: dict[str, Callable[..., Any]] = {
    "detach": lambda x: x, "alias": lambda x: x, "clone": lambda x, **_: x.copy(),
    "view": np.reshape, "_unsafe_view": np.reshape, "expand": _expand, "permute": np.transpose, "transpose": np.swapaxes, "t": np.transpose,
    "unsqueeze": np.expand_dims, "squeeze": lambda x, dim: np.squeeze(x, dim) if x.shape[dim] == 1 else x,
    "slice": _slice, "select": _select, "diagonal": _diagonal, "split": _split, "split_with_sizes": _split,
    "unbind": lambda x, dim=0: [_select(x, dim, i) for i in range(x.shape[dim])],
}


def _gradient_of(view: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """The backward pass of a view: the gradient where the view looked, zero elsewhere."""
    def rule(gradient: np.ndarray, shape: Sequence[int], *where: Any) -> np.ndarray:
        out = _filled(shape, 0.0, torch.float64)
        view(out, *where)[...] = gradient
        return out

    return rule


# --- tables -----------------------------------------------------------------------------------------

_LARGE = 256        # a matrix product with a table of more elements becomes a loop
_WHOLE = 4096       # a table of more elements can only be looked up
_VECTORS = 16       # a loop over the terms of a sum takes this many at a time in single precision, half in double


class _Table:
    """A tensor of vehicle data, the same for every rocket.

    ``places`` are positions in data tensor number ``slot``, in the shape of this tensor. Views
    rearrange them. Numbers are loaded only when they are calculated with.
    """

    def __init__(self, program: _Program, slot: int, kind: str, places: np.ndarray):
        self.program, self.slot, self.kind, self.places = program, slot, kind, places

    def show(self, places: np.ndarray) -> _Table:
        return _Table(self.program, self.slot, self.kind, places)

    def load(self) -> np.ndarray:
        if self.places.size > _WHOLE:
            raise _Unsupported(f"calculating with all {self.places.size} numbers of a table; look up what is needed")
        text = f"{'splat' if self.kind == _REAL else 'whole'}(d{self.slot}[{{:d}}])"
        return _array(np.frompyfunc(lambda k: self.program.add(self.kind, text, int(k)), 1, 1)(self.places))

    def pointer(self) -> str:
        """Where the first number is, in C++."""
        return f"d{self.slot} + {self.places.flat[0]}"

    def stride(self, dim: int) -> int:
        """Distance between neighbours along a dimension, which has to be the same everywhere."""
        gaps = np.diff(self.places, axis=dim)
        if gaps.size and np.any(gaps != gaps.flat[0]):
            raise _Unsupported("lookups in a table whose rows are not evenly spaced")
        return int(gaps.flat[0]) if gaps.size else 0


def _index(table: Any, indices: Sequence[Any]) -> np.ndarray:
    """Rows of a table, by numbers known at run time. For safety they are kept inside the table."""
    if not isinstance(table, _Table) or len(indices) != 1 or indices[0] is None:
        raise _Unsupported("indexing with a tensor, except to look up rows of a table of vehicle data")
    program, stride, first = table.program, table.stride(0), table.places[0]

    def row(i: _Cell) -> list[_Cell]:
        start = program.add(_INT, "clamp({}, {:d})", i, len(table.places) - 1) * stride
        return [program.add(table.kind, f"gather(d{table.slot} + {{:d}}, {{}})", int(k), start) for k in first.flat]

    rows = _loaded(indices[0])
    return _array([c for i in rows.flat for c in row(i)]).reshape(*rows.shape, *first.shape)


def _searchsorted(table: Any, values: Any, *, right: bool = False, side: str | None = None, **_: Any) -> np.ndarray:
    values = _loaded(values)
    if not isinstance(table, _Table) or table.places.shape[:-1] != values.shape[:-1]:
        raise _Unsupported("searchsorted, except in a table of vehicle data with one row for each row of values")
    table.stride(-1)
    text = f"search<{'true' if right or side == 'right' else 'false'}>(d{table.slot} + {{:d}}, {{:d}}, {{}})"
    lines = zip(table.places.reshape(-1, table.places.shape[-1]), values.reshape(-1, values.shape[-1]))
    return _array([table.program.add(_INT, text, int(row[0]), len(row), v) for row, line in lines for v in line]).reshape(values.shape)


def _matmul(a: Any, b: Any) -> np.ndarray:
    """Matrix product. With a large table it is a loop; otherwise it is written out, which leaves out the zeros."""
    if isinstance(a, _Table) and a.places.size > _LARGE:
        turned = b.show(np.swapaxes(b.places, -1, -2)) if isinstance(b, _Table) else np.swapaxes(b, -1, -2)
        return np.swapaxes(_matmul(turned, a.show(np.swapaxes(a.places, -1, -2))), -1, -2)
    a = _loaded(a)
    if not isinstance(b, _Table) or b.places.size <= _LARGE:
        return a @ _loaded(b)
    if b.places.ndim != 2:
        raise _Unsupported("products with a stack of large tables")
    n, m = b.places.shape
    rows = [[_convert(c, _REAL) for c in row] for row in a.reshape(-1, n)]
    if n % _VECTORS == 0:
        with contextlib.suppress(_NotAlike):
            sums = _Terms(b.program, n).sums(rows, b)
            return _array([b.program.add(_REAL, "{}[{:d}]", sums, k) for k in range(len(rows) * m)]).reshape(*a.shape[:-1], m)
    text = f"product<{m}>({_blanks(n)}, {b.pointer()}, {{:d}}, {{:d}})"
    products = [b.program.add(_MANY, text, *row, b.stride(0), b.stride(1)) for row in rows]
    b.program.products.update((product.index, (row, b)) for product, row in zip(products, rows))
    return _array([b.program.add(_REAL, "{}[{:d}]", product, k) for product in products for k in range(m)]).reshape(*a.shape[:-1], m)


def _add_product(x: Any, a: Any, b: Any, beta: float = 1, alpha: float = 1) -> np.ndarray:
    return _loaded(x) * beta + _matmul(a, b) * alpha


def _blanks(count: int) -> str:
    """Placeholders for the elements of an array in C++."""
    return "{{" + ", ".join(["{}"] * count) + "}}"


class _NotAlike(Exception):
    """The cells of a row are not one expression with an index in it."""


class _Terms:
    """A loop over the terms of a matrix product, where these are all the same expression and differ only in the
    places of the tables they read.

    That is so for the waves of turbulence and for the neurons of a layer. Written out, each of hundreds of
    terms would be statements of its own.
    """

    def __init__(self, program: _Program, count: int):
        self.program, self.count = program, count
        self.given: list[_Cell] = []            # what the terms have in common, x[k] in C++
        self.lines: list[str] = []
        self._names: dict[tuple[int, ...], str] = {}

    def sums(self, rows: Sequence[Sequence[_Cell]], table: _Table) -> _Var:
        """The product of these rows with the table, one after the other in one array."""
        values = ", ".join([self._name(row) for row in rows])
        body = f"{' '.join(self.lines)} return std::array<V, {len(rows)}>{{{values}}};".replace("{", "{{").replace("}", "}}")
        given = f"{_blanks(len(self.given))}, {table.pointer()}, {{:d}}, {{:d}}"
        text = f"terms<{table.places.shape[1]}, {self.count}>({given}, [&](const V* x, int n) {{{{ {body} }}}})"
        return self.program.add(_MANY, text, *self.given, table.stride(0), table.stride(1))

    def _name(self, cells: Sequence[_Cell]) -> str:
        """The C++ variable that holds cell ``n`` and those after it."""
        if all(c is cells[0] for c in cells):
            if not any(c is cells[0] for c in self.given):
                self.given.append(cells[0])
            return f"x[{next(k for k, c in enumerate(self.given) if c is cells[0])}]"
        if not all(isinstance(c, _Var) for c in cells):
            raise _NotAlike
        key = tuple(c.index for c in cells)
        if key not in self._names:
            expression = self._expression([self.program.statements[i] for i in key])
            self._names[key] = f"t{len(self.lines)}"
            self.lines.append(f"const V t{len(self.lines)} = {expression};")
        return self._names[key]

    def _expression(self, statements: Sequence[tuple[str, str, tuple[_Cell, ...]]]) -> str:
        kind, text, first = statements[0]
        if kind != _REAL or any(s[:2] != (kind, text) for s in statements):
            raise _NotAlike
        columns = list(zip(*(operands for _, _, operands in statements)))
        if text == "{}[{:d}]":
            if any(c is not first[0] for c in columns[0]) or first[0].index not in self.program.products or columns[1] != tuple(range(self.count)):
                raise _NotAlike
            row, table = self.program.products[first[0].index]
            return " + ".join(f"{self._name([c] * self.count)} * {self._read(table.slot, places)}" for c, places in zip(row, table.places))
        if found := re.fullmatch(r"splat\(d(\d+)\[\{:d\}\]\)", text):
            return self._read(int(found[1]), np.array(columns[0]))
        if "{:d}" in text:
            raise _NotAlike
        return text.format(*map(self._name, columns))

    @staticmethod
    def _read(slot: int, places: np.ndarray) -> str:
        steps = np.diff(places)
        if np.any(steps != steps[0]):
            raise _NotAlike
        return f"every(d{slot} + {places[0]} + n * {steps[0]}, {steps[0]})"


def _chosen(cells: Sequence[_Cell], i: _Var) -> _Cell:
    """Element ``i`` of a list.

    Where the cells are the same expression of different operands, the choice is passed on to the
    operands. To interpolate a whole row of a table and then take a few numbers of the result, as the
    drag of the vehicle does, thus becomes interpolating these few.
    """
    alike = lambda values: all(v is values[0] or (not isinstance(v, _Var) and v == values[0]) for v in values)  # noqa: E731
    if alike(cells):
        return cells[0]
    program = i.program
    if all(isinstance(c, _Var) for c in cells):
        kind, text, _ = program.statements[cells[0].index]
        statements = [program.statements[c.index] for c in cells]
        if "[" not in text and all(s[:2] == (kind, text) for s in statements):
            operands = list(zip(*(s[2] for s in statements)))
            if not text.startswith("gather("):
                return program.add(kind, text, *(_chosen(o, i) for o in operands))
            places, starts = operands
            if alike(starts) and all(p == places[0] + k for k, p in enumerate(places)):
                return program.add(kind, text, places[0], starts[0] + program.add(_INT, "clamp({}, {:d})", i, len(cells) - 1))
    row = program.add(_MANY, f"std::array<V, {len(cells)}>{_blanks(len(cells))}", *(_convert(c, _REAL) for c in cells))
    return program.add(_REAL, "pick({}, {})", row, i)


def _gather(x: np.ndarray, dim: int, index: np.ndarray, **_: Any) -> np.ndarray:
    """Elements of each row, by numbers known at run time."""
    x, index = np.moveaxis(x, dim, -1), np.moveaxis(index, dim, -1)
    if x.shape[:-1] != index.shape[:-1]:
        raise _Unsupported("gather with an index that leaves out some of the rows")
    lines = zip(x.reshape(-1, x.shape[-1]), index.reshape(-1, index.shape[-1]))
    chosen = _array([_chosen(row, i) if isinstance(i, _Var) else row[i] for row, line in lines for i in line])
    return np.moveaxis(chosen.reshape(index.shape), -1, dim)


def _scatter_add(x: np.ndarray, dim: int, index: np.ndarray, source: np.ndarray) -> np.ndarray:
    """The backward pass of :func:`_gather`."""
    if x.ndim != 2 or dim % 2 != 1:
        raise _Unsupported("scatter_add along anything but the last of two dimensions")
    out = x.copy()
    for k, (line, values) in enumerate(zip(index, source)):
        pairs = [(i, v) for i, v in zip(line, values) if isinstance(v, _Var)]       # the others are zero
        if pairs:
            program, n = pairs[0][1].program, x.shape[1]
            row = program.add(_MANY, f"scatter<{n}>({_blanks(len(pairs))}, {_blanks(len(pairs))})", *(i for i, _ in pairs), *(v for _, v in pairs))
            out[k] = out[k] + _array([program.add(_REAL, "{}[{:d}]", row, c) for c in range(n)])
    return out


# --- symbolic tensors ---------------------------------------------------------------------------------


class _BranchedOn(Exception):
    """Python code asked for numbers of the vehicle, given by their slots, to decide what to do."""

    def __init__(self, slots: set[int]):
        super().__init__(slots)
        self.slots = slots


def _reveal(x: np.ndarray) -> Any:
    """``float(tensor)`` or ``bool(tensor)``, which only works for what is part of the structure."""
    if not isinstance(x.flat[0], _Var):
        return x.flat[0]
    slots, waiting = set(), [x.flat[0]]
    while waiting:
        cell = waiting.pop()
        _, text, operands = cell.program.statements[cell.index]
        if found := re.match(r"(splat|whole)\(d(\d+)\[", text):
            slots.add(int(found[2]))
        elif text.startswith("in["):
            raise _Unsupported("a Python branch on the state of the rocket; use torch.where")
        waiting += [o for o in operands if isinstance(o, _Var)]
    raise _BranchedOn(slots)


def _loaded(x: Any) -> Any:
    """The cells of what an operator was given."""
    if isinstance(x, _Symbolic):
        return x.cells
    if isinstance(x, _Table):
        return x.load()
    if isinstance(x, Tensor):       # one that the plant made itself, like torch.eye
        return x.detach().cpu().numpy().astype(object)
    return x


_RULES: dict[str, Callable[..., Any]] = {
    **_SMOOTH,
    "add": lambda a, b, alpha=1: a + b * alpha, "sub": lambda a, b, alpha=1: a - b * alpha, "rsub": lambda a, b, alpha=1: b - a * alpha,
    "mul": operator.mul, "div": _divide, "neg": operator.neg, "reciprocal": lambda x: _divide(1.0, x), "rsqrt": lambda x: _divide(1.0, _SMOOTH["sqrt"](x)),
    "pow": _power, "abs": _elementwise(abs, "abs({})", operands=1), "round": _elementwise(np.round, "nearest({})", _REAL, operands=1),
    "sgn": _sign, "sign": _sign, "atan2": _elementwise(np.arctan2, "atan2({}, {})", _REAL),
    "remainder": _elementwise(np.remainder, "remainder({}, {})"), "sigmoid": lambda x: _divide(1.0, 1.0 + _SMOOTH["exp"](-x)),
    "maximum": _maximum, "minimum": _minimum, "clamp": _clamp, "clamp_min": _maximum, "clamp_max": _minimum,
    "gt": _elementwise(operator.gt, "{} > {}", _MASK), "ge": _elementwise(operator.ge, "{} >= {}", _MASK), "eq": _elementwise(operator.eq, "{} == {}", _MASK),
    "lt": _elementwise(operator.lt, "{} < {}", _MASK), "le": _elementwise(operator.le, "{} <= {}", _MASK), "ne": _elementwise(operator.ne, "{} != {}", _MASK),
    "logical_and": _both, "bitwise_and": _both, "logical_or": _either, "bitwise_or": _either, "logical_not": _invert, "bitwise_not": _invert,
    "where": _where, "masked_fill": lambda x, mask, value: _where(mask, value, x),
    "sum": _sum, "mean": _mean, "amax": _reduce(_maximum), "amin": _reduce(_minimum), "any": _reduce(_either), "all": _reduce(_both),
    "linalg_vector_norm": _norm, "linalg_cross": _cross, "mm": _matmul, "bmm": _matmul, "mv": _matmul, "addmm": _add_product, "baddbmm": _add_product,
    "addcmul": lambda x, a, b, value=1: x + a * b * value, "lerp": _lerp, "sinc": _sinc,
    "cat": lambda xs, dim=0: np.concatenate(xs, dim), "stack": lambda xs, dim=0: np.stack(xs, dim),
    "slice_backward": _gradient_of(_slice), "select_backward": _gradient_of(_select), "diagonal_backward": _gradient_of(_diagonal),
    "index": _index, "searchsorted": _searchsorted, "gather": _gather, "scatter_add": _scatter_add, "_local_scalar_dense": _reveal,
    "fill": lambda x, value: np.full(x.shape, value, object),
}
#: Operators whose result has the dtype they are told, or else that of their first operand.
_TYPED: dict[str, Callable[..., Any]] = {
    "_to_copy": lambda x, dtype, **_: _as(_KINDS[dtype], x), "full_like": lambda x, value, dtype, **_: _filled(x.shape, value, dtype),
    "zeros_like": lambda x, dtype, **_: _filled(x.shape, 0, dtype), "ones_like": lambda x, dtype, **_: _filled(x.shape, 1, dtype),
    "empty_like": lambda x, dtype, **_: _filled(x.shape, 0, dtype), "new_empty": lambda x, size, dtype, **_: _filled(size, 0, dtype),
    "new_zeros": lambda x, size, dtype, **_: _filled(size, 0, dtype), "new_ones": lambda x, size, dtype, **_: _filled(size, 1, dtype),
    "new_full": lambda x, size, value, dtype, **_: _filled(size, value, dtype),
}
_ON_TABLES = ("index", "searchsorted", "mm", "bmm", "addmm", "baddbmm")     # operators that want tables as they are


def _in_simpler_terms(func: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> Any:
    """An operator without a rule, by means of torch's own definition of it if there is one."""
    from torch._decomp import decomposition_table

    try:
        if func._can_decompose():
            return func.decompose(*args, **kwargs)
        return decomposition_table[func](*args, **kwargs)
    except (KeyError, _Unsupported):
        raise _Unsupported(f"the operator {func._schema.name}; add a rule for it to _RULES in {__name__}") from None


class _Symbolic(Tensor):
    """A tensor that holds cells or a table instead of numbers. Torch operators on it add to its program."""

    @staticmethod
    def __new__(cls, program: _Program, held: np.ndarray | _Table):
        cells = held.places if isinstance(held, _Table) else held
        kind = held.kind if isinstance(held, _Table) else _kind(cells.flat[0]) if cells.size else _REAL
        self = Tensor._make_wrapper_subclass(cls, cells.shape, dtype={_REAL: program.dtype, _INT: torch.int64, _MASK: torch.bool}[kind])
        self.program, self.held = program, held
        return self

    @property
    def cells(self) -> np.ndarray:
        if isinstance(self.held, _Table):
            self.held = self.held.load()
        return self.held

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        with torch._C.DisableTorchFunctionSubclass():
            if func in (Tensor.clamp, torch.clamp) and any(isinstance(b, Tensor) for b in (*args[1:], *kwargs.values())):
                # Its bounds are two numbers or two tensors. A float of the vehicle is a tensor here, a literal beside it is not.
                bound = lambda b: args[0].new_tensor(b) if isinstance(b, (int, float)) else b  # noqa: E731
                args, kwargs = (args[0], *map(bound, args[1:])), {k: bound(b) for k, b in kwargs.items()}
            return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        name, kwargs = func._schema.name.removeprefix("aten::"), kwargs or {}
        program = next(a.program for a in tree_leaves((args, kwargs)) if isinstance(a, _Symbolic))
        if name in _VIEWS:
            held = args[0].held
            table = isinstance(held, _Table)
            result = _VIEWS[name](held.places if table else held, *args[1:], **kwargs)
            wrap = lambda part: cls(program, held.show(part) if table else _array(part))  # noqa: E731
            return [wrap(part) for part in result] if isinstance(result, list) else wrap(result)
        in_place = name.endswith("_") and name[:-1] in _RULES
        rule = _RULES.get(name[:-1] if in_place else name) or _TYPED.get(name)
        if rule is None:
            return _in_simpler_terms(func, args, kwargs)
        if name in _TYPED:
            kwargs = {**kwargs, "dtype": kwargs.get("dtype") or args[0].dtype}
            if kwargs["dtype"].is_floating_point and kwargs["dtype"] != program.dtype:
                raise _Unsupported("mixed single and double precision")
        prepare = (lambda a: a.held if isinstance(a, _Symbolic) else _loaded(a)) if name in _ON_TABLES else _loaded
        with np.errstate(all="ignore"):
            result = rule(*tree_map(prepare, args), **tree_map(prepare, kwargs))
        if in_place:
            args[0].cells[...] = _as(_KINDS[args[0].dtype], result)
            return args[0]
        return result if rule is _reveal else cls(program, _array(result))


# --- code from elsewhere ------------------------------------------------------------------------------------


def entry(function: Any, settings: ctypes.Structure | None = None) -> Tensor:
    """A C function from a library of ``ctypes`` and its settings, in the form in which :func:`call_rows` and native code can read them."""
    words = bytes(settings) if settings is not None else b""
    return torch.tensor([ctypes.cast(function, ctypes.c_void_p).value, *np.frombuffer(words.ljust(-(-len(words) // 8) * 8, b"\0"), np.int64).tolist()])


def call_rows(entry: Tensor, x: Tensor, width: int) -> Tensor:
    """What a C function makes of every row of ``x``, a (rows, width) tensor without a gradient.

    With it a controller can run other software, such as the firmware, and still be recorded: native
    code calls the function by itself.

    Args:
        entry: of ``void f(int rows, const Settings* settings, const double* in, double* out)``. Several threads
            call it at once, and what it makes of a row must not depend on anything else.
    """
    if isinstance(x, _Symbolic):
        cells = [_convert(c, _REAL) for c in x.cells.flat]
        result = x.program.add(_MANY, f"call_rows<{width}>({entry.held.pointer()}, {_blanks(len(cells))})", *cells)
        return _Symbolic(x.program, _array([x.program.add(_REAL, "{}[{:d}]", result, k) for k in range(width)]).reshape(1, width))
    given, function = x.detach().to("cpu", torch.float64).contiguous(), ctypes.CFUNCTYPE(None, ctypes.c_int, *[ctypes.c_void_p] * 3)(int(entry[0]))
    result = given.new_empty(len(x), width)
    function(len(x), entry[1:].data_ptr(), given.data_ptr(), result.data_ptr())
    return result.to(x)


# --- the numbers and the structure of an object -----------------------------------------------------------


class _Unseen:
    """Stands in for an attribute that is neither a number nor structure. The equations must not use it."""

    def __init__(self, path: str):
        self.__dict__["_path"] = path

    def __getattr__(self, name: str) -> Any:
        raise _Unsupported(f"{self._path}, which is neither a tensor nor a plain value")

    __call__ = __getitem__ = __iter__ = __len__ = __bool__ = __eq__ = lambda self, *_: self.__getattr__("")


def _is_plain(value: Any) -> bool:
    if isinstance(value, (tuple, list)):
        return all(map(_is_plain, value))
    if isinstance(value, dict):
        return all(_is_plain(k) and _is_plain(v) for k, v in value.items())
    return value is None or isinstance(value, (bool, int, str, slice, enum.Enum, np.integer, np.bool_, torch.dtype))


def _is_data(value: Any) -> bool:
    """Plain values and floats, on their own or in tuples, lists and dataclasses within one another."""
    if isinstance(value, (tuple, list)):
        return all(map(_is_data, value))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return all(map(_is_data, vars(value).values()))
    return isinstance(value, float) or _is_plain(value)


def _describe(value: Any) -> str:
    """Everything there is to know about a plain value or an object made of them."""
    if isinstance(value, (tuple, list)):
        return f"({', '.join(map(_describe, value))})"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_describe(k)}: {_describe(v)}" for k, v in value.items()) + "}"
    if isinstance(value, float) or _is_plain(value):
        return repr(value)
    if hasattr(value, "__dict__") and not callable(value):
        return f"{type(value).__module__}.{type(value).__qualname__} {_describe(vars(value))}"
    raise _Unsupported(f"a {type(value).__name__} as part of the structure")


_MODULE_INTERNALS = frozenset(vars(nn.Module()))


def _separate(plant: nn.Module, number: Callable[[str, Tensor | float], Any], fixed: frozenset[str]) -> tuple[nn.Module, list[str]]:
    """A copy of a module tree with its numbers replaced, and a description of everything else.

    ``number(path, value)`` is called for each tensor and float, always in the same order, and
    returns what to put there. Floats named in ``fixed`` stay as they are. Two plants with the same
    description run through the same code and differ in their numbers only.
    """
    structure: list[str] = []
    copies: dict[int, tuple[str, Any]] = {}

    def attributes(path: str, values: dict[str, Any]) -> dict[str, Any]:
        return {name: replica(f"{path}.{name}", value) for name, value in values.items()}

    def replica(path: str, value: Any) -> Any:
        if isinstance(value, float):
            structure.append(f"{path}: number")
            replacement = number(path, float(value))
            return float(value) if path in fixed else replacement
        if _is_plain(value):
            structure.append(f"{path} = {value!r}")
            return value
        if id(value) in copies:
            first, twin = copies[id(value)]
            structure.append(f"{path} is {first}")
            return twin
        kind = type(value)
        name = f"{kind.__module__}.{kind.__qualname__}"
        if isinstance(value, Tensor):
            structure.append(f"{path}: {value.dtype} {tuple(value.shape)}")
            twin = number(path, value)
        elif isinstance(value, nn.Module):
            structure.append(f"{path}: {name}")
            twin = object.__new__(kind)
            copies[id(value)] = path, twin
            state = vars(value)
            twin.__dict__ = {
                **{k: attributes(path, v) if k in ("_buffers", "_parameters", "_modules") else v for k, v in state.items() if k in _MODULE_INTERNALS},
                **attributes(path, {k: v for k, v in state.items() if k not in _MODULE_INTERNALS}),
            }
        elif hasattr(kind, "model_fields"):     # a specification
            structure.append(f"{path}: {name}")
            twin = SimpleNamespace(**attributes(path, {k: getattr(value, k) for k in kind.model_fields}))
        elif hasattr(value, "__dict__") and _is_plain(vars(value)):
            structure.append(f"{path}: {name} {vars(value)!r}")
            twin = value
        elif isinstance(value, (tuple, list)) and _is_data(value):
            structure.append(f"{path}: {len(value)} values")
            twin = kind(replica(f"{path}[{k}]", v) for k, v in enumerate(value))
        elif dataclasses.is_dataclass(value) and _is_data(value):
            structure.append(f"{path}: {name}")
            twin = object.__new__(kind)
            for attribute, v in attributes(path, vars(value)).items():
                object.__setattr__(twin, attribute, v)      # it may be frozen
        else:
            structure.append(f"{path}: {name}, not used")
            twin = _Unseen(path)
        copies[id(value)] = path, twin
        return twin

    return replica("plant", plant), structure


class _Parts:
    """An object taken apart into its numbers and a description of everything else.

    Attributes:
        numbers: tensors and floats by path.
        structure: the description.
        data: the numbers in the form in which C++ reads them, in the same order. Tensors stay where they are if possible.
    """

    def __init__(self, thing: nn.Module, dtype: torch.dtype):
        self.thing, self.dtype = thing, dtype
        self.numbers: dict[str, Tensor | float] = {}
        _, self.structure = _separate(thing, self.numbers.setdefault, frozenset())

    @functools.cached_property
    def data(self) -> list[Tensor]:
        tensors = [v for v in self.numbers.values() if isinstance(v, Tensor)]
        if not all(v.is_cpu and (v.dtype == self.dtype or not v.is_floating_point()) for v in tensors):
            raise _Unsupported("it has to be on the CPU, and of one precision")
        return [self._readable(v) for v in self.numbers.values()]

    def _readable(self, value: Tensor | float) -> Tensor:
        if isinstance(value, float):
            return torch.tensor([value], dtype=self.dtype)
        if not value.is_floating_point():
            value = -value.long() if value.dtype == torch.bool else value.long()        # true is minus one
        return value.detach().contiguous()

    @property
    def floats(self) -> dict[str, float]:
        return {path: v for path, v in self.numbers.items() if isinstance(v, float)}


# --- recording ----------------------------------------------------------------------------------------------


def flatten(value: Any) -> list[Tensor]:
    """The tensors in nested dataclasses, dictionaries and tuples, always in the same order. There may be None among them, which counts for nothing."""
    if isinstance(value, Tensor):
        return [value]
    if value is None:
        return []
    if isinstance(value, EpisodeParams):
        return [value.data]
    if dataclasses.is_dataclass(value):
        parts = [getattr(value, f.name) for f in dataclasses.fields(value)]
    elif isinstance(value, (dict, tuple, list)):
        parts = value.values() if isinstance(value, dict) else value
    else:
        raise _Unsupported(f"a {type(value).__name__} among the inputs or outputs of a function")
    return [tensor for part in parts for tensor in flatten(part)]


def assembler(template: Any, places: Iterator[int] | None = None) -> Callable[[Sequence[Tensor]], Any]:
    """The reverse of :func:`flatten`: puts (rows, width) tensors of real numbers into something nested like ``template``."""
    places = places if places is not None else iter(range(1_000_000))
    if isinstance(template, Tensor):
        k, shape = next(places), template.shape[1:]
        shaped = (lambda v: v) if len(shape) == 1 else (lambda v: v.unflatten(1, shape)) if shape else (lambda v: v[:, 0])
        return (lambda values: shaped(values[k]) > 0.5) if template.dtype == torch.bool else (lambda values: shaped(values[k]))
    if template is None:
        return lambda values: None
    if isinstance(template, EpisodeParams):
        k = next(places)
        return lambda values: EpisodeParams(values[k])
    if isinstance(template, dict):
        entries = {name: assembler(part, places) for name, part in template.items()}
        return lambda values: {name: part(values) for name, part in entries.items()}
    if isinstance(template, (tuple, list)):
        items = [assembler(part, places) for part in template]
        return lambda values: tuple(part(values) for part in items)
    kind, parts = type(template), [assembler(getattr(template, f.name), places) for f in dataclasses.fields(template)]
    return lambda values: kind(*[part(values) for part in parts])


def _as_rows(v: Tensor, dtype: torch.dtype) -> Tensor:
    """In the form (rows, width) in which numbers go into native code and come out of it."""
    return v.reshape(len(v), math.prod(v.shape[1:])).to(dtype)


def held(u: Tensor, ctx: EpisodeContext) -> tuple[Tensor, ...]:
    """What stays the same during a step, as (rows, width) tensors."""
    return u, ctx.ep.data, ctx.t_ignite, ctx.on_rail, ctx.t_deploy, ctx.fill_time


def _evaluate(plant: Any, t: Tensor, x: Tensor, *held: Tensor) -> PlantOutput:
    u, parameters, t_ignite, on_rail, t_deploy, fill_time = held
    return plant.evaluate(t, x, u, EpisodeContext(EpisodeParams(parameters), t_ignite, on_rail, t_deploy, fill_time))


def _record(function: Callable, thing: nn.Module, dtype: torch.dtype, fixed: frozenset[str], widths: Sequence[int], *, gradient: bool = False) -> _Program:
    """All outputs of ``function(thing, *inputs)``, or the sensitivities to these inputs for given ones to all outputs."""
    program = _Program(dtype)
    slots = iter(range(1_000_000))

    def symbol(path: str, value: Tensor | float) -> _Symbolic:
        kind, shape = (_REAL, ()) if isinstance(value, float) else (_KINDS[value.dtype], tuple(value.shape))
        return _Symbolic(program, _Table(program, next(slots), kind, np.arange(math.prod(shape)).reshape(shape)))

    twin, _ = _separate(thing, symbol, fixed)
    inputs = [program.input(w).requires_grad_(gradient) for w in widths]
    with torch.set_grad_enabled(gradient):
        outputs = flatten(function(twin, *inputs))
    if gradient:
        outputs = _vjp(outputs, [program.input(*v.shape[1:]) for v in outputs], inputs)
    program.output(*outputs)
    return program


def _write(functions: dict[str, tuple[Callable, Sequence[int]]], parts: _Parts, *, gradient: bool = False) -> tuple[str, dict[str, float]]:
    """C++ for functions of an object, given by name with the widths of their inputs, and the floats that are compiled
    in because Python code branches on them."""
    paths, fixed = list(parts.numbers), frozenset()
    while True:
        try:
            programs = {name: _record(function, parts.thing, parts.dtype, fixed, widths, gradient=gradient) for name, (function, widths) in functions.items()}
            return _source(programs, parts.data), {path: parts.numbers[path] for path in sorted(fixed)}
        except _BranchedOn as branch:
            names = {paths[k] for k in branch.slots}
            if any(isinstance(parts.numbers[name], Tensor) for name in names):
                raise _Unsupported(f"a Python branch on the numbers in {' and '.join(sorted(names))}") from None
            fixed |= names


class _Watched:
    """The state derivative ``f(t, x)`` for a function that is recorded or checked.

    ``everything`` is what the plant said at the latest call, one (rows, width) tensor for each output, the
    derivative first. ``derivatives`` are those of all calls.
    """

    def __init__(self, evaluate: Callable[[Tensor, Tensor], list[Tensor]]):
        self.evaluate, self.everything, self.derivatives = evaluate, [], []

    def __call__(self, t: Tensor, x: Tensor) -> Tensor:
        self.everything = self.evaluate(t, x)
        self.derivatives.append(self.everything[0])
        return self.everything[0]


def _record_function(function: Callable, structure: dict[str, Any], plant: _Loaded, widths: Sequence[int]) -> _Program:
    """``function(f, *inputs)``, where ``f(t, x)`` calls the C++ function of the plant.

    The last ``widths`` are those of :func:`held`. The derivatives that ``f`` returned are outputs,
    too, because the gradient needs them.
    """
    program = _Program(plant.dtype)
    inputs = [program.input(w) for w in widths]
    held = inputs[2 - len(plant.inputs):]
    f = _Watched(lambda t, x: _invoke(plant, [t, x, *held]))
    with torch.no_grad():
        outputs = function(f, *inputs[:-len(held)], **structure)
    program.output(*outputs, *f.derivatives)
    program.shown = len(outputs)
    return program


def _record_function_gradient(function: Callable, structure: dict[str, Any], value: _Loaded, plant: _Loaded) -> _Program:
    """Sensitivities to the inputs of ``value``, the native ``function``, with calls of the gradient function of the plant."""
    program = _Program(plant.dtype)
    inputs = [program.input(w).requires_grad_() for w in value.inputs]
    derivatives = iter([program.input(w) for w in value.outputs[value.shown:]])
    held = inputs[2 - len(plant.outputs):]
    with torch.enable_grad():
        outputs = function(lambda t, x: _Known.apply(plant, next(derivatives), t, x, *held), *inputs[:-len(held)], **structure)
    program.output(*_vjp(outputs, [program.input(w) for w in value.outputs[:value.shown]], inputs))
    return program


class _Known(torch.autograd.Function):
    """A state derivative that was worked out before. Its gradient calls the gradient function of the plant."""

    @staticmethod
    def forward(ctx, plant: _Loaded, derivative: _Symbolic, *inputs: _Symbolic) -> Tensor:
        ctx.plant, ctx.inputs = plant, inputs
        return derivative.detach()

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        others = [seed.new_zeros(1, w) for w in ctx.plant.inputs[len(ctx.inputs) + 1:]]
        return None, None, *_invoke(ctx.plant, [*ctx.inputs, seed, *others])


def _vjp(outputs: Sequence[Tensor], seeds: Sequence[Tensor], inputs: Sequence[Tensor]) -> list[Tensor]:
    """Sensitivities to the inputs, zero where there is no connection."""
    pairs = [(v, s) for v, s in zip(outputs, seeds) if v.requires_grad]
    gradients = torch.autograd.grad([v for v, _ in pairs], inputs, [s for _, s in pairs], allow_unused=True)
    return [torch.zeros_like(v) if g is None else g for v, g in zip(inputs, gradients)]


def _invoke(plant: _Loaded, arguments: Sequence[_Symbolic]) -> list[_Symbolic]:
    """Call a C++ function of the plant from another program, which is given ``plant.address`` in place of data."""
    program, cells = arguments[0].program, [_convert(c, _REAL) for a in arguments for c in a.cells.flat]
    total = sum(plant.outputs)
    result = program.add(_MANY, f"call<{total}>((Block*)data[0], (const void* const*)data[1], {_blanks(len(cells))})", *cells)
    values = _array([program.add(_REAL, "{}[{:d}]", result, k) for k in range(total)])
    return [_Symbolic(program, part.reshape(1, -1)) for part in np.split(values, np.cumsum(plant.outputs)[:-1])]


# --- C++ ------------------------------------------------------------------------------------------------------

# Vectors with a lane for each rocket, what the programs do with them, and threads. Also the head of C++ that is written by hand.
_LANES = r"""
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>
#define __FAST_MATH__ 1     // the condition under which glibc offers its vector functions
#include <cmath>
#undef __FAST_MATH__

typedef @REAL@ real;
constexpr int W = 64 / sizeof(real);                        // rockets side by side
typedef real V __attribute__((vector_size(64)));
typedef decltype(V{} < V{}) I;                              // integers as wide as a real
typedef I M;                                                // 0 or -1
typedef std::remove_reference<decltype(I{}[0])>::type integer;
#define EACH for (int l = 0; l < W; ++l)

static inline V splat(real a) { return a - V{}; }
static inline I whole(integer a) { return a - I{}; }
static inline V real_part(I a) { return __builtin_convertvector(a, V); }
static inline I whole_part(V a) { return __builtin_convertvector(a, I); }
static inline V max(V a, V b) { return (a > b) | (a != a) ? a : b; }        // NaN wins, as in torch
static inline V min(V a, V b) { return (a < b) | (a != a) ? a : b; }
static inline I max(I a, I b) { return a > b ? a : b; }
static inline I min(I a, I b) { return a < b ? a : b; }
static inline I clamp(I a, integer last) { return min(max(a, I{}), whole(last)); }
static inline V abs(V a) { return a < 0 ? -a : a; }
static inline V sign(V a) { return real_part((a < 0) - (a > 0)); }
static inline I remainder(I a, I b) { I r = a % b; return r < 0 ? r + b : r; }

// Sine and cosine in plain arithmetic, which every compiler can do for all lanes at once. Reducing the angle to |r| <= pi/2
// takes away a whole number of half turns. Adding HALVES leaves that number in the last bits, and an odd one turns the sign.
constexpr bool FINE = sizeof(real) == 8;
constexpr real HALVES = FINE ? 6755399441055744.0 : 12582912.0f, PI_HIGH = FINE ? 3.141592653589793116 : 3.1415927410125732f,
               PI_LOW = FINE ? 1.2246467991473532e-16 : -8.7422776573475858e-8f;
static inline V nearest(V a) { return abs(a) < HALVES / 4 ? a + HALVES - HALVES : a; }     // whole number, the even one of two
static inline V half_turns(V a) { return a * (real)0.31830988618379067154 + HALVES; }
static inline V reduced(V a, V turns) { const V n = turns - HALVES; return a - n * PI_HIGH - n * PI_LOW; }
static inline V signed_by(V turns, V a) { return (V)((I)a ^ ((I)turns << (8 * sizeof(real) - 1))); }
template <size_t N> static inline V polynomial(V z, const double (&c)[N]) {
  V p = splat(c[N - 1]);
  for (int k = N - 2; k >= 0; --k) p = p * z + (real)c[k];
  return p;
}
static inline V sin(V a) {
  const V turns = half_turns(a), r = reduced(a, turns), z = r * r;
  if (FINE) return signed_by(turns, r + r * z * polynomial(z, {-0.16666666666666186, 0.008333333333285542, -0.00019841269825056424, 2.7557316600575163e-06,
                                                               -2.505188027532206e-08, 1.6048095450149664e-10, -7.373345070625189e-13}));
  return signed_by(turns, r + r * z * polynomial(z, {-0.16666659550397264, 0.008333066245654719, -0.00019809602878231882, 2.6057805903714665e-06}));
}
static inline V cos(V a) {
  const V turns = half_turns(a), r = reduced(a, turns), z = r * r;
  if (FINE) return signed_by(turns, polynomial(z, {1.0, -0.49999999999999983, 0.04166666666666437, -0.0013888888888785643, 2.4801587279147688e-05,
                                                   -2.755731652512416e-07, 2.0876567736515364e-09, -1.1463039266282336e-11, 4.6102931965648095e-14}));
  return signed_by(turns, polynomial(z, {1.0, -0.49999999549527463, 0.04166664072713093, -0.0013888403498198579, 2.4761885801489348e-05,
                                         -2.6077098310074524e-07}));
}

// Lane by lane, in a form the compiler can turn into calls of vector functions. Not inline, because it would then check
// every load in the program against the arrays of every call, and take ten times as long over a program with many of them.
#define ALONE static __attribute__((noinline, const))
#ifdef __clang__
#define AT_ONCE _Pragma("clang loop unroll(disable)") EACH      // or it takes so short a loop apart before it looks for vectors
#else
#define AT_ONCE _Pragma("omp simd") EACH
#endif
#define FUNCTION(f) \
  ALONE V f(V a) { alignas(64) real x[W], y[W]; V r; EACH x[l] = a[l]; AT_ONCE y[l] = std::f(x[l]); EACH r[l] = y[l]; return r; }
#define FUNCTION2(f) \
  ALONE V f(V a, V b) { \
    alignas(64) real x[W], y[W], z[W]; V r; EACH x[l] = a[l]; EACH y[l] = b[l]; AT_ONCE z[l] = std::f(x[l], y[l]); EACH r[l] = z[l]; return r; }
@FUNCTIONS@ FUNCTION2(atan2) FUNCTION2(pow) FUNCTION2(fmod)
static inline V remainder(V a, V b) { const V r = fmod(a, b); return (r != 0) & ((r < 0) != (b < 0)) ? r + b : r; }        // with the sign of b

static inline V gather(const real* table, I i) { V r; EACH r[l] = table[i[l]]; return r; }
static inline I gather(const int64_t* table, I i) { I r; EACH r[l] = table[i[l]]; return r; }
template <size_t N> static inline V pick(const std::array<V, N>& a, I i) { i = clamp(i, N - 1); V r; EACH r[l] = a[i[l]][l]; return r; }

template <int N, size_t K> static inline std::array<V, N> scatter(const I (&i)[K], const V (&v)[K]) {
  std::array<V, N> a{};
  for (size_t k = 0; k < K; ++k) { const I at = clamp(i[k], N - 1); EACH a[at[l]][l] += v[k][l]; }
  return a;
}

template <bool RIGHT> static inline I search(const real* sorted, int n, V v) {      // how many numbers come before each value
  I r;
  EACH {
    const real *p = sorted, x = v[l];
    for (int left = n; left > 0;) {
      const int half = (left + 1) / 2;
      p += (RIGHT ? p[half - 1] <= x : p[half - 1] < x) ? half : 0;
      left -= half;
    }
    r[l] = p - sorted;
  }
  return r;
}

template <int M, size_t N> static inline void sums(const V (&x)[N], const real* table, int down, int across, V* y) {
  V sum[M] = {};
  for (size_t n = 0; n < N; ++n) for (int m = 0; m < M; ++m) sum[m] += x[n] * table[n * down + m * across];
  for (int m = 0; m < M; ++m) y[m] = sum[m];
}
template <int M, size_t N> static std::array<V, M> product(const V (&x)[N], const real* table, int down, int across) {
  std::array<V, M> y;
  int m = 0;
  for (; m + 8 <= M; m += 8) sums<8>(x, table + m * across, down, across, &y[m]);       // as many as fit the registers
  if constexpr (M % 8) sums<M % 8>(x, table + m * across, down, across, &y[m]);
  return y;
}

// The product of a table with rows whose elements term(x, n) are so many and so much alike that it pays to fill the lanes with them
// instead of with rockets. A rocket that flies alone, and is therefore in every lane, then needs to be dealt with only once.
static inline V every(const real* table, int step) { V r; if (step == 1) memcpy(&r, table, sizeof r); else EACH r[l] = table[l * step]; return r; }
template <int M, int N, size_t K, class Term> static auto terms(const V (&given)[K], const real* table, int down, int across, Term term) {
  constexpr int R = std::tuple_size<decltype(term(given, 0))>::value;
  std::array<V, R * M> y;
  I differs{};
  for (size_t k = 0; k < K; ++k) differs |= given[k] != splat(given[k][0]);
  int alone = 1;
  EACH alone &= !differs[l];
  for (int l = 0; l < (alone ? 1 : W); ++l) {
    V x[K], sum[R * M] = {};
    for (size_t k = 0; k < K; ++k) x[k] = splat(given[k][l]);
    for (int n = 0; n < N; n += W) {
      const auto row = term(x, n);
      for (int m = 0; m < M; ++m) {
        const V weight = every(table + n * down + m * across, down);
        for (int r = 0; r < R; ++r) sum[r * M + m] += row[r] * weight;
      }
    }
    for (int k = 0; k < R * M; ++k) {
      real total = 0;
      for (int i = 0; i < W; ++i) total += sum[k][i];
      if (alone) y[k] = splat(total); else y[k][l] = total;
    }
  }
  return y;
}

// Lets a C function work on the rockets, each of which has a row of its input and of its output. One that flies alone, and is therefore
// in every lane, has only one.
template <int M, size_t N> static std::array<V, M> call_rows(const int64_t* entry, const V (&x)[N]) {
  double in[W][N], out[W][M];
  I differs{};
  for (size_t k = 0; k < N; ++k) { differs |= x[k] != splat(x[k][0]); EACH in[l][k] = x[k][l]; }
  int alone = 1;
  EACH alone &= !differs[l];
  ((void (*)(int, const void*, const double*, double*))entry[0])(alone ? 1 : W, entry + 1, in[0], out[0]);
  std::array<V, M> y;
  for (int k = 0; k < M; ++k) EACH y[k][l] = out[alone ? 0 : l][k];
  return y;
}

typedef void Block(const void* const* data, const V* in, V* out);
template <int N, size_t K> static inline std::array<V, N> call(Block* function, const void* const* data, const V (&in)[K]) {
  std::array<V, N> out;
  function(data, in, out.data());
  return out;
}

// Calls task(k) for every k below ``threads``, each in a thread of its own, or here if there are no more to be had.
template <class Task> static void share(int threads, const Task& task) {
  std::vector<std::thread> others;
  for (int k = 1; k < threads; ++k) {
    try { others.emplace_back([&task, k] { task(k); }); } catch (const std::system_error&) { task(k); }
  }
  task(0);
  for (auto& other : others) other.join();
}
"""

_PROGRAM = r"""
extern "C" void @NAME@(const void* const* data, const V* in, V* out) {
@CODE@
}
extern "C" const int @NAME@_layout[] = {@LAYOUT@};
"""

# Calls a program for any number of rockets.
_RUN = r"""
static inline void load(const real* rows, int width, int n, V* to) {        // lanes beyond the last row repeat it
  for (int c = 0; c < width; ++c) EACH to[c][l] = rows[std::min(l, n - 1) * width + c];
}
static inline void store(const V* from, int width, int n, real* rows) {
  for (int c = 0; c < width; ++c) for (int l = 0; l < n; ++l) rows[l * width + c] = from[c][l];
}

// Every input and output is an array of rows, whose widths are in ``layout``. A null pointer reads as zeros and is not written to.
// With ``joined``, there is one array for all outputs, whose rows hold them side by side.
extern "C" void run(Block* block, const int* layout, int64_t rows, int threads, const real* const* in, const void* const* data, real* const* out, int joined) {
  const int inputs = layout[0], outputs = layout[1], *const wide_in = layout + 3, *const wide_out = wide_in + inputs;
  int total_in = 0, total_out = 0;
  for (int k = 0; k < inputs; ++k) total_in += wide_in[k];
  for (int k = 0; k < outputs; ++k) total_out += wide_out[k];
  const int64_t vectors = (rows + W - 1) / W;
  share(threads, [&](int64_t thread) {
    const std::unique_ptr<V[]> a(new V[total_in]), b(new V[total_out]);
    for (int64_t first = vectors * thread / threads * W; first < vectors * (thread + 1) / threads * W; first += W) {
      const int n = std::min<int64_t>(W, rows - first);
      for (int k = 0, at = 0; k < inputs; at += wide_in[k++]) {
        if (in[k]) load(in[k] + first * wide_in[k], wide_in[k], n, &a[at]);
        else std::fill_n(&a[at], wide_in[k], V{});
      }
      block(data, a.get(), b.get());
      if (joined) { store(b.get(), total_out, n, out[0] + first * total_out); continue; }
      for (int k = 0, at = 0; k < outputs; at += wide_out[k++])
        if (out[k]) store(&b[at], wide_out[k], n, out[k] + first * wide_out[k]);
    }
  });
}
"""


def _filled_in(template: str, **parts: Any) -> str:
    return re.sub(r"@(\w+)@", lambda m: str(parts[m[1]]), template)


def lanes(dtype: torch.dtype) -> str:
    """The head of all native code in one precision."""
    functions = " ".join(f"FUNCTION({name})" for name in _SMOOTH if name not in ("sin", "cos"))
    return _filled_in(_LANES, REAL="double" if dtype == torch.float64 else "float", FUNCTIONS=functions)


def _source(programs: dict[str, _Program], data: Sequence[Tensor]) -> str:
    """The complete C++ file of some programs of one precision, which all get the same ``data``."""
    parts = [lanes(next(iter(programs.values())).dtype)]
    for name, program in programs.items():
        code, widths = program.code(), [v.size for v in program.outputs]
        pointers = [f"  const {kind}* const d{k} = (const {kind}*)data[{k}];" for k in sorted({int(k) for k in re.findall(r"\bd(\d+)\b", code)})
                    for kind in ["real" if data[k].is_floating_point() else "int64_t"]]
        layout = [len(program.widths), len(widths), program.shown or len(widths), *program.widths, *widths]
        parts.append(_filled_in(_PROGRAM, NAME=name, CODE="\n".join([*pointers, code]), LAYOUT=", ".join(map(str, layout))))
    return "".join([*parts, _RUN])


# --- building and keeping --------------------------------------------------------------------------------------

# The search for operations to combine into vectors (slp) finds nothing here, but keeps clang busy for minutes.
_FLAGS = ("-O3", "-fno-tree-slp-vectorize", "-std=c++17", "-fPIC", "-shared", "-pthread", "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=fast", "-w")


def default_cache_dir() -> Path:
    """Where libraries are kept unless the caller wants them elsewhere."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ember" / "native"


def _private(folder: Path) -> Path:
    """The folder, once it is certain that nobody else can put code there for us to run."""
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError as error:
        raise _Unsupported(f"there is no place to keep it ({error}); set the environment variable XDG_CACHE_HOME to a folder of yours") from None
    if os.name == "posix":
        status = folder.stat()
        if status.st_uid != os.getuid() or status.st_mode & 0o022:
            raise _Unsupported(f"the cache folder {folder} belongs to somebody else or can be changed by others; run 'chmod go-w' on it or use another one")
    return folder


def _tidy(folder: Path) -> None:
    """Remove what has not been used for a month. Every change of the physics or of torch leaves libraries behind."""
    for path in folder.iterdir():
        if re.fullmatch(r"\w+-[0-9a-f]{32}-\w+(\.so|\.json)?", path.name):       # nothing but what comes from here
            with contextlib.suppress(OSError):      # another process may be doing the same
                status = path.stat()
                if time.time() - max(status.st_atime, status.st_mtime) > 30 * 86400:
                    shutil.rmtree(path) if path.is_dir() else path.unlink()


def _digest(*parts: bytes | str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode() if isinstance(part, str) else part)
        h.update(b"\0")
    return h.hexdigest()


# What programs are made from, this file included. It is read now, because the code in memory stays what it is when a file is edited later.
_PHYSICS = [f for part in ("aero", "core", "dynamics", "environment", "propulsion") for f in sorted((Path(__file__).parents[1] / part).glob("*.py"))]
_SOURCE = _digest(*(f.read_bytes() for f in _PHYSICS))
_STARTED, _PROCESS = time.time(), os.urandom(16).hex()


@functools.lru_cache(maxsize=1024)
def _source_of(thing: Any) -> str:
    """Stands for the source code of a class or a function, together with all else in its file."""
    with contextlib.suppress(OSError, TypeError):
        file = Path(inspect.getsourcefile(thing))
        if file in _PHYSICS:
            return file.name
        if file.stat().st_mtime < _STARTED:
            return _digest(file.read_bytes())
    return f"{_PROCESS} {id(thing)}"        # edited since, or typed into a notebook: no other process can tell whether it has the same


@functools.lru_cache
def _processor() -> str:
    """What decides which instructions a library may contain. Different machines can share a home folder."""
    try:
        return next(line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith(("flags", "Features")))
    except (OSError, StopIteration):
        return f"{platform.system()} {platform.machine()} {platform.processor()}"


def _compile(source: str, library: Path) -> None:
    wishes = [shlex.split(os.environ.get("CXX", "")), ["g++"], ["clang++"], ["c++"]]
    compiler = next((c for c in wishes if c and shutil.which(c[0])), None)
    if compiler is None:
        raise _Unsupported("there is no C++ compiler; install g++ or clang++, or name one in the environment variable CXX")
    native = ["-mcpu=native"] if platform.machine() in ("arm64", "aarch64") else ["-march=native", "-mprefer-vector-width=512"]
    if os.name == "nt" and Path(compiler[0]).stem not in ("zig", "clang++"):
        native = []     # GCC does not align the stack of 64-bit Windows for wide vectors (its bug 54412), and the program crashes
    # Loops over exp and its like become calls of the vector functions of the system's library, which Windows has not got.
    # gcc knows them, clang has to be told.
    vectors = {"Darwin": ["-fveclib=Darwin_libsystem_m"], "Windows": []}.get(platform.system(), ["-fveclib=libmvec"])
    file = library.with_suffix(".cpp")
    file.write_text(source)
    for wishes in ([*native, "-fopenmp-simd", *vectors], [*native, "-fopenmp-simd"], native, []):   # not every compiler has all of it or knows the processor
        command = [*compiler, *_FLAGS, *wishes, str(file), "-o", str(library), "-lm", *self_contained(compiler)]
        run = subprocess.run(command, capture_output=True, text=True, check=False, timeout=600)
        if run.returncode == 0:
            return
        if run.returncode < 0:      # which says nothing about the options, so there must not be a library with fewer of them
            raise _Unsupported(f"{compiler[0]} was stopped by signal {-run.returncode}")
    raise _Unsupported(f"{compiler[0]} failed: " + next((line for line in run.stderr.splitlines() if "error" in line), run.stderr[:200]))


def _fits(compiled_in: Mapping[str, float], numbers: Mapping[str, Any]) -> bool:
    """Whether the numbers that are part of some code still have the same values, be they NaN."""
    return all(repr(numbers.get(path)) == repr(v) for path, v in compiled_in.items())


class _Library:
    """A C++ function that is looked up in the cache, or else written, compiled and added to it.

    Args:
        kind: what the files are called, besides a hash.
        parts: returns what the code depends on, besides the source of the physics, torch and the processor.
        numbers: the floats of the plant by path. Some may turn out to be compiled into the code.
        write: returns the C++ source, and the numbers that are compiled into it.
        load: makes a function of a library. With True as its second argument it checks it, too, and raises if it is not right.
        freeze: called before the compiler starts. What ``write`` and ``load`` refer to must not change from then on.

    In the end there is either the function, ``loaded``, or the reason why there is none, ``failure``.
    """

    _right: set[tuple[str, str]] = set()        # path and digest of all files that this process has checked
    _writing = threading.Lock()                 # one writes at a time, first come, first served: writing is Python, and two would only wait for each other

    def __init__(self, folder: Path, kind: str, parts: Callable[[], Sequence[str | bytes]], numbers: dict[str, float],
                 write: Callable[[], tuple[str, dict[str, float]]], load: Callable[[Path, bool], Any], freeze: Callable[[], None] = lambda: None):
        self.folder, self.kind, self.parts, self.numbers, self.write, self.load, self.freeze = folder, kind, parts, numbers, write, load, freeze
        self.loaded: Any = None
        self.failure: Exception | None = None
        self.compiled_in: dict[str, float] = {}
        self.builder = threading.Thread(target=self._attempt, args=[self._build], name=f"building native code ({kind})")

    def obtain(self, *, background: bool) -> None:
        """Look the library up, and start building it if it is not there."""
        self._attempt(self._find)
        if self.loaded is None and self.failure is None:
            self._attempt(self.freeze)
        if self.loaded is None and self.failure is None:
            self.builder.start()
            if not background:
                self.builder.join()

    def _attempt(self, way: Callable[[], Any]) -> None:
        try:
            with torch.inference_mode(False):
                self.loaded = way()
        except Exception as error:  # noqa: BLE001 - whatever it is, there is still the eager plant
            self.failure = error

    def _find(self) -> Any:
        self.name = f"{self.kind}-{_digest(_SOURCE, torch.__version__, _processor(), *self.parts())[:32]}"
        for note in sorted(_private(self.folder).glob(f"{self.name}-*.json")):
            with contextlib.suppress(Exception):        # damaged, or no longer right: it will be built again
                facts, library = json.loads(note.read_text()), note.with_suffix(".so")
                if _fits(facts["numbers"], self.numbers) and _digest(library.read_bytes()) == facts["digest"]:
                    known = str(library), facts["digest"]
                    loaded = self.load(library, known not in self._right)
                    self._right.add(known)
                    self.compiled_in = facts["numbers"]
                    return loaded
        return None

    def _build(self) -> Any:
        """Write, compile and check the library, and only then put it into the cache."""
        _tidy(self.folder)
        # Windows deletes nothing that is loaded. What stays behind is tidied up one day.
        with tempfile.TemporaryDirectory(dir=self.folder, prefix=f"{self.name}-", ignore_cleanup_errors=True) as scratch:
            with self._writing:
                source, numbers = self.write()
            built = Path(scratch) / f"{self.name}-built.so"
            _compile(f'{source}extern "C" const char name[] = "{self.name}";\n', built)
            # Somebody else may be building the same at this moment, and no two builds are alike everywhere. With the
            # contents in the name, neither library can end up with the note of the other.
            digest = _digest(built.read_bytes())
            library = built.rename(built.with_name(f"{self.name}-{digest[:16]}.so"))
            loaded = self.load(library, True)
            note = library.with_suffix(".json")
            note.write_text(json.dumps({"numbers": numbers, "digest": digest}))
            for file in (library, note):        # in this order, because the note says that the library is complete
                file.chmod(0o600)               # nobody else may change it, whatever the umask
                add_file(file, self.folder / file.name)
        self.compiled_in = numbers
        return loaded


# --- calling -----------------------------------------------------------------------------------------------------

_FEW = 32           # rows up to which the outputs share an array, which is faster to allocate and slower to use
_MANY_ROWS = 256    # rows from which it pays to start other threads
_local = threading.local()


def threads() -> int:
    """How many threads native code may use: as many as torch, unless :func:`native_threads_only` has taken them away from torch."""
    return getattr(_local, "threads", None) or torch.get_num_threads()


@contextlib.contextmanager
def native_threads_only(count: int | None = None) -> Iterator[None]:
    """Lets native code have all threads, or ``count``, and torch only one, in the Python thread that calls this.

    A batch of flights is full of operators on tensors of medium size. For each of them torch would wake its
    threads and let them wait for one another, which takes several times as long as the work if the
    processor has other things to do as well.
    """
    before, _local.threads, of_torch = getattr(_local, "threads", None), count or threads(), torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(of_torch)
        _local.threads = before


def _open(path: Path) -> ctypes.CDLL:
    library = ctypes.CDLL(str(path))
    if not path.name.startswith(ctypes.cast(library.name, ctypes.c_char_p).value.decode() + "-"):
        raise _Unsupported("the library was built for something else")       # and could crash if it were called
    return library


def _pointers(tensors: Sequence[Tensor | None]) -> ctypes.Array:
    return (ctypes.c_void_p * len(tensors))(*[None if v is None else v.data_ptr() for v in tensors])


class _Loaded:
    """One of the C++ functions of a library, with its data.

    Args:
        name: of the function.
        data: pointers to the numbers of the vehicle, or the ``address`` of another function to call.
        owner: what these pointers lead to. It has to live as long as this function, which a gradient
            that is still to be computed can keep in use when the plant is long forgotten.

    Attributes:
        inputs, outputs: numbers per row in each.
        shown: outputs that are for the caller. The others are for the gradient function, which takes the
            inputs, these other outputs, and the sensitivity to each output shown.
        address: pointers to the function and to its data, for programs that call it.
        owner: as given.
    """

    def __init__(self, library: ctypes.CDLL, name: str, data: ctypes.Array, dtype: torch.dtype, owner: Any):
        self.dtype = dtype
        self._block, self._layout = (ctypes.cast(getattr(library, symbol), ctypes.c_void_p) for symbol in (name, f"{name}_layout"))
        self.give(data, owner)
        self._run = library.run
        self._run.argtypes, self._run.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, *[ctypes.c_void_p] * 3, ctypes.c_int], None
        layout = ctypes.cast(self._layout, ctypes.POINTER(ctypes.c_int))
        inputs, outputs, self.shown = layout[:3]
        self.inputs, self.outputs = layout[3:3 + inputs], layout[3 + inputs:3 + inputs + outputs]

    def give(self, data: ctypes.Array, owner: Any) -> None:
        """Exchange the data."""
        self._data, self.owner = data, owner
        self.address = (ctypes.c_void_p * 2)(self._block, ctypes.addressof(data))

    def __call__(self, inputs: Sequence[Tensor | None], wanted: Sequence[bool]) -> list[Tensor | None]:
        """The outputs that are wanted, (rows, width) each. Inputs that are None count as zero."""
        inputs = [v if v is None else v.contiguous() for v in inputs]
        rows = len(inputs[0])
        joined = rows <= _FEW and all(wanted)
        if joined:
            arrays = [torch.empty(rows, sum(self.outputs), dtype=self.dtype)]
        else:
            arrays = [torch.empty(rows, w, dtype=self.dtype) if wish else None for wish, w in zip(wanted, self.outputs)]
        self._run(self._block, self._layout, rows, threads() if rows >= _MANY_ROWS else 1, _pointers(inputs), self._data, _pointers(arrays), joined)
        return list(arrays[0].split_with_sizes(self.outputs, 1)) if joined else arrays


class _Differentiable(torch.autograd.Function):
    """The first ``shown`` outputs of a C++ function whose gradient is another one."""

    @staticmethod
    def forward(ctx, value: _Loaded, gradient: _Loaded, shown: int, *inputs: Tensor):
        outputs = value(inputs, [k < shown or k >= value.shown for k in range(len(value.outputs))])
        ctx.gradient, ctx.absent = gradient, value.shown - shown
        ctx.save_for_backward(*inputs, *outputs[value.shown:])
        ctx.set_materialize_grads(False)
        return tuple(outputs[:shown])

    @staticmethod
    @once_differentiable
    def backward(ctx, *seeds):
        return None, None, None, *ctx.gradient([*ctx.saved_tensors, *seeds, *[None] * ctx.absent], ctx.needs_input_grad[3:])


# --- checking ------------------------------------------------------------------------------------------------------

_TOLERANCE = {torch.float64: 1e-10, torch.float32: 1e-3}    # difference from the eager plant, over the largest value; a good library stays 100 times below


def _some_conditions(plant: Plant, rows: int, dtype: torch.dtype) -> tuple[Tensor, ...]:
    """Random but plausible ``t, x, *held`` from all phases of a flight, always the same ones."""
    generator = torch.Generator().manual_seed(0)
    uniform = lambda low, high, size: low + (high - low) * torch.rand(rows, size, generator=generator, dtype=dtype)  # noqa: E731
    normal = lambda spread, size: spread * torch.randn(rows, size, generator=generator, dtype=dtype)  # noqa: E731
    ep = EpisodeParams(torch.cat([uniform(*p.spread, p.size) for p in PARAMS], dim=-1))
    ctx = plant.context(ep)
    t = uniform(0.0, 5.0, 1)
    x = torch.cat([
        normal(30.0, 2), uniform(0.0, 500.0, 1), nn.functional.normalize(normal(0.3, 4) + t.new_tensor([0.0, 0.0, 0.0, 1.0]), dim=-1),
        normal(20.0, 3), normal(1.0, 3), normal(0.05, 2), normal(0.5, 2), uniform(0.0, 0.1, plant.layout.dim - S.BASE),
    ], dim=-1)
    phase = torch.arange(rows).unsqueeze(-1) % 4        # guided, burning, coasting, descending
    never = torch.full_like(t, NEVER)
    return t, x, *held(uniform(-0.1, 0.1, plant.controls.dim), ctx.replace(
        on_rail=ctx.on_rail * (phase == 0),
        t_ignite=torch.where(phase < 2, t * uniform(0.0, 1.0, ctx.t_ignite.shape[1]), never),
        t_deploy=torch.where(phase == 3, t * uniform(0.0, 1.0, ctx.t_deploy.shape[1]), never),
        fill_time=uniform(0.1, 1.0, ctx.fill_time.shape[1]),
    ))


def _variations(inputs: Sequence[Tensor], rows: int = 40) -> list[Tensor]:
    """The first rows of ``inputs``, repeated as often as necessary, with every number but those of the first row changed a little."""
    generator, which = torch.Generator().manual_seed(0), torch.arange(rows)

    def vary(v: Tensor) -> Tensor:
        v = v.detach()[which % len(v)]
        change, shift = torch.randn(2, *v.shape, generator=generator, dtype=v.dtype) * (which > 0).unsqueeze(-1)
        return v * (1.0 + 0.1 * change) + 0.01 * shift

    return [vary(v) for v in inputs]


def _check(loaded: _Loaded, eager: Callable[..., Sequence[Tensor]], inputs: Sequence[Tensor]) -> None:
    """Raise unless a C++ function returns what the Python function ``eager`` does."""
    def reference(given: Sequence[Tensor]) -> list[Tensor]:
        with torch.no_grad():
            return list(eager(*given))

    _compare(loaded, reference, inputs, loaded.outputs[:loaded.shown])


def _check_gradient(loaded: _Loaded, value: _Loaded, eager: Callable[..., Sequence[Tensor]], inputs: Sequence[Tensor]) -> None:
    """The same for a gradient function, which goes with the function ``value``."""
    outputs = value(inputs, [True] * len(value.outputs))
    generator = torch.Generator().manual_seed(1)
    sizes = [v.nan_to_num(posinf=0.0, neginf=0.0).abs().amax() for v in outputs[:value.shown]]
    seeds = [torch.randn(v.shape, generator=generator, dtype=v.dtype) / (size + 1e-6) for v, size in zip(outputs, sizes)]

    def reference(given: Sequence[Tensor]) -> list[Tensor]:
        with torch.enable_grad():
            leaves = [v.detach().clone().requires_grad_() for v in given[:len(inputs)]]
            return _vjp(eager(*leaves), seeds, leaves)

    _compare(loaded, reference, [*inputs, *outputs[value.shown:], *seeds], loaded.outputs)


def _compare(loaded: _Loaded, reference: Callable[[Sequence[Tensor]], list[Tensor]], inputs: Sequence[Tensor], widths: Sequence[int]) -> None:
    """Raise unless a C++ function agrees with ``reference``, up to a small fraction of the largest value.

    What rounding errors of the inputs do to the result is allowed for, too, because some results,
    like the error estimate of an accurate step, are little else. One row in ten may be an exception:
    rounding can take it to the other side of a threshold, where a derivative or the verdict on a step
    is a different one.
    """
    generator, eps = torch.Generator().manual_seed(2), torch.finfo(loaded.dtype).eps
    nudge = lambda v: v * (1.0 + 4.0 * eps * torch.randn(v.shape, generator=generator, dtype=v.dtype).sign())  # noqa: E731
    expected, nudged = reference(inputs), reference([nudge(v) for v in inputs])
    if loaded.inputs != [v.shape[1] for v in inputs] or widths != [v.shape[1] for v in expected]:
        raise _Unsupported("the native code has other inputs or outputs")
    for k, (native, eager, other) in enumerate(zip(loaded(inputs, [True] * len(loaded.outputs)), expected, nudged)):
        if eager.numel():
            usable = eager.isfinite() & other.isfinite()        # some random condition may be absurd
            eager, off, noise = (torch.where(usable, v, 0.0).abs() for v in (eager, (native - eager).nan_to_num(nan=math.inf), other - eager))
            allowed = _TOLERANCE[loaded.dtype] * (eager.amax(0) + 0.01 * eager.max()) + 1e3 * noise.amax(0) + 1e-30
            wrong = (off > allowed).any(1)
            if int(wrong.sum()) > len(wrong) // 10:
                raise _Unsupported(f"output {k} of the native code is off by {float((off / allowed).max()):.2g} times what is allowed")


# --- functions of other objects --------------------------------------------------------------------------------------------


class CompiledFunctions:
    """Functions of an object, such as a flight computer, as native code that other native code can call.

    ::

        native = CompiledFunctions("tick", loop, {"tick": tick}, {"tick": (t, x, ctx)})
        native("tick", t, x, ctx)   # what tick(loop, t, x, ctx) returns
        native["tick"].address      # for other native code; None instead of a function while it is being built, or if that is not possible

    How they are recorded, built, kept and checked is told at the top of this file.

    Args:
        kind: what the files are called, besides a hash.
        thing: every tensor and float in it is a variable of the code. The others of its attributes are compiled in.
        functions: by name, defined at the top level of a module. They are called with ``thing`` and their inputs,
            and return tensors, nested in dataclasses, dictionaries or tuples if they like.
        examples: the inputs of one call of each, nested in the same way, with a row for each rocket.
        sources: the code of what the functions use beyond the physics and the classes of the modules in ``thing``.
        background: False waits for the compiler when a function is needed for the first time.
    """

    def __init__(self, kind: str, thing: nn.Module, functions: dict[str, Callable], examples: dict[str, Sequence[Any]], *,
                 sources: Sequence[str | bytes] = (), background: bool = True, cache_dir: str | Path | None = None):
        self._kind, self._thing, self._functions, self._sources, self._background = kind, thing, functions, sources, background
        self._folder = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        self._dtype = next(v.dtype for v in flatten(tuple(examples.values())) if v.is_floating_point())
        self._examples = {name: [_as_rows(v.detach(), self._dtype) for v in flatten(given)] for name, given in examples.items()}
        self._assemblers = {name: assembler(given) for name, given in examples.items()}
        self._results: dict[str, Callable[[Sequence[Tensor]], Any]] = {}
        self._nesting = [f"{name}: {_nesting(given)}" for name, given in examples.items()]
        self._look_up(_Parts(thing, self._dtype))

    def __getitem__(self, name: str) -> _Loaded | None:
        if not self._background:
            self.wait()
        if not _fits(self._library.compiled_in, self._parts.numbers):       # Python may take another branch
            self._look_up(self._parts)
            return self[name]
        if self._library.loaded is None:
            return None
        function = self._library.loaded[name]
        if function.owner is not self._parts.data:
            function.give(_pointers(self._parts.data), self._parts.data)
        return function

    def __call__(self, name: str, *inputs: Any) -> Any:
        """What the function returns for these inputs. It runs as it is until there is native code, and if it does not take them."""
        native = self[name]
        if native is None or not self.takes(name, *inputs):
            return self._functions[name](self._thing, *inputs)
        if name not in self._results:
            self._results[name] = assembler(self._functions[name](self._thing, *self._assemblers[name](self._examples[name])))
        return self._results[name](native([_as_rows(v, self._dtype) for v in flatten(inputs)], [True] * len(native.outputs)))

    def takes(self, name: str, *inputs: Any) -> bool:
        """Whether these inputs have the same widths as the examples."""
        return [v.shape[1:].numel() for v in flatten(inputs)] == [v.shape[1] for v in self._examples[name]]

    @property
    def failure(self) -> Exception | None:
        """Why there is no native code, if there will be none."""
        if not self._background:
            self.wait()
        return self._library.failure

    def wait(self) -> bool:
        """Block until the code is there. False if there will be none."""
        if self._library.builder.is_alive():
            self._library.builder.join()
        return self._library.loaded is not None

    def refresh(self) -> None:
        """Read the numbers of the object again. If something else in it has changed, too, there will be other code."""
        before, self._parts = self._parts, _Parts(self._thing, self._dtype)
        if self._parts.structure != before.structure:
            self._look_up(self._parts)

    def _call(self, name: str) -> Callable[..., Any]:
        """A function in the form ``f(thing, *inputs)`` with (rows, width) tensors of real numbers for inputs."""
        function, assemble = self._functions[name], self._assemblers[name]
        return lambda thing, *inputs: function(thing, *assemble(inputs))

    def _look_up(self, parts: _Parts) -> None:
        described = parts

        def freeze() -> None:
            nonlocal parts
            parts = _Parts(copy.deepcopy(self._thing), self._dtype)

        def hashed() -> list[str | bytes]:
            return [*described.structure, *(_source_of(type(m)) for m in self._thing.modules()), *self._nesting, *self._sources,
                    *(f"{f.__module__}.{f.__qualname__}" for f in self._functions.values()), *(_source_of(f) for f in self._functions.values())]

        def write() -> tuple[str, dict[str, float]]:
            return _write({name: (self._call(name), [v.shape[1] for v in self._examples[name]]) for name in self._functions}, parts)

        def load(path: Path, check: bool) -> dict[str, _Loaded]:
            library, data = _open(path), _pointers(parts.data)
            loaded = {name: _Loaded(library, name, data, self._dtype, parts.data) for name in self._functions}
            for name, function in loaded.items() if check else ():
                eager = lambda *inputs, name=name: [_as_rows(v, self._dtype) for v in flatten(self._call(name)(parts.thing, *inputs))]  # noqa: E731
                _check(function, eager, _variations(self._examples[name]))
            return loaded

        self._parts = described
        self._library = _Library(self._folder, self._kind, hashed, described.floats, write, load, freeze)
        self._library.obtain(background=True)


class CompiledSource:
    """C++ that is written by hand, to follow the head of all native code: a library that is built once and kept like the others.

    Args:
        kind: what the file is called, besides a hash.
        dtype: what ``real`` is in it.
    """

    def __init__(self, kind: str, source: str, dtype: torch.dtype, *, background: bool = True, cache_dir: str | Path | None = None):
        source = lanes(dtype) + source
        self._library = _Library(Path(cache_dir) if cache_dir is not None else default_cache_dir(), kind, lambda: [source], {},
                                 lambda: (source, {}), lambda path, check: _open(path))
        self._background = background
        self._library.obtain(background=True)

    @property
    def library(self) -> ctypes.CDLL | None:
        """None while it is being built, for which this waits unless it may happen in the background, or if that is not possible."""
        if not self._background:
            self.wait()
        return self._library.loaded

    @property
    def failure(self) -> Exception | None:
        return self._library.failure

    def wait(self) -> bool:
        """Block until the library is there. False if there will be none."""
        if self._library.builder.is_alive():
            self._library.builder.join()
        return self._library.loaded is not None


def _nesting(value: Any) -> str:
    """The types and widths in something that :func:`flatten` can take."""
    if isinstance(value, Tensor):
        return f"{value.dtype} {tuple(value.shape[1:])}"
    if value is None or isinstance(value, EpisodeParams):
        return type(value).__name__
    if isinstance(value, (tuple, list)):
        entries = enumerate(value)
    else:
        entries = value.items() if isinstance(value, dict) else ((f.name, getattr(value, f.name)) for f in dataclasses.fields(value))
    return f"{type(value).__name__}({', '.join(f'{name}: {_nesting(part)}' for name, part in entries)})"


# --- the compiled plant ------------------------------------------------------------------------------------------------


def _rk4(f: Callable[[Tensor, Tensor], Tensor], t: Tensor, x: Tensor, dt: Tensor) -> tuple[Tensor]:
    return (rk4_step(f, t, x, dt),)


class CompiledPlant:
    """Does what the plant does where it is called, many times faster.

    The first time a vehicle of a new structure is seen its code has to be built, which takes a few
    seconds; the eager plant serves in the meantime. Code for gradients is built when a gradient is
    first asked for. Later processes find both in the cache.

    Args:
        plant: copied, so later changes to it have no effect here.
        background: False waits for the compiler instead of flying eagerly until it is done. Results
            are then the same to the last bit in every run. Otherwise they depend on when the native code
            takes over, and an adaptive integrator turns a difference in the last bit into one of the
            size of its own error, because it chooses other steps.
        cache_dir: where libraries are kept, ``ember/native`` in the user's cache folder by default.
            They are run without further questions, so nobody else may have write access.

    Whatever else a plant has (``layout``, ``controls``, ``context``, ``propulsion``, ...) is there, too.
    Gradients flow to ``t``, ``x``, ``u`` and the context, and only once. Second derivatives need the
    plant itself. So do gradients with respect to the numbers of the vehicle, and the transforms of
    ``torch.func``; for these it takes over by itself.
    """

    def __init__(self, plant: Plant, *, background: bool = True, cache_dir: str | Path | None = None):
        self._background, self._cache_dir, self._usable, self._warned = background, cache_dir, False, False
        self._libraries: dict[tuple, _Library] = {}
        self.plant = plant
        try:
            self._folder = Path(cache_dir) if cache_dir is not None else default_cache_dir()
            with torch.inference_mode(False), torch.no_grad():
                self._take_apart(plant)
        except Exception as error:  # noqa: BLE001 - whatever it is, there is still the eager plant
            self._warn(error)
        else:
            self._usable = True
            self._plant_code(gradient=False)

    def _take_apart(self, plant: Plant) -> None:
        """Copy the plant and separate its numbers from its structure."""
        numbers: dict[str, Tensor | float] = {}
        _separate(plant, numbers.setdefault, frozenset())
        if any(isinstance(v, Tensor) and v.requires_grad for v in numbers.values()):
            raise _Unsupported("gradients with respect to the numbers of a vehicle need the plant itself")
        self.plant = copy.deepcopy(plant)
        self._dtype = next(v.dtype for v in numbers.values() if isinstance(v, Tensor) and v.is_floating_point())
        self._parts = _Parts(self.plant, self._dtype)
        self._conditions = _some_conditions(self.plant, 40, self._dtype)
        self._assemble = assembler(_evaluate(self.plant, *self._conditions))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.plant, name)

    def __reduce__(self) -> tuple[Any, ...]:
        """Copies and pickles contain the plant only and look the native code up again."""
        return functools.partial(CompiledPlant, background=self._background, cache_dir=self._cache_dir), (self.plant,)

    # -- what a plant does --------------------------------------------------------------------------

    def __call__(self, t: Tensor, x: Tensor, u: Tensor, ctx: EpisodeContext) -> Tensor:
        """State derivative, like ``plant(t, x, u, ctx)``."""
        outputs = self._call((t, x, *held(u, ctx)), 1, self._plant_code)
        return outputs[0] if outputs is not None else self.plant(t, x, u, ctx)

    def evaluate(self, t: Tensor, x: Tensor, u: Tensor, ctx: EpisodeContext) -> PlantOutput:
        """Everything known at one instant, like ``plant.evaluate(t, x, u, ctx)``."""
        outputs = self._call((t, x, *held(u, ctx)), None, self._plant_code)
        return self._assemble(outputs) if outputs is not None else self.plant.evaluate(t, x, u, ctx)

    def launch_state(self, ctx: EpisodeContext, roll: float = 0.0) -> Tensor:
        """Like ``plant.launch_state(ctx, roll)``."""
        return Plant.launch_state(self, ctx, roll)

    # -- and what is built on it ----------------------------------------------------------------------

    def step(self, t: Tensor, x: Tensor, u: Tensor, ctx: EpisodeContext, dt: float | Tensor) -> Tensor:
        """State after an RK4 step of ``dt`` seconds, like ``core.integrate.rk4_step`` on the plant."""
        return self.run(_rk4, (t, x, dt), u, ctx)[0]

    def run(self, function: Callable[..., Sequence[Tensor]], inputs: Sequence[Tensor | float], u: Tensor, ctx: EpisodeContext,
            **structure: Any) -> Sequence[Tensor]:
        """``function(f, *inputs, **structure)`` in native code, ``f(t, x)`` being the state derivative under ``u`` and ``ctx``.

        For the steps of integrators, whose own arithmetic would otherwise take longer than the plant.

        Args:
            function: defined at the top level of a module and made of torch operators on (rows, width)
                tensors. It returns a sequence of such tensors, all of them real. A change in its file
                leads to new code; if it uses functions from other files, except those of the physics,
                a change there is only found if it makes a difference to the call that comes first.
            inputs: tensors with one row for each rocket, or a number for all of them.
            structure: what else the function needs to know. It may branch on this, but not on ``inputs``.
        """
        if getattr(sys.modules[function.__module__], function.__qualname__, None) is not function:
            raise TypeError(f"{function.__qualname__} is not defined at the top level of its module, so what it refers to could change without notice")
        inputs = [v if isinstance(v, Tensor) else u.new_full((len(u), 1), v) for v in inputs]
        everything = (*inputs, *held(u, ctx))
        outputs = self._call(everything, None, lambda gradient: self._function_code(function, structure, everything, gradient))
        return outputs if outputs is not None else function(lambda t, x: self(t, x, u, ctx), *inputs, **structure)

    # -- for other native code ------------------------------------------------------------------------

    @property
    def build_options(self) -> dict[str, Any]:
        """How this code was asked for: ``background`` and ``cache_dir``, for more that goes with it."""
        return {"background": self._background, "cache_dir": self._cache_dir}

    def native(self, function: Callable[..., Sequence[Tensor]] | None = None, inputs: Sequence[Tensor] = (), u: Tensor | None = None,
               ctx: EpisodeContext | None = None, **structure: Any) -> _Loaded | None:
        """The code of the plant, whose inputs are ``t, x, *held(u, ctx)`` and whose first output is the state derivative, or of what :meth:`run`
        does with these arguments. None while it is being built, or if that is not possible."""
        if not self._usable:
            return None
        if function is None:
            return self._plant_code(False)
        return self._function_code(function, structure, (*inputs, *held(u, ctx)), False)

    def wait(self, *, gradient: bool = False) -> bool:
        """Block until no code is being built any more, that for gradients of the plant included if wanted. False if some of it failed."""
        self._join()
        if gradient and self._usable:
            self._plant_code(gradient=True)
            self._join()
        return self._usable and all(library.loaded is not None for library in self._libraries.values())

    # -- machinery ---------------------------------------------------------------------------------------

    def _join(self) -> None:
        for library in list(self._libraries.values()):
            if library.builder.is_alive():
                library.builder.join()

    def _call(self, inputs: Sequence[Tensor], shown: int | None, code: Callable[[bool], _Loaded | None]) -> Sequence[Tensor] | None:
        """The first ``shown`` outputs of a C++ function, or None if the eager plant has to do it."""
        if not self._usable or not inputs[0].numel():
            return None
        obstacle = self._obstacle(inputs)
        value = None if obstacle else code(False)
        if value is not None and value.inputs != [v.shape[1] for v in inputs]:
            obstacle = f"it was called with rows of {[v.shape[1] for v in inputs]} numbers instead of {value.inputs}"
        if obstacle:
            self._warn(obstacle)
        if obstacle or value is None:
            return None
        shown = value.shown if shown is None else shown
        if torch.is_grad_enabled() and any(v.requires_grad for v in inputs):
            gradient = code(True)
            return None if gradient is None else _Differentiable.apply(value, gradient, shown, *inputs)
        return value(inputs, [k < shown for k in range(len(value.outputs))])[:shown]

    def _obstacle(self, inputs: Sequence[Tensor]) -> str | None:
        """Why these inputs cannot be handed to C++, if they cannot."""
        if torch._C._are_functorch_transforms_active() or torch.autograd.forward_ad._current_level >= 0:
            return "torch.func and forward-mode gradients have to see every operator"
        first = inputs[0].shape
        for v in inputs:
            shape = v.shape
            if len(shape) != 2 or shape[0] != first[0] or v.dtype != self._dtype or not v.is_cpu:
                return (f"it was called with a {v.dtype} tensor of shape {tuple(shape)} on {v.device}, "
                        f"where it takes {self._dtype} on the CPU with as many rows as the time, which has shape {tuple(first)}")
        return None

    def _plant_code(self, gradient: bool) -> _Loaded | None:
        return self._code((gradient,), lambda: self._plant_library(gradient))

    def _function_code(self, function: Callable, structure: dict[str, Any], inputs: Sequence[Tensor], gradient: bool) -> _Loaded | None:
        key = (function, gradient, *(v.shape[1] for v in inputs), *structure.items())
        return self._code(key, lambda: self._function_library(function, structure, inputs, gradient))

    def _code(self, key: tuple, make: Callable[[], _Library | None]) -> _Loaded | None:
        """The function of a library, if it is there by now. Asking for the first time looks it up or starts building it."""
        library = self._libraries.get(key)
        if library is None:
            library = make()
            if library is None:         # something it depends on is not there
                return None
            self._libraries[key] = library
            library.obtain(background=self._background)
        if library.failure is not None:
            self._warn(library.failure)
        return library.loaded

    def _plant_library(self, gradient: bool) -> _Library | None:
        value = self._plant_code(False) if gradient else None
        if gradient and value is None:
            return None

        def parts() -> list[str | bytes]:
            return [*self._parts.structure, *(_source_of(type(m)) for m in self.plant.modules()), f"gradient: {gradient}"]

        def write() -> tuple[str, dict[str, float]]:
            return _write({"block": (_evaluate, [v.shape[1] for v in self._conditions])}, self._parts, gradient=gradient)

        def load(path: Path, check: bool) -> _Loaded:
            loaded = _Loaded(_open(path), "block", _pointers(self._parts.data), self._dtype, self._parts.data)
            if check:
                _check_gradient(loaded, value, self._outputs, self._conditions) if gradient else _check(loaded, self._outputs, self._conditions)
            return loaded

        return _Library(self._folder, "gradient" if gradient else "plant", parts, self._parts.floats, write, load)

    def _outputs(self, *inputs: Tensor) -> list[Tensor]:
        """All outputs of the eager plant for ``t, x, *held``, (rows, width) each."""
        return [v.flatten(1) for v in flatten(_evaluate(self.plant, *inputs))]

    def _function_library(self, function: Callable, structure: dict[str, Any], inputs: Sequence[Tensor], gradient: bool) -> _Library | None:
        plant = self._plant_code(gradient)
        value = self._function_code(function, structure, inputs, False) if gradient else plant
        if plant is None or value is None:
            return None
        own = len(inputs) - len(self._conditions) + 2       # the others are those of ``_held``
        widths, examples = [v.shape[1] for v in inputs], _variations(inputs)

        def parts() -> list[str | bytes]:
            return [f"{function.__module__}.{function.__qualname__}", _source_of(function), _describe(structure),
                    f"{self._dtype} {widths} {plant.inputs} {plant.outputs} gradient: {gradient}"]

        def write() -> tuple[str, dict[str, float]]:
            program = _record_function_gradient(function, structure, value, plant) if gradient else _record_function(function, structure, plant, widths)
            return _source({"block": program}, ()), {}

        def eager(*inputs: Tensor) -> Sequence[Tensor]:
            return function(_Watched(lambda t, x: self._outputs(t, x, *inputs[own:])), *inputs[:own], **structure)

        def load(path: Path, check: bool) -> _Loaded:
            loaded = _Loaded(_open(path), "block", plant.address, self._dtype, plant)
            if check:
                _check_gradient(loaded, value, eager, examples) if gradient else _check(loaded, eager, examples)
            return loaded

        return _Library(self._folder, function.__name__.strip("_"), parts, {}, write, load)

    def _warn(self, reason: str | Exception) -> None:
        if not self._warned:
            self._warned = True
            if isinstance(reason, Exception) and not isinstance(reason, _Unsupported):
                reason = f"{type(reason).__name__}: {reason}"
            warnings.warn(f"the plant runs without native code, many times slower than it could: {reason}", RuntimeWarning, stacklevel=2)
