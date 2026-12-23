"""The C++ program that an exported policy becomes: its frame, its building blocks and its text.

:class:`Code` collects what the parts of a policy need, and turns it into a header and a source
file. The text follows the .clang-format of the firmware, which a test checks.
"""

from __future__ import annotations

import math
import re
import textwrap
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from torch import Tensor

from ..control.guidance_base import Guidance

#: First line of every file. Nothing that begins with anything else is ever replaced.
MARK = "// Trained policy for the flight computer. Written by Ember; do not edit it, export it again."

_WIDTH = 100                # columns


class NotExportable(ValueError):
    """The flight computer cannot run this policy. The message says why, and what would help."""


@dataclass(frozen=True)
class Surroundings:
    """What the flight software has to know besides the policy itself.

    None means that nobody could tell, which only matters to a policy that asks for it.
    """

    guidance: Guidance                  # what the policy was trained to follow
    start_time: float | None = None     # s from the ignition command to the first call, when the launch has been detected
    pad_altitude: float | None = None   # m, altitude the simulator gives the rocket while it stands on the pad


@dataclass(frozen=True)
class Member:
    """A variable of the class."""

    declaration: str            # without the semicolon
    comment: str
    size: int                   # bytes on a 32-bit processor


@dataclass
class Code:
    """The program as it grows. Every part of the policy adds what it needs.

    ``steps`` are the body of ``Run()``, which finds the reading in ``in`` and the memory in ``m``.
    """

    surroundings: Surroundings
    signals: list[str] = field(default_factory=list)    # members of ctrl::CtrlInput that are read
    constants: dict[str, tuple[float, str]] = field(default_factory=dict)   # name: value, comment
    tables: list[str] = field(default_factory=list)
    helpers: set[str] = field(default_factory=set)      # names in HELPERS
    memory: list[Member] = field(default_factory=list)  # what one run leaves to the next
    layers: list[Member] = field(default_factory=list)  # scratch space
    steps: list[str] = field(default_factory=list)
    methods: list[tuple[str, str]] = field(default_factory=list)    # declaration, definition
    numbers: int = 0            # in tables
    multiply_adds: int = 0      # in one run
    functions: int = 0          # evaluations of exp, tanh and the like in one run
    keeps_time: bool = False

    # -- what a part can ask for ----------------------------------------------------------

    def reads(self, *signals: str) -> None:
        self.signals += [s for s in signals if s not in self.signals]

    def constant(self, name: str, value: float, comment: str) -> None:
        self.constants[name] = value, comment

    def table(self, name: str, values: Tensor | np.ndarray, comment: str = "") -> None:
        """An array of one or two dimensions, with an optional line above it."""
        values = np.asarray(values.detach().cpu() if isinstance(values, Tensor) else values, float)
        self.numbers += values.size
        self.tables.append((f"// {comment}\n" if comment else "") + _definition(name, values))

    def uses(self, *helpers: str) -> None:
        self.helpers.update(helpers)

    def remember(self, name: str, size: int, comment: str) -> None:
        """An array that lasts from one run to the next and is zero after Reset()."""
        self.memory.append(Member(f"float {name}[{size}] = {{}}", comment, 4 * size))

    def layer(self, name: str, size: int) -> None:
        self.layers.append(Member(f"float {name}[{size}]", "", 4 * size))

    def step(self, text: str, **values: object) -> None:
        self.steps.append(fill(text, **values))

    def method(self, declaration: str, definition: str, **values: object) -> None:
        self.methods.append((declaration, fill(definition, **values)))

    def needs_time(self) -> None:
        """Have ``time``, s since the ignition command, in ``Run()``."""
        if self.surroundings.start_time is None:
            raise NotExportable("the policy looks at the time, so its C++ version has to know how long after ignition the launch is detected; "
                                "pass the vehicle it flies on")
        self.keeps_time = True

    # -- the files --------------------------------------------------------------------------

    @property
    def object_bytes(self) -> int:
        frame = 4 + 4 + 4 + 8       # virtual functions, running, since_run_us and command
        return frame + 4 * self.keeps_time + sum(m.size for m in (*self.memory, *self.layers))

    def header(self, class_name: str, *, about: Sequence[tuple[str, str]], limit: float, period: float) -> str:
        """
        Args:
            about: lines for the comment at the top, as pairs of a label and a text.
            limit: of the gimbal, rad.
            period: of the network, s.
        """
        clock = [Member("uint32_t elapsed_us = 0", "since the first run", 4)] if self.keeps_time else []
        memory = [Member("bool running = false", "after the first run", 4), Member("uint32_t since_run_us = 0", "since the last run was due", 4),
                  *clock, *self.memory, Member("GimbalCmd command = {}", "the last one", 8)]
        layers = [f"{m.declaration};" for m in self.layers]
        if layers:
            layers.insert(0, "// Between the layers. Not on the stack, so that the linker knows about them.")
        return fill(
            _HEADER, mark=MARK, cls=class_name, about=_about(about), limit=number(math.degrees(limit)), period=round(1e6 * period),
            signals=_listed([f"in.{s}" for s in self.signals]), memory=indented(aligned([(f"{m.declaration};", f"// {m.comment}") for m in memory]), 4),
            methods="".join(f"\n  {declaration}" for declaration, _ in self.methods), layers="".join(f"\n  {line}" for line in layers),
        ) + "\n"

    def source(self, class_name: str) -> str:
        constants, steps = dict(self.constants), list(self.steps)
        if self.keeps_time:
            constants["kStartTime"] = self.surroundings.start_time, "s from the ignition command to the first run"
            steps.insert(0, "// Seconds since the ignition command.\nconst float time = kStartTime + 1e-6f * static_cast<float>(m.elapsed_us);")
        scalars = [s for s in self.signals if s in ("alt_m", "vz_mps")]
        finite = [f"std::isfinite(in.{s})" if s in scalars else f"Finite(in.{s})" for s in self.signals]
        return fill(
            _SOURCE, mark=MARK, cls=class_name, stem=file_stem(class_name),
            constants="\n".join(aligned([(f"constexpr float {name} = {number(value)};", f"// {comment}") for name, (value, comment) in constants.items()])),
            tables="\n".join(self.tables),
            helpers="\n\n".join(text.strip("\n") for name, text in HELPERS.items() if name in self.helpers | {"Finite"}),
            tick="\n    m.elapsed_us += dt_us;" if self.keeps_time else "",
            broken="\n      ".join(textwrap.wrap(" || ".join("!" + f for f in finite), _WIDTH - 10)),
            steps="\n\n".join(indented(step.split("\n"), 2) for step in steps),
            methods="".join(f"\n{fill(definition, cls=class_name)}\n" for _, definition in self.methods),
        ) + "\n"


def file_stem(class_name: str) -> str:
    """Name of the files without suffix, in the style of the firmware: PidController is in pid_controller.h."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", class_name).lower()


# --- text ------------------------------------------------------------------------------------------


def number(value: float) -> str:
    """The shortest C++ literal that gives back the same float."""
    return f"{np.float32(value)!s}f"


def fill(text: str, **values: object) -> str:
    """Replace ``@name@``; names without a value stay. C++ is full of braces, so ``str.format`` would be hard to read."""
    text = textwrap.dedent(text).strip("\n")
    return re.sub(r"@(\w+)@", lambda m: str(values.get(m[1], m[0])), text)


def aligned(lines: Sequence[tuple[str, str]]) -> list[str]:
    """Code with comments that begin in the same column."""
    column = max(len(code) for code, _ in lines) + 2
    return [f"{code:<{column}}{comment}" for code, comment in lines]


def indented(lines: Sequence[str], by: int) -> str:
    return "\n".join(" " * by + line if line else "" for line in lines)


def _definition(name: str, values: np.ndarray) -> str:
    """A constant array, one row per line as far as it fits."""
    head = f"constexpr float {name}{''.join(f'[{n}]' for n in values.shape)} = {{"
    rows = [textwrap.wrap(", ".join(map(number, row)), _WIDTH - 5) for row in np.atleast_2d(values)]
    if values.ndim == 1:
        return "\n".join([head, *(f"    {line}" for line in rows[0]), "};"])
    return "\n".join([head, *("    {" + "\n     ".join(lines) + "}," for lines in rows), "};"])


def _listed(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _about(lines: Sequence[tuple[str, str]]) -> str:
    """The table in the comment at the top."""
    width = max((len(label) for label, _ in lines), default=0) + 2
    margin = "//   " + " " * width
    return "\n".join("\n".join(textwrap.wrap(text, _WIDTH, initial_indent=f"//   {label:<{width}}", subsequent_indent=margin)) for label, text in lines)


# --- the frame --------------------------------------------------------------------------------------

_HEADER = """
@mark@
//
@about@
//
// To fly it, declare a ctrl::@cls@ in main.cpp, reset it where Arm() resets
// g_controller, and call its Update() in place of the one of g_controller.
// Then let it fly in Ember first, with the controller "firmware".
//
// Pure C++17 — no Arduino.h (compiled by the native test env).

#pragma once

#include <cstdint>

#include "controller.h"
#include "ctrl_types.h"

namespace ctrl {

class @cls@ : public Controller {
public:
  // Commands never leave this range.
  static constexpr float kGimbalLimitDeg = @limit@;
  // The network runs at the rate it was trained at. In between its command is held.
  static constexpr uint32_t kPeriodUs = @period@;

  // Reads @signals@.
  GimbalCmd Update(const CtrlInput& in, float dt) override;
  void Reset() override;

private:
  // Everything that one run of the network leaves to the next.
  struct Memory {
@memory@
  };

  void Run(const CtrlInput& in);@methods@

  Memory memory_{};@layers@
};

}  // namespace ctrl
"""

_SOURCE = """
@mark@

#include "@stem@.h"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace ctrl {

namespace {

@constants@

// clang-format off
@tables@
// clang-format on

@helpers@

}  // namespace

GimbalCmd @cls@::Update(const CtrlInput& in, float dt) {
  Memory& m = memory_;
  if (m.running) {
    // Whole microseconds, because fractions of a second would not add up exactly.
    const uint32_t dt_us = dt > 0.0f ? static_cast<uint32_t>(dt * 1e6f + 0.5f) : 0;
    m.since_run_us += dt_us;@tick@
    if (m.since_run_us < kPeriodUs)
      return m.command;
    // Being late by a call or two does not lower the rate. After a gap it starts over.
    m.since_run_us = m.since_run_us < 2 * kPeriodUs ? m.since_run_us - kPeriodUs : 0;
  }
  Run(in);
  return m.command;
}

void @cls@::Reset() {
  memory_ = Memory{};
}

// One run of the network, from the estimated state to the command.
void @cls@::Run(const CtrlInput& in) {
  Memory& m = memory_;
  // What is not a number would stay in the memory for the rest of the flight. The nozzle waits
  // where it is for the next reading.
  if (@broken@)
    return;

@steps@

  // A positive x_deg turns the rocket about body +y, thrust toward body +x about -y.
  constexpr float kDegPerRad = 57.29578f;
  m.command.x_deg = std::clamp(-kDegPerRad * nozzle[0], -kGimbalLimitDeg, kGimbalLimitDeg);
  m.command.y_deg = std::clamp(kDegPerRad * nozzle[1], -kGimbalLimitDeg, kGimbalLimitDeg);
  m.running = true;
}
@methods@
}  // namespace ctrl
"""

#: Functions a program can use, in the order in which it defines them. The sizes of arrays are part of
#: their types, so a table that does not fit does not compile.
HELPERS = {
    "Finite": """
template <int kSize>
bool Finite(const float (&v)[kSize]) {
  return std::all_of(v, v + kSize, [](float x) { return std::isfinite(x); });
}
""",
    "Rotate": """
// Turns a vector from body to world axes for a sign of 1, from world to body axes for -1.
void Rotate(const float (&q)[4], float sign, const float (&v)[3], float (&out)[3]) {
  const float w = sign * q[0], x = q[1], y = q[2], z = q[3];
  const float a = 2.0f * (y * v[2] - z * v[1]);
  const float b = 2.0f * (z * v[0] - x * v[2]);
  const float c = 2.0f * (x * v[1] - y * v[0]);
  out[0] = v[0] + w * a + y * c - z * b;
  out[1] = v[1] + w * b + z * a - x * c;
  out[2] = v[2] + w * c + x * b - y * a;
}
""",
    "Interpolate": """
// The table at a time, on straight lines between its rows and held beyond its ends.
template <int kRows, int kColumns>
void Interpolate(const float (&table)[kRows][kColumns],
                 float start,
                 float rows_per_second,
                 float time,
                 float (&out)[kColumns]) {
  const float row = std::clamp((time - start) * rows_per_second, 0.0f, kRows - 1.0f);
  const int i = std::min(static_cast<int>(row), kRows - 2);
  const float share = row - static_cast<float>(i);
  for (int j = 0; j < kColumns; ++j)
    out[j] = table[i][j] + share * (table[i + 1][j] - table[i][j]);
}
""",
    "Multiply": """
// y = matrix * x.
template <int kOut, int kIn>
void Multiply(const float (&matrix)[kOut][kIn], const float (&x)[kIn], float (&y)[kOut]) {
  for (int i = 0; i < kOut; ++i) {
    float sum = 0.0f;
    for (int j = 0; j < kIn; ++j)
      sum += matrix[i][j] * x[j];
    y[i] = sum;
  }
}
""",
    "Dense": """
// y = weight * x + bias.
template <int kOut, int kIn>
void Dense(const float (&weight)[kOut][kIn],
           const float (&bias)[kOut],
           const float (&x)[kIn],
           float (&y)[kOut]) {
  Multiply(weight, x, y);
  for (int i = 0; i < kOut; ++i)
    y[i] += bias[i];
}
""",
    "Tanh": """
template <int kSize>
void Tanh(float (&v)[kSize]) {
  for (float& x : v)
    x = std::tanh(x);
}
""",
    "Relu": """
template <int kSize>
void Relu(float (&v)[kSize]) {
  for (float& x : v)
    x = std::max(x, 0.0f);
}
""",
    "Elu": """
template <int kSize>
void Elu(float (&v)[kSize]) {
  for (float& x : v)
    x = x > 0.0f ? x : std::expm1(x);
}
""",
    "Gru": """
float Sigmoid(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

// Gated recurrent unit as torch.nn.GRUCell defines it. What comes from the input and what comes
// from the state hold the reset gate, the update gate and the candidate, one after the other.
template <int kGates, int kSize>
void Gru(const float (&input)[kGates], const float (&state)[kGates], float (&hidden)[kSize]) {
  static_assert(kGates == 3 * kSize);
  for (int i = 0; i < kSize; ++i) {
    const int u = kSize + i, c = 2 * kSize + i;
    const float reset = Sigmoid(input[i] + state[i]);
    const float update = Sigmoid(input[u] + state[u]);
    const float candidate = std::tanh(input[c] + reset * state[c]);
    hidden[i] = (1.0f - update) * candidate + update * hidden[i];
  }
}
""",
}
