"""The flight computer's own attitude controller, compiled for this machine."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

from ember_sim.control.base import Controller
from ember_sim.deploy.native import self_contained

FIRMWARE = Path(__file__).resolve().parents[3] / "firmware" / "flight_computer" / "src" / "control"
COMPILER = shutil.which("g++")

# The state of the two PIDs is private; opening it up lets the batch of the simulator be flown by one
# object, and lets the analysis treat it as part of the loop.
_HARNESS = """
#include <algorithm>
#include <cmath>
#define private public
#include "pid_controller.h"

extern "C" void run(int rows, const float* gains, const float* quat, float dt, float* memory, float* out) {
  for (int i = 0; i < rows; ++i, quat += 4, memory += 6, out += 2) {
    ctrl::PidController c;
    c.SetGains(0, gains[0], gains[1], gains[2]);
    c.SetGains(1, gains[0], gains[1], gains[2]);
    ctrl::Pid* axis[2] = {&c.pid_x_, &c.pid_y_};
    for (int k = 0; k < 2; ++k) {
      axis[k]->integral_ = memory[3 * k];
      axis[k]->prev_measurement_ = memory[3 * k + 1];
      axis[k]->has_prev_ = memory[3 * k + 2] > 0.5f;
    }
    ctrl::CtrlInput in{};
    std::copy(quat, quat + 4, in.quat);
    const ctrl::GimbalCmd cmd = c.Update(in, dt);
    out[0] = cmd.x_deg;
    out[1] = cmd.y_deg;
    for (int k = 0; k < 2; ++k) {
      memory[3 * k] = axis[k]->integral_;
      memory[3 * k + 1] = axis[k]->prev_measurement_;
      memory[3 * k + 2] = axis[k]->has_prev_ ? 1.0f : 0.0f;
    }
  }
}
"""


def compile_firmware(folder: Path) -> ctypes.CDLL:
    source, library = folder / "pid.cpp", folder / "pid.so"
    source.write_text(_HARNESS, encoding="utf-8")
    parts = [source, FIRMWARE / "pid.cpp", FIRMWARE / "pid_controller.cpp"]
    subprocess.run([COMPILER, "-std=c++17", "-O1", "-shared", "-fPIC", f"-I{FIRMWARE}", *map(str, parts), "-o", str(library), *self_contained([COMPILER])], check=True)
    return ctypes.CDLL(str(library))


class FirmwarePid(Controller):
    """``ctrl::PidController`` in single precision and in degrees, translated at its border.

    It works out the tilt from the attitude alone and ignores the reference.
    """

    memory_size = 6

    def __init__(self, library: ctypes.CDLL, kp: float, ki: float, kd: float, dt: float):
        super().__init__()
        self.library, self.dt = library, dt
        self.gains = np.array([kp, ki, kd], np.float32)

    def forward(self, nav, ref, memory):
        quat = np.ascontiguousarray(np.roll(nav.quat.detach().numpy(), 1, axis=1), np.float32)      # scalar first
        after, out = np.array(memory.detach().numpy(), np.float32, order="C"), np.empty((len(quat), 2), np.float32)
        pointers = [a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in (self.gains, quat, after, out)]
        self.library.run(len(quat), pointers[0], pointers[1], ctypes.c_float(self.dt), pointers[2], pointers[3])
        x_deg, y_deg = torch.as_tensor(np.radians(out.astype(float)), dtype=memory.dtype).unbind(1)
        return torch.stack([-x_deg, y_deg], dim=1), torch.as_tensor(after, dtype=memory.dtype)
