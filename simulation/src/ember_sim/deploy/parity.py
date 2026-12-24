"""Does an exported policy compute the same as the one that was trained?"""

from __future__ import annotations

import copy
import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
from torch import Tensor

from ..control.base import Controller, NavState, Reference
from ..control.guidance_base import Guidance
from ..core.math3d import quat_exp, quat_mul, quat_normalize
from ..learn.policy import PolicyController
from ..spec.control import EstimatorSpec
from ..spec.training import TrainingSpec
from .convention import ctrl_input, nozzle_command
from .cpp import CppSource
from .native import build_library

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

_HARNESS = """
#include <cstring>

#include "@stem@.h"

using Policy = ctrl::@class@;

extern "C" {

int policy_memory_size() {
  return sizeof(Policy::Memory);
}

// One call of Update() for every row of a batch. A memory of zeros is one after Reset().
void policy_update(int rows, const ctrl::CtrlInput* in, float dt, unsigned char* memory, ctrl::GimbalCmd* out) {
  Policy policy;
  for (int row = 0; row < rows; ++row, memory += sizeof(Policy::Memory)) {
    std::memcpy(&policy.memory_, memory, sizeof(Policy::Memory));
    out[row] = policy.Update(in[row], dt);
    std::memcpy(memory, &policy.memory_, sizeof(Policy::Memory));
  }
}

}  // extern "C"
"""


class CompiledPolicy(Controller):
    """An exported policy, compiled for this machine and flown like any other controller.

    As on the flight computer it is called a thousand times per second, but the reading stays the same
    during a tick. Its clock starts with its first tick. The memory holds the bytes of the C++ object,
    one per number.
    """

    def __init__(self, source: CppSource, firmware: Path, *, dt: float, pad_altitude: float | None = None, channels: int = 2):
        """
        Args:
            firmware: the folder ``firmware/flight_computer``, for the interface of a controller.
            pad_altitude: see :class:`~ember_sim.deploy.cpp.Surroundings`.
        """
        super().__init__()
        harness = _HARNESS.replace("@stem@", source.stem).replace("@class@", source.class_name)
        self.library = build_library("policy", {**source.files, "harness.cpp": harness}, include=(firmware / "src" / "control",), flags=("-fno-access-control",))
        self.dt, self.pad_altitude, self.channels = dt, pad_altitude, channels
        self.memory_size = self.library.functions.policy_memory_size()
        # The network runs in the first of these calls, once the time since the first call of the last tick is a period.
        period = round(1e6 * dt)
        self.calls = [period - 1000 * ((period - 1) // 1000), *[1000] * ((period - 1) // 1000)]     # us

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        seen, gimbal = ctrl_input(nav, self.pad_altitude), np.empty((nav.quat.shape[0], 2), np.float32)
        after = np.array(memory.detach().cpu().numpy(), np.uint8, order="C")
        for dt in self.calls:
            self.update(seen, 1e-6 * dt, after, gimbal)
        return nozzle_command(torch.as_tensor(gimbal).to(memory), self.channels), torch.as_tensor(after).to(memory)

    def update(self, seen: np.ndarray, dt: float, memory: np.ndarray, gimbal: np.ndarray) -> None:
        """``Update()`` for every row. Changes ``memory`` (B, n), uint8, and ``gimbal`` (B, 2), float32, deg."""
        pointers = (a.ctypes.data_as(ctypes.c_void_p) for a in (memory, gimbal))
        self.library.functions.policy_update(len(seen), seen.ctypes.data_as(ctypes.c_void_p), ctypes.c_float(dt), *pointers)


# --- what to compare on ---------------------------------------------------------------------------------


def flight_recording(policy: PolicyController, spec: TrainingSpec, vehicle: "Vehicle", *, rows: int = 64, ticks: int = 340) -> list[NavState]:
    """What the flight computer believes, tick by tick, while the policy flies the rocket it was trained on.

    The flights are those of the training, with its randomisation and starts, but seen through the
    sensors and the attitude filter that are on board.
    """
    from ..dynamics.compiled import CompiledPlant
    from ..learn.env import RocketVecEnv

    spec = spec.model_copy(update={"num_envs": rows, "estimator": EstimatorSpec(type="mahony")})
    env = RocketVecEnv(spec, vehicle, device="cpu", dtype=torch.float64, compile=False, autoreset=False)
    env.dynamics = CompiledPlant(env.plant)     # which flies without its native code until that is there
    env.interface = copy.deepcopy(policy.interface).double()
    actor = copy.deepcopy(policy.actor).double()
    recording = []
    with torch.no_grad():
        obs, memory = env.reset(), actor.initial_memory(rows, dtype=torch.float64)
        for _ in range(ticks):
            recording.append(env.state.nav)
            action, memory = actor(obs, memory)
            obs = env.step(action).obs
    return recording


def random_recording(*, rows: int = 512, ticks: int = 40) -> list[NavState]:
    """Readings that need not make sense: any attitude, and signals from tiny to the ends of their ranges."""
    g, like = torch.Generator().manual_seed(0), dict(dtype=torch.float64)
    normal = lambda n: torch.randn(rows, n, generator=g, **like)  # noqa: E731
    size = 10.0 ** (-3.0 * torch.rand(rows, 1, generator=g, **like))
    heading = quat_exp(torch.cat([torch.zeros(rows, 2, **like), 3.0 * normal(1)], dim=-1))
    recording = []
    for _ in range(ticks):
        attitude = quat_mul(quat_exp(size * normal(3)), heading)
        attitude[: rows // 8] = quat_normalize(normal(4)[: rows // 8])
        recording.append(NavState(
            time=torch.zeros(rows, 1, **like), quat=attitude, omega=10.0 * size * normal(3), accel=50.0 * size * normal(3),
            altitude=500.0 * size * normal(1), velocity=100.0 * size * normal(3), position=torch.zeros(rows, 3, **like),
        ))
    return recording


@dataclass(frozen=True)
class Difference:
    """Between the nozzle angles that two controllers command for the same readings."""

    states: int                 # readings compared
    sequences: int              # flights, or series of random readings, that they belong to
    largest_deg: float
    rms_deg: float
    command_deg: float          # RMS of the command itself, to compare with


def compare(policy: Controller, other: Controller, recording: Sequence[NavState], guidance: Guidance, *, limit: float, start_time: float = 0.0) -> Difference:
    """Play a recording to both and compare what they command within the ``limit`` (rad) of the gimbal.

    Both start at ``start_time`` (s) on the clock of the policy, whatever time the recording has.
    """
    rows, launch_quat = recording[0].quat.shape[0], recording[0].quat
    memories = [c.initial_memory(rows, dtype=torch.float64) for c in (policy, other)]
    commands = []
    with torch.no_grad():
        for k, nav in enumerate(recording):
            nav = nav.replace(time=torch.full_like(nav.time, start_time + k * policy.dt))
            ref = guidance(nav, launch_quat)
            given, memories = zip(*(c(nav, ref, m) for c, m in zip((policy, other), memories)))
            commands.append(torch.stack([u[:, :2] for u in given]).clamp(-limit, limit))
    ours, theirs = torch.rad2deg(torch.stack(commands, dim=1))
    rms = lambda v: float(v.square().mean().sqrt())  # noqa: E731
    return Difference(rows * len(recording), rows, float((ours - theirs).abs().max()), rms(ours - theirs), rms(ours))
