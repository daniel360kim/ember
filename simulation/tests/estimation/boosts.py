"""A batch of boosts with different sensor errors, seen through both filters at once."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from sensors.rigid_motion import RigidMotion

from ember_sim.core.math3d import quat_conj, quat_from_euler, quat_log, quat_mul
from ember_sim.core.param_defs import PARAM_INDEX
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.estimation.ekf import EkfEstimator, EkfState
from ember_sim.estimation.mahony import MahonyEstimator
from ember_sim.sensors.avionics import AvionicsSensors
from ember_sim.spec.vehicle import Avionics

F64 = torch.float64
DT = 0.01               # s
LIFTOFF, END = 50, 350  # ticks


def spread(name: str) -> float:
    """RMS of an episode parameter over its usual range."""
    low, high = PARAM_INDEX[name].spread
    return (high - low) / math.sqrt(12)


def sensor_errors(batch, seed, names=("gyro_bias", "accel_bias", "imu_misalign", "gyro_scale_error", "baro_bias")) -> EpisodeParams:
    """Episode parameters drawn uniformly from their usual ranges."""
    g, drawn = torch.Generator().manual_seed(seed), {}
    for name in names:
        low, high = PARAM_INDEX[name].spread
        drawn[name] = low + (high - low) * torch.rand(batch, PARAM_INDEX[name].size, generator=g, dtype=F64)
    return EpisodeParams.nominal(batch, dtype=F64).replace(**drawn)


def attitude_error(true, estimate):
    """Rotation vector in world axes from the estimated to the true attitude, (B, 3)."""
    return quat_log(quat_mul(true, quat_conj(estimate)))


def boost(batch: int, **air) -> RigidMotion:
    """Half a second on the pad, then 2 g for three seconds with the nose swinging by a few degrees."""
    r = torch.rand(batch, 6, generator=torch.Generator().manual_seed(9), dtype=F64)

    def attitude(t):
        on = torch.sigmoid((t - 0.5) / 0.05)
        swing = 0.05 * (r[:, 0:2] - 0.5) + 0.08 * on * torch.sin((2 + 2 * r[:, 2:4]) * (t - 0.5)) * (2 * r[:, 4:6] - 1)
        return quat_from_euler(torch.cat([swing, 0.03 * on * (t - 0.5)], dim=-1))

    def position(t):
        since = 0.02 * torch.nn.functional.softplus((t - 0.5) / 0.02)
        return torch.cat([0 * t, 0 * t, 0.5 * 10.0 * since**2], dim=-1)

    return RigidMotion(attitude, position, **air)


@dataclass
class Boosts:
    ep: EpisodeParams
    attitude: dict          # filter -> (ticks, B, 3) rad, error in world axes
    altitude: dict          # filter -> (ticks, B) m, error
    climb: dict             # filter -> (ticks, B) m/s, error
    speed: torch.Tensor     # (ticks, B) m/s, true climb rate
    ekf: EkfState           # at the end
    gyro_bias: torch.Tensor # (B, 3) rad/s, true, at the end


def fly(ep: EpisodeParams, *, seed: int | None = None, **air) -> Boosts:
    b, avionics = ep.batch, Avionics()
    motion, sensors = boost(b, **air), AvionicsSensors(avionics, dt=DT)
    filters = {"mahony": MahonyEstimator(dt=DT), "ekf": EkfEstimator(avionics, dt=DT)}
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    logs, speed, memory = {name: [] for name in filters}, [], {}
    for k in range(END + 1):
        t = torch.full((b, 1), k * DT, dtype=F64)
        x, out = motion.at(t)
        if k == 0:
            sensed = sensors.initial_memory(out, x, ep)
            rest = sensors.at_rest(t, out, x, ep, sensed)
            memory = {name: f.initial_memory(rest, x) for name, f in filters.items()}
        meas, sensed = sensors(t, out, x, ep, sensed, g)
        for name, f in filters.items():
            nav, memory[name] = f(t, meas, x, memory[name])
            logs[name].append(torch.cat([attitude_error(x[:, S.QUAT], nav.quat), nav.altitude - x[:, 2:3], nav.velocity[:, 2:] - x[:, 9:10]], dim=-1))
        speed.append(x[:, 9])
    logs = {name: torch.stack(rows) for name, rows in logs.items()}
    return Boosts(ep, *({n: v[..., part] for n, v in logs.items()} for part in (slice(0, 3), 3, 4)),
                  torch.stack(speed), EkfState.unpack(memory["ekf"]), ep.gyro_bias + sensed[:, 16:19])
