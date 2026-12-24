"""Records of simulated flights, with the errors that real instruments make."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ember_sim.core.constants import G0
from ember_sim.core.params import EpisodeParams
from ember_sim.dynamics.compiled import CompiledPlant
from ember_sim.estimation.mahony import mahony_step
from ember_sim.sim.dispersion import sample_dispersions
from ember_sim.sim.flight import FlightSimulator
from ember_sim.sim.mission import build_simulator
from ember_sim.sim.result import Flight
from ember_sim.spec import DispersionSpec, MissionSpec, SimulationSpec
from ember_sim.studio.configs import load_job
from ember_sim.sysid.flightlog import standard_altitude

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=4)
def simulator(mission: str, *changes: str) -> FlightSimulator:
    """One of the example missions, compiled once."""
    spec: MissionSpec = load_job("flight", ROOT / "configs" / "missions" / f"{mission}.yaml", changes)
    sim = build_simulator(spec)
    if isinstance(sim.bodies[0]._f, CompiledPlant):
        sim.bodies[0]._f.wait()
    return sim


def fly(sim: FlightSimulator, parameters: dict, *, rate: float, stop: str = "apogee", seed: int = 0, disturbances: DispersionSpec | None = None) -> Flight:
    """One flight with these episode parameters, and with others drawn from ``disturbances``."""
    ep = EpisodeParams.nominal(1, dtype=torch.float64)
    if disturbances is not None:
        ep = sample_dispersions(disturbances, 2, seed).index([1])
    sim.settings = SimulationSpec(stop=stop, output_rate=rate, rtol=1e-6, atol=1e-7)
    return sim.fly(ep.replace(**parameters), seed=seed)[0]


# --- instruments ----------------------------------------------------------------------------


def lagged(time: np.ndarray, value: np.ndarray, constant: float) -> np.ndarray:
    """Behind a first-order low-pass that has settled before the record begins."""
    out, decay = np.empty_like(value), np.exp(-np.diff(time) / constant)
    out[0] = value[0]
    for k, d in enumerate(decay):
        out[k + 1] = d * out[k] + (1 - d) * 0.5 * (value[k] + value[k + 1])
    return out


def axial_force(flight: Flight) -> np.ndarray:
    """What an accelerometer along the rocket shows, m/s^2."""
    return specific_force(flight)[:, 2]


def specific_force(flight: Flight) -> np.ndarray:
    """(T, 3) in body axes at the centre of gravity."""
    x, y, z, w = flight.data["quaternion"].T
    rotation = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1)], axis=1)
    return np.einsum("tji,tj->ti", rotation, flight.data["acceleration"] + [0.0, 0.0, G0])


def altimeter_csv(path: Path, flight: Flight, rng: np.random.Generator, *, noise: float = 0.5, lag: float = 0.05, clock: float = 3.7, pad: float = 2.0,
                  accelerometer: float | None = None) -> Path:
    """An altimeter with a barometer in feet, and with an accelerometer in g if its noise (g) is given.

    ``clock`` is what its clock shows at the ignition command, and ``pad`` how long it has recorded until then, s.
    """
    step = float(np.median(np.diff(flight.time)))
    before = np.arange(-pad, -0.5 * step, step)
    time = np.concatenate([before, flight.time])
    held = lambda v: np.concatenate([np.full(len(before), v[0]), v])  # noqa: E731
    pressure = held(flight.data["pressure"])
    altitude = lagged(time, standard_altitude(pressure, pressure[0], "standard"), lag) + noise * rng.standard_normal(len(time))
    columns, titles = [time + clock, altitude / 0.3048], ["Time (s)", "Altitude (ft)"]
    if accelerometer is not None:
        columns.append(held(axial_force(flight)) / G0 + accelerometer * rng.standard_normal(len(time)))
        titles.append("Accel (G)")
    path.write_text(",".join(titles) + "\n" + "\n".join(",".join(f"{v:.3f}" for v in row) for row in zip(*columns)) + "\n")
    return path


def flight_computer_readings(flight: Flight, rng: np.random.Generator, *, gyro_bias: float = 0.01, pad: float = 2.0) -> dict[str, np.ndarray]:
    """What the Ember flight computer measures and works out, once per sample of the flight.

    Attitude comes from its own filter, started on the pad. Quaternions are scalar-first and nozzle angles in
    degrees with the signs of the firmware.
    """
    step = float(np.median(np.diff(flight.time)))
    n = round(pad / step)
    held = lambda v: np.concatenate([np.repeat(v[:1], n, axis=0), v])  # noqa: E731
    time = np.concatenate([flight.time[0] - step * np.arange(n, 0, -1), flight.time])
    bias = gyro_bias * rng.standard_normal(3)
    gyro = held(flight.data["omega"]) + bias + 4e-3 * rng.standard_normal((len(time), 3))
    accel = held(specific_force(flight)) + 0.03 * rng.standard_normal((len(time), 3))
    command = np.nan_to_num(held(flight.data["gimbal_command"]))
    # The filter, with the mean of the gyroscope on the pad taken off, as GyroBiasCal in main.cpp does it.
    quat, up = torch.as_tensor(flight.data["quaternion"][:1]), torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    calm, quats = torch.as_tensor(gyro - gyro[:n].mean(axis=0)), []
    for g, a in zip(calm, torch.as_tensor(accel)):
        quat = mahony_step(quat, g[None], a[None], up, step)
        quats.append(quat[0].numpy())
    x, y, z, w = np.array(quats).T
    pressure = lagged(time, held(flight.data["pressure"]), 0.07) + 1.2 * rng.standard_normal(len(time))
    held_for = max(1, round(0.02 / step))       # the barometer delivers 50 samples per second
    pressure = pressure[np.arange(len(time)) // held_for * held_for]
    return {"time": time, "gyro": gyro, "accel": accel, "quat": np.column_stack([w, x, y, z]), "pressure": pressure,
            "gimbal": np.degrees(np.column_stack([-command[:, 0], command[:, 1]])), "state": np.where(time < 0.45, 1, 2)}


def sd_log(readings: dict[str, np.ndarray]) -> bytes:
    """The readings as records of sd_logger.h."""
    from ember_sim.sysid.ember_records import _SD_RECORD

    n = len(readings["time"])
    records = np.zeros(n, _SD_RECORD)
    records["magic"], records["seq"] = 0x4C45, np.arange(n) % 65536
    records["t_us"] = np.round((readings["time"] + 60.0) * 1e6)
    records["accel"] = np.round(readings["accel"] / (0.488e-3 * G0))
    records["gyro"] = np.round(readings["gyro"] / math.radians(70e-3))
    records["quaternion"] = np.round(np.sign(readings["quat"][:, :1]) * readings["quat"][:, 1:] * 32767)
    records["pressure"], records["gimbal"], records["state"] = readings["pressure"], np.round(readings["gimbal"] * 100), readings["state"]
    return records.tobytes()
