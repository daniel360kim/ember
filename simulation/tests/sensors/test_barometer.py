"""Lag, sample clock and noise of the pressure sensor."""

import math

import numpy as np
import pytest
import torch
from sensors.rigid_motion import RigidMotion

from ember_sim.core.params import EpisodeParams
from ember_sim.sensors.avionics import AvionicsSensors
from ember_sim.spec.vehicle import Avionics, Barometer

F64 = torch.float64
UPRIGHT = lambda t: torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=F64).expand(len(t), 4)  # noqa: E731


def climb(barometer, ticks, *, speed=0.0, batch=1, dt=0.01, seed=None, start=0.0, **ep):
    """(ticks, batch) delivered pressures, whether each is new, and the true pressure."""
    motion = RigidMotion(UPRIGHT, lambda t: torch.cat([0 * t, 0 * t, start + speed * t], dim=-1))
    ep = EpisodeParams.nominal(batch, dtype=F64).replace(**ep)
    sensors = AvionicsSensors(Avionics(barometer=barometer), dt=dt)
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    memory, rows = None, []
    for k in range(ticks):
        t = torch.full((batch, 1), k * dt, dtype=F64)
        x, out = motion.at(t)
        memory = sensors.initial_memory(out, x, ep) if memory is None else memory
        meas, memory = sensors(t, out, x, ep, memory, g)
        rows.append(torch.stack([meas.pressure[:, 0], meas.pressure_new[:, 0], out.air.pressure[:, 0]]))
    return torch.stack(rows, dim=1).numpy()


@pytest.mark.parametrize("rate, expected", [(50, 50), (30, 30), (100, 100), (400, 100)])
def test_sample_clock(rate, expected):
    """One second at 100 Hz: samples at the rate of the chip, at most one per tick, held in between."""
    pressure, new, _ = climb(Barometer(rate=rate, time_constant=0.0), 101, speed=20.0)
    assert new[0, 0] == (rate >= 100), "a chip slower than the loop has nothing new at the instant of launch"
    assert new[1:].sum() == pytest.approx(expected, abs=1)
    changed = np.diff(pressure[:, 0]) != 0
    np.testing.assert_array_equal(changed, new[1:, 0] > 0)


@pytest.mark.parametrize("start", [0.0, 80.0])
def test_a_climbing_rocket_reads_the_pressure_of_a_moment_ago(start):
    """By the time constant, and from the first sample on, also when the episode starts in mid-climb."""
    tau, speed = 0.07, 40.0
    pressure, new, true = climb(Barometer(rate=50, time_constant=tau), 80, speed=speed, start=start)
    fresh = new[:, 0] > 0
    slope = np.gradient(true[:, 0], 0.01)
    np.testing.assert_allclose((pressure - true)[fresh, 0], -tau * slope[fresh], rtol=0.02)


def test_noise_and_its_correlation():
    """RMS as specified. A 20 ms sample period and a 50 ms filter leave exp(-0.4) = 0.67 of it from one sample to the next."""
    pressure, new, true = climb(Barometer(rate=50, noise=1.2, time_constant=0.05), 60, batch=4000, seed=0, sensor_noise_scale=1.5)
    noise = (pressure - true)[new[:, 0] > 0][-6:]
    assert noise.std() == pytest.approx(1.8, rel=0.03)
    assert np.mean(noise[1:] * noise[:-1]) / noise.var() == pytest.approx(math.exp(-0.4), abs=0.03)


def test_bias_appears_after_the_pad_reference():
    ep = EpisodeParams.nominal(1, dtype=F64).replace(baro_bias=15.0)
    x, out = RigidMotion(UPRIGHT).at(torch.zeros(1, 1, dtype=F64))
    sensors = AvionicsSensors(Avionics(), dt=0.01)
    memory = sensors.initial_memory(out, x, ep)
    assert float(sensors.at_rest(x[:, :1], out, x, ep, memory).pressure - out.air.pressure) == 0.0
    assert float(sensors(x[:, :1], out, x, ep, memory)[0].pressure - out.air.pressure) == pytest.approx(15.0)
