"""Gyro and accelerometer against the motion they ride on and the data sheet they claim."""

import math

import numpy as np
import pytest
import torch
from scipy.signal import welch
from sensors.rigid_motion import RigidMotion, tumbling

from ember_sim.core.math3d import quat_error, quat_exp, quat_mul, quat_rotate_inv
from ember_sim.core.params import EpisodeParams, param_slice
from ember_sim.core.state import S
from ember_sim.sensors.avionics import AvionicsSensors
from ember_sim.sensors.imu import DRIFT_TIME
from ember_sim.spec.vehicle import Avionics, Imu

F64 = torch.float64
EXACT = Imu(rate=1e6, bandwidth=1e5, bits=24)
STILL = RigidMotion(lambda t: torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=F64).expand(len(t), 4))


def nominal(batch=1, **ep):
    return EpisodeParams.nominal(batch, dtype=F64).replace(**ep)


def times(value, batch=1):
    return torch.full((batch, 1), float(value), dtype=F64)


def fly(motion, sensors, ep, ticks, *, dt, generator=None):
    """Measurements of ``ticks`` control ticks after the one at time zero."""
    b = ep.batch
    x, out = motion.at(times(0.0, b))
    memory = sensors.initial_memory(out, x, ep)
    seen = []
    for k in range(ticks + 1):
        x, out = motion.at(times(k * dt, b))
        meas, memory = sensors(times(k * dt, b), out, x, ep, memory, generator)
        seen.append(meas)
    return seen[1:]


def noise_only(imu, ep, ticks, *, dt, seed=0):
    """Same as ``fly`` at rest, without evaluating the motion again and again."""
    x, out = STILL.at(times(0.0, ep.batch))
    sensors = AvionicsSensors(Avionics(imu=imu), dt=dt)
    memory, g, seen = sensors.initial_memory(out, x, ep), torch.Generator().manual_seed(seed), []
    for _ in range(ticks):
        meas, memory = sensors(x[:, :1], out, x, ep, memory, g)
        seen.append(meas)
    return seen


def test_accelerometer_away_from_the_centre_of_mass():
    """Its reading is the acceleration of the very point it is screwed to, less gravity."""
    batch = 6
    where = torch.tensor([[0.02, -0.03, 0.75]], dtype=F64)
    path = lambda t: torch.cat([torch.sin(3 * t), 0.5 * t**2, 40 * t + torch.cos(5 * t)], dim=-1)  # noqa: E731
    motion = RigidMotion(tumbling(batch, size=1.5), path)
    t = torch.linspace(0.1, 0.9, batch, dtype=F64).unsqueeze(-1)
    x, out = motion.at(t)
    expected = quat_rotate_inv(x[:, S.QUAT], motion.acceleration(t, where) - motion.g)
    sensors = AvionicsSensors(Avionics(imu=EXACT, offset_xy=(0.02, -0.03)), dt=0.01, station=0.75)
    meas, _ = sensors(t, out, x, nominal(batch), sensors.initial_memory(out, x, nominal(batch)))
    torch.testing.assert_close(meas.accel, expected, atol=2e-5, rtol=0)
    assert (expected - out.specific_force_b).abs().max() > 5.0, "the lever arm should matter in this motion"


def test_without_a_station_the_imu_sits_at_the_centre_of_mass():
    x, out = RigidMotion(tumbling(4)).at(times(0.3, 4))
    sensors = AvionicsSensors(Avionics(imu=EXACT), dt=0.01)
    meas, _ = sensors(times(0.3, 4), out, x, nominal(4), sensors.initial_memory(out, x, nominal(4)))
    torch.testing.assert_close(meas.accel, out.specific_force_b, atol=1e-5, rtol=0)


def test_mean_rate_adds_up_to_the_true_attitude():
    """In a motion where integrating one sample per tick loses a degree within two seconds.

    What is left is the lag of the low-pass, 1.6 microseconds here, at several rad/s.
    """
    motion, ep = RigidMotion(tumbling(4, size=1.5)), nominal(4)
    seen = fly(motion, AvionicsSensors(Avionics(imu=EXACT), dt=0.01), ep, 200, dt=0.01)
    start, end = motion.attitude(times(0.0, 4)), motion.attitude(times(2.0, 4))

    def error(rates):
        q = start
        for rate in rates:
            q = quat_mul(q, quat_exp(0.01 * rate))
        return 2 * quat_error(q, end)[:, :3].norm(dim=-1).max()

    assert error([m.gyro_mean for m in seen]) < 1e-5
    assert error([m.gyro for m in seen]) > math.radians(1.0)


def test_fixed_errors():
    """Bias, scale and mounting, at rest and in a steady turn about the body axis."""
    mu = 0.02
    ep = nominal(gyro_bias=[0.001, 0.002, -0.003], gyro_scale_error=[0.0, 0.0, 0.01], accel_bias=[0.1, 0.0, -0.1], imu_misalign=[0.0, mu, 0.0])
    spin = RigidMotion(lambda t: torch.cat([torch.zeros(len(t), 2, dtype=F64), torch.sin(t), torch.cos(t)], dim=-1))    # 2 rad/s about z
    sensors = AvionicsSensors(Avionics(imu=EXACT), dt=0.01)
    x, out = spin.at(times(0.0))
    rest = sensors.at_rest(times(0.0), out, x, ep, sensors.initial_memory(out, x, ep))
    # A chip pitched up by mu about y sees gravity, and the spin, lean toward its own -x.
    lean = np.array([-math.sin(mu), 0.0, math.cos(mu)])
    np.testing.assert_allclose(rest.accel[0], 9.80665 * lean + [0.1, 0.0, -0.1], atol=1e-9)
    np.testing.assert_allclose(rest.gyro[0], [0.001, 0.002, -0.003], atol=1e-12)
    meas = fly(spin, sensors, ep, 3, dt=0.01)[-1]
    expected = 2.0 * lean * [1.0, 1.0, 1.01] + [0.001, 0.002, -0.003]
    np.testing.assert_allclose(meas.gyro[0], expected, atol=1e-5)
    np.testing.assert_allclose(meas.gyro_mean[0], expected, atol=1e-6)


def test_noise_density_and_bandwidth_are_those_of_the_data_sheet():
    """One-sided power spectrum of the delivered samples, as a noise analyser would show it."""
    imu = Imu(rate=2000, gyro_noise_density=1e-3, accel_noise_density=0.02, bandwidth=100.0, bits=24, gyro_bias_instability=0.0)
    seen = noise_only(imu, nominal(100), 1100, dt=1 / 2000)[76:]
    gyro = torch.stack([m.gyro for m in seen]).numpy()
    accel = torch.stack([m.accel for m in seen]).numpy() - [0.0, 0.0, 9.80665]
    for signal, density in ((gyro, 1e-3), (accel, 0.02)):
        f, power = welch(signal, fs=2000, nperseg=512, axis=0, detrend=False)
        power = power.mean(axis=(1, 2))
        low = (f > 5) & (f < 16)
        assert math.sqrt(power[low].mean()) == pytest.approx(density, rel=0.04)
        corner = np.interp(-0.5, -power[f > 5] / density**2, f[f > 5])
        assert corner == pytest.approx(100.0, rel=0.08)


def test_a_sample_is_noisy_and_the_mean_over_a_tick_is_not():
    """RMS of a sample is density x sqrt(pi/2 bandwidth); the integrated angle walks with density x sqrt(t/2).

    The first is the limit of fast sampling. A filter that works on few samples per time constant lets less noise through:
    of each second's ``rate`` / 2 hertz the share (1 - s) / (1 + s), where s is what is left of a step after one sample.
    """
    for imu, left in [(Imu(rate=66600, bandwidth=1440.0, gyro_bias_instability=0.0), 1.0), (Imu(gyro_bias_instability=0.0), 0.93)]:
        seen = noise_only(imu, nominal(4000, sensor_noise_scale=2.0), 40, dt=0.01)
        s = math.exp(-2 * math.pi * imu.bandwidth / imu.rate)
        sample = 2.0 * imu.gyro_noise_density * math.sqrt(imu.rate / 2 * (1 - s) / (1 + s))
        assert sample == pytest.approx(left * 2.0 * imu.gyro_noise_density * math.sqrt(math.pi / 2 * imu.bandwidth), rel=0.005)
        assert float(seen[-1].gyro.std()) == pytest.approx(math.hypot(sample, math.radians(2000) / 2**15 / math.sqrt(12)), rel=0.02)
        angle = 0.01 * torch.stack([m.gyro_mean for m in seen]).sum(0)
        assert float(angle.std()) == pytest.approx(2.0 * imu.gyro_noise_density * math.sqrt(0.4 / 2), rel=0.03)
        speed = 0.01 * torch.stack([m.accel_mean for m in seen]).sum(0)[:, 0]
        assert float(speed.std()) == pytest.approx(2.0 * imu.accel_noise_density * math.sqrt(0.4 / 2), rel=0.05)


def allan_deviation(rate: np.ndarray, m: int) -> float:
    """From (T, rows) rates, over clusters of m samples."""
    means = rate[:len(rate) // m * m].reshape(-1, m, rate.shape[1]).mean(axis=1)
    return math.sqrt(0.5 * np.mean(np.diff(means, axis=0) ** 2))


def test_allan_deviation():
    """White noise falling with the root of time, then a hump of 0.62 times the bias instability.

    The curve of a Gauss-Markov process is the textbook one (IEEE Std 952, annex C).
    """
    imu, dt, tc = Imu(rate=6660, bandwidth=200.0), 2.0, DRIFT_TIME
    seen = noise_only(imu, nominal(250), 1350, dt=dt)[150:]
    rate = torch.stack([m.gyro_mean for m in seen]).flatten(1).numpy()
    for m in (1, 3, 10, 30, 95, 250):
        tau = m * dt
        white = imu.gyro_noise_density**2 / 2 / tau
        drift = 2 * imu.gyro_bias_instability**2 * tc / tau * (1 - tc / (2 * tau) * (3 - 4 * math.exp(-tau / tc) + math.exp(-2 * tau / tc)))
        assert allan_deviation(rate, m) == pytest.approx(math.sqrt(white + drift), rel=0.07), f"at {tau} s"
    assert allan_deviation(rate, 95) == pytest.approx(0.62 * imu.gyro_bias_instability, rel=0.07)


def test_range_resolution_and_their_gradients():
    imu = Imu(rate=1e6, bandwidth=1e5, gyro_range_dps=250.0, bits=8)
    sensors = AvionicsSensors(Avionics(imu=imu), dt=0.01)
    x, out = STILL.at(times(0.0, 2))
    x[:, S.OMEGA] = torch.tensor([[1.0, 0.1, 9.0], [-9.0, 0.0, 0.0]], dtype=F64)
    ep = EpisodeParams(nominal(2).data.requires_grad_(True))
    meas, _ = sensors(times(0.0, 2), out, x, ep, sensors.initial_memory(out, x, ep))
    step = math.radians(250.0) / 2**7
    gyro = meas.gyro.detach().numpy()
    np.testing.assert_allclose(gyro / step, np.round(gyro / step), atol=1e-9)
    np.testing.assert_allclose(gyro, [[1.0, 0.1, math.radians(250)], [-math.radians(250), 0.0, 0.0]], atol=step / 2 + 1e-9)
    meas.gyro.sum().backward()
    np.testing.assert_array_equal(ep.data.grad[:, param_slice("gyro_bias")], [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])


def test_bending_of_the_airframe_reaches_the_imu():
    """A gyro on a bent airframe reads the bending rate too, and its mean the change of the bending angle."""
    sensors = AvionicsSensors(Avionics(imu=EXACT), dt=0.01)
    x, out = STILL.at(times(0.0))
    angle = lambda t: 0.01 * math.sin(50 * t)  # noqa: E731
    memory = None
    for k in range(4):
        t = 0.01 * k
        v = lambda value: torch.tensor([[value, 0.0, 0.0]], dtype=F64)  # noqa: E731
        out.aux = {"flex_angle_imu": v(angle(t)), "flex_rate_imu": v(0.5 * math.cos(50 * t)), "flex_accel_imu": torch.tensor([[0.0, 3.0, 0.0]], dtype=F64)}
        memory = sensors.initial_memory(out, x, nominal()) if memory is None else memory
        meas, memory = sensors(times(t), out, x, nominal(), memory)
    assert float(meas.gyro[0, 0]) == pytest.approx(0.5 * math.cos(1.5), abs=1e-3)
    assert float(meas.gyro_mean[0, 0]) == pytest.approx((angle(0.03) - angle(0.02)) / 0.01, abs=1e-4)
    # Gravity tips over in the leaning axes of the chip, and the sideways acceleration adds.
    assert float(meas.accel[0, 1]) == pytest.approx(9.80665 * math.sin(angle(0.03)) + 3.0 * math.cos(angle(0.03)), abs=1e-3)


def test_an_imu_slower_than_the_control_loop_is_refused():
    with pytest.raises(ValueError, match="avionics.imu.rate"):
        AvionicsSensors(Avionics(imu=Imu(rate=50)), dt=0.01)
