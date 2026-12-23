"""Whether the filter knows how wrong it is, and how the attitude error grows without a reference."""

import math

import numpy as np
import pytest
import torch
from estimation.boosts import DT, END, F64, LIFTOFF, attitude_error, boost, sensor_errors, spread
from scipy.stats import chi2
from sensors.rigid_motion import RigidMotion

from ember_sim.core.math3d import quat_exp, quat_rotate_inv
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.estimation.ekf import SHAKING_RMS, SHAKING_TIME, EkfEstimator, EkfState
from ember_sim.sensors.avionics import AvionicsSensors, TickMeasurement
from ember_sim.spec.vehicle import Avionics

G = 9.80665


def nees(error, covariance):
    """Mean over the batch of the squared error in units of the covariance the filter claims."""
    return float((error * torch.linalg.solve(covariance, error)).sum(-1).mean())


def band(dof, batch):
    """Where that mean lies in 99.9 percent of all batches if the filter is right."""
    return chi2.ppf([0.0005, 0.9995], dof * batch) / batch


def test_attitude_error_grows_like_the_integral_of_the_gyro(boosts):
    """No filter can do better while the accelerometer feels thrust.

    Per axis: bias times time, and the random walk of the white noise. On top of that the tilt keeps
    what it had on the pad: accelerometer bias over g, and the mounting error of the IMU.
    """
    duration, density = (END - LIFTOFF) * DT, Avionics().imu.gyro_noise_density
    drift = math.hypot(spread("gyro_bias") * duration, density * math.sqrt(duration / 2))
    start = math.hypot(spread("accel_bias") / G, spread("imu_misalign"))
    assert math.degrees(drift) == pytest.approx(0.20, abs=0.01) and math.degrees(start) == pytest.approx(0.89, abs=0.01)
    for name, error in boosts.attitude.items():
        launch, end = error[LIFTOFF], error[END]
        assert float(launch[:, :2].std()) == pytest.approx(start, rel=0.1), name
        assert float((end - launch).std()) == pytest.approx(drift, rel=0.08), name
        assert float(end[:, :2].std()) == pytest.approx(math.hypot(start, drift), rel=0.1), name


def test_consistency_in_a_boost(boosts):
    """With all errors of the sensors, including scale errors the filter does not know of."""
    p, (low, high) = boosts.ekf.covariance, band(3, boosts.ep.batch)
    assert low < nees(boosts.attitude["ekf"][END], p[:, :3, :3]) < high
    assert low < nees(boosts.gyro_bias - boosts.ekf.gyro_bias, p[:, 3:6, 3:6]) < high


def test_waiting_on_a_shaking_pad(batch=300, seconds=10.0, dt=0.02):
    """The filter learns the gyro bias about both horizontal axes, and knows how well.

    It also knows that no amount of waiting makes the tilt better than the accelerometer.
    """
    avionics = Avionics()
    sensors, ekf = AvionicsSensors(avionics, dt=dt), EkfEstimator(avionics, dt=dt)
    ep = sensor_errors(batch, 11, ("gyro_bias", "accel_bias", "imu_misalign"))
    q = quat_exp(torch.tensor([[0.05, -0.03, 0.4]], dtype=F64))
    x, out = RigidMotion(lambda t: q.expand(len(t), 4)).at(torch.zeros(batch, 1, dtype=F64))
    t, weight = x[:, :1], out.specific_force_b
    sensed = sensors.initial_memory(out, x, ep)
    memory = ekf.initial_memory(sensors.at_rest(t, out, x, ep, sensed), x)
    before = EkfState.unpack(memory)
    g, shaking, keep = torch.Generator().manual_seed(2), 0.0, math.exp(-dt / SHAKING_TIME)
    for _ in range(round(seconds / dt)):
        kick = SHAKING_RMS * torch.randn(batch, 3, generator=g, dtype=F64)
        shaking = keep * shaking + math.sqrt(1 - keep**2) * kick
        out.specific_force_b = weight + shaking
        meas, sensed = sensors(t, out, x, ep, sensed, g)
        nav, memory = ekf(t, meas, x, memory)
    after = EkfState.unpack(memory)
    error, bias = attitude_error(x[:, S.QUAT], nav.quat), ep.gyro_bias + sensed[:, 16:19] - after.gyro_bias
    for e, block, dof in ((error, slice(0, 3), 3), (bias, slice(3, 6), 3), (torch.cat([error, bias], -1), slice(0, 6), 6)):
        low, high = band(dof, batch)
        assert low < nees(e, after.covariance[:, block, block]) < high
    assert float(bias[:, :2].std()) < 0.5 * spread("gyro_bias")
    assert float(after.covariance[:, 0, 0].mean() / before.covariance[:, 0, 0].mean()) == pytest.approx(1.0, abs=0.15)
    torch.testing.assert_close(nav.omega, meas.gyro - after.gyro_bias)


def test_thrust_is_not_mistaken_for_gravity():
    """One second of thrust of exactly one weight along an axis that leans by 10 degrees.

    The complementary filter of the firmware gives up 6 of the 10 degrees (see test_mahony).
    """
    lean = quat_exp(torch.tensor([[math.radians(10), 0.0, 0.0]], dtype=F64))
    x = torch.zeros(1, 17, dtype=F64)
    x[:, S.QUAT] = lean
    ekf, zero, one = EkfEstimator(Avionics(), dt=DT), torch.zeros(1, 3, dtype=F64), torch.ones(1, 1, dtype=F64)
    reading = lambda f: TickMeasurement(zero, f, 101325 * one, one, zero, f, 288.15 * one)  # noqa: E731
    memory = ekf.initial_memory(reading(G * quat_rotate_inv(lean, torch.tensor([[0.0, 0.0, 1.0]], dtype=F64))), x)
    for _ in range(100):
        nav, memory = ekf(one, reading(torch.tensor([[0.0, 0.0, G]], dtype=F64)), x, memory)
    assert math.degrees(float(attitude_error(lean, nav.quat).norm())) < 0.2


def test_dead_reckoning_of_the_horizontal_motion():
    """With perfect sensors velocity and position are right without any GPS."""
    x_of = lambda t: 0.5 * 3.0 * torch.clamp(t - 0.2, min=0) ** 3  # noqa: E731
    motion = RigidMotion(lambda t: quat_exp(torch.cat([0.2 * torch.sin(t), 0.1 * t, 0 * t], dim=-1)),
                         lambda t: torch.cat([x_of(t), 5 - 2 * x_of(t), 4 * t**2], dim=-1))
    avionics, ep = Avionics(), EpisodeParams.nominal(1, dtype=F64)
    sensors, ekf, memory = AvionicsSensors(avionics, dt=DT), EkfEstimator(avionics, dt=DT), None
    for k in range(201):
        t = torch.full((1, 1), k * DT, dtype=F64)
        x, out = motion.at(t)
        if memory is None:
            sensed = sensors.initial_memory(out, x, ep)
            memory = ekf.initial_memory(sensors.at_rest(t, out, x, ep, sensed), x)
        meas, sensed = sensors(t, out, x, ep, sensed)
        nav, memory = ekf(t, meas, x, memory)
    np.testing.assert_allclose(nav.velocity[0, :2], x[0, 7:9], atol=0.05)
    np.testing.assert_allclose(nav.position[0, :2], x[0, 0:2], atol=0.05)
    assert abs(float(x[0, 1])) > 10


def test_more_steps_per_tick_change_nothing():
    motion, ep, avionics = boost(3), sensor_errors(3, 1), Avionics()
    sensors, results = AvionicsSensors(avionics, dt=DT), []
    for steps in (1, 5):
        ekf, g, memory = EkfEstimator(avionics, dt=DT, steps=steps), torch.Generator().manual_seed(0), None
        for k in range(100):
            t = torch.full((3, 1), k * DT, dtype=F64)
            x, out = motion.at(t)
            if memory is None:
                sensed = sensors.initial_memory(out, x, ep)
                memory = ekf.initial_memory(sensors.at_rest(t, out, x, ep, sensed), x)
            meas, sensed = sensors(t, out, x, ep, sensed, g)
            nav, memory = ekf(t, meas, x, memory)
        results.append(nav)
    torch.testing.assert_close(results[0].quat, results[1].quat, rtol=0, atol=1e-5)
    torch.testing.assert_close(results[0].velocity, results[1].velocity, rtol=0, atol=1e-3)
