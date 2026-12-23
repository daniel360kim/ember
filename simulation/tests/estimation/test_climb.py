"""The baro-inertial filter against a full Kalman filter, and on a climb."""

import numpy as np
import pytest
from estimation.boosts import DT, F64, LIFTOFF, fly

from ember_sim.core.params import EpisodeParams
from ember_sim.estimation.climb import OFFSET_RMS, OFFSET_TIME, ClimbFilter
from ember_sim.spec.vehicle import Barometer, Imu

METRES_PER_PASCAL = 44330 * 0.1902949 / 101325      # of the barometric formula at sea level


@pytest.mark.parametrize("barometer", [Barometer(), Barometer(time_constant=0.0), Barometer(rate=25, noise=5.0, time_constant=0.1)])
def test_gain_is_where_a_full_kalman_filter_settles(barometer):
    """Covariance propagated in small steps and updated sample by sample, starting from ignorance."""
    imu, design = Imu(), ClimbFilter(barometer, Imu(), dt=DT)
    lag, noise = max(barometer.time_constant, 0.1 * DT), barometer.noise * METRES_PER_PASCAL
    a = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [1 / lag, 0, 0, -1 / lag]])
    q = np.diag([0, imu.accel_noise_density**2 / 2, 2 * OFFSET_RMS**2 / OFFSET_TIME, 2 * noise**2 / lag])
    h, p = 2e-4, np.eye(4)
    step, half = np.eye(4) + h * a + 0.5 * h * h * a @ a, np.eye(4) + 0.5 * h * a
    see = np.array([0, 0, 0, 1.0])
    for _ in range(round(8 * barometer.rate)):
        for _ in range(round(1 / barometer.rate / h)):
            p = step @ p @ step.T + h * half @ q @ half.T
        gain = p @ see / (see @ p @ see + (0.1 * noise) ** 2 + 1e-8)
        p = p - np.outer(gain, see @ p)
    np.testing.assert_allclose(design.gain[0], gain, rtol=0.02, atol=2e-3)
    np.testing.assert_allclose(np.sqrt(np.diag(design.covariance))[:3], np.sqrt(np.diag(p))[:3], rtol=0.02)


def test_no_lag_in_a_climb_on_a_hot_day():
    """Noise-free sensors, 2 g up to 30 m/s and 45 m at 35 degrees C. The filter is right.

    The differentiated barometer of the firmware trails and takes the thin warm air for less height.
    """
    b = fly(EpisodeParams.nominal(2, dtype=F64), temperature=308.15)
    assert b.speed[-1].max() > 29.0
    assert b.altitude["ekf"].abs().max() < 0.05 and b.climb["ekf"].abs().max() < 0.05
    short = 1 - 288.15 / 308.15
    # Barometer 50 ms, plus 60 ms of smoothing and half a sample for the climb rate.
    assert float(b.altitude["mahony"][-10:].mean()) == pytest.approx(-0.050 * 30 - short * 45, rel=0.15)
    assert float(b.climb["mahony"][-10:].mean()) == pytest.approx(-10 * (0.05 + 0.06 + 0.01) - short * 30, rel=0.15)


def test_accuracy_with_real_sensors(boosts):
    """Within what the filter claims, although the attitude is wrong by a degree and the barometer by 12 Pa RMS."""
    claimed = np.sqrt(np.diag(ClimbFilter(Barometer(), Imu(), dt=DT).covariance))
    altitude, climb = boosts.altitude["ekf"], boosts.climb["ekf"]
    offset = -boosts.ep.baro_bias[:, 0] * METRES_PER_PASCAL      # a wrong pressure is a wrong altitude, for good
    assert (altitude - offset)[150:].std() < 1.3 * claimed[0] < 0.1
    assert climb[150:].std() < 1.1 * claimed[1] < 0.2
    assert climb[2:LIFTOFF].abs().max() < 0.5, "the offset must not look like a climb at launch"
    rms = lambda e: float(e[150:].square().mean().sqrt())  # noqa: E731
    assert rms(boosts.climb["mahony"]) > 8 * rms(climb)
